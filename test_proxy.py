"""proxy.py tests. Stdlib only: python3 -m unittest (Python 3.9+)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

import proxy

HERE = os.path.dirname(os.path.abspath(__file__))
BACKEND = {"model": "up-model", "max_tokens": 100, "vision": False}

STREAM = [
    {"choices": [{"delta": {"reasoning_content": "thinking"}}]},
    {"choices": [{"delta": {"content": "Hel"}}]},
    {"choices": [{"delta": {"content": "lo"}}]},
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "Read"}}]}}]},
    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": '{"a":'}}]}}]},
    {
        "choices": [
            {
                "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]},
                "finish_reason": "tool_calls",
            }
        ]
    },
    {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 2}},
]


class FakeUpstream(BaseHTTPRequestHandler):
    seen: ClassVar[list[dict[str, Any]]] = []

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeUpstream.seen.append({"auth": self.headers["Authorization"], **body})
        if body["model"] == "too-long":
            raw = b'{"error": "maximum context length is 170000 tokens"}'
            self.send_response(400)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for chunk in STREAM:
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def serve(handler: Any) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


class TranslationTest(unittest.TestCase):
    def test_request(self) -> None:
        body = {
            "model": "glm53",
            "max_tokens": 32000,
            "stream": True,
            "system": [{"type": "text", "text": "be terse"}],
            "tools": [
                {"name": "Read", "description": "read", "input_schema": {"type": "object"}},
                {"type": "web_search_20250305", "name": "web_search"},
            ],
            "tool_choice": {"type": "any"},
            "messages": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "hmm"},
                        {"type": "tool_use", "id": "t1", "name": "Read", "input": {"p": 1}},
                    ],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": [{"type": "text", "text": "ok"}],
                            "is_error": True,
                        },
                        {"type": "text", "text": "next"},
                        {"type": "image", "source": {"type": "base64", "data": "x"}},
                    ],
                },
            ],
        }

        req = proxy.to_openai(body, BACKEND)

        self.assertEqual(req["model"], "up-model")
        self.assertEqual(req["max_tokens"], 100)
        self.assertEqual(req["stream_options"], {"include_usage": True})
        self.assertEqual(req["tool_choice"], "required")
        self.assertEqual([t["function"]["name"] for t in req["tools"]], ["Read"])
        call = {"id": "t1", "type": "function", "function": {"name": "Read", "arguments": '{"p": 1}'}}
        self.assertEqual(
            req["messages"],
            [
                {"role": "system", "content": "be terse"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "t1", "content": "[tool error] ok"},
                {"role": "user", "content": "next\n[image omitted: model has no vision]"},
            ],
        )

    def test_vision_images_follow_tool_results(self) -> None:
        image = {"type": "image", "source": {"media_type": "image/png", "data": "QQ=="}}
        result = {"type": "tool_result", "tool_use_id": "t1", "content": [image]}
        body = {"messages": [{"role": "user", "content": [result]}]}

        messages = proxy.to_openai(body, {**BACKEND, "vision": True})["messages"]

        self.assertEqual(messages[0], {"role": "tool", "tool_call_id": "t1", "content": ""})
        self.assertEqual(
            messages[1]["content"],
            [{"type": "image_url", "image_url": {"url": "data:image/png;base64,QQ=="}}],
        )

    def test_response(self) -> None:
        call = {"id": "c1", "function": {"name": "Bash", "arguments": "{}"}}
        resp = {
            "choices": [{"finish_reason": "stop", "message": {"content": "done", "tool_calls": [call]}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        }

        msg = proxy.to_anthropic(resp, "glm53")

        self.assertEqual(msg["stop_reason"], "tool_use")
        self.assertEqual(
            msg["content"],
            [
                {"type": "text", "text": "done"},
                {"type": "tool_use", "id": "c1", "name": "Bash", "input": {}},
            ],
        )
        self.assertEqual(msg["usage"], {"input_tokens": 7, "output_tokens": 3})


class ServerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.upstream = serve(FakeUpstream)
        url = f"http://127.0.0.1:{self.upstream.server_port}/v1"
        proxy.Handler.config = proxy.load_config_data(
            {
                "default": "glm53",
                "models": {
                    "glm53": {"url": url, "api_key": "k1", "model": "up"},
                    "small": {"url": url, "api_key": "k2", "model": "too-long"},
                    "nokey": {"url": url, "api_key": ""},
                },
            }
        )
        self.server = serve(proxy.Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def tearDown(self) -> None:
        for server in (self.server, self.upstream):
            server.shutdown()
            server.server_close()

    def post(self, body: dict[str, Any]) -> Any:
        req = urllib.request.Request(
            self.url + "/v1/messages?beta=true",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        return urllib.request.urlopen(req, timeout=10)

    def test_stream_end_to_end(self) -> None:
        body = {"model": "unknown", "max_tokens": 10, "stream": True, "messages": [{"role": "user", "content": "hi"}]}

        with self.post(body) as resp:
            lines = resp.read().decode().splitlines()
        events = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]

        self.assertEqual(FakeUpstream.seen[-1]["auth"], "Bearer k1")  # unknown -> default
        self.assertEqual(
            [e["type"] for e in events],
            ["message_start"]
            + ["content_block_start", "content_block_delta", "content_block_delta", "content_block_stop"] * 2
            + ["message_delta", "message_stop"],
        )
        self.assertEqual(
            events[5]["content_block"], {"type": "tool_use", "id": "c1", "name": "Read", "input": {}}
        )
        args = "".join(e["delta"].get("partial_json", "") for e in events[6:8])
        self.assertEqual(json.loads(args), {"a": 1})
        self.assertEqual(events[9]["delta"]["stop_reason"], "tool_use")
        self.assertEqual(events[9]["usage"]["output_tokens"], 2)

    def test_context_overflow_maps_to_prompt_too_long(self) -> None:
        body = {"model": "small", "messages": [{"role": "user", "content": "hi"}]}

        with self.assertRaises(urllib.error.HTTPError) as err:
            self.post(body)

        self.assertEqual(err.exception.code, 400)
        error = json.loads(err.exception.read())["error"]
        self.assertEqual(error["type"], "invalid_request_error")
        self.assertTrue(error["message"].startswith("prompt is too long"))

    def test_models_without_key_are_skipped(self) -> None:
        with urllib.request.urlopen(self.url + "/health", timeout=10) as resp:
            self.assertEqual(json.load(resp)["models"], ["glm53", "small"])


class LifecycleTest(unittest.TestCase):
    def test_ensure_status_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            config = os.path.join(tmp, "config.json")
            with open(config, "w") as f:
                json.dump({"default": "m", "models": {"m": {"url": "http://127.0.0.1:9", "api_key": "k"}}}, f)
            env = {**os.environ, "CLAUDE_PROXY_CONFIG": config, "CLAUDE_PROXY_PORT": "4987", "CLAUDE_PROXY_RUN_DIR": tmp}

            def run(cmd: str) -> subprocess.CompletedProcess[str]:
                script = os.path.join(HERE, "proxy.py")
                return subprocess.run([sys.executable, script, cmd], env=env, capture_output=True, text=True)

            try:
                ensure = run("ensure")
                self.assertEqual((ensure.returncode, ensure.stdout), (0, ""))  # silent: hook output
                self.assertEqual(run("ensure").returncode, 0)  # already up: no second server
                self.assertIn("PROXY: UP", run("status").stdout)
            finally:
                run("stop")
            self.assertIn("PROXY: DOWN", run("status").stdout)


if __name__ == "__main__":
    unittest.main()
