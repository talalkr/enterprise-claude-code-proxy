#!/usr/bin/env python3
"""Claude Code -> OpenAI chat-completions proxy. Stdlib only, Python 3.9+.

Claude Code speaks the Anthropic Messages API to one base URL. The internal models
speak OpenAI chat-completions, each on its own host with its own key. This proxy
serves POST /v1/messages on localhost, picks the backend by the request's `model`,
translates the request and the (streamed) answer, and returns Anthropic format.

Usage: proxy.py serve | ensure | start | stop | status | logs | check [config]
  ensure  start in the background unless already up; silent on success. Claude
          Code's SessionStart hook runs it, so a restarted workspace needs nothing.

Config: $CLAUDE_PROXY_CONFIG or /etc/claude-proxy/config.json (install.sh mounts
it there; see config.example.json). Port: $CLAUDE_PROXY_PORT or 4000.
Log and pid file: $CLAUDE_PROXY_RUN_DIR or /tmp.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, ClassVar

CONFIG_PATH = os.environ.get("CLAUDE_PROXY_CONFIG", "/etc/claude-proxy/config.json")
PORT = int(os.environ.get("CLAUDE_PROXY_PORT", "4000"))
RUN_DIR = os.environ.get("CLAUDE_PROXY_RUN_DIR", "/tmp")
LOG = os.path.join(RUN_DIR, "claude-proxy.log")
PID = os.path.join(RUN_DIR, "claude-proxy.pid")
TIMEOUT = 600  # seconds per socket read: reasoning models can think for minutes
PING_EVERY = 10  # seconds: keep Claude Code's stream alive while the model reasons

STOP_REASONS = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}
ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    529: "overloaded_error",
}


def load_config(path: str) -> dict[str, Any]:
    with open(path) as f:
        return load_config_data(json.load(f))


def load_config_data(cfg: dict[str, Any]) -> dict[str, Any]:
    models = {}
    for name, m in cfg["models"].items():
        if not m.get("api_key"):
            print(f"claude-proxy: skipping {name}: no api_key", file=sys.stderr)
            continue
        url = m["url"].rstrip("/")
        if not url.endswith("/chat/completions"):
            url += "/chat/completions"
        models[name] = {**m, "url": url, "model": m.get("model", name)}
    if cfg.get("default") not in models:
        sys.exit(
            f"claude-proxy: default {cfg.get('default')!r} is not a model with a key"
        )
    return {"default": cfg["default"], "models": models}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


# ---- request: Anthropic -> OpenAI -------------------------------------------------


def text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(b.get("text", "") for b in content if b.get("type") == "text")


def user_parts(blocks: list[dict[str, Any]], vision: bool) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    for b in blocks:
        kind = b.get("type")
        if kind == "text":
            parts.append({"type": "text", "text": b.get("text", "")})
        elif kind == "image" and vision:
            src = b.get("source", {})
            if src.get("type") == "url":
                url = src["url"]
            else:
                url = f"data:{src.get('media_type')};base64,{src.get('data')}"
            parts.append({"type": "image_url", "image_url": {"url": url}})
        elif kind == "image":
            parts.append(
                {"type": "text", "text": "[image omitted: model has no vision]"}
            )
        elif kind == "document":
            parts.append({"type": "text", "text": "[document omitted: not supported]"})
    return parts


def as_content(parts: list[dict[str, Any]]) -> Any:
    """Plain string when there is no image: every server accepts that."""
    if all(p["type"] == "text" for p in parts):
        return "\n".join(p["text"] for p in parts)
    return parts


def to_openai_messages(body: dict[str, Any], vision: bool) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if body.get("system"):
        out.append({"role": "system", "content": text_of(body["system"])})
    for msg in body["messages"]:
        content = msg["content"]
        if isinstance(content, str):
            out.append({"role": msg["role"], "content": content})
        elif msg["role"] == "assistant":
            calls = [
                {
                    "id": b["id"],
                    "type": "function",
                    "function": {
                        "name": b["name"],
                        "arguments": json.dumps(b["input"]),
                    },
                }
                for b in content
                if b.get("type") == "tool_use"
            ]
            text = text_of(content)
            m: dict[str, Any] = {"role": "assistant", "content": text or None}
            if calls:
                m["tool_calls"] = calls
            elif not text:
                m["content"] = ""
            out.append(m)
        else:
            # Tool results become `tool` messages, which must come right after the
            # assistant turn. Their images (vision only) follow in a user message.
            blocks, images = [], []
            for b in content:
                if b.get("type") != "tool_result":
                    blocks.append(b)
                    continue
                inner = b.get("content", "")
                if isinstance(inner, str):
                    inner = [{"type": "text", "text": inner}]
                parts = user_parts(inner, vision)
                text = "\n".join(p["text"] for p in parts if p["type"] == "text")
                if b.get("is_error"):
                    text = "[tool error] " + text
                out.append(
                    {"role": "tool", "tool_call_id": b["tool_use_id"], "content": text}
                )
                images += [p for p in parts if p["type"] != "text"]
            parts = user_parts(blocks, vision) + images
            if parts:
                out.append({"role": "user", "content": as_content(parts)})
    return out


def to_openai(body: dict[str, Any], backend: dict[str, Any]) -> dict[str, Any]:
    req: dict[str, Any] = {
        "model": backend["model"],
        "messages": to_openai_messages(body, backend.get("vision", False)),
        "max_tokens": min(
            body.get("max_tokens", 4096), backend.get("max_tokens", 1 << 30)
        ),
        "stream": bool(body.get("stream")),
    }
    if req["stream"]:
        req["stream_options"] = {"include_usage": True}
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("stop_sequences", "stop"),
    ):
        if src in body:
            req[dst] = body[src]
    tools = [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t["input_schema"],
            },
        }
        for t in body.get("tools", [])
        if "input_schema" in t  # server tools (web search etc.) have none: skip
    ]
    if tools:
        req["tools"] = tools
        choice = body.get("tool_choice", {}).get("type")
        if choice == "any":
            req["tool_choice"] = "required"
        elif choice == "tool":
            req["tool_choice"] = {
                "type": "function",
                "function": {"name": body["tool_choice"]["name"]},
            }
        elif choice in ("auto", "none"):
            req["tool_choice"] = choice
    return req


# ---- response: OpenAI -> Anthropic ------------------------------------------------


def parse_args(raw: str | None) -> Any:
    try:
        return json.loads(raw or "{}")
    except ValueError:
        return {}


def to_anthropic(resp: dict[str, Any], model: str) -> dict[str, Any]:
    choice = resp["choices"][0]
    msg = choice.get("message") or {}
    content: list[dict[str, Any]] = []
    if msg.get("content"):
        content.append({"type": "text", "text": msg["content"]})
    for c in msg.get("tool_calls") or []:
        content.append(
            {
                "type": "tool_use",
                "id": c.get("id") or new_id("toolu"),
                "name": c["function"]["name"],
                "input": parse_args(c["function"].get("arguments")),
            }
        )
    usage = resp.get("usage") or {}
    has_tool = any(b["type"] == "tool_use" for b in content)
    return {
        "id": new_id("msg"),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": "tool_use"
        if has_tool
        else STOP_REASONS.get(choice.get("finish_reason"), "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
        },
    }


class SSE:
    """Writes Anthropic stream events and tracks the open content block."""

    def __init__(self, wfile: Any) -> None:
        self.wfile = wfile
        self.index = -1
        self.block: Any = None  # "text", ("tool", n) or None
        self.last = time.monotonic()

    def send(self, event: str, data: dict[str, Any]) -> None:
        self.wfile.write(f"event: {event}\ndata: {json.dumps(data)}\n\n".encode())
        self.wfile.flush()
        self.last = time.monotonic()

    def open(self, key: Any, block: dict[str, Any]) -> None:
        self.close()
        self.index += 1
        self.block = key
        self.send(
            "content_block_start",
            {
                "type": "content_block_start",
                "index": self.index,
                "content_block": block,
            },
        )

    def close(self) -> None:
        if self.block is not None:
            self.send(
                "content_block_stop",
                {"type": "content_block_stop", "index": self.index},
            )
            self.block = None

    def delta(self, delta: dict[str, Any]) -> None:
        self.send(
            "content_block_delta",
            {"type": "content_block_delta", "index": self.index, "delta": delta},
        )


def relay_stream(upstream: Any, sse: SSE, model: str) -> None:
    sse.send(
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": new_id("msg"),
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )
    finish, used_tool, usage = None, False, {}
    for line in upstream:
        line = line.strip()
        if not line.startswith(b"data:"):
            continue
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        chunk = json.loads(data)
        usage = chunk.get("usage") or usage
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                if sse.block != "text":
                    sse.open("text", {"type": "text", "text": ""})
                sse.delta({"type": "text_delta", "text": delta["content"]})
            for call in delta.get("tool_calls") or []:
                fn = call.get("function") or {}
                key = ("tool", call.get("index", 0))
                if sse.block != key:
                    used_tool = True
                    block = {
                        "type": "tool_use",
                        "id": call.get("id") or new_id("toolu"),
                        "name": fn.get("name", ""),
                        "input": {},
                    }
                    sse.open(key, block)
                if fn.get("arguments"):
                    sse.delta(
                        {"type": "input_json_delta", "partial_json": fn["arguments"]}
                    )
            if (
                time.monotonic() - sse.last > PING_EVERY
            ):  # reasoning tokens: not relayed
                sse.send("ping", {"type": "ping"})
            finish = choice.get("finish_reason") or finish
    sse.close()
    stop = "tool_use" if used_tool else STOP_REASONS.get(finish or "stop", "end_turn")
    sse.send(
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {
                "input_tokens": usage.get("prompt_tokens", 0),
                "output_tokens": usage.get("completion_tokens", 0),
            },
        },
    )
    sse.send("message_stop", {"type": "message_stop"})


def error_body(status: int, message: str) -> dict[str, Any]:
    return {
        "type": "error",
        "error": {"type": ERROR_TYPES.get(status, "api_error"), "message": message},
    }


def upstream_error(name: str, status: int, detail: str) -> str:
    text = f"upstream {name} returned HTTP {status}: {detail[:500]}"
    low = detail.lower()
    if status == 400 and "context" in low and ("length" in low or "too long" in low):
        text = (
            "prompt is too long: " + text
        )  # makes Claude Code compact the conversation
    return text


# ---- server -----------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    config: ClassVar[dict[str, Any]] = {}

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write(f"{time.strftime('%H:%M:%S')} {format % args}\n")

    def reply(self, status: int, data: dict[str, Any]) -> None:
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_HEAD(self) -> None:
        self.send_response(200)
        self.end_headers()

    def do_GET(self) -> None:
        self.reply(
            200,
            {
                "ok": True,
                "default": self.config["default"],
                "models": sorted(self.config["models"]),
            },
        )

    def do_POST(self) -> None:
        path = self.path.split("?")[0]
        try:
            body = json.loads(
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
            )
        except ValueError:
            self.reply(400, error_body(400, "request body is not JSON"))
            return
        if (
            path == "/v1/messages/count_tokens"
        ):  # rough estimate: ~4 characters per token
            self.reply(200, {"input_tokens": len(json.dumps(body)) // 4})
        elif path == "/v1/messages":
            self.messages(body)
        else:
            self.reply(404, error_body(404, f"no route {path}"))

    def messages(self, body: dict[str, Any]) -> None:
        models = self.config["models"]
        name = body.get("model", "")
        if name not in models:
            self.log_message("unknown model %r: using %s", name, self.config["default"])
            name = self.config["default"]
        backend = models[name]
        request = urllib.request.Request(
            backend["url"],
            data=json.dumps(to_openai(body, backend)).encode(),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {backend['api_key']}",
            },
        )
        try:
            upstream = urllib.request.urlopen(request, timeout=TIMEOUT)
        except urllib.error.HTTPError as e:
            status = e.code if e.code >= 400 else 502
            detail = e.read().decode(errors="replace")
            self.reply(status, error_body(status, upstream_error(name, e.code, detail)))
            return
        except (urllib.error.URLError, OSError) as e:
            self.reply(502, error_body(502, f"upstream {name} unreachable: {e}"))
            return
        with upstream:
            if not body.get("stream"):
                self.reply(200, to_anthropic(json.load(upstream), name))
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            sse = SSE(self.wfile)
            try:
                relay_stream(upstream, sse, name)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Claude Code cancelled the request
            except (OSError, ValueError) as e:
                sse.send(
                    "error", error_body(502, f"upstream {name} stream failed: {e}")
                )


def serve() -> None:
    Handler.config = load_config(CONFIG_PATH)
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    server.daemon_threads = True
    with open(PID, "w") as f:
        f.write(str(os.getpid()))
    names = ", ".join(Handler.config["models"])
    print(f"claude-proxy on http://127.0.0.1:{PORT}: {names}", file=sys.stderr, flush=True)
    server.serve_forever()


def healthy() -> bool:
    # No HTTP(S)_PROXY for our own health check: the corporate proxy cannot reach it.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        opener.open(f"http://127.0.0.1:{PORT}/health", timeout=2).close()
    except OSError:
        return False
    return True


def tail(path: str, lines: int) -> str:
    try:
        with open(path, errors="replace") as f:
            return "".join(f.readlines()[-lines:])
    except OSError:
        return ""


def start(quiet: bool) -> int:
    if not healthy():
        with open(LOG, "ab") as log:
            subprocess.Popen(
                [sys.executable, "-s", os.path.abspath(__file__), "serve"],
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=log,
                start_new_session=True,  # outlives the hook or shell that started it
            )
        for _ in range(20):
            time.sleep(0.5)
            if healthy():
                break
        else:
            print(tail(LOG, 20) + f"PROXY: DOWN (log: {LOG})", file=sys.stderr)
            return 1
    if not quiet:
        print(f"PROXY: UP on port {PORT}")
    return 0


def stop() -> int:
    try:
        with open(PID) as f:
            os.kill(int(f.read()), signal.SIGTERM)
        os.remove(PID)
    except (OSError, ValueError):
        pass
    print("PROXY: STOPPED")
    return 0


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "status"
    if cmd == "serve":
        serve()
    elif cmd in ("ensure", "start"):
        return start(quiet=cmd == "ensure")
    elif cmd == "stop":
        return stop()
    elif cmd == "status":
        print(f"PROXY: {'UP' if healthy() else 'DOWN'} on port {PORT}")
    elif cmd == "logs":
        print(tail(LOG, 50), end="")
    elif cmd == "check":
        cfg = load_config(argv[1] if len(argv) > 1 else CONFIG_PATH)
        print(f"CONFIG: OK default={cfg['default']} models={', '.join(cfg['models'])}")
    else:
        print(__doc__, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
