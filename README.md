# claude-code-proxy

This lets Claude Code use the internal models in every Dev Spaces workspace and project, with no
per-project setup.

Claude Code talks to a single base URL using the Anthropic Messages API. The internal models use OpenAI
chat-completions, and each one has its own host and key. `proxy.py` listens on `127.0.0.1:4000`. It picks
the backend from the request's `model` field and translates in both directions, streaming and tool calls
included. It needs only the standard library, so it runs on the tools container's Python 3.9 with nothing
to install.

## How it reaches every workspace

`install.sh` creates three objects in your Dev Spaces namespace. They carry the automount labels, so every
workspace you own mounts them when it starts:

| Object | Mounted at | Holds |
|---|---|---|
| ConfigMap `claude-proxy` | `/opt/claude-proxy/proxy.py` | the proxy |
| Secret `claude-proxy-config` | `/etc/claude-proxy/config.json` | model URLs and keys |
| ConfigMap `claude-code-managed` | `/etc/claude-code/managed-settings.json` | Claude Code settings |

Claude Code reads `managed-settings.json` in every project, both the CLI and the VS Code extension. The
file does three things:

- It points Claude Code at the proxy with the `ANTHROPIC_*` env vars.
- It denies Claude itself from reading or editing the keys file.
- It runs `proxy.py ensure` in a `SessionStart` hook. The hook starts the proxy if it is not running, so a
  restarted workspace needs nothing from you.

## Install (once, from any workspace terminal)

1. Log in to the cluster with `oc login`.
2. Create your config. It is git-ignored, so the keys stay out of the repo:

   ```bash
   cp config.example.json config.json
   ```

   Fill in `api_key` for each model you have a key for. The proxy skips models that have no key.
   - The key under `models` is the name Claude Code sends.
   - `model` is the upstream model id, when it differs from that name.
   - `max_tokens` is the most output tokens the server allows. The proxy caps each request at this value.
   - `vision: false` replaces images with a short text note, so the server does not reject the request.
   - `default` handles any model name the config does not list.
3. Run the installer:

   ```bash
   ./install.sh
   ```

4. Restart your workspaces, this first time only, so they mount the objects. Then open Claude Code. Its
   `SessionStart` hook starts the proxy.

To change keys, models or settings later, edit the file and run `./install.sh` again. Running workspaces
pick up the change within about a minute. Then run `python3 /opt/claude-proxy/proxy.py stop`, and the next
Claude Code session starts the proxy with the new config.

To uninstall:

```bash
oc delete configmap claude-proxy claude-code-managed
oc delete secret claude-proxy-config
```

## Use

- Switch models at any time with `/model <name>`, for example `/model minimaxm3`.
- Background tasks use the model set in `ANTHROPIC_DEFAULT_HAIKU_MODEL`.
- Check the proxy with `python3 /opt/claude-proxy/proxy.py status`. Use `logs` to see one line per request;
  the log never contains keys or prompts.
- Managed settings take precedence over user and project settings. To change the default models, edit
  `managed-settings.json` and run `./install.sh` again.

## Troubleshooting

- If the VS Code extension asks you to sign in, set `claudeCode.disableLoginPrompt` to `true` in the VS
  Code settings.
- If requests to `127.0.0.1:4000` go through the corporate proxy, add `127.0.0.1` to `NO_PROXY` for the
  editor.
- If the mounts are missing after a restart, your cluster may restrict automount paths. Run
  `ls /opt/claude-proxy /etc/claude-proxy /etc/claude-code` and ask the platform team.

## Limits

- Reasoning tokens are not passed to Claude Code. While the model reasons, the proxy sends keep-alive pings.
- Token counting (`/v1/messages/count_tokens`) is an estimate of about 4 characters per token.
- PDF and other document blocks are replaced with a text note. Server-side tools such as web search are
  dropped.
- The deny rules block Claude's Read and Edit tools only. A shell command can still read the mounted
  Secret file.

## Tests

```bash
python3 -m unittest
```
