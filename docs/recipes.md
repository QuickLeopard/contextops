# Integration recipes

`contextops proxy` speaks Anthropic's native `/v1/messages` protocol (plus a
chat-only OpenAI shape), so any tool that lets you override a provider's
base URL gets reordering + cache markers + logging with **zero code changes
in the tool**. The proxy authenticates upstream with its own API key — the
key your tool sends is ignored, so a placeholder is fine.

Start the proxy once:

```bash
contextops proxy --upstream zen --model claude-haiku-4-5 --port 8377
```

All recipes below were **smoke-tested live against the proxy on
2026-12-09** (each tool sent a real request through it). Verified gotchas
are called out per tool.

---

## Pi (coding agent)

`~/.pi/agent/models.json` — redirect the built-in anthropic provider:

```json
{
  "$schema": "https://pi.dev/schemas/models.schema.json",
  "providers": {
    "anthropic": { "baseUrl": "http://127.0.0.1:8377" }
  }
}
```

Then use any anthropic model normally (`--provider anthropic --model claude-haiku-4-5`).
Pi appends `?beta=true` to the path and streams everything — both are handled.

- Gotcha: Pi's model picker wants *some* credential present:
  `ANTHROPIC_API_KEY=dummy` is enough.

## OpenCode (coding agent)

`~/.config/opencode/opencode.jsonc` — register a custom provider:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "contextops": {
      "npm": "@ai-sdk/anthropic",
      "options": {
        "baseURL": "http://127.0.0.1:8377",
        "apiKey": "dummy"
      },
      "models": {
        "claude-haiku-4-5": { "name": "Haiku via ContextOps" }
      }
    }
  }
}
```

Run with `opencode run --model contextops/claude-haiku-4-5 "..."`.

- Gotcha 1: `baseURL` is **bare** (`http://127.0.0.1:8377`, no `/v1`) —
  OpenCode's Anthropic SDK adds `/v1` itself; adding it gives a
  `/v1/v1/messages` 404.
- Gotcha 2: OpenCode runs a background daemon that **caches config** —
  run `opencode reload` after editing, or the new provider silently won't
  exist (and OpenCode falls back to its default provider without an error
  that points at the cause).

## LangChain (Python)

```python
from langchain_anthropic import ChatAnthropic

llm = ChatAnthropic(
    model="claude-haiku-4-5",
    anthropic_api_key="dummy",                # ignored by the proxy
    anthropic_api_url="http://127.0.0.1:8377",
)
llm.invoke("Hello")   # reordered, cache-marked, logged
```

## Anthropic SDK / raw clients

Anything reading `ANTHROPIC_BASE_URL`:

```bash
export ANTHROPIC_BASE_URL=http://127.0.0.1:8377
export ANTHROPIC_API_KEY=dummy    # ignored by the proxy
```

The proxy reorders system prompts that arrive inside `messages`
(harness-style) and applies the `cache_control` marker that Anthropic
requires for caching — most raw-API callers never send it.

## Anthropic SDK patch (native, no proxy)

If you call the Anthropic Python SDK directly, you can skip the proxy and
patch the client in one line:

```python
import anthropic
from contextops.integrations.anthropic import patch

client = anthropic.Anthropic()
patch(client)
```

Hoists in-message system prompts into the top-level `system` field, applies
`cache_control: ephemeral` (without which Anthropic caching never engages),
and logs true prompt volume to the local SQLite DB. Tool-use blocks are
passed through verbatim. Synchronous non-streaming `messages.create` only.

## LiteLLM

LiteLLM doesn't need the proxy — it has a dedicated first-party callback:

```python
from contextops.integrations import install_callback
install_callback()   # logs every litellm call to the local DB
```

## What you get

Every recipe above feeds the same local SQLite log, so after any real
session:

```bash
contextops doctor      # cache health + estimated overspend for YOUR traffic
contextops calibrate   # feed observed hit rates back into the estimator
```
