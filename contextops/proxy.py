"""`contextops proxy` — a local Anthropic/OpenAI-compatible endpoint that
reorders prompts for cache friendliness and logs every call.

This is the zero-code integration surface for tools that are not Python:
any harness that lets you point a custom provider at a base URL (Pi's
`models.json`, OpenCode's provider config, anything reading
`ANTHROPIC_BASE_URL` / `OPENAI_BASE_URL`) gets ContextOps' value with one
config change — no SDK patch, no code change in the tool.

What the proxy does to each request:
1. **Reorder**: system-role messages are hoisted out of `messages` into the
   top-level Anthropic `system` field (stable content first, cache marker
   applied) — the canonical ContextOps ordering. Conversation turns are
   never reordered among themselves (assistant/user alternation is
   semantic).
2. **Cache-mark**: the system content gets `cache_control: {type:
   "ephemeral"}`, which Anthropic requires for prompt caching to engage at
   all. Many harnesses never send it — without the marker there are zero
   cache reads, no matter how stable the prompt is.
3. **Log**: every response's usage (input/output/cache_read/cache_creation
   tokens, latency, cost estimate) is appended to the local SQLite log,
   so `contextops doctor` / `contextops calibrate` work on real harness
   traffic.
4. **Passthrough**: responses stream through untouched (SSE relay);
   bodies are never modified.

Stdlib only — same constraint as the rest of the project.

Security note: the proxy deliberately IGNORES the API key the caller sends
and always authenticates to the upstream with the key from this process's
environment. Callers don't need real credentials (any placeholder works),
and a harness's key can never leak through the proxy to a different
upstream.
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional

from contextops.logger import CallLog, Logger
from contextops.pricing import price_per_million

DEFAULT_PORT = 8377

UPSTREAMS: dict[str, tuple[str, tuple[str, ...]]] = {
    # name -> (base_url, env var names to try for the API key, in order)
    "anthropic": ("https://api.anthropic.com", ("ANTHROPIC_API_KEY",)),
    "zen": ("https://opencode.ai/zen/v1", ("OPENCODE_ZEN_API_KEY", "ZEN_API_KEY")),
}


def reorder_messages(
    messages: list[dict], system: Any
) -> tuple[list[dict], Any]:
    """Hoist system-role messages out of `messages` into the top-level system.

    Returns (remaining_messages, combined_system). Anthropic's native API
    rejects a "system" role inside `messages` (HTTP 400) — harnesses that
    build message lists generically (Pi, OpenCode, LangChain) hit this, and
    the common workaround of leaving system in messages-last order breaks
    the cached prefix. Hoisting fixes both: system becomes the stable,
    cacheable head.

    All non-system messages keep their exact relative order — conversation
    semantics are never touched.
    """
    system_texts: list[str] = []
    if isinstance(system, str) and system:
        system_texts.append(system)
    elif isinstance(system, list):
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                system_texts.append(block.get("text", ""))
            elif isinstance(block, str):
                system_texts.append(block)

    rest: list[dict] = []
    for m in messages:
        if m.get("role") == "system":
            content = m.get("content", "")
            if isinstance(content, list):
                system_texts.extend(
                    b.get("text", "") for b in content if isinstance(b, dict)
                )
            else:
                system_texts.append(str(content))
        else:
            rest.append(m)

    combined = "\n\n".join(t for t in system_texts if t)
    return rest, combined or None


def messages_url(base_url: str, upstream: str) -> str:
    """The Anthropic /v1/messages path for an upstream base URL.

    Anthropic's base is bare (`api.anthropic.com` → `…/v1/messages`);
    Zen's base already ends in `/v1` (`opencode.ai/zen/v1` → `…/messages`).
    """
    base = base_url.rstrip("/")
    return f"{base}/messages" if upstream == "zen" else f"{base}/v1/messages"


def _system_with_cache_control(system: Any) -> Any:
    """Wrap the system string in a cache-marked content block."""
    if not system:
        return None
    return [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]


def estimate_cost_usd(*, model: str, input_tokens: int, output_tokens: int,
                      cache_read_tokens: int, cache_creation_tokens: int) -> float:
    """Anthropic-style cost: input 1.0×, cache read 0.1×, cache write 1.25×, output 5× input price."""
    price = price_per_million(model) / 1_000_000
    return round(
        input_tokens * price
        + cache_read_tokens * price * 0.1
        + cache_creation_tokens * price * 1.25
        + output_tokens * price * 5.0,
        8,
    )


class ProxyState:
    """Mutable bits shared by request handlers."""

    def __init__(self, *, upstream: str, model: str, logger: Logger):
        base, key_envs = UPSTREAMS[upstream]
        key = next((os.environ.get(k) for k in key_envs if os.environ.get(k)), "")
        if not key:
            raise ValueError(
                f"No API key for upstream {upstream!r}: set one of {key_envs}."
            )
        self.upstream = upstream
        self.base_url = base.rstrip("/")
        self.api_key = key
        self.model = model
        self.logger = logger
        self.requests_seen = 0
        self.tokens_cached = 0
        self.tokens_total = 0


class AnthropicProxyHandler(BaseHTTPRequestHandler):
    state: ProxyState  # set on the class by make_server()

    # -- plumbing ---------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:  # keep stderr quiet
        pass

    def _capture_caller(self) -> None:
        """Record provenance from the incoming request for the log."""
        self._caller_ua = self.headers.get("User-Agent", "")
        self._caller_source = self.headers.get("X-ContextOps-Source", "")

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _upstream_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.state.api_key,
            "anthropic-version": "2023-06-01",
        }
        # Zen sits behind Cloudflare WAF and blocks Python's default
        # User-Agent (same handling as contextops_bench.clients.ZenDirectClient).
        if self.state.upstream == "zen":
            headers["User-Agent"] = os.environ.get("ZEN_USER_AGENT", "opencode-cli/0.5.0")
        # Pass through beta features the caller asked for (e.g. Pi's
        # anthropic-beta headers) — the proxy must not silently downgrade.
        beta = self.headers.get("anthropic-beta")
        if beta:
            headers["anthropic-beta"] = beta
        return headers

    # -- routes -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
        if self.path.split("?")[0].rstrip("/") in ("/healthz", "/health"):
            self._send_json(200, {
                "ok": True,
                "upstream": self.state.base_url,
                "model": self.state.model,
                "requests_seen": self.state.requests_seen,
                "cache_hit_rate": (
                    round(self.state.tokens_cached / self.state.tokens_total, 4)
                    if self.state.tokens_total else 0.0
                ),
            })
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802 (stdlib naming)
        path = self.path.split("?")[0].rstrip("/")
        if path == "/v1/messages":
            self._handle_messages()
        elif path == "/v1/chat/completions":
            self._handle_chat_completions()
        else:
            self._send_json(404, {"error": f"unknown path {path!r}"})

    # -- /v1/messages (Anthropic native) -----------------------------------

    def _handle_messages(self) -> None:
        self._capture_caller()
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        except (ValueError, KeyError) as e:
            self._send_json(400, {"error": f"bad request: {e}"})
            return

        # 1. Reorder (system hoisted) + 2. cache-mark.
        messages, system = reorder_messages(body.get("messages", []), body.get("system"))
        model = body.get("model") or ""
        if model in ("", "default"):
            model = self.state.model
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": body.get("max_tokens", 4096),
            "temperature": body.get("temperature", 0.0),
        }
        if system:
            payload["system"] = _system_with_cache_control(system)
        for key in ("tools", "tool_choice", "stop_sequences", "top_p", "top_k", "metadata"):
            if key in body:
                payload[key] = body[key]
        stream = bool(body.get("stream"))
        if stream:
            # Upstream must actually stream for the relay to make sense.
            payload["stream"] = True

        req = urllib.request.Request(
            messages_url(self.state.base_url, self.state.upstream),
            data=json.dumps(payload).encode(),
            method="POST",
            headers=self._upstream_headers(),
        )
        t0 = time.time()
        try:
            upstream = urllib.request.urlopen(req, timeout=600)
        except urllib.error.HTTPError as e:
            self._send_json(e.code, {"error": e.read().decode("utf-8", "replace")[:500]})
            return
        except urllib.error.URLError as e:
            self._send_json(502, {"error": f"upstream unreachable: {e}"})
            return

        if stream:
            self._relay_sse(upstream, t0=t0)
            return

        raw = json.loads(upstream.read().decode("utf-8"))
        latency_ms = (time.time() - t0) * 1000
        self._log_call(payload, raw, latency_ms)
        self._send_json(200, raw)

    def _relay_sse(self, upstream: Any, payload: Optional[dict] = None,
                   t0: Optional[float] = None) -> None:
        """Stream SSE chunks through untouched; log usage at stream end."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        usage: dict[str, Any] = {}
        model = self.state.model
        try:
            for raw_line in upstream:
                line = raw_line.decode("utf-8", "replace")
                if line.startswith("data:"):
                    data = line[5:].strip()
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        event = {}
                    if event.get("type") == "message_start":
                        usage = event.get("message", {}).get("usage", {})
                        model = event.get("message", {}).get("model", model)
                    elif event.get("type") == "message_delta":
                        usage.update(event.get("usage", {}))
                self.wfile.write(raw_line)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        input_tokens = usage.get("input_tokens", 0) or 0
        output_tokens = usage.get("output_tokens", 0) or 0
        cache_read = usage.get("cache_read_input_tokens", 0) or 0
        cache_creation = usage.get("cache_creation_input_tokens", 0) or 0
        self.state.tokens_cached += cache_read
        # True prompt volume — Anthropic's input_tokens EXCLUDES the cached
        # prefix, so input-only accounting breaks cached<=prompt and every
        # downstream ratio (doctor, healthz, calibrate).
        self.state.tokens_total += input_tokens + cache_read + cache_creation
        # Streaming calls land in the same SQLite log as non-streaming ones —
        # harnesses like Pi stream every request; without this the log (and
        # therefore `contextops doctor`/`calibrate`) would see no traffic.
        if usage:
            self.state.logger.log(CallLog(
                timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
                model=model,
                prompt_tokens=input_tokens + cache_read + cache_creation,
                completion_tokens=output_tokens,
                cached_tokens=cache_read,
                cost_usd=estimate_cost_usd(
                    model=model, input_tokens=input_tokens, output_tokens=output_tokens,
                    cache_read_tokens=cache_read, cache_creation_tokens=cache_creation,
                ),
                latency_ms=((time.time() - t0) * 1000) if t0 else None,
                metadata=self._provenance(cache_creation),
            ))
            self.state.requests_seen += 1

    def _provenance(self, cache_creation: int) -> dict:
        meta: dict[str, Any] = {"proxy": True, "cache_creation_tokens": cache_creation}
        ua = getattr(self, "_caller_ua", "")
        source = getattr(self, "_caller_source", "")
        if ua:
            meta["caller_user_agent"] = ua[:200]
        if source:
            meta["source"] = source[:100]
        return meta

    def _log_call(self, payload: dict, raw: dict, latency_ms: float) -> None:
        usage = raw.get("usage", {})
        input_tokens = usage.get("input_tokens", 0) or 0
        output_tokens = usage.get("output_tokens", 0) or 0
        cache_read = usage.get("cache_read_input_tokens", 0) or 0
        cache_creation = usage.get("cache_creation_input_tokens", 0) or 0
        model = raw.get("model", payload.get("model", self.state.model))
        cost = estimate_cost_usd(
            model=model, input_tokens=input_tokens, output_tokens=output_tokens,
            cache_read_tokens=cache_read, cache_creation_tokens=cache_creation,
        )
        self.state.requests_seen += 1
        self.state.tokens_cached += cache_read
        # True prompt volume — Anthropic's input_tokens EXCLUDES the cached
        # prefix, so input-only accounting breaks cached<=prompt and every
        # downstream ratio (doctor, healthz, calibrate).
        self.state.tokens_total += input_tokens + cache_read + cache_creation
        self.state.logger.log(CallLog(
            timestamp=time.strftime("%Y-%m-%dT%H:%M:%S"),
            model=model,
            prompt_tokens=input_tokens + cache_read + cache_creation,
            completion_tokens=output_tokens,
            cached_tokens=cache_read,
            cost_usd=cost,
            latency_ms=latency_ms,
            metadata=self._provenance(cache_creation),
        ))

    # -- /v1/chat/completions (OpenAI shape, chat-only) ---------------------

    def _handle_chat_completions(self) -> None:
        """Best-effort OpenAI chat → Anthropic conversion for chat-only requests.

        Tools/tool_calls are not converted (error out clearly) — use the
        Anthropic endpoint for those. Covers the common "custom provider
        with api: openai-completions" case for plain chat models.
        """
        self._capture_caller()
        try:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        except (ValueError, KeyError) as e:
            self._send_json(400, {"error": f"bad request: {e}"})
            return
        if body.get("tools"):
            self._send_json(400, {"error": "OpenAI tools are not supported by the proxy; use /v1/messages"})
            return

        messages = body.get("messages", [])
        system = next((m.get("content", "") for m in messages if m.get("role") == "system"), None)
        convo = [
            {"role": "assistant" if m.get("role") == "assistant" else "user",
             "content": m.get("content", "")}
            for m in messages if m.get("role") != "system"
        ]
        model = body.get("model") or ""
        if model in ("", "default"):
            model = self.state.model
        payload: dict[str, Any] = {
            "model": model,
            "messages": convo,
            "max_tokens": body.get("max_tokens", 4096),
            "temperature": body.get("temperature", 0.0),
        }
        if system:
            payload["system"] = _system_with_cache_control(system)

        req = urllib.request.Request(
            messages_url(self.state.base_url, self.state.upstream),
            data=json.dumps(payload).encode(),
            method="POST",
            headers=self._upstream_headers(),
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=600) as upstream:
                raw = json.loads(upstream.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            self._send_json(e.code, {"error": e.read().decode("utf-8", "replace")[:500]})
            return
        except urllib.error.URLError as e:
            self._send_json(502, {"error": f"upstream unreachable: {e}"})
            return

        latency_ms = (time.time() - t0) * 1000
        self._log_call(payload, raw, latency_ms)

        text = "".join(
            b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text"
        )
        self._send_json(200, {
            "id": raw.get("id", "chatcmpl-contextops"),
            "object": "chat.completion",
            "created": int(time.time()),
            "model": raw.get("model", payload["model"]),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
            "usage": {
                "prompt_tokens": raw.get("usage", {}).get("input_tokens", 0),
                "completion_tokens": raw.get("usage", {}).get("output_tokens", 0),
                "total_tokens": raw.get("usage", {}).get("input_tokens", 0)
                                + raw.get("usage", {}).get("output_tokens", 0),
            },
        })


def make_server(*, upstream: str, model: str, port: int = DEFAULT_PORT,
                host: str = "127.0.0.1", logger: Optional[Logger] = None) -> ThreadingHTTPServer:
    """Build (but don't start) the proxy server. Raises ValueError if the
    upstream API key env var is missing."""
    state = ProxyState(upstream=upstream, model=model, logger=logger or Logger())
    handler = type("BoundHandler", (AnthropicProxyHandler,), {"state": state})
    return ThreadingHTTPServer((host, port), handler)


def serve(*, upstream: str, model: str, port: int = DEFAULT_PORT,
          host: str = "127.0.0.1", db_path: Optional[Path] = None) -> None:
    server = make_server(upstream=upstream, model=model, port=port, host=host,
                         logger=Logger(db_path))
    print(f"[proxy] listening on http://{host}:{port} -> {UPSTREAMS[upstream][0]} (model={model})")
    print("[proxy] point your harness's base URL here; logs go to the local DB.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
