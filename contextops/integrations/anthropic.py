"""One-line Anthropic SDK integration.

Wraps an `anthropic.Anthropic` client so every `messages.create` call is
reordered for cache friendliness, cache-marked, and optionally logged to
the local SQLite database.

Usage:
    import anthropic
    from contextops.integrations.anthropic import patch

    client = anthropic.Anthropic()
    patch(client)

    # Subsequent calls are automatically reordered, cache-marked, and logged:
    response = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=512,
        messages=[
            {"role": "user", "content": "What's the weather in Berlin?"},
            # Generic harnesses often append system last — the proxy/patch
            # hoists it to the top-level `system` field and cache-marks it:
            {"role": "system", "content": "You are a weather assistant."},
        ],
    )

To unpatch:
    from contextops.integrations.anthropic import unpatch
    unpatch(client)

Scope: synchronous `client.messages.create` (non-streaming), matching the
OpenAI SDK patch. Tool-use blocks (`tool_use` / `tool_result`) are never
stringified or split — conversations containing non-text blocks keep their
exact turn structure.
"""
from __future__ import annotations

import functools
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contextops.logger import Logger
from contextops.models import CallLog, HistoryMessage, Prompt
from contextops.optimizer import reorder
from contextops.proxy import estimate_cost_usd, reorder_messages

try:
    import anthropic
except ImportError:  # pragma: no cover - optional dep
    anthropic = None  # type: ignore[assignment]

_patched: dict[int, tuple[Any, Any]] = {}

# Anthropic requires at least one message in `messages`.
_EMPTY_MESSAGE = {"role": "user", "content": "(empty)"}


def _text_content(content: Any) -> str | None:
    """Return plain text if `content` is a string or pure text blocks.

    Returns None for tool_use / tool_result / image blocks — those must be
    preserved verbatim, never flattened to text (doing so breaks the
    tool_use/tool_result id pairing Anthropic enforces).
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(b, dict) and b.get("type") == "text" for b in content
    ):
        return "\n".join(str(b.get("text", "")) for b in content)
    return None


def _system_to_text(system: Any) -> str:
    """Extract plain text from Anthropic's `system` string or block list."""
    if not system:
        return ""
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        return "\n\n".join(
            str(b.get("text", "")) for b in system if isinstance(b, dict)
        )
    return str(system)


def _contains_non_text(messages: list[dict[str, Any]]) -> bool:
    """True if any message carries tool_use / tool_result / image blocks."""
    return any(_text_content(m.get("content")) is None for m in messages)


def _messages_to_prompt(
    messages: list[dict[str, Any]],
    *,
    system: Any = None,
    tools: list[dict[str, Any]] | None = None,
    model: str = "claude-haiku-4-5",
) -> Prompt:
    """Convert a TEXT-only Anthropic payload to a ContextOps Prompt.

    System messages embedded in `messages` are hoisted into `system`. Raises
    ValueError if any message contains tool/image blocks — `Prompt.history`
    is string-typed by design, so those conversations go through
    `_reorder_payload()`'s passthrough path instead of being flattened.
    """
    if _contains_non_text(messages):
        raise ValueError(
            "_messages_to_prompt is for text conversations; use _reorder_payload for tool blocks"
        )
    rest, combined_system = reorder_messages(messages, _system_to_text(system))
    tools_str = json.dumps(tools) if tools else ""

    query = ""
    history: list[Any] = list(rest)
    if rest and rest[-1].get("role") == "user":
        q = _text_content(rest[-1].get("content"))
        if q is not None:
            query = q
            history = list(rest[:-1])

    return Prompt(
        system=combined_system or "",
        tools=tools_str,
        history=history,
        query=query,
        model=model,
    )


def _reorder_payload(
    messages: list[dict[str, Any]],
    *,
    system: Any,
    tools: list[dict[str, Any]] | None,
    model: str,
    original_kwargs: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reorder + cache-mark an Anthropic request without ever corrupting blocks.

    Text-only payloads go through the full ContextOps `reorder()`. Tool-use
    payloads skip Prompt.history (which is string-typed) and instead hoist
    system messages, apply the cache marker, and pass the original turns
    through verbatim — so tool_use/tool_result id pairing is untouched.
    """
    if _contains_non_text(messages):
        rest, combined_system = reorder_messages(messages, _system_to_text(system))
        kwargs = dict(original_kwargs)
        if combined_system:
            kwargs["system"] = [{
                "type": "text",
                "text": combined_system,
                "cache_control": {"type": "ephemeral"},
            }]
        return (rest or [dict(_EMPTY_MESSAGE)]), kwargs

    prompt = _messages_to_prompt(messages, system=system, tools=tools, model=model)
    optimized = reorder(prompt)
    return _prompt_to_messages(optimized, original_kwargs)


def _prompt_to_messages(
    prompt: Prompt, original_kwargs: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Convert a ContextOps Prompt back to Anthropic `messages` + kwargs.

    The top-level `system` field gets a `cache_control: ephemeral` marker —
    the switch Anthropic requires before prompt caching can engage at all.
    """
    messages: list[dict[str, Any]] = []
    for item in prompt.history:
        if isinstance(item, HistoryMessage):
            messages.append({"role": item.role, "content": item.content})
        elif isinstance(item, dict):
            messages.append(item)
        else:
            messages.append({"role": "user", "content": str(item)})

    if prompt.query:
        messages.append({"role": "user", "content": prompt.query})
    if not messages:
        messages.append(dict(_EMPTY_MESSAGE))

    kwargs = dict(original_kwargs)
    if prompt.system:
        kwargs["system"] = [{
            "type": "text",
            "text": prompt.system,
            "cache_control": {"type": "ephemeral"},
        }]
    if "tools" in kwargs and prompt.tools:
        kwargs["tools"] = json.loads(prompt.tools)
    return messages, kwargs


def _extract_usage(usage: Any) -> tuple[int, int, int, int]:
    """Extract (input, output, cache_read, cache_creation) from SDK usage."""
    if usage is None:
        return 0, 0, 0, 0
    return (
        getattr(usage, "input_tokens", 0) or 0,
        getattr(usage, "output_tokens", 0) or 0,
        getattr(usage, "cache_read_input_tokens", 0) or 0,
        getattr(usage, "cache_creation_input_tokens", 0) or 0,
    )


def patch(
    client: Any,
    *,
    optimize: bool = True,
    log: bool = True,
    db_path: str | None = None,
) -> Any:
    """Patch an Anthropic client so messages are cache-optimized and logged.

    Args:
        client: An `anthropic.Anthropic` instance (or duck-typed object with
            `messages.create`).
        optimize: Reorder sections + hoist system + apply cache_control.
        log: Persist a `CallLog` (with TRUE prompt volume: input + cache
            read + cache creation) to the local SQLite logger.
        db_path: Optional path to the SQLite database.

    Returns:
        The wrapper function for introspection/testing.
    """
    if anthropic is None:
        raise RuntimeError(
            "anthropic not installed. Run: pip install 'anthropic'"
        )

    orig = client.messages.create
    if id(orig) in _patched:
        return _patched[id(orig)][1]

    logger = Logger(Path(db_path) if db_path else None) if log else None

    @functools.wraps(orig)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        messages = list(kwargs.get("messages", []))
        system = kwargs.get("system")
        tools = kwargs.get("tools")
        model = kwargs.get("model", "claude-haiku-4-5")

        if optimize:
            new_messages, kwargs = _reorder_payload(
                messages, system=system, tools=tools, model=model,
                original_kwargs=kwargs,
            )
            kwargs["messages"] = new_messages

        start = time.time()
        response = orig(*args, **kwargs)
        elapsed_ms = (time.time() - start) * 1000

        if logger is not None:
            input_tokens, output_tokens, cached_tokens, creation_tokens = _extract_usage(
                getattr(response, "usage", None)
            )
            # Anthropic's input_tokens EXCLUDES cached reads and the created
            # prefix — log true prompt volume so cached <= prompt holds.
            true_volume = input_tokens + cached_tokens + creation_tokens
            cost = getattr(response, "cost_usd", None)
            if cost is None:
                cost = estimate_cost_usd(
                    model=model,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_tokens=cached_tokens,
                    cache_creation_tokens=creation_tokens,
                )

            entry = CallLog(
                timestamp=datetime.now(timezone.utc).isoformat(),
                model=model,
                prompt_tokens=true_volume,
                completion_tokens=output_tokens,
                cached_tokens=cached_tokens,
                cost_usd=cost,
                latency_ms=elapsed_ms,
                prompt_hash="",
                section_order=[],
                metadata={
                    "via": "contextops-anthropic-integration",
                    "cache_creation_tokens": creation_tokens,
                },
            )
            logger.log(entry)

        return response

    client.messages.create = wrapped
    _patched[id(wrapped)] = (client, orig)
    return wrapped


def unpatch(client: Any) -> bool:
    """Restore the original `messages.create` method on a client."""
    for wrapper_id, (patched_client, orig) in list(_patched.items()):
        if patched_client is client:
            client.messages.create = orig
            del _patched[wrapper_id]
            return True
    return False
