"""Tests for the one-line Anthropic SDK integration."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("anthropic", reason="Anthropic integration tests require the anthropic package")

from contextops.integrations.anthropic import (
    _messages_to_prompt,
    _prompt_to_messages,
    patch,
    unpatch,
)
from contextops.logger import Logger
from contextops.models import Prompt


class _FakeMessages:
    def __init__(self):
        self.calls = []
        self.usage = SimpleNamespace(
            input_tokens=50,
            output_tokens=20,
            cache_read_input_tokens=4400,
            cache_creation_input_tokens=100,
        )

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            id="msg_fake",
            usage=self.usage,
            cost_usd=None,
            content=[SimpleNamespace(type="text", text="ok")],
        )


class _FakeClient:
    def __init__(self):
        self.messages = _FakeMessages()


def test_messages_to_prompt_hoists_in_message_system():
    prompt = _messages_to_prompt(
        [{"role": "user", "content": "Query first."}, {"role": "system", "content": "Sys late."}],
        system="Sys base.",
        model="claude-haiku-4-5",
    )
    assert prompt.system == "Sys base.\n\nSys late."
    assert prompt.query == "Query first."


def test_messages_to_prompt_list_system_blocks():
    prompt = _messages_to_prompt(
        [{"role": "user", "content": "hi"}],
        system=[{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}],
    )
    assert prompt.system == "part one\n\npart two"


def test_messages_to_prompt_extracts_text_blocks():
    prompt = _messages_to_prompt([
        {"role": "user", "content": [{"type": "text", "text": "line 1"}, {"type": "text", "text": "line 2"}]}
    ])
    assert prompt.query == "line 1\nline 2"


def test_messages_to_prompt_serializes_tools():
    tools = [{"name": "get_weather", "input_schema": {"type": "object", "properties": {}}}]
    prompt = _messages_to_prompt([{"role": "user", "content": "hi"}], tools=tools)
    assert json.loads(prompt.tools) == tools


def test_prompt_to_messages_applies_cache_control_on_system():
    prompt = Prompt(system="Stable instructions.", query="hi", model="claude-haiku-4-5")
    messages, kwargs = _prompt_to_messages(prompt, {"system": "original"})
    assert messages == [{"role": "user", "content": "hi"}]
    assert kwargs["system"] == [{
        "type": "text",
        "text": "Stable instructions.",
        "cache_control": {"type": "ephemeral"},
    }]


def test_prompt_to_messages_empty_fallback():
    prompt = Prompt(model="claude-haiku-4-5")
    messages, _ = _prompt_to_messages(prompt, {})
    assert messages == [{"role": "user", "content": "(empty)"}]


def test_patch_wraps_create_method():
    client = _FakeClient()
    patch(client, optimize=False, log=False)
    client.messages.create(model="claude-haiku-4-5", messages=[{"role": "user", "content": "hi"}])
    assert len(client.messages.calls) == 1


def test_patch_reorders_and_cache_marks_system():
    client = _FakeClient()
    patch(client, log=False)
    client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=64,
        messages=[
            {"role": "user", "content": "Query first."},
            {"role": "system", "content": "System late."},
        ],
    )
    sent = client.messages.calls[0]
    assert sent["system"][0]["text"] == "System late."
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert all(m["role"] != "system" for m in sent["messages"])
    assert sent["messages"][-1] == {"role": "user", "content": "Query first."}


def test_patch_preserves_tool_conversation_blocks():
    """Tool use/result blocks must never be flattened into plain text."""
    client = _FakeClient()
    patch(client, log=False)
    convo = [
        {"role": "user", "content": "weather?"},
        {"role": "system", "content": "Late system hoisted."},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "get_w", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "18C"}]},
    ]
    client.messages.create(model="claude-haiku-4-5", messages=convo)
    sent = client.messages.calls[0]
    assert sent["system"][0]["text"] == "Late system hoisted."
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    expected = [convo[0], convo[2], convo[3]]
    assert sent["messages"] == expected


def test_patch_on_real_anthropic_client():
    """Duck-typing the SDK client must not break on SDK internals."""
    import anthropic

    client = anthropic.Anthropic(api_key="sk-ant-test")
    captured: dict = {}

    def fake_create(**kwargs):
        captured.update(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(input_tokens=10, output_tokens=5,
                                  cache_read_input_tokens=4000,
                                  cache_creation_input_tokens=50),
            cost_usd=None,
        )

    client.messages.create = fake_create
    patch(client, log=False)
    client.messages.create(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "hi"}, {"role": "system", "content": "sys"}],
    )
    assert captured["system"][0]["text"] == "sys"
    assert unpatch(client) is True


def test_patch_logs_true_prompt_volume(tmp_path):
    db = tmp_path / "anthropic.db"
    client = _FakeClient()
    patch(client, log=True, db_path=str(db))
    client.messages.create(model="claude-haiku-4-5", messages=[{"role": "user", "content": "hi"}])

    rows = Logger(db).recent(limit=5)
    assert len(rows) == 1
    row = rows[0]
    # True volume = input(50) + read(4400) + creation(100) = 4550, NOT 50.
    assert row["prompt_tokens"] == 4550
    assert row["cached_tokens"] == 4400
    assert row["metadata"]["cache_creation_tokens"] == 100
    assert row["metadata"]["via"] == "contextops-anthropic-integration"
    assert row["cost_usd"] > 0


def test_patch_optimize_false_leaves_payload_untouched():
    client = _FakeClient()
    patch(client, optimize=False, log=False)
    client.messages.create(
        model="claude-haiku-4-5",
        messages=[{"role": "user", "content": "hi"}],
        system="plain system",
    )
    assert client.messages.calls[0]["system"] == "plain system"


def test_patch_is_idempotent():
    client = _FakeClient()
    patch(client, optimize=False, log=False)
    patch(client, optimize=False, log=False)
    client.messages.create(model="claude-haiku-4-5", messages=[{"role": "user", "content": "hi"}])
    assert len(client.messages.calls) == 1


def test_unpatch_restores_original_create():
    client = _FakeClient()
    orig = client.messages.create
    patch(client, optimize=False, log=False)
    assert unpatch(client) is True
    assert client.messages.create == orig
    assert unpatch(client) is False
