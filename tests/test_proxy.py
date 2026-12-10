"""Tests for the contextops proxy and the coding-tasks A/B bench.

All offline: proxy handlers are tested against a stubbed upstream via
in-process servers on ephemeral ports; the task loop uses a fake caller.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import ClassVar

import pytest

from contextops.logger import Logger
from contextops.proxy import (
    estimate_cost_usd,
    make_server,
    reorder_messages,
)
from contextops_bench.coding_tasks import (
    TASKS,
    Usage,
    compare_arms,
    extract_code,
    run_task,
)


class TestReorderMessages:
    def test_hoists_system_anywhere_to_top_level(self):
        msgs = [
            {"role": "user", "content": "a"},
            {"role": "system", "content": "sys1"},
            {"role": "assistant", "content": "b"},
            {"role": "system", "content": "sys2"},
            {"role": "user", "content": "c"},
        ]
        rest, system = reorder_messages(msgs, None)
        assert system == "sys1\n\nsys2"
        assert [m["role"] for m in rest] == ["user", "assistant", "user"]
        # Non-system messages keep exact order and content.
        assert [m["content"] for m in rest] == ["a", "b", "c"]

    def test_combines_top_level_and_in_message_system(self):
        rest, system = reorder_messages(
            [{"role": "user", "content": "q"}, {"role": "system", "content": "extra"}],
            "base",
        )
        assert system == "base\n\nextra"
        assert [m["role"] for m in rest] == ["user"]

    def test_list_system_blocks(self):
        _rest, system = reorder_messages(
            [{"role": "user", "content": "q"}],
            [{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}],
        )
        assert system == "part one\n\npart two"

    def test_no_system(self):
        rest, system = reorder_messages([{"role": "user", "content": "q"}], None)
        assert system is None
        assert len(rest) == 1


class _StubUpstream(BaseHTTPRequestHandler):
    """Records the last Anthropic request and replies with canned usage.

    `?stream=1` replies as an SSE message stream (like Anthropic's
    `stream: true`) to exercise the proxy's relay-and-log path.
    """

    last_payload: ClassVar[dict] = {}

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).last_payload = body
        if body.get("stream"):
            events = [
                {"type": "message_start", "message": {
                    "id": "msg_stub", "model": body.get("model", "stub"),
                    "usage": {"input_tokens": 100, "output_tokens": 0,
                              "cache_read_input_tokens": 80,
                              "cache_creation_input_tokens": 20}}},
                {"type": "content_block_start", "index": 0,
                 "content_block": {"type": "text", "text": ""}},
                {"type": "content_block_delta", "index": 0,
                 "delta": {"type": "text_delta", "text": "stub "}},
                {"type": "content_block_delta", "index": 0,
                 "delta": {"type": "text_delta", "text": "reply"}},
                {"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                 "usage": {"output_tokens": 10}},
                {"type": "message_stop"},
            ]
            payload = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        usage = {"input_tokens": 100, "output_tokens": 10,
                 "cache_read_input_tokens": 80, "cache_creation_input_tokens": 20}
        payload = json.dumps({
            "id": "msg_stub", "model": body.get("model", "stub"),
            "content": [{"type": "text", "text": "stub reply"}],
            "usage": usage,
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


def _start_stub() -> HTTPServer:
    server = HTTPServer(("127.0.0.1", 0), _StubUpstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.fixture()
def zen_key(monkeypatch):
    monkeypatch.setenv("OPENCODE_ZEN_API_KEY", "sk-test-stub")


class TestProxy:
    def test_healthz(self, zen_key):
        stub = _start_stub()
        try:
            from contextops import proxy as proxy_mod
            monkey_base = stub.server_address[1]
            # Point the zen upstream at the stub by patching UPSTREAMS.
            proxy_mod.UPSTREAMS["zen"] = (
                f"http://127.0.0.1:{monkey_base}", ("OPENCODE_ZEN_API_KEY",),
            )
            server = make_server(upstream="zen", model="claude-haiku-4-5", port=0,
                                 logger=Logger(self._tmp_db()))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{server.server_address[1]}/healthz", timeout=5
                ) as resp:
                    data = json.loads(resp.read())
                assert data["ok"] is True
            finally:
                server.shutdown()
        finally:
            stub.shutdown()

    def _tmp_db(self):
        import tempfile
        return Path(tempfile.mkdtemp()) / "proxy.db"

    def test_messages_hoists_system_and_marks_cache(self, zen_key):
        stub = _start_stub()
        db = self._tmp_db()
        try:
            from contextops import proxy as proxy_mod
            proxy_mod.UPSTREAMS["zen"] = (
                f"http://127.0.0.1:{stub.server_address[1]}", ("OPENCODE_ZEN_API_KEY",),
            )
            server = make_server(upstream="zen", model="claude-haiku-4-5", port=0,
                                 logger=Logger(db))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_address[1]}/v1/messages",
                    data=json.dumps({
                        "model": "claude-haiku-4-5",
                        "messages": [
                            {"role": "user", "content": "hello"},
                            {"role": "system", "content": "Be nice."},
                        ],
                        "max_tokens": 64,
                    }).encode(),
                    method="POST", headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    raw = json.loads(resp.read())
                assert raw["content"][0]["text"] == "stub reply"

                upstream_payload = _StubUpstream.last_payload
                # System hoisted out of messages, into a cache-marked block.
                assert all(m["role"] != "system" for m in upstream_payload["messages"])
                sys_block = upstream_payload["system"][0]
                assert sys_block["text"] == "Be nice."
                assert sys_block["cache_control"] == {"type": "ephemeral"}
            finally:
                server.shutdown()
        finally:
            stub.shutdown()

        # The call was logged with usage parsed from the response.
        rows = Logger(db).recent(limit=10)
        assert len(rows) == 1
        assert rows[0]["cached_tokens"] == 80
        assert rows[0]["metadata"]["proxy"] is True

    def test_openai_shape_converts(self, zen_key):
        stub = _start_stub()
        try:
            from contextops import proxy as proxy_mod
            proxy_mod.UPSTREAMS["zen"] = (
                f"http://127.0.0.1:{stub.server_address[1]}", ("OPENCODE_ZEN_API_KEY",),
            )
            server = make_server(upstream="zen", model="claude-haiku-4-5", port=0,
                                 logger=Logger(self._tmp_db()))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions",
                    data=json.dumps({
                        "model": "claude-haiku-4-5",
                        "messages": [
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "hi"},
                        ],
                    }).encode(),
                    method="POST", headers={"Content-Type": "application/json"},
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    raw = json.loads(resp.read())
                assert raw["object"] == "chat.completion"
                assert raw["choices"][0]["message"]["content"] == "stub reply"
                upstream_payload = _StubUpstream.last_payload
                assert upstream_payload["system"][0]["cache_control"]["type"] == "ephemeral"
            finally:
                server.shutdown()
        finally:
            stub.shutdown()

    def test_missing_key_raises(self, monkeypatch):
        monkeypatch.delenv("OPENCODE_ZEN_API_KEY", raising=False)
        monkeypatch.delenv("ZEN_API_KEY", raising=False)
        with pytest.raises(ValueError, match="API key"):
            make_server(upstream="zen", model="m", port=0)

    def test_streaming_relay_logs_call_with_provenance(self, zen_key):
        stub = _start_stub()
        db = self._tmp_db()
        try:
            from contextops import proxy as proxy_mod
            proxy_mod.UPSTREAMS["zen"] = (
                f"http://127.0.0.1:{stub.server_address[1]}", ("OPENCODE_ZEN_API_KEY",),
            )
            server = make_server(upstream="zen", model="claude-haiku-4-5", port=0,
                                 logger=Logger(db))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_address[1]}/v1/messages",
                    data=json.dumps({
                        "model": "claude-haiku-4-5",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 64,
                        "stream": True,
                    }).encode(),
                    method="POST", headers={
                        "Content-Type": "application/json",
                        "User-Agent": "pi-coding-agent/1.0",
                        "X-ContextOps-Source": "pi-demo",
                    },
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    body = resp.read().decode()
                # SSE relayed through untouched, with all events present.
                assert "text/event-stream" in resp.headers.get("Content-Type", "")
                assert body.count("data:") >= 5
                assert "stub " in body and "reply" in body
            finally:
                server.shutdown()
        finally:
            stub.shutdown()

        # The streamed call landed in the SQLite log with usage + provenance.
        rows = Logger(db).recent(limit=10)
        assert len(rows) == 1
        assert rows[0]["cached_tokens"] == 80
        # prompt_tokens = true prompt volume: input(100) + read(80) + creation(20).
        assert rows[0]["prompt_tokens"] == 200
        assert rows[0]["metadata"]["caller_user_agent"] == "pi-coding-agent/1.0"
        assert rows[0]["metadata"]["source"] == "pi-demo"

    def test_anthropic_beta_header_forwarded(self, zen_key):
        captured: dict = {}

        class HeaderStub(_StubUpstream):
            def do_POST(self):
                captured["beta"] = self.headers.get("anthropic-beta")
                super().do_POST()

        server_stub = HTTPServer(("127.0.0.1", 0), HeaderStub)
        threading.Thread(target=server_stub.serve_forever, daemon=True).start()
        db = self._tmp_db()
        try:
            from contextops import proxy as proxy_mod
            proxy_mod.UPSTREAMS["zen"] = (
                f"http://127.0.0.1:{server_stub.server_address[1]}", ("OPENCODE_ZEN_API_KEY",),
            )
            server = make_server(upstream="zen", model="claude-haiku-4-5", port=0,
                                 logger=Logger(db))
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                req = urllib.request.Request(
                    f"http://127.0.0.1:{server.server_address[1]}/v1/messages",
                    data=json.dumps({
                        "model": "claude-haiku-4-5",
                        "messages": [{"role": "user", "content": "hi"}],
                        "max_tokens": 64,
                    }).encode(),
                    method="POST", headers={
                        "Content-Type": "application/json",
                        "anthropic-beta": "prompt-caching-2024-07-31",
                    },
                )
                with urllib.request.urlopen(req, timeout=5) as resp:
                    resp.read()
                assert captured.get("beta") == "prompt-caching-2024-07-31"
            finally:
                server.shutdown()
        finally:
            server_stub.shutdown()


class TestCostEstimate:
    def test_cache_read_cheaper_than_input(self):
        full = estimate_cost_usd(model="claude-haiku-4-5", input_tokens=1000,
                                 output_tokens=0, cache_read_tokens=0,
                                 cache_creation_tokens=0)
        cached = estimate_cost_usd(model="claude-haiku-4-5", input_tokens=0,
                                   output_tokens=0, cache_read_tokens=1000,
                                   cache_creation_tokens=0)
        assert cached < full * 0.2  # reads ~10% of full price

    def test_creation_surcharge(self):
        plain = estimate_cost_usd(model="claude-haiku-4-5", input_tokens=1000,
                                  output_tokens=0, cache_read_tokens=0,
                                  cache_creation_tokens=0)
        written = estimate_cost_usd(model="claude-haiku-4-5", input_tokens=0,
                                    output_tokens=0, cache_read_tokens=0,
                                    cache_creation_tokens=1000)
        assert written > plain  # writes cost more than plain input


class TestExtractCode:
    def test_fenced_block(self):
        assert extract_code("Here:\n```python\nx = 1\n```\nDone") == "x = 1"

    def test_bare_code(self):
        assert extract_code("x = 1") == "x = 1"


class _FakeCaller:
    """Scripted caller: pops replies; counts calls; returns canned usage.

    A task that passes its gate triggers one extra (review) call — supply
    replies accordingly (impl attempts + one review reply)."""

    def __init__(self, replies: list[str]):
        self._replies = list(replies)
        self.calls = 0

    def __call__(self, messages, *, max_tokens=2048):
        self.calls += 1
        return self._replies.pop(0), Usage(input_tokens=100, output_tokens=50)


class TestTaskLoop:
    def test_passes_first_try(self, tmp_path):
        task = TASKS[0]
        good = extract_code(_reference_solution(task))
        caller = _FakeCaller([f"```python\n{good}\n```", "Looks good."])
        r = run_task(task, caller, arm="proxy", workdir=tmp_path / "w")
        assert r.gate_passed is True
        assert r.iterations == 1
        assert r.calls == 2  # implementation + review pass

    def test_retries_until_green(self, tmp_path):
        task = TASKS[0]
        good = extract_code(_reference_solution(task))
        caller = _FakeCaller([
            "```python\ndef chunk_text(text, max_chars):\n    return []  # wrong\n```",
            f"```python\n{good}\n```",
            "Fixed the word-boundary logic.",
        ])
        r = run_task(task, caller, arm="direct", workdir=tmp_path / "w")
        assert r.gate_passed is True
        assert r.iterations == 2

    def test_gate_failure_respected(self, tmp_path):
        task = TASKS[0]
        caller = _FakeCaller(["```python\nraise RuntimeError('nope')\n```"] * 3)
        r = run_task(task, caller, arm="direct", workdir=tmp_path / "w", max_iters=3)
        assert r.gate_passed is False
        assert r.iterations == 3
        assert r.calls == 3  # no review pass on a failed gate

    def test_usage_and_cost_accumulate(self, tmp_path):
        task = TASKS[1]
        good = extract_code(_reference_solution(task))
        caller = _FakeCaller([f"```python\n{good}\n```", "Summary."])
        r = run_task(task, caller, arm="proxy", workdir=tmp_path / "w")
        assert r.usage.input_tokens == 100 * r.calls
        assert r.cost_usd > 0

    def test_all_reference_solutions_pass_their_gates(self, tmp_path):
        """Sanity: every bundled task's reference solution is actually green —
        otherwise the A/B bench would measure a broken gate, not a tool."""
        for task in TASKS:
            workdir = tmp_path / task.name
            caller = _FakeCaller([_reference_solution(task), "Summary."])
            r = run_task(task, caller, arm="proxy", workdir=workdir)
            assert r.gate_passed, f"reference solution for {task.name} failed its gate"

    def test_compare_arms_renders_totals(self):
        from contextops_bench.coding_tasks import TaskRunResult
        results = [
            TaskRunResult(task="t1", arm="direct", gate_passed=True, iterations=1,
                          wall_s=5.0, calls=1, usage=Usage(input_tokens=1000),
                          cost_usd=0.01),
            TaskRunResult(task="t1", arm="proxy", gate_passed=True, iterations=1,
                          wall_s=4.0, calls=1, usage=Usage(input_tokens=1000,
                                                           cache_read_tokens=800),
                          cost_usd=0.005),
        ]
        md = compare_arms(results)
        assert "t1" in md and "Cost Δ" in md and "Quality gates identical: True" in md


def _reference_solution(task) -> str:
    if task.name == "chunk_text":
        return '''```python
def chunk_text(text: str, max_chars: int) -> list[str]:
    if not text:
        raise ValueError("empty text")
    if max_chars < 1:
        raise ValueError("max_chars")
    words = text.split()
    chunks = []
    current = ""
    for word in words:
        while len(word) > max_chars:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(word[:max_chars])
            word = word[max_chars:]
        if not current:
            current = word
        elif len(current) + 1 + len(word) <= max_chars:
            current += " " + word
        else:
            chunks.append(current)
            current = word
    if current:
        chunks.append(current)
    return chunks
```'''
    if task.name == "parse_kv":
        return '''```python
def parse_kv(spec: str) -> dict[str, str]:
    # Quote-aware split: a ';' inside single quotes does not end a segment.
    segments = []
    current = []
    in_quote = False
    for ch in spec:
        if ch == "'":
            in_quote = not in_quote
            current.append(ch)
        elif ch == ";" and not in_quote:
            segments.append("".join(current))
            current = []
        else:
            current.append(ch)
    segments.append("".join(current))

    result = {}
    for segment in segments:
        segment = segment.strip()
        if not segment:
            continue
        if "=" not in segment:
            raise ValueError(f"segment lacks '=': {segment!r}")
        key, _, value = segment.partition("=")
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value.startswith("'") and value.endswith("'"):
            value = value[1:-1]
        result[key] = value
    return result
```'''
    return '''```python
import time


class TTLCache:
    def __init__(self, capacity: int):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self._store = {}

    def set(self, key, value, ttl_seconds: float):
        if ttl_seconds <= 0:
            raise ValueError("ttl must be > 0")
        if key in self._store:
            del self._store[key]
        while len(self._store) >= self.capacity:
            oldest = next(iter(self._store))
            del self._store[oldest]
        self._store[key] = (value, time.monotonic() + ttl_seconds)

    def get(self, key):
        entry = self._store.get(key)
        if entry is None:
            return None
        value, expiry = entry
        if time.monotonic() >= expiry:
            del self._store[key]
            return None
        return value
```'''
