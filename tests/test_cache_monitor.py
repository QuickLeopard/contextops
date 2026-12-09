"""Tests for scripts/cache_monitor.py — the provider caching change detector."""

from __future__ import annotations

import json


from scripts.cache_monitor import (
    ProbeResult,
    evaluate,
    load_state,
    probe,
    render,
    save_outputs,
)


def _result(*, engaged=True, hit_rate=0.9, when="2026-12-09T00:00:00+00:00") -> ProbeResult:
    cached = 9000 if engaged else 0
    uncached = 1000 if engaged else 10000
    return ProbeResult(
        provider="direct_zen", model="claude-haiku-4-5", calls=4,
        engaged=engaged, hit_rate=hit_rate,
        cached_tokens=cached, uncached_tokens=uncached,
        cache_creation_tokens=4400 if engaged else 0,
        measured_at=when,
    )


class _ScriptedCaller:
    """Returns canned (input, cache_read, cache_creation) per call."""

    def __init__(self, responses: list[tuple[int, int, int]]):
        self._responses = list(responses)
        self.calls = 0

    def __call__(self, system, messages):
        self.calls += 1
        return self._responses.pop(0)


class TestProbe:
    def test_engaged_probe_reports_hit_rate(self):
        caller = _ScriptedCaller([(100, 4400, 4400)] + [(100, 4400, 0)] * 3)
        r = probe(caller, provider="p", model="m")
        assert r.engaged is True
        assert r.calls == 4
        assert r.cached_tokens == 4 * 4400
        assert r.hit_rate == round(4 * 4400 / (4 * 4400 + 4 * 100), 4)

    def test_unengaged_probe(self):
        caller = _ScriptedCaller([(4500, 0, 0)] * 4)
        r = probe(caller, provider="p", model="m")
        assert r.engaged is False
        assert r.hit_rate == 0.0


class TestEvaluate:
    def test_first_probe_engaged_establishes_baseline(self):
        v = evaluate(_result(), None)
        assert v.status == "unchanged"

    def test_first_probe_unengaged_is_degraded(self):
        v = evaluate(_result(engaged=False), None)
        assert v.status == "degraded"
        assert any("did not engage" in r for r in v.reasons)

    def test_steady_state_unchanged(self):
        prev = {"engaged": True, "hit_rate": 0.92}
        v = evaluate(_result(hit_rate=0.9), prev)
        assert v.status == "unchanged"

    def test_caching_stops_is_degraded(self):
        prev = {"engaged": True, "hit_rate": 0.9}
        v = evaluate(_result(engaged=False), prev)
        assert v.status == "degraded"

    def test_large_hit_rate_drop_is_changed(self):
        prev = {"engaged": True, "hit_rate": 0.95}
        v = evaluate(_result(hit_rate=0.6), prev)
        assert v.status == "changed"

    def test_small_hit_rate_wiggle_unchanged(self):
        prev = {"engaged": True, "hit_rate": 0.9}
        v = evaluate(_result(hit_rate=0.82), prev)
        assert v.status == "unchanged"

    def test_started_engaging_is_changed(self):
        prev = {"engaged": False, "hit_rate": 0.0}
        v = evaluate(_result(hit_rate=0.9), prev)
        assert v.status == "changed"


class TestStateIO:
    def test_roundtrip_and_verdict_persisted(self, tmp_path):
        state = tmp_path / "state.json"
        summary = tmp_path / "summary.json"
        r = _result()
        save_outputs(r, evaluate(r, None), state_path=state, summary_path=summary)
        loaded = load_state(state)
        assert loaded["engaged"] is True
        assert loaded["hit_rate"] == 0.9
        s = json.loads(summary.read_text())
        assert s["status"] == "unchanged"
        assert s["provider"] == "direct_zen"

    def test_load_state_missing_returns_none(self, tmp_path):
        assert load_state(tmp_path / "nope.json") is None

    def test_load_state_corrupt_returns_none(self, tmp_path):
        p = tmp_path / "bad.json"
        p.write_text("{not json")
        assert load_state(p) is None


class TestRender:
    def test_degraded_render_shows_reasons(self):
        v = evaluate(_result(engaged=False), {"engaged": True, "hit_rate": 0.9})
        text = render(_result(engaged=False), v)
        assert "DEGRADED" in text
        assert "STOPPED ENGAGING" in text
