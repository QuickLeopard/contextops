#!/usr/bin/env python3
"""Cache monitor — a change detector for provider caching behavior.

Runs a tiny probe (a few identical calls with a large stable system prompt)
against a provider, checks whether prefix caching still behaves the way we
last measured, and compares to the stored state:

- status "unchanged": caching engages and the hit rate is within tolerance
- status "changed": behavior shifted (hit-rate delta beyond tolerance)
- status "degraded": caching stopped engaging entirely — the alarm case

Design intent (see README/roadmap discussions): this is a canary, not a
content machine. Most runs do nothing but refresh `last_verified`; the
valuable output is the *week something silently changed* — providers update
pricing, TTLs, and cache minimums without announcing it (we measured one:
OpenCode Zen + Haiku's real minimum is ~4096 tokens, not the documented
2048).

State lives in `bench/monitor/state.json` (committed when it changes, so
the diff itself is the audit trail); a human-readable summary goes to
`bench/monitor/cache_monitor_summary.json`.

Usage:
    python scripts/cache_monitor.py                  # live probe (needs OPENCODE_ZEN_API_KEY)
    exit 0: unchanged/changed, 2: degraded

Weekly automation lives in .github/workflows/cache-monitor.yml.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

REPO_ROOT = Path(__file__).resolve().parent.parent
STATE_PATH = REPO_ROOT / "bench" / "monitor" / "state.json"
SUMMARY_PATH = REPO_ROOT / "bench" / "monitor" / "cache_monitor_summary.json"

# Probe design: the system prompt must be comfortably above the measured
# cache minimum (Zen+Haiku ~4096; see README "When this doesn't help") so
# "engaged" reflects real provider behavior, not threshold edge effects.
PROBE_SYSTEM = (
    "You are a monitoring probe for prompt-caching behavior. Your instructions are "
    "long and stable so that the provider can cache this prefix across calls. "
) * 180  # ~4400+ tokens, above every provider minimum we know of
PROBE_N_CALLS = 4
PROBE_MAX_TOKENS = 16
HIT_RATE_TOLERANCE = 0.2  # flag "changed" only beyond ±20 points


@dataclass(frozen=True)
class ProbeResult:
    provider: str
    model: str
    calls: int
    engaged: bool               # caching produced reads on repeat calls
    hit_rate: float             # read / (read + uncached input) over repeat calls
    cached_tokens: int
    uncached_tokens: int
    cache_creation_tokens: int
    measured_at: str


@dataclass(frozen=True)
class Verdict:
    status: str                 # unchanged | changed | degraded
    reasons: list[str] = field(default_factory=list)
    previous_hit_rate: Optional[float] = None
    previous_engaged: Optional[bool] = None


def probe(caller: Callable[..., tuple[int, int, int]], *, provider: str, model: str) -> ProbeResult:
    """Run the probe through an injected caller.

    `caller(system, messages)` -> (input_tokens, cache_read_tokens,
    cache_creation_tokens) for one completion, exactly as the provider
    reports them. Injection keeps this testable offline.
    """
    cached = uncached = created = 0
    for _ in range(PROBE_N_CALLS):
        inp, read, create = caller(PROBE_SYSTEM, [{"role": "user", "content": "Ping. Reply OK."}])
        cached += read
        uncached += inp
        created += create
    total = cached + uncached
    return ProbeResult(
        provider=provider,
        model=model,
        calls=PROBE_N_CALLS,
        engaged=cached > 0,
        hit_rate=round(cached / total, 4) if total > 0 else 0.0,
        cached_tokens=cached,
        uncached_tokens=uncached,
        cache_creation_tokens=created,
        measured_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )


def evaluate(current: ProbeResult, previous: Optional[dict]) -> Verdict:
    """Compare the current probe to the stored state."""
    if previous is None:
        if not current.engaged:
            return Verdict(status="degraded", reasons=[
                "first probe: caching did not engage at all",
            ])
        return Verdict(status="unchanged", reasons=["first probe; establishing baseline"])

    prev_engaged = bool(previous.get("engaged"))
    prev_hit = previous.get("hit_rate")

    if prev_engaged and not current.engaged:
        return Verdict(
            status="degraded",
            reasons=["caching STOPPED ENGAGING — provider behavior changed"],
            previous_hit_rate=prev_hit,
            previous_engaged=prev_engaged,
        )
    if not prev_engaged and current.engaged:
        return Verdict(
            status="changed",
            reasons=["caching started engaging (previously it did not)"],
            previous_hit_rate=prev_hit,
            previous_engaged=prev_engaged,
        )
    if prev_hit is not None and abs(current.hit_rate - float(prev_hit)) > HIT_RATE_TOLERANCE:
        return Verdict(
            status="changed",
            reasons=[f"hit rate moved {float(prev_hit):.1%} -> {current.hit_rate:.1%} "
                     f"(tolerance ±{HIT_RATE_TOLERANCE:.0%})"],
            previous_hit_rate=prev_hit,
            previous_engaged=prev_engaged,
        )
    return Verdict(status="unchanged", reasons=[], previous_hit_rate=prev_hit,
                   previous_engaged=prev_engaged)


def load_state(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def save_outputs(result: ProbeResult, verdict: Verdict, *,
                 state_path: Path, summary_path: Path) -> None:
    state = asdict(result)
    state["status"] = verdict.status
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2) + "\n")

    summary = {
        "generated_at": result.measured_at,
        "status": verdict.status,
        "provider": result.provider,
        "model": result.model,
        "engaged": result.engaged,
        "hit_rate": result.hit_rate,
        "cached_tokens": result.cached_tokens,
        "uncached_tokens": result.uncached_tokens,
        "cache_creation_tokens": result.cache_creation_tokens,
        "calls": result.calls,
        "reasons": verdict.reasons,
        "note": "Automated weekly probe (scripts/cache_monitor.py). 'degraded' means "
                "provider caching behavior changed — investigate before trusting "
                "published benchmark numbers.",
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


def render(result: ProbeResult, verdict: Verdict) -> str:
    lines = [
        f"[cache-monitor] {result.provider}/{result.model} @ {result.measured_at}",
        f"  status:   {verdict.status.upper()}",
        f"  engaged:  {result.engaged}",
        f"  hit rate: {result.hit_rate:.1%} over {result.calls} calls "
        f"({result.cached_tokens:,} cached / {result.uncached_tokens:,} uncached)",
    ]
    if verdict.reasons:
        lines.append(f"  reasons:  {'; '.join(verdict.reasons)}")
    return "\n".join(lines)


def live_caller(provider: str, model: str) -> Callable[..., tuple[int, int, int]]:
    """Real caller via the bench's provider clients."""
    sys.path.insert(0, str(REPO_ROOT))
    from contextops_bench.clients import get_client

    client = get_client(provider)

    def call(system: str, messages: list[dict]) -> tuple[int, int, int]:
        resp = client.complete(
            model=model, messages=messages, system=system, max_tokens=PROBE_MAX_TOKENS,
        )
        usage = resp.raw.get("usage", {}) if isinstance(resp.raw, dict) else {}
        return (
            usage.get("input_tokens", 0) or 0,
            usage.get("cache_read_input_tokens", 0) or 0,
            usage.get("cache_creation_input_tokens", 0) or 0,
        )

    return call


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--provider", default="direct_zen")
    parser.add_argument("--model", default="claude-haiku-4-5")
    parser.add_argument("--state", type=Path, default=STATE_PATH)
    parser.add_argument("--summary", type=Path, default=SUMMARY_PATH)
    parser.add_argument("--once", action="store_true", help="Alias for a single live run")
    args = parser.parse_args(argv)

    caller = live_caller(args.provider, args.model)
    # One warmup call so cache_creation state exists before we measure reads.
    probe(caller, provider=args.provider, model=args.model)
    time.sleep(1)
    result = probe(caller, provider=args.provider, model=args.model)

    verdict = evaluate(result, load_state(args.state))
    save_outputs(result, verdict, state_path=args.state, summary_path=args.summary)
    print(render(result, verdict))

    if verdict.status == "degraded":
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
