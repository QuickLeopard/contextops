"""Benchmark runner — drives prompts through ContextOps + a real LLM provider."""

from __future__ import annotations

import csv
import statistics
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from contextops.models import Prompt
from contextops.optimizer import count_tokens, reorder
from contextops_bench.breakdown import per_prompt_breakdown, render_breakdown_table
from contextops_bench.clients import BenchResult, CompletionResponse
from contextops_bench.quality import evaluate_quality_gate, summarize_errors

# Providers whose usage shape reports `prompt_tokens` as the TOTAL including
# cache hits (OpenAI-style: prompt_tokens = whole prompt, cached_tokens =
# the cached subset). Anthropic-style providers (direct_anthropic, direct_zen)
# EXCLUDE cache reads from input_tokens. True prompt volume is:
#   cache-inclusive provider -> prompt_tokens
#   cache-exclusive provider -> prompt_tokens + cached_tokens
# Without this split, OpenAI-family rows double-count the cache (their
# prompt_tokens already includes it) — the "same prompt, two sizes" bug.
_CACHE_INCLUSIVE_PROVIDERS = ("openai", "openrouter", "google", "echo")


def _prompt_volume(prompt_tokens: int, cached_tokens: int, provider: str,
                   cache_creation_tokens: int = 0) -> int:
    """True prompt size for one observation, provider-semantics-aware."""
    if any(p in provider for p in _CACHE_INCLUSIVE_PROVIDERS):
        return prompt_tokens
    # Cache-exclusive (Anthropic-style): input excludes BOTH cache reads and
    # the created prefix, so true volume adds both. Without the creation term,
    # write calls under-report by the created prefix (bounded distortion, but
    # visible as a negative volume delta on cache-heavy optimized arms).
    return prompt_tokens + cached_tokens + cache_creation_tokens
from contextops_bench.stats import bootstrap_ci, effect_size_pct

# Sections treated as "stable" content (sent in the system message for
# Anthropic cache_control). Anything not in this set is treated as variable
# content (sent in the user message).
STABLE_SECTIONS: frozenset[str] = frozenset({"system", "tools", "role"})


def _render_prompt(p: Prompt) -> tuple[str, list[str]]:
    """Render prompt to a single string + return its current section order.

    If `_bench_render_order` is set (by reorder() / _reverse_prompt()), use it
    instead of the default declaration order. This lets bench swap orders
    without mutating Prompt fields.
    """
    custom_order = getattr(p, "_bench_render_order", None)
    if custom_order is not None:
        section_map: dict[str, str] = {}
        for sec, content in p.sections():
            section_map[sec] = content
        parts = [section_map[name] for name in custom_order if name in section_map]
        order = [name for name in custom_order if name in section_map]
        return "\n\n".join(parts), order

    # Default: declaration order.
    parts: list[str] = []
    order: list[str] = []
    for sec, content in p.sections():
        parts.append(content)
        order.append(sec)
    return "\n\n".join(parts), order


def _split_prompt(p: Prompt) -> tuple[str, str, list[str]]:
    """Split a prompt into (system_content, user_content, section_order).

    System content = stable sections (system, tools, role) joined with double newlines.
    User content = variable sections (context, documents, history, query) in render order.
    Section order = full ordered list of section names from the rendered prompt.

    For Anthropic via OpenRouter, system_content is sent as a system message
    with `cache_control: {type: "ephemeral"}` so the provider can cache the
    stable prefix explicitly. For all other models, the bench falls back to
    sending everything as a single user message.
    """
    _prompt_str, order = _render_prompt(p)
    # Map section name -> content from the underlying Prompt
    section_map: dict[str, str] = {name: content for name, content in p.sections()}

    # Use the rendered order to determine stable vs variable splits
    sys_parts: list[str] = []
    usr_parts: list[str] = []
    for name in order:
        if name in STABLE_SECTIONS:
            sys_parts.append(section_map.get(name, ""))
        else:
            usr_parts.append(section_map.get(name, ""))
    return "\n\n".join(s for s in sys_parts if s), "\n\n".join(u for u in usr_parts if u), order


def _reverse_prompt(p: Prompt) -> Prompt:
    """Return a new Prompt rendered in WORST-CASE order for cache.

    Worst case = query/history first, system/tools last. This is what a naive
    prompt template often produces (e.g. putting the user's question at the top
    of the message). Sets `_bench_render_order` to override `_render_prompt`.
    """
    new = p.model_copy(deep=True)
    sections = new.sections()
    if not sections:
        return new
    current_order = [s[0] for s in sections]
    new._bench_render_order = list(reversed(current_order))  # type: ignore[attr-defined]
    return new


def run_one(
    prompt: Prompt,
    *,
    prompt_id: int,
    client,
    use_optimized: bool = True,
    reverse_baseline: bool = True,
) -> BenchResult:
    """Run a single prompt through the chosen client.

    `use_optimized=True` runs `reorder(p)` to put stable sections first.
    `use_optimized=False` with `reverse_baseline=True` runs `_reverse_prompt(p)`
    to simulate the WORST ordering (query first, system last) — this is what
    naive prompt construction often produces and is the real-world counterfactual.
    """
    if use_optimized:
        target = reorder(prompt)
    elif reverse_baseline:
        target = _reverse_prompt(prompt)
    else:
        target = prompt
    prompt_str, section_order = _render_prompt(target)
    system_str, user_str, _ = _split_prompt(target)

    provider = client.PROVIDER
    # OPTIMIZED arm: send stable sections (system, tools, role) as a separate
    # system message with cache_control. Variable sections go in a user message.
    # This is what a well-designed prompt template does in production.
    #
    # BASELINE arm: send EVERYTHING in a single user message with no system
    # field. This is the "naive" prompt template that doesn't separate stable
    # from variable content — what most teams accidentally ship. The provider
    # has no cache_control marker to anchor on, so cache hits depend entirely
    # on whether the prefix matches a previous call.
    if use_optimized and getattr(client, "supports_split_messages", False) and system_str:
        messages = [{"role": "user", "content": user_str or "(empty)"}]
        complete_kwargs = {"system": system_str}
    else:
        messages = [{"role": "user", "content": prompt_str}] if prompt_str else [
            {"role": "user", "content": "(empty)"}
        ]
        complete_kwargs = {}

    try:
        resp: CompletionResponse = client.complete(
            model=target.model,
            messages=messages,
            temperature=0.0,
            max_tokens=32,
            **complete_kwargs,
        )
        usage = resp.raw.get("usage", {}) if isinstance(resp.raw, dict) else {}
        return BenchResult(
            prompt_id=prompt_id,
            model=target.model,
            provider=provider,
            use_optimized=use_optimized,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            cached_tokens=resp.cached_tokens,
            cache_creation_tokens=usage.get("cache_creation_input_tokens", 0) or 0,
            cost_usd=resp.cost_usd,
            latency_ms=resp.raw.get("_latency_ms", 0.0),  # optional override
            section_order=section_order,
        )
    except Exception as e:  # noqa: BLE001 — record the error, return a row
        return BenchResult(
            prompt_id=prompt_id,
            model=target.model,
            provider=provider,
            use_optimized=use_optimized,
            prompt_tokens=count_tokens(prompt_str, target.model),
            completion_tokens=0,
            cost_usd=0.0,
            latency_ms=0.0,
            error=str(e)[:200],
            section_order=section_order,
        )


def _make_fresh_client(client) -> object:
    """Return a client with empty cache state.

    For stateful clients like EchoClient: call `reset()` in-place to wipe cache.
    For stateless HTTP clients (Ollama, OpenRouter): return the same instance.
    """
    if hasattr(client, "reset"):
        client.reset()
    return client


def run_batch(
    prompts: Iterable[Prompt],
    *,
    client,
    parallel: int = 1,
    label: str = "bench",
    on_progress: Callable[[int, int], None] | None = None,
    cache_warm: bool = True,
) -> list[BenchResult]:
    """Run a batch of prompts. Each prompt is run TWICE — once optimized, once
    baseline — so the A/B comparison is on the same content, just rendered in
    two orderings. Total result count is 2 * len(prompts).

    `cache_warm=True` (default): runs ALL optimized first to warm the cache, then
    ALL baseline with a FRESH client (no in-memory state leakage between phases).
    This simulates a real deployment: new layout deployed, used for a while,
    then someone tries the old layout for comparison. Result: optimized wins
    because its cache is warm and stable prefix is in the same position.

    `cache_warm=False`: alternate optimized/baseline, single client.
    Less realistic but isolates the effect of reorder on identical prompt strings
    with a shared cache.
    """
    items = list(prompts)
    n = len(items)

    # Each prompt produces 2 results: (prompt_id, item, use_optimized)
    jobs: list[tuple[int, Prompt, bool]] = []
    for i, p in enumerate(items):
        jobs.append((i, p, True))   # optimized version
        jobs.append((i, p, False))  # baseline version

    if cache_warm:
        # Run all optimized first (cache warms on stable prefix), then all baseline
        # with a fresh client. The fresh client just resets in-memory state for
        # stateful clients like EchoClient; for stateless HTTP clients the server-
        # side provider cache is global to the API key and persists either way.
        client_opt = client
        client_base = _make_fresh_client(client)
        optimized_jobs = [(idx, p, True, client_opt) for (idx, p, use_opt) in jobs if use_opt]
        baseline_jobs = [(idx, p, False, client_base) for (idx, p, use_opt) in jobs if not use_opt]
        jobs_with_client = optimized_jobs + baseline_jobs
    else:
        # Alternate: optimized, baseline, optimized, baseline ...
        jobs_with_client = [
            (idx, p, use_opt, client) for (idx, p, use_opt) in jobs
        ]

    results: list[BenchResult | None] = [None] * len(jobs_with_client)
    completed = 0

    def _work(slot: int, prompt_id: int, p: Prompt, use_opt: bool, c) -> tuple[int, BenchResult]:
        return slot, run_one(p, prompt_id=prompt_id, client=c, use_optimized=use_opt)

    if parallel <= 1:
        for slot, (prompt_id, p, use_opt, c) in enumerate(jobs_with_client):
            i, r = _work(slot, prompt_id, p, use_opt, c)
            results[i] = r
            completed += 1
            if on_progress:
                on_progress(completed, n)
    else:
        # For parallel, alternate so each prompt's two jobs may run concurrently
        # on different workers — better throughput, but cache_warm semantics are
        # weaker (no clean warm-then-cold split).
        with ThreadPoolExecutor(max_workers=parallel) as pool:
            futures = [
                pool.submit(_work, slot, prompt_id, p, use_opt, c)
                for slot, (prompt_id, p, use_opt, c) in enumerate(jobs_with_client)
            ]
            for fut in as_completed(futures):
                i, r = fut.result()
                results[i] = r
                completed += 1
                if on_progress:
                    on_progress(completed, n)

    return [r for r in results if r is not None]


# Pre-defined edge-case prompt IDs in `EDGE_CASES` (smoke only). Used by summarize
# to exclude degenerate rows from headline numbers.
EDGE_CASE_PROMPT_IDS: set[int] = set()  # populated by smoke benchmark


def save_csv(results: list[BenchResult], path: str | Path) -> None:
    """Persist all observations to CSV."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="") as f:
        if not results:
            return
        fieldnames = list(asdict(results[0]).keys())
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            d = asdict(r)
            d["section_order"] = "|".join(d["section_order"])
            writer.writerow(d)


def summarize(
    results: list[BenchResult],
    *,
    exclude_ids: set[int] | None = None,
    breakdown_top_n: int = 10,
) -> dict:
    """Compute summary stats. Group by `use_optimized`.

    Each prompt runs twice (once optimized, once baseline) so the A/B is on the
    same content rendered in two orderings. `exclude_ids` is a set of prompt_ids
    to drop from headline stats (e.g. edge cases that are deliberately degenerate
    — empty prompts, 100k-token blobs). Excluded prompt_ids are dropped from BOTH
    arms so the A/B stays paired.
    """
    n = len(results)
    if n == 0:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "optimized": {},
            "baseline": {},
            "delta": {},
        }

    # Filter out excluded ids (edge cases) before computing headline stats.
    excluded = exclude_ids or set()
    optimized_all = [r for r in results if r.use_optimized]
    baseline_all = [r for r in results if not r.use_optimized]

    optimized = [r for r in optimized_all if r.prompt_id not in excluded]
    baseline = [r for r in baseline_all if r.prompt_id not in excluded]
    excluded_optimized = [r for r in optimized_all if r.prompt_id in excluded]
    excluded_baseline = [r for r in baseline_all if r.prompt_id in excluded]

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "optimized": _stats(optimized),
        "baseline": _stats(baseline),
        "excluded": {
            "optimized": _stats(excluded_optimized),
            "baseline": _stats(excluded_baseline),
            "count": len(excluded),
        },
        "delta": {},
    }

    if summary["optimized"] and summary["baseline"]:
        delta: dict[str, object] = {
            "cache_hit_rate_delta": round(
                summary["optimized"]["cache_hit_rate_mean"]
                - summary["baseline"]["cache_hit_rate_mean"],
                3,
            ),
            "cost_per_call_delta_usd": round(
                summary["optimized"]["cost_usd_per_call"]
                - summary["baseline"]["cost_usd_per_call"],
                6,
            ),
            # Token delta vs TRUE PROMPT VOLUME (billed input + cache reads),
            # not the billed input alone: a pure reorder changes zero tokens,
            # so the honest delta is ~0 — the OLD input-only formula reported
            # huge phantom "savings" (e.g. -4364 tokens) for cache-heavy
            # optimized arms, because their input_tokens shrank when caching
            # engaged. Same fix as the proxy's true-volume logging (v0.5.1).
            "prompt_tokens_delta_mean": round(
                summary["optimized"]["prompt_volume_mean"]
                - summary["baseline"]["prompt_volume_mean"],
                1,
            ),
        }
        summary["delta"] = delta
        # Paired bootstrap CI on cost delta + median effect size (v0.3.3).
        # Both arms iterate the same prompt_ids in the same insertion order
        # because `run_batch` emits optimized before baseline for matched id.
        opt_costs = [r.cost_usd for r in optimized]
        base_costs = [r.cost_usd for r in baseline]
        paired = list(zip(opt_costs, base_costs))
        if paired:
            paired_diffs = [o - b for o, b in paired]
            ci_low, ci_high = bootstrap_ci(paired_diffs, n_boot=10_000, ci=0.95, seed=0)
            delta["cost_delta_ci_low_usd"] = ci_low
            delta["cost_delta_ci_high_usd"] = ci_high
            delta["effect_size_pct"] = effect_size_pct(opt_costs, base_costs)

        # Token and latency deltas + paired bootstrap CIs (v0.4, Track C).
        # Local/self-hosted providers report zero cost, so the quality gate
        # verifies them on statistically significant token or latency savings.
        # Token diffs use true prompt volume (billed input + cache reads) —
        # see the prompt_tokens_delta_mean note above.
        opt_tokens = [float(_prompt_volume(r.prompt_tokens, r.cached_tokens, r.provider,
                                           r.cache_creation_tokens)) for r in optimized]
        base_tokens = [float(_prompt_volume(r.prompt_tokens, r.cached_tokens, r.provider,
                                            r.cache_creation_tokens)) for r in baseline]
        token_pairs = list(zip(opt_tokens, base_tokens))
        if token_pairs:
            token_diffs = [o - b for o, b in token_pairs]
            tk_low, tk_high = bootstrap_ci(token_diffs, n_boot=10_000, ci=0.95, seed=0)
            delta["prompt_tokens_delta_ci_low"] = tk_low
            delta["prompt_tokens_delta_ci_high"] = tk_high

        latency_pairs = [
            (o.latency_ms, b.latency_ms)
            for o, b in zip(optimized, baseline)
            if o.latency_ms > 0 and b.latency_ms > 0
        ]
        if latency_pairs:
            lat_diffs = [o - b for o, b in latency_pairs]
            lat_low, lat_high = bootstrap_ci(lat_diffs, n_boot=10_000, ci=0.95, seed=0)
            delta["latency_ms_p50_delta"] = round(statistics.median(lat_diffs), 1)
            delta["latency_ms_p50_delta_ci_low"] = lat_low
            delta["latency_ms_p50_delta_ci_high"] = lat_high
        # Per-prompt breakdown (v0.3.3, item 2): top-N rows by |delta cost|.
        summary["breakdown"] = per_prompt_breakdown(
            optimized, baseline, top_n=breakdown_top_n
        )
        # Ground-truth provider/model as actually used at runtime (e.g.
        # provider="openrouter", model="anthropic/claude-sonnet-4.6") — this
        # is more reliable than reverse-parsing a summary filename, and lets
        # downstream consumers (dashboard) apply quality gates correctly.
        provider = optimized[0].provider if optimized else ""
        model = optimized[0].model if optimized else ""
        summary["provider"] = provider
        summary["model"] = model
        # Deterministic quality gate (v0.3.4): is this run adequately powered,
        # low-error, and statistically significant? See contextops_bench.quality.
        summary["quality"] = evaluate_quality_gate(summary, provider=provider, model=model)

    return summary


def _stats(rows: list[BenchResult]) -> dict:
    """Aggregate stats. Always returns the same keys (NaN-ish defaults for empty)."""
    if not rows:
        return {
            "n": 0, "errors": 0,
            "prompt_tokens_mean": 0.0, "prompt_tokens_p50": 0.0,
            "prompt_volume_mean": 0.0, "prompt_volume_p50": 0.0,
            "completion_tokens_mean": 0.0, "cached_tokens_mean": 0.0,
            "cost_usd_total": 0.0, "cost_usd_per_call": 0.0,
            "latency_ms_p50": 0.0, "latency_ms_p95": 0.0,
            "cache_hit_rate_mean": 0.0, "cache_hit_rate_p50": 0.0,
            "error_breakdown": {}, "error_samples": [],
        }
    prompt_tokens = [r.prompt_tokens for r in rows]
    volumes = [_prompt_volume(r.prompt_tokens, r.cached_tokens, r.provider,
                              r.cache_creation_tokens) for r in rows]
    completion_tokens = [r.completion_tokens for r in rows]
    cached_tokens = [r.cached_tokens for r in rows]
    costs = [r.cost_usd for r in rows]
    latencies = [r.latency_ms for r in rows if r.latency_ms > 0]
    errors = [r for r in rows if r.error]
    error_breakdown = summarize_errors([r.error for r in errors])
    # Cache hit rate: cached_tokens / (cached_tokens + prompt_tokens).
    # Anthropic's API reports `input_tokens` EXCLUDING cached tokens, so
    # the denominator must be the sum of cached + uncached to get a
    # correct 0..1 fraction. (The earlier formula `cached / prompt`
    # gives nonsensical values > 100% when the cache is working well.)
    cache_hits = [
        r.cached_tokens / (r.cached_tokens + r.prompt_tokens)
        for r in rows if (r.cached_tokens + r.prompt_tokens) > 0
    ]
    return {
        "n": len(rows),
        "errors": len(errors),
        # `prompt_tokens_*` is the BILLED uncached input, exactly as the
        # provider reports it (Anthropic-family APIs EXCLUDE cached tokens
        # from `input_tokens`). It is NOT the size of the prompt. The true
        # prompt volume is `prompt_volume_*` = billed input + cache reads.
        "prompt_tokens_mean": round(statistics.mean(prompt_tokens), 1),
        "prompt_tokens_p50": round(statistics.median(prompt_tokens), 1),
        "prompt_volume_mean": round(statistics.mean(volumes), 1),
        "prompt_volume_p50": round(statistics.median(volumes), 1),
        "completion_tokens_mean": round(statistics.mean(completion_tokens), 1),
        "cached_tokens_mean": round(statistics.mean(cached_tokens), 1),
        "cost_usd_total": round(sum(costs), 6),
        "cost_usd_per_call": round(statistics.mean(costs), 6),
        "latency_ms_p50": round(statistics.median(latencies), 1) if latencies else 0.0,
        "latency_ms_p95": (
            round(sorted(latencies)[int(len(latencies) * 0.95)], 1)
            if len(latencies) >= 20 else 0.0
        ),
        "cache_hit_rate_mean": round(statistics.mean(cache_hits), 3) if cache_hits else 0.0,
        "cache_hit_rate_p50": round(statistics.median(cache_hits), 3) if cache_hits else 0.0,
        "error_breakdown": error_breakdown,
        "error_samples": [r.error for r in errors[:10]],
    }


def render_summary(summary: dict, label: str) -> str:
    """Render summary as a fixed-width table."""
    lines = [f"=== {label} ==="]
    if summary.get("generated_at"):
        lines.append(f"generated_at: {summary['generated_at']}")
    for side in ("optimized", "baseline"):
        s = summary.get(side, {})
        if not s or s.get("n", 0) == 0:
            continue
        lines.append(f"\n[{side.upper()}] (n={s.get('n', 0)}, errors={s.get('errors', 0)})")
        lines.append(f"  uncached input tokens (billed): mean={s['prompt_tokens_mean']:>8}  p50={s['prompt_tokens_p50']:>8}")
        lines.append(f"  prompt volume (true size):      mean={s['prompt_volume_mean']:>8}  p50={s['prompt_volume_p50']:>8}")
        lines.append(f"  completion tokens: mean={s['completion_tokens_mean']:>8}")
        lines.append(f"  cached tokens:     mean={s['cached_tokens_mean']:>8}")
        lines.append(f"  cache hit rate:    mean={s['cache_hit_rate_mean']:.1%}  p50={s['cache_hit_rate_p50']:.1%}")
        lines.append(f"  cost / call:       ${s['cost_usd_per_call']:.6f}   total=${s['cost_usd_total']:.4f}")
        lines.append(f"  latency:           p50={s['latency_ms_p50']:.0f}ms  p95={s['latency_ms_p95']:.0f}ms")
        error_breakdown = s.get("error_breakdown") or {}
        if error_breakdown:
            breakdown_str = ", ".join(f"{k}={v}" for k, v in sorted(error_breakdown.items()))
            lines.append(f"  error breakdown:   {breakdown_str}")

    excluded = summary.get("excluded", {})
    if excluded.get("count", 0) > 0:
        lines.append(f"\n[EXCLUDED] {excluded['count']} edge-case prompt(s) excluded from headline stats")
        lines.append(f"  optimized:  n={excluded['optimized'].get('n', 0)}")
        lines.append(f"  baseline:   n={excluded['baseline'].get('n', 0)}")

    d = summary.get("delta", {})
    if d:
        lines.append("\n[DELTA] (optimized − baseline)")
        sign = "+" if d["cache_hit_rate_delta"] >= 0 else ""
        lines.append(f"  cache hit rate:    {sign}{d['cache_hit_rate_delta']:.1%}")
        sign = "+" if d["cost_per_call_delta_usd"] >= 0 else ""
        lines.append(f"  cost / call:       {sign}${d['cost_per_call_delta_usd']:.6f}")
        lines.append(f"  prompt volume Δ:   {d['prompt_tokens_delta_mean']:+.1f}")
        if "cost_delta_ci_low_usd" in d:
            lines.append(
                f"  cost Δ CI @ 95%:  [${d['cost_delta_ci_low_usd']:+.6f}, "
                f"${d['cost_delta_ci_high_usd']:+.6f}]"
            )
            lines.append(
                f"  effect size:      {d['effect_size_pct']:+.2f}% "
                f"(median, optimized vs baseline)"
            )
    # Per-prompt breakdown table (v0.3.3, item 2)
    breakdown_lines = render_breakdown_table(summary.get("breakdown", []))
    if breakdown_lines:
        lines.append(breakdown_lines)

    q = summary.get("quality")
    if q:
        lines.append("\n[QUALITY GATE]")
        status = "PASS (verified)" if q["verified"] else "FAIL (unverified)"
        lines.append(f"  status:      {status}")
        lines.append(f"  confidence:  {q['confidence']}")
        lines.append(f"  n={q['n']}  error_rate={q['error_rate']:.1%}")
        if q.get("error_breakdown"):
            breakdown_str = ", ".join(f"{k}={v}" for k, v in sorted(q["error_breakdown"].items()))
            lines.append(f"  errors:      {breakdown_str}")
        for reason in q["reasons"]:
            lines.append(f"  - {reason}")

    return "\n".join(lines)