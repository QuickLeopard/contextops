from __future__ import annotations

import csv
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from contextops.models import Prompt
from contextops.optimizer import reorder
from contextops_bench.bigbench_datasets import HumanEvalItem, humaneval_item_to_prompt
from contextops_bench.bigbench_scorers import (
    extract_code_block,
    run_python_tests,
    score_pass_at_1,
)
from contextops_bench.runner import _render_prompt, _reverse_prompt
from contextops_bench.stats import bootstrap_ci, effect_size_pct


@dataclass
class BigBenchRow:
    task_id: str
    arm: str
    response_text: str
    extracted_code: str
    score: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    error: str = ""
    model: str = ""


def _complete_single(
    client: Any,
    *,
    model: str,
    prompt_str: str,
    max_tokens: int,
) -> tuple[str, dict]:
    resp = client.complete(
        model=model,
        messages=[{"role": "user", "content": prompt_str or "(empty)"}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    raw = resp.raw if isinstance(resp.raw, dict) else {}
    return resp.text, {
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "cost_usd": resp.cost_usd,
        "latency_ms": raw.get("_latency_ms", 0.0),
    }


def _execute_row(
    prompt: Prompt,
    item: HumanEvalItem,
    client: Any,
    model: str,
    max_tokens: int,
    arm: str,
) -> BigBenchRow:
    prompt_str, _ = _render_prompt(prompt)
    try:
        text, stats = _complete_single(
            client, model=model, prompt_str=prompt_str, max_tokens=max_tokens,
        )
        extracted = extract_code_block(text)
        result = run_python_tests(extracted, item.test, item.entry_point)
        score = score_pass_at_1(result)
        return BigBenchRow(
            task_id=item.task_id,
            arm=arm,
            response_text=text,
            extracted_code=extracted,
            score=score,
            cost_usd=stats["cost_usd"],
            prompt_tokens=stats["prompt_tokens"],
            completion_tokens=stats["completion_tokens"],
            latency_ms=stats["latency_ms"],
            error="",
            model=model,
        )
    except Exception as e:  # noqa: BLE001 — record the error, return a row
        return BigBenchRow(
            task_id=item.task_id,
            arm=arm,
            response_text="",
            extracted_code="",
            score=0.0,
            cost_usd=0.0,
            prompt_tokens=0,
            completion_tokens=0,
            latency_ms=0.0,
            error=str(e)[:200],
            model=model,
        )


def run_single_humaneval_item(
    item: HumanEvalItem,
    client: Any,
    model: str,
    max_tokens: int,
    *,
    arm: str = "single",
) -> BigBenchRow:
    prompt = humaneval_item_to_prompt(item)
    if arm == "optimized":
        prompt = reorder(prompt)
    elif arm == "baseline":
        prompt = _reverse_prompt(prompt)
    return _execute_row(prompt, item, client, model, max_tokens, arm)


def run_single_humaneval_item_paired(
    item: HumanEvalItem,
    client: Any,
    model: str,
    max_tokens: int,
) -> tuple[BigBenchRow, BigBenchRow]:
    prompt = humaneval_item_to_prompt(item)
    optimized = _execute_row(reorder(prompt), item, client, model, max_tokens, "optimized")
    baseline = _execute_row(_reverse_prompt(prompt), item, client, model, max_tokens, "baseline")
    return optimized, baseline


def run_bigbench_batch(
    items: list[HumanEvalItem],
    client: Any,
    model: str,
    max_tokens: int,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[BigBenchRow]:
    rows: list[BigBenchRow] = []
    total = len(items)
    for i, item in enumerate(items):
        opt, base = run_single_humaneval_item_paired(item, client, model, max_tokens)
        rows.extend([opt, base])
        if on_progress:
            on_progress(i + 1, total)
    return rows


def save_bigbench_csv(rows: list[BigBenchRow], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = [f.name for f in BigBenchRow.__dataclass_fields__.values()]
    with p.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(asdict(r))


def _arm_stats(rows: list[BigBenchRow]) -> dict:
    if not rows:
        return {}
    scores = [r.score for r in rows]
    costs = [r.cost_usd for r in rows]
    prompt_tokens = [r.prompt_tokens for r in rows]
    completion_tokens = [r.completion_tokens for r in rows]
    latencies = [r.latency_ms for r in rows if r.latency_ms > 0]
    errors = [r for r in rows if r.error]
    return {
        "n": len(rows),
        "pass_rate": round(statistics.mean(scores), 3),
        "cost_usd_mean": round(statistics.mean(costs), 6),
        "cost_usd_total": round(sum(costs), 6),
        "prompt_tokens_mean": round(statistics.mean(prompt_tokens), 1),
        "completion_tokens_mean": round(statistics.mean(completion_tokens), 1),
        "latency_ms_p50": round(statistics.median(latencies), 1) if latencies else 0.0,
        "errors": len(errors),
    }


def summarize_bigbench(rows: list[BigBenchRow]) -> dict:
    if not rows:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "n": 0,
            "optimized": {},
            "baseline": {},
            "delta": {},
        }

    optimized = [r for r in rows if r.arm == "optimized"]
    baseline = [r for r in rows if r.arm == "baseline"]
    n = min(len(optimized), len(baseline))

    optimized_stats = _arm_stats(optimized)
    baseline_stats = _arm_stats(baseline)
    summary: dict[str, object] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "n": n,
        "optimized": optimized_stats,
        "baseline": baseline_stats,
        "delta": {},
    }

    if optimized and baseline:
        opt_pass = optimized_stats["pass_rate"]
        base_pass = baseline_stats["pass_rate"]
        delta: dict = {
            "pass_rate_delta": round(opt_pass - base_pass, 3),
            "cost_per_call_delta_usd": round(
                optimized_stats["cost_usd_mean"] - baseline_stats["cost_usd_mean"], 6
            ),
        }

        paired: dict[str, dict[str, BigBenchRow]] = {}
        for r in rows:
            paired.setdefault(r.task_id, {})[r.arm] = r
        shared = [
            task_id for task_id, d in paired.items()
            if "optimized" in d and "baseline" in d
        ]

        if shared:
            cost_diffs = [paired[t]["optimized"].cost_usd - paired[t]["baseline"].cost_usd for t in shared]
            score_diffs = [paired[t]["optimized"].score - paired[t]["baseline"].score for t in shared]

            if len(shared) >= 2:
                cost_low, cost_high = bootstrap_ci(cost_diffs, seed=0)
                score_low, score_high = bootstrap_ci(score_diffs, seed=0)
                delta["cost_delta_ci_low_usd"] = cost_low
                delta["cost_delta_ci_high_usd"] = cost_high
                delta["pass_rate_delta_ci_low"] = score_low
                delta["pass_rate_delta_ci_high"] = score_high

            opt_costs = [paired[t]["optimized"].cost_usd for t in shared]
            base_costs = [paired[t]["baseline"].cost_usd for t in shared]
            delta["cost_delta_effect_size_pct"] = effect_size_pct(opt_costs, base_costs)

        summary["delta"] = delta

    return summary


def render_bigbench_summary(summary: dict, label: str) -> str:
    lines = [f"=== {label} ==="]
    if summary.get("generated_at"):
        lines.append(f"generated_at: {summary['generated_at']}")
    lines.append(f"n={summary.get('n', 0)}")

    for side in ("optimized", "baseline"):
        s = summary.get(side, {})
        if not s:
            continue
        lines.append(f"\n[{side.upper()}] (n={s.get('n', 0)}, errors={s.get('errors', 0)})")
        lines.append(f"  pass rate:         {s.get('pass_rate', 0.0):.3f}")
        lines.append(f"  cost / call:       ${s.get('cost_usd_mean', 0.0):.6f}   total=${s.get('cost_usd_total', 0.0):.4f}")
        lines.append(f"  prompt tokens:     mean={s.get('prompt_tokens_mean', 0.0):>8}")
        lines.append(f"  completion tokens: mean={s.get('completion_tokens_mean', 0.0):>8}")
        lines.append(f"  latency p50:       {s.get('latency_ms_p50', 0.0):.0f}ms")

    d = summary.get("delta", {})
    if d:
        lines.append("\n[DELTA] (optimized - baseline)")
        lines.append(f"  pass rate:         {d['pass_rate_delta']:+.3f}")
        lines.append(f"  cost / call:       ${d['cost_per_call_delta_usd']:+.6f}")
        if "cost_delta_ci_low_usd" in d:
            lines.append(
                f"  cost Δ CI @ 95%:  [${d['cost_delta_ci_low_usd']:+.6f}, "
                f"${d['cost_delta_ci_high_usd']:+.6f}]"
            )
            lines.append(
                f"  pass rate Δ CI:    [{d['pass_rate_delta_ci_low']:+.3f}, "
                f"{d['pass_rate_delta_ci_high']:+.3f}]"
            )
            lines.append(f"  effect size:       {d['cost_delta_effect_size_pct']:+.2f}%")

    return "\n".join(lines)
