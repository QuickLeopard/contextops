#!/usr/bin/env python3
"""Re-summarize a bench run from its CSV, without re-benching.

Used to re-publish corrected summary JSONs after a semantics fix in
`summarize()` (e.g. the v0.5.1 true-prompt-volume change): the CSVs hold
the raw per-call observations, so the corrected stats are recoverable
offline. Quality gates are re-evaluated from the same data, so verified
status is preserved unless the fix legitimately changes it.

Usage:
    python scripts/resummarize_bench.py bench/results/<label>.csv [--edge-cases]

Writes <label>.summary.json next to the CSV (same path the bench writes).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from contextops_bench.prompt_factory import EDGE_CASES
from contextops_bench.runner import BenchResult, summarize


def load_csv(path: Path) -> list[BenchResult]:
    rows: list[BenchResult] = []
    with path.open(newline="") as f:
        for d in csv.DictReader(f):
            rows.append(BenchResult(
                prompt_id=int(d["prompt_id"]),
                model=d["model"],
                provider=d["provider"],
                use_optimized=d["use_optimized"] == "True",
                prompt_tokens=int(d["prompt_tokens"]),
                completion_tokens=int(d["completion_tokens"]),
                cached_tokens=int(d.get("cached_tokens") or 0),
                cache_creation_tokens=int(d.get("cache_creation_tokens") or 0),
                cost_usd=float(d["cost_usd"]),
                latency_ms=float(d.get("latency_ms") or 0.0),
                error=d.get("error") or "",
                section_order=(d.get("section_order") or "").split("|"),
            ))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv_path", type=Path)
    parser.add_argument("--edge-cases", action="store_true",
                        help="exclude the EDGE_CASES prompt ids (as the bench CLI does)")
    args = parser.parse_args()

    results = load_csv(args.csv_path)
    exclude = None
    if args.edge_cases:
        # Replicate the bench CLI's edge-case exclusion (_execute): with E
        # edge cases and n regular prompts, edge ids are the first half and
        # last half of the [0, n+E) id space.
        total_pairs = len(results) // 2
        e = len(EDGE_CASES)
        n = total_pairs - e
        half = e // 2
        exclude = set(range(half)) | set(range(n + half, n + e))
    summary = summarize(results, exclude_ids=exclude)
    summary["resummarized_from_csv"] = str(args.csv_path)

    out = args.csv_path.with_suffix(".summary.json")
    out.write_text(json.dumps(summary, indent=2) + "\n")

    gate = summary.get("quality", {})
    print(f"[resummarize] {out.name}: n={summary['optimized']['n']} "
          f"hit={summary['optimized']['cache_hit_rate_mean']:.1%} "
          f"cost/call=${summary['optimized']['cost_usd_per_call']:.6f} "
          f"volΔ={summary['delta'].get('prompt_tokens_delta_mean', 0):+.1f} "
          f"gate={'verified' if gate.get('verified') else 'unverified'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
