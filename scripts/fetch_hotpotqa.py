#!/usr/bin/env python3
"""Fetch a real HotpotQA (distractor) sample for the curator bench.

Downloads N rows from the HuggingFace datasets-server (paged JSON API —
no 500MB dataset download), converts them to the curation-dataset schema
with real TF-IDF cosine similarities, saves the JSON, and prints a
deterministic gold-recall analysis of the curator against the dataset's
supporting-fact labels (no LLM calls, no cost).

Usage:
    python scripts/fetch_hotpotqa.py                      # 50 items -> bench/data/hotpotqa_sample.json
    python scripts/fetch_hotpotqa.py --n 100 --out bench/data/hotpotqa_100.json
    python scripts/fetch_hotpotqa.py --offline bench/data/hotpotqa_sample.json  # analysis only

Then run the real-LLM bench on the saved file (similarity-only weights —
see the note printed by the analysis):
    python -m contextops_bench curator --dataset bench/data/hotpotqa_sample.json \
        --provider direct_zen --model claude-haiku-4-5 \
        --weights similarity=1.0,recency=0,trust=0 --threshold 0.10
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from contextops.curator import CuratorConfig
from contextops_bench.curator_bench import load_curation_dataset
from contextops_bench.public_datasets import (
    fetch_hotpotqa_rows,
    gold_chunk_recall,
    hotpotqa_rows_to_items,
    save_curation_dataset,
)

# TF-IDF cosines live on a much lower scale than the synthetic similarity
# ranges — analyze a spread of thresholds around the documented ~0.05 value.
_ANALYSIS_THRESHOLDS = (0.05, 0.10, 0.15, 0.20, 0.30)

# HotpotQA chunks carry no recency/trust signals; score_chunk() now
# renormalizes weights over present signals automatically (so default
# weights behave as pure similarity). Setting them explicitly also guards
# the analysis against callers injecting timestamps into the dataset.
_SIMILARITY_ONLY = {"similarity": 1.0, "recency": 0.0, "trust": 0.0}


def _print_analysis(path: Path) -> None:
    items = load_curation_dataset(str(path))
    n_chunks = sum(len(i.chunks) for i in items)
    n_gold = sum(1 for i in items for c in i.chunks if (c.metadata or {}).get("is_supporting"))
    print(f"\n[hotpotqa] {len(items)} items, {n_chunks} chunks ({n_gold} gold / {n_chunks - n_gold} distractors)")
    print("[hotpotqa] deterministic gold-recall analysis (curate() vs supporting-fact labels,")
    print("           similarity-only weights — recency/trust signals absent in this data):")
    print(f"  {'threshold':>9}  {'gold recall':>11}  {'distractor drop':>15}  {'gold kept':>9}")
    for t in _ANALYSIS_THRESHOLDS:
        r = gold_chunk_recall(items, CuratorConfig(weights=_SIMILARITY_ONLY, threshold=t))
        print(
            f"  {t:>9.2f}  {r.gold_recall:>10.1%}  {r.distractor_drop_rate:>14.1%}"
            f"  {r.gold_kept:>4}/{r.n_gold:<4}"
        )
    print(
        "\n[hotpotqa] note: gold recall < 100% at a given threshold means the curator\n"
        "dropped ground-truth paragraphs — the honest cost of aggressive filtering.\n"
        "Pick the threshold where distractor drop is high and gold recall is acceptable."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=50, help="Number of HotpotQA rows to fetch")
    parser.add_argument("--offset", type=int, default=0, help="Row offset into the split")
    parser.add_argument("--split", default="validation", help="HF split (validation/train/test)")
    parser.add_argument("--out", type=Path, default=Path("bench/data/hotpotqa_sample.json"))
    parser.add_argument(
        "--offline", type=Path, default=None,
        help="Skip fetching; run the gold-recall analysis on an existing dataset file",
    )
    args = parser.parse_args()

    if args.offline:
        _print_analysis(args.offline)
        return 0

    print(f"[hotpotqa] fetching {args.n} rows (split={args.split}, offset={args.offset})...")
    rows = fetch_hotpotqa_rows(args.n, offset=args.offset, split=args.split)
    if not rows:
        print("[hotpotqa] ERROR: no rows returned", file=sys.stderr)
        return 1
    items = hotpotqa_rows_to_items(rows)
    save_curation_dataset(items, args.out)
    print(f"[hotpotqa] wrote {len(items)} items to {args.out}")
    _print_analysis(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
