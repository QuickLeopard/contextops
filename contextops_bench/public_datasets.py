"""Real public retrieval datasets for the curator bench.

The synthetic `generate_curation_dataset()` generator is deterministic and
free, but it's still *synthetic* — its "relevant" and "noise" chunks come
from templates, not from a real retriever's mistakes. This module wires a
real public dataset — HotpotQA's `distractor` config — into the same
curation-dataset schema that `load_curation_dataset()` and
`python -m contextops_bench curator --dataset` already consume.

Why HotpotQA distractor: every question ships with exactly the shape a RAG
curator is meant to handle — 10 candidate paragraphs of which only ~2 are
gold ("supporting facts") and ~8 are retrieval distractors — plus the
ground-truth answer. That gives us two independent validation layers:

1. **Deterministic gold recall** (`gold_chunk_recall`): run `curate()` and
   measure what fraction of gold paragraphs survive vs how many
   distractors are dropped. No LLM, no cost, fully reproducible.
2. **Real-LLM bench** (`curator --dataset`): token/cost deltas and
   answer-quality impact via the existing harness.

Similarity scores: HotpotQA provides no retriever scores, so we compute
real TF-IDF cosine similarity between the question and each paragraph
using the existing `TfidfEmbedder` — same per-item corpus scoping as
`generate_curation_dataset(..., embedder=...)`. Note the scale caveat:
TF-IDF cosines are much lower than synthetic uniform scores (typically
0.01–0.45 on this data). Also note that `curate()` treats absent
recency/trust signals as a neutral 1.0, which puts a floor under combined
scores — for this dataset, use similarity-only weights
(`CuratorConfig(weights={"similarity": 1.0, "recency": 0.0, "trust": 0.0})`,
or `--weights similarity=1.0,recency=0,trust=0` on the bench CLI) so the
threshold applies to raw similarity.

Fetching uses the HuggingFace datasets-server `rows` API (JSON, paged by
100), avoiding the ~500MB full-dataset download. Only `fetch_hotpotqa_rows`
touches the network; everything else is pure and unit-tested offline.
"""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from contextops.curator import CuratorConfig, curate
from contextops_bench.curator_bench import CurationBenchItem
from contextops_bench.embedders import Embedder, TfidfEmbedder, cosine_similarity

HF_ROWS_URL = (
    "https://datasets-server.huggingface.co/rows"
    "?dataset=hotpotqa/hotpot_qa&config=distractor&split={split}&offset={offset}&length={length}"
)
_PAGE_SIZE = 100  # datasets-server hard limit per request


def fetch_hotpotqa_rows(
    n: int,
    *,
    offset: int = 0,
    split: str = "validation",
    timeout: float = 30.0,
) -> list[dict]:
    """Fetch `n` raw HotpotQA distractor rows from the HF datasets-server.

    Pages in chunks of 100 (the API's per-request max). Deterministic for a
    given (offset, split) — the datasets-server serves rows in stable order.
    """
    rows: list[dict] = []
    while len(rows) < n:
        length = min(_PAGE_SIZE, n - len(rows))
        url = HF_ROWS_URL.format(split=split, offset=offset + len(rows), length=length)
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            payload = json.load(resp)
        page = [r["row"] for r in payload.get("rows", [])]
        if not page:
            break  # ran out of rows in the split
        rows.extend(page)
    return rows[:n]


def hotpotqa_row_to_item(row: dict, *, embedder: Optional[Embedder] = None) -> dict:
    """Convert one raw HotpotQA distractor row to the curation-dataset schema.

    One chunk per context paragraph (sentences joined). Gold paragraphs —
    those whose title appears in `supporting_facts.title` — are tagged via
    `metadata.is_supporting` so `gold_chunk_recall()` can score the curator
    against ground truth. Similarity is real TF-IDF cosine (question vs
    paragraph) unless a different embedder is supplied.
    """
    embedder = embedder or TfidfEmbedder()
    question = row["question"]
    titles: list[str] = row["context"]["title"]
    sentences: list[list[str]] = row["context"]["sentences"]
    gold_titles = set(row["supporting_facts"]["title"])

    texts = [" ".join(sents).strip() for sents in sentences]
    vectors = embedder.embed([question, *texts])
    query_vec, chunk_vecs = vectors[0], vectors[1:]

    chunks = [
        {
            "text": text,
            "similarity": round(cosine_similarity(query_vec, vec), 4),
            "metadata": {
                "title": title,
                "is_supporting": title in gold_titles,
            },
        }
        for title, text, vec in zip(titles, texts, chunk_vecs)
    ]
    return {
        "query": question,
        "expected": row.get("answer", ""),
        "chunks": chunks,
    }


def hotpotqa_rows_to_items(rows: list[dict]) -> list[dict]:
    """Convert raw rows to the curation-dataset schema (list of dicts)."""
    embedder = TfidfEmbedder()
    return [hotpotqa_row_to_item(r, embedder=embedder) for r in rows]


def save_curation_dataset(items: list[dict], path: Path) -> None:
    """Write items in the schema `load_curation_dataset()` reads."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=1, ensure_ascii=False))


@dataclass(frozen=True)
class GoldRecallResult:
    """Deterministic curator-vs-ground-truth scores over a labeled dataset."""

    n_items: int
    n_gold: int
    n_distractor: int
    gold_kept: int
    distractor_dropped: int

    @property
    def gold_recall(self) -> float:
        """Fraction of gold (supporting) chunks the curator kept."""
        return self.gold_kept / self.n_gold if self.n_gold else 1.0

    @property
    def distractor_drop_rate(self) -> float:
        """Fraction of distractor chunks the curator dropped."""
        return (
            self.distractor_dropped / self.n_distractor if self.n_distractor else 1.0
        )


def gold_chunk_recall(
    items: list[CurationBenchItem],
    config: Optional[CuratorConfig] = None,
    *,
    now: Optional[float] = None,
) -> GoldRecallResult:
    """Score `curate()` against `metadata.is_supporting` ground truth.

    Deterministic and LLM-free: for each item, run the curator and count
    how many gold paragraphs survived (recall) and how many distractors
    were dropped (specificity). Items without any `is_supporting` metadata
    still contribute their distractor counts; a dataset with no gold labels
    at all reports recall=1.0 vacuously (nothing to miss).
    """
    config = config or CuratorConfig()
    n_gold = n_distractor = gold_kept = distractor_dropped = 0
    for item in items:
        result = curate(item.chunks, config, now=now)
        kept_ids = {id(c) for c in result.kept}
        for chunk in item.chunks:
            is_gold = bool((chunk.metadata or {}).get("is_supporting"))
            if is_gold:
                n_gold += 1
                if id(chunk) in kept_ids:
                    gold_kept += 1
            else:
                n_distractor += 1
                if id(chunk) not in kept_ids:
                    distractor_dropped += 1
    return GoldRecallResult(
        n_items=len(items),
        n_gold=n_gold,
        n_distractor=n_distractor,
        gold_kept=gold_kept,
        distractor_dropped=distractor_dropped,
    )
