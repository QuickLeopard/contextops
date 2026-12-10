"""RAG Curator — multi-signal filtering of retrieved chunks before they ever
reach the optimizer.

ContextOps' optimizer answers "in what order should I send my prompt
sections?". The curator answers the question that comes before it: "should
this retrieved chunk be in the prompt at all?" Retrieval (similarity search)
is a proxy for relevance, not ground truth — some retrieved chunks are
irrelevant, stale, or near-duplicates of chunks already selected. More
context is not free: it costs tokens and can increase hallucination risk
("lost in the middle" / distractor effect).

Everything here is a pure function — no network calls, no LLM calls. The
caller is responsible for supplying `similarity` (we don't want to force a
specific vector DB or embedding model).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field


@dataclass
class DocumentChunk:
    """One retrieved chunk, plus optional signals beyond similarity."""

    text: str
    similarity: float                      # 0..1, required — caller-computed
    updated_at: float | None = None     # unix timestamp, optional
    trust_score: float | None = None    # 0..1, optional, caller-provided
    metadata: dict | None = None


@dataclass
class CuratorConfig:
    """Scoring weights + cutoffs for `curate()`."""

    weights: dict[str, float] = field(
        default_factory=lambda: {"similarity": 0.6, "recency": 0.2, "trust": 0.2}
    )
    threshold: float = 0.6         # strict cutoff — chunks below this are dropped
    dedup_threshold: float = 0.9   # chunks more similar to each other than this are duplicates
    half_life_days: float = 30.0   # recency decay half-life
    max_chunks: int | None = None  # optional hard cap even after filtering
    # --- v0.5 selection improvements ---
    min_chunks: int = 0            # floor: backfill top below-threshold chunks up to this many
    threshold_mode: str = "absolute"   # "absolute" (use `threshold`) | "relative" (fraction of best score)
    relative_threshold: float = 0.5    # relative mode: keep chunks scoring >= this × top score
    selection: str = "threshold"       # "threshold" (score order) | "mmr" (diversity-aware order)
    mmr_lambda: float = 0.5            # MMR tradeoff: 1.0 = pure relevance, 0.0 = pure diversity


@dataclass
class CurationResult:
    """Output of `curate()`."""

    kept: list[DocumentChunk]
    dropped: list[tuple[DocumentChunk, str]]  # (chunk, human-readable reason)
    scores: list[float]                        # combined score per kept chunk, same order as `kept`


def _recency_score(updated_at: float, half_life_days: float, now: float) -> float:
    """Exponential half-life decay: a doc from today scores ~1.0, a doc aged
    exactly `half_life_days` scores 0.5, older docs decay further."""
    age_days = max(0.0, (now - updated_at) / 86400.0)
    return math.pow(0.5, age_days / half_life_days) if half_life_days > 0 else 1.0


def score_chunk(chunk: DocumentChunk, config: CuratorConfig, *, now: float | None = None) -> float:
    """Combined 0..1 score for one chunk, renormalized over the signals that
    are actually present.

    Missing signals are NOT treated as a perfect 1.0: awarding free points
    for absent metadata silently put a floor under every score (with the
    default 60/20/20 weights, any dataset without timestamps/trust had a
    0.40 floor — so `--threshold 0.05` dropped nothing at all). Instead,
    weights of absent signals are redistributed proportionally to the
    signals that exist:

      only similarity        -> 100% similarity
      similarity + trust     -> 75% similarity, 25% trust (scaled proportionally)
      all three              -> unchanged (60% / 20% / 20%)
    """
    now = time.time() if now is None else now
    raw_weights = config.weights
    signals: dict[str, float] = {"similarity": chunk.similarity}
    if chunk.updated_at is not None:
        signals["recency"] = _recency_score(chunk.updated_at, config.half_life_days, now)
    if chunk.trust_score is not None:
        signals["trust"] = chunk.trust_score

    active = {k: float(raw_weights.get(k, 0.0)) for k in signals if raw_weights.get(k, 0.0) > 0}
    total = sum(active.values())
    if total <= 0:
        raise ValueError(
            f"No present signals with positive weight (present: {sorted(signals)}, "
            f"weights: {raw_weights})"
        )
    return sum((w / total) * signals[k] for k, w in active.items())


def _tokenize(text: str) -> set[str]:
    return set(text.lower().split())


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def _mmr_order(
    kept: list[tuple[int, DocumentChunk, float]],
    kept_tokens: list[set[str]],
    lambda_: float,
) -> list[tuple[int, DocumentChunk, float]]:
    """Reorder `kept` by Maximal Marginal Relevance.

    Greedy selection: start with the highest-scored chunk, then repeatedly
    pick the candidate maximizing `lambda * score - (1 - lambda) * max
    Jaccard similarity to anything already selected`. The effect: when a
    downstream `max_chunks` cap truncates the list, the survivors cover
    *diverse* aspects of the query instead of being several near-identical
    high-scorers about the same aspect — the classic multi-hop failure
    (keep 3 paragraphs about entity A, drop the only one about entity B).

    Similarity between chunks reuses the same bag-of-words Jaccard as
    dedup — no embeddings required, deterministic (ties resolve to the
    higher-scored candidate, since iteration follows score order).
    """
    if len(kept) <= 2:
        return kept
    selected = [0]  # highest-scored first (kept is sorted by score desc)
    remaining = list(range(1, len(kept)))
    while remaining:
        best_i = remaining[0]
        best_val = float("-inf")
        for i in remaining:
            max_sim = max(_jaccard(kept_tokens[i], kept_tokens[j]) for j in selected)
            val = lambda_ * kept[i][2] - (1.0 - lambda_) * max_sim
            if val > best_val:
                best_i, best_val = i, val
        selected.append(best_i)
        remaining.remove(best_i)
    return [kept[i] for i in selected]


def curate(
    chunks: list[DocumentChunk],
    config: CuratorConfig | None = None,
    *,
    now: float | None = None,
) -> CurationResult:
    """Filter `chunks` down to the ones worth paying tokens for.

    Pipeline: score every chunk -> threshold filter (absolute or relative)
    -> dedup remaining (keeping the higher-scored of any near-duplicate
    pair) -> `min_chunks` backfill from the best below-threshold chunks ->
    optional MMR diversity reorder -> `max_chunks` cap. Every dropped chunk
    carries a human-readable reason string for debugging bad RAG answers
    later.

    `threshold_mode="relative"` makes the cutoff `relative_threshold × the
    best chunk's score` instead of the absolute `threshold` — robust to
    retrievers whose similarity scores live on different numeric scales
    (e.g. TF-IDF cosines at 0.01–0.45 vs neural scores at 0.5–0.99).

    `selection="mmr"` reorders the survivors by Maximal Marginal Relevance
    so a `max_chunks` cap keeps a diverse set rather than the raw top-k.
    """
    config = config or CuratorConfig()
    if config.threshold_mode not in ("absolute", "relative"):
        raise ValueError(
            f"CuratorConfig.threshold_mode must be 'absolute' or 'relative', "
            f"got {config.threshold_mode!r}"
        )
    if config.selection not in ("threshold", "mmr"):
        raise ValueError(
            f"CuratorConfig.selection must be 'threshold' or 'mmr', got {config.selection!r}"
        )
    now = time.time() if now is None else now

    # Score everything, remembering original index for reason strings.
    scored: list[tuple[int, DocumentChunk, float]] = [
        (i, c, score_chunk(c, config, now=now)) for i, c in enumerate(chunks)
    ]
    # Sort by score descending; ties broken by original order for determinism.
    scored.sort(key=lambda t: (-t[2], t[0]))

    # 1. Threshold filter — absolute, or relative to the best available score.
    if config.threshold_mode == "relative":
        top_score = scored[0][2] if scored else 0.0
        cutoff = config.relative_threshold * top_score
    else:
        cutoff = config.threshold

    dropped: list[tuple[DocumentChunk, str]] = []
    survivors: list[tuple[int, DocumentChunk, float]] = []
    below: list[tuple[int, DocumentChunk, float]] = []
    for i, chunk, s in scored:
        if s < cutoff:
            below.append((i, chunk, s))
        else:
            survivors.append((i, chunk, s))

    # 2. Dedup: iterate best-score-first; a candidate is dropped if it's too
    # similar to a chunk already accepted (which is necessarily >= scored,
    # since we're iterating in descending score order).
    kept: list[tuple[int, DocumentChunk, float]] = []
    kept_tokens: list[set[str]] = []
    dup_dropped: list[tuple[DocumentChunk, str]] = []
    for i, chunk, s in survivors:
        candidate_tokens = _tokenize(chunk.text)
        duplicate_of: int | None = None
        for kept_idx, (orig_i, _, _) in enumerate(kept):
            if _jaccard(candidate_tokens, kept_tokens[kept_idx]) >= config.dedup_threshold:
                duplicate_of = orig_i
                break
        if duplicate_of is not None:
            dup_dropped.append((chunk, f"duplicate of chunk #{duplicate_of}"))
        else:
            kept.append((i, chunk, s))
            kept_tokens.append(candidate_tokens)

    # 3. min_chunks floor: backfill the best below-threshold chunks (still
    # dedup-checked — a near-duplicate adds no information) until we reach
    # the floor. Prevents the catastrophic "sent the LLM zero context" case.
    backfilled: set[int] = set()
    if config.min_chunks > 0 and len(kept) < config.min_chunks:
        for i, chunk, s in below:
            if len(kept) >= config.min_chunks:
                break
            candidate_tokens = _tokenize(chunk.text)
            if any(
                _jaccard(candidate_tokens, kt) >= config.dedup_threshold
                for kt in kept_tokens
            ):
                continue
            kept.append((i, chunk, s))
            kept_tokens.append(candidate_tokens)
            backfilled.add(i)

    # Dropped-reason ordering matches the historical behavior: threshold
    # drops (score order) first, then duplicate drops, then cap drops.
    for i, chunk, s in below:
        if i not in backfilled:
            dropped.append((chunk, f"below threshold ({s:.2f} < {cutoff:.2f})"))
    dropped.extend(dup_dropped)

    # 4. Optional diversity-aware reorder (matters when max_chunks truncates).
    if config.selection == "mmr":
        kept = _mmr_order(kept, kept_tokens, config.mmr_lambda)

    # 5. max_chunks cap — applied last, on the already-deduped, selected list.
    if config.max_chunks is not None and len(kept) > config.max_chunks:
        overflow = kept[config.max_chunks:]
        kept = kept[: config.max_chunks]
        for _, chunk, _ in overflow:
            dropped.append((chunk, "exceeds max_chunks cap"))

    return CurationResult(
        kept=[c for _, c, _ in kept],
        dropped=dropped,
        scores=[s for _, _, s in kept],
    )


def build_documents(chunks: list[DocumentChunk], config: CuratorConfig | None = None) -> tuple[str, CurationResult]:
    """Curate `chunks` and join the survivors into a single string suitable
    for `Prompt.documents`. Returns (documents_str, curation_result) so
    callers can inspect what was kept/dropped and why.
    """
    result = curate(chunks, config)
    documents = "\n\n".join(c.text for c in result.kept)
    return documents, result


def _ngrams(text: str, n: int) -> set[tuple[str, ...]]:
    words = text.lower().split()
    if len(words) < n:
        return {tuple(words)} if words else set()
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def context_precision(
    kept: list[DocumentChunk],
    response: str,
    *,
    ngram_size: int = 3,
    use_threshold: float = 0.05,
) -> dict:
    """Deterministic (no LLM call) estimate of how many `kept` chunks were
    actually drawn on in `response`, via word n-gram overlap.

    A chunk counts as "used" if the fraction of its n-grams that also appear
    in the response's n-grams exceeds `use_threshold`. This is a coarse
    heuristic (paraphrased content won't be detected), traded off against
    zero cost/latency — see ROADMAP.md Track A for the LLM-judge alternative.

    Returns {"precision": float, "per_chunk_used": list[bool]} — precision
    is `used_count / len(kept)`, or 1.0 for an empty `kept` list (vacuously
    true: nothing was provided, so nothing was wasted).
    """
    if not kept:
        return {"precision": 1.0, "per_chunk_used": []}

    response_ngrams = _ngrams(response, ngram_size)
    per_chunk_used: list[bool] = []
    for chunk in kept:
        chunk_ngrams = _ngrams(chunk.text, ngram_size)
        if not chunk_ngrams:
            per_chunk_used.append(False)
            continue
        overlap = len(chunk_ngrams & response_ngrams) / len(chunk_ngrams)
        per_chunk_used.append(overlap >= use_threshold)

    used_count = sum(1 for u in per_chunk_used if u)
    return {
        "precision": round(used_count / len(kept), 3),
        "per_chunk_used": per_chunk_used,
    }


@dataclass(frozen=True)
class TuneRow:
    """One threshold evaluation against `metadata.is_supporting` labels."""

    threshold: float
    gold_recall: float
    distractor_drop_rate: float
    f1: float
    kept_chunks: int


def tune_threshold(
    chunk_groups: list[list[DocumentChunk]],
    config: CuratorConfig | None = None,
    *,
    grid: list[float] | None = None,
    now: float | None = None,
) -> list[TuneRow]:
    """Sweep thresholds and score each against ground-truth labels.

    Input is a list of chunk groups (one group per query, so cross-query
    chunks are never deduped against each other). Chunks whose
    `metadata.is_supporting` is truthy are the gold set; the rest are
    distractors. Treat "keep" as predicting relevant:

      precision = gold kept / all kept
      recall    = gold kept / all gold  (1.0 vacuously if no gold labels)
      F1        = 2 * P * R / (P + R)

    Deterministic, zero LLM calls — runs `curate()` once per grid point.
    """
    config = config or CuratorConfig()
    points = grid or [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95
    rows: list[TuneRow] = []
    for threshold in points:
        cfg = CuratorConfig(
            weights=dict(config.weights),
            threshold=threshold,
            dedup_threshold=config.dedup_threshold,
            half_life_days=config.half_life_days,
            max_chunks=config.max_chunks,
            min_chunks=config.min_chunks,
            threshold_mode=config.threshold_mode,
            relative_threshold=config.relative_threshold,
            selection=config.selection,
            mmr_lambda=config.mmr_lambda,
        )
        n_gold = n_dist = gold_kept = dist_dropped = kept_total = 0
        for group in chunk_groups:
            result = curate(group, cfg, now=now)
            kept_ids = {id(c) for c in result.kept}
            kept_total += len(result.kept)
            for c in group:
                if (c.metadata or {}).get("is_supporting"):
                    n_gold += 1
                    if id(c) in kept_ids:
                        gold_kept += 1
                else:
                    n_dist += 1
                    if id(c) not in kept_ids:
                        dist_dropped += 1
        recall = gold_kept / n_gold if n_gold else 1.0
        drop = dist_dropped / n_dist if n_dist else 1.0
        precision = gold_kept / kept_total if kept_total else (1.0 if not n_gold else 0.0)
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        rows.append(TuneRow(
            threshold=threshold,
            gold_recall=round(recall, 4),
            distractor_drop_rate=round(drop, 4),
            f1=round(f1, 4),
            kept_chunks=kept_total,
        ))
    return rows


def best_threshold(rows: list[TuneRow], *, target_recall: float = 0.0) -> TuneRow:
    """Pick the best row, preferring F1 among thresholds that meet
    `target_recall` (tie-break: higher distractor-drop rate, then higher
    threshold). Falls back to the best-F1 row overall if no point reaches
    the target recall (caller should surface that honestly)."""
    if not rows:
        raise ValueError("best_threshold requires at least one TuneRow")
    eligible = [r for r in rows if r.gold_recall >= target_recall]
    pool = eligible or rows
    return max(pool, key=lambda r: (r.f1, r.distractor_drop_rate, r.threshold))
