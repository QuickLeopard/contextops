"""Calibration — replace the optimizer's estimated cache-hit constants with
hit rates *observed* in the local call log.

`contextops.optimizer` ships conservative empirical constants
(`baseline_hit_rate=0.05`, `optimized_hit_rate=0.78`). They're fine for
relative before/after comparisons but say nothing about *your* workload.
The logger, meanwhile, records real per-call usage — including
`cached_tokens` as reported by the provider. This module closes the loop:
aggregate the observed hit rate per model from `~/.contextops/calls.db`
and inject it into an `OptimizerConfig`, so `optimize()` reports savings
anchored to what your traffic actually achieves.

Design notes:

- The observed rate is **token-weighted** (`SUM(cached)/SUM(prompt)`),
  because cost scales with tokens, not calls. The per-call mean is also
  reported for context.
- Calibration scales the estimator's section bonuses proportionally
  (`observed / default_ceiling`), preserving its shape: a fully
  cache-friendly prompt estimates ≈ the observed rate, a half-broken
  ordering estimates proportionally less. Just raising the ceiling would
  be a no-op — the bonus sum, not the cap, usually binds first.
- Below `MIN_CALLS` observations for a model, calibration is refused and
  the default config is returned unchanged — a hit rate measured on three
  calls is noise, not signal (mirrors the bench quality gate's `MIN_N`).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

from contextops.logger import Logger
from contextops.optimizer import DEFAULT_CONFIG, OptimizerConfig
from contextops.pricing import _normalize_model

# Minimum logged calls per model before calibration is trusted.
# Mirrors contextops_bench.quality.MIN_N — same bar for "enough data".
MIN_CALLS = 20


@dataclass(frozen=True)
class ModelCalibration:
    """Observed cache behavior for one model, aggregated from the log."""

    model: str                      # model string exactly as logged
    calls: int
    prompt_tokens: int
    cached_tokens: int
    token_weighted_hit_rate: float  # SUM(cached) / SUM(prompt) — used for calibration
    mean_call_hit_rate: float       # mean of per-call cached/prompt — for context


@dataclass(frozen=True)
class CalibrationResult:
    """Output of `calibrate()`: the config to use, plus what it was based on.

    `calibration is None` means there wasn't enough data — `config` is the
    (possibly customized) base config, unchanged.
    """

    config: OptimizerConfig
    calibration: Optional[ModelCalibration]

    @property
    def calibrated(self) -> bool:
        return self.calibration is not None


def observed_hit_rates(
    logger: Optional[Logger] = None,
    *,
    limit: int = 1000,
) -> dict[str, ModelCalibration]:
    """Aggregate observed hit rates per model over the last `limit` calls.

    Returns a dict keyed by the model string exactly as logged, ordered
    by call count (most-called first).
    """
    logger = logger or Logger()
    rows = logger.hit_rates_by_model(limit=limit)
    out: dict[str, ModelCalibration] = {}
    for r in rows:
        prompt = r["prompt_tokens"] or 0
        cached = r["cached_tokens"] or 0
        out[r["model"]] = ModelCalibration(
            model=r["model"],
            calls=r["calls"],
            prompt_tokens=prompt,
            cached_tokens=cached,
            token_weighted_hit_rate=round(cached / prompt, 4) if prompt > 0 else 0.0,
            mean_call_hit_rate=round(r["mean_call_hit_rate"] or 0.0, 4),
        )
    return out


def match_model(
    requested: str, observed: dict[str, ModelCalibration]
) -> Optional[ModelCalibration]:
    """Find the observed entry for `requested`, tolerating ID variations.

    Matching mirrors `contextops.pricing.price_per_million`: exact match
    first, then normalized longest-prefix match (boundary-aware), so a
    request for `gpt-4o` matches calls logged as `gpt-4o-2024-08-06` and
    vice versa. Returns None when nothing matches.
    """
    if requested in observed:
        return observed[requested]
    norm = _normalize_model(requested)
    best: Optional[ModelCalibration] = None
    best_len = -1
    for logged, cal in observed.items():
        key = _normalize_model(logged)
        if norm == key or norm.startswith(key) and norm[len(key)] in "-:" \
                or key.startswith(norm) and key[len(norm)] in "-:":
            if len(key) > best_len:
                best, best_len = cal, len(key)
    return best


def calibrate(
    model: str,
    *,
    logger: Optional[Logger] = None,
    db_path: Optional[Path] = None,
    limit: int = 1000,
    min_calls: int = MIN_CALLS,
    base: OptimizerConfig = DEFAULT_CONFIG,
) -> CalibrationResult:
    """Build an `OptimizerConfig` whose cache-hit ceiling reflects the
    observed hit rate for `model` in the local call log.

    Refuses (returns the base config unchanged, `calibration=None`) when
    the model has fewer than `min_calls` logged calls. Otherwise:

    - `optimized_hit_rate` ← observed token-weighted hit rate
    - `section_bonuses` scaled by `(observed − baseline) / (default_ceiling − baseline)`
      so the estimator's shape is preserved and a fully cache-friendly
      prompt estimates ≈ the observed rate. When the observed rate is at
      or below the baseline constant, bonuses scale to zero and the cap
      binds at the observed rate — the estimator honestly reports that
      caching isn't paying off for this workload.

    Usage:

        from contextops import optimize
        from contextops.calibrate import calibrate

        result = calibrate("gpt-4o")
        optimize(p, config=result.config)
    """
    logger = logger or Logger(db_path)
    observed = observed_hit_rates(logger, limit=limit)
    cal = match_model(model, observed)
    if cal is None or cal.calls < min_calls:
        return CalibrationResult(config=base, calibration=None)

    observed_rate = min(1.0, max(0.0, cal.token_weighted_hit_rate))
    default_span = base.optimized_hit_rate - base.baseline_hit_rate
    if default_span <= 0:
        scale = 0.0
    else:
        scale = max(0.0, (observed_rate - base.baseline_hit_rate) / default_span)

    scaled_bonuses = tuple(
        (max_rank, round(bonus * scale, 6)) for max_rank, bonus in base.section_bonuses
    )
    config = replace(
        base,
        optimized_hit_rate=observed_rate,
        section_bonuses=scaled_bonuses,
        default_section_bonus=round(base.default_section_bonus * scale, 6),
    )
    return CalibrationResult(config=config, calibration=cal)
