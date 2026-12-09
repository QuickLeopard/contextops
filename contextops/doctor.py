"""`contextops doctor` — diagnose your LLM cache health from the local log.

Reads the calls recorded in `~/.contextops/calls.db` (via the OpenAI SDK
patch, LiteLLM callback, or manual `Logger.log()`), and answers the
question users actually have: *"am I overpaying, and why?"* — before they
integrate anything. Diagnosis first, prescription second.

The analysis is pure and deterministic: `diagnose()` takes a `Logger` and
returns a `DoctorReport` with ordered `Finding`s (severity, title, detail,
fix). The CLI (`contextops doctor`) renders them; tests exercise the pure
function. No network, no LLM calls.

Overspend model: every prompt token that *could* have been a cache read
but wasn't costs `(1 - CACHE_READ_DISCOUNT) × price`. The report estimates
overspend against a target hit rate (default: the optimizer's calibrated
0.78 — what cache-friendly ordering achieves on real benches; see
`contextops calibrate` to use your own observed ceiling instead).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from contextops.calibrate import MIN_CALLS, ModelCalibration, observed_hit_rates
from contextops.logger import Logger
from contextops.optimizer import DEFAULT_CONFIG
from contextops.pricing import CACHE_READ_DISCOUNT, is_known_model, price_per_million

# Provider cache minimums (tokens in the cached prefix). Below these, no
# provider caches at all, no matter the prompt order.
CACHE_MIN_TOKENS = 1024
CACHE_MIN_TOKENS_HAIKU = 2048

# Hit-rate bands for the per-model verdict.
_HIT_OK = 0.6
_HIT_WARN = 0.2


@dataclass(frozen=True)
class Finding:
    """One diagnostic result. `severity` ∈ critical | warn | info | ok."""

    severity: str
    title: str
    detail: str
    fix: str = ""


@dataclass(frozen=True)
class DoctorReport:
    """Aggregate output of `diagnose()`."""

    findings: list[Finding] = field(default_factory=list)
    total_calls: int = 0
    total_prompt_tokens: int = 0
    total_cost_usd: float = 0.0
    # $ that would have been saved over the analyzed window if every model
    # hit the target hit rate (prompt-side only; completion costs ignored).
    estimated_overspend_usd: float = 0.0
    target_hit_rate: float = DEFAULT_CONFIG.optimized_hit_rate
    models: list[ModelCalibration] = field(default_factory=list)

    @property
    def healthy(self) -> bool:
        return not any(f.severity in ("critical", "warn") for f in self.findings)


def _model_findings(
    cal: ModelCalibration,
    *,
    target_hit_rate: float,
) -> tuple[list[Finding], float]:
    """Diagnose one model's observed cache behavior.

    Returns (findings, overspend_usd) — overspend is this model's
    contribution to the report total.
    """
    findings: list[Finding] = []
    hit = cal.token_weighted_hit_rate
    price = price_per_million(cal.model)
    mean_prompt = cal.prompt_tokens / cal.calls if cal.calls else 0.0

    # Cost of the missed-cache gap: tokens that should have been cache
    # reads but were paid at full price.
    gap = max(0.0, target_hit_rate - hit)
    overspend = gap * cal.prompt_tokens * (price / 1_000_000) * (1.0 - CACHE_READ_DISCOUNT)

    if cal.calls < MIN_CALLS:
        findings.append(Finding(
            severity="info",
            title=f"{cal.model}: not enough data ({cal.calls} calls)",
            detail=f"Need {MIN_CALLS}+ logged calls for a reliable verdict; "
                   f"observed hit rate so far: {hit:.1%}.",
            fix="Keep logging traffic, then re-run `contextops doctor`.",
        ))
        return findings, 0.0  # too little data to claim overspend

    if hit == 0.0:
        findings.append(Finding(
            severity="critical",
            title=f"{cal.model}: prompt caching never engaged (0% hit rate over {cal.calls} calls)",
            detail=(
                f"You sent {cal.prompt_tokens:,} prompt tokens at full price. "
                "Typical causes: the 'stable' prefix isn't byte-identical across calls "
                "(timestamps / request IDs / randomized sections), the prompt is below "
                f"the provider cache minimum ({CACHE_MIN_TOKENS} tokens, "
                f"{CACHE_MIN_TOKENS_HAIKU} for Haiku), or calls are further apart than "
                "the cache TTL (~5 min on Anthropic)."
            ),
            fix="Run `optimize()` / the SDK patch to pin a stable prefix order; see "
                "README 'When this doesn't help'. On Anthropic, cache writes cost 1.25× — "
                "below ~22% hit rate they LOSE money, so fix the hit rate first.",
        ))
    elif hit < _HIT_WARN:
        findings.append(Finding(
            severity="warn",
            title=f"{cal.model}: low cache hit rate ({hit:.1%})",
            detail=(
                f"Below the ~22% Anthropic write-surcharge break-even and far below the "
                f"{target_hit_rate:.0%} that cache-friendly ordering achieves in our "
                f"verified benches. Estimated overspend: ${overspend:.4f} over these "
                f"{cal.calls} calls."
            ),
            fix="Reorder prompt sections (stable content first): `optimize(p)` or the "
                "one-line OpenAI SDK patch. Then re-run `contextops doctor`.",
        ))
    elif hit < _HIT_OK:
        findings.append(Finding(
            severity="info",
            title=f"{cal.model}: decent cache hit rate ({hit:.1%})",
            detail=(
                f"Caching is working, but there's headroom to {target_hit_rate:.0%}. "
                f"Estimated remaining overspend: ${overspend:.4f} over {cal.calls} calls."
            ),
            fix="Check what varies at the TOP of your prompt — anything above the "
                "first variable section invalidates everything below it.",
        ))
    else:
        findings.append(Finding(
            severity="ok",
            title=f"{cal.model}: healthy cache hit rate ({hit:.1%})",
            detail=f"{cal.cached_tokens:,} of {cal.prompt_tokens:,} prompt tokens served from cache.",
        ))

    if mean_prompt < CACHE_MIN_TOKENS:
        findings.append(Finding(
            severity="warn",
            title=f"{cal.model}: prompts average {mean_prompt:.0f} tokens — below the cache minimum",
            detail=(
                f"Providers don't cache prefixes under {CACHE_MIN_TOKENS} tokens "
                f"({CACHE_MIN_TOKENS_HAIKU} for Haiku). At {mean_prompt:.0f} tokens/call, "
                "prompt caching cannot engage regardless of ordering."
            ),
            fix="If this is a RAG/chat workload, consolidating retrieval into fewer, "
                "larger prompts both caches better and costs less per answer.",
        ))

    if not is_known_model(cal.model):
        findings.append(Finding(
            severity="info",
            title=f"{cal.model}: unknown pricing",
            detail="Cost estimates for this model use the conservative $1.00/1M fallback.",
            fix="Add the model to contextops/pricing.py (PRs welcome) for accurate numbers.",
        ))

    return findings, overspend


def diagnose(
    logger: Optional[Logger] = None,
    *,
    limit: int = 1000,
    target_hit_rate: Optional[float] = None,
) -> DoctorReport:
    """Analyze the local call log and return ordered findings + totals.

    `target_hit_rate` defaults to the optimizer's calibrated ceiling
    (0.78). Pass your own (e.g. from `contextops.calibrate`) to compare
    against a workload-specific bar instead.
    """
    logger = logger or Logger()
    target = DEFAULT_CONFIG.optimized_hit_rate if target_hit_rate is None else target_hit_rate
    rates = observed_hit_rates(logger, limit=limit)

    if not rates:
        return DoctorReport(
            findings=[Finding(
                severity="info",
                title="No logged calls yet",
                detail="The doctor reads ~/.contextops/calls.db, which is populated by "
                       "the OpenAI SDK patch, the LiteLLM callback, or manual Logger.log().",
                fix="Add one line to your app:\n"
                    "  from contextops.integrations.openai import patch; patch(client)\n"
                    "or\n"
                    "  from contextops.integrations import install_callback; install_callback()\n"
                    "then make some calls and re-run `contextops doctor`.",
            )],
            target_hit_rate=target,
        )

    findings: list[Finding] = []
    total_overspend = 0.0
    total_prompt = 0
    models = list(rates.values())
    for cal in models:
        f, overspend = _model_findings(cal, target_hit_rate=target)
        findings.extend(f)
        total_overspend += overspend
        total_prompt += cal.prompt_tokens

    # Most severe first; stable within a severity by model order (call count desc).
    order = {"critical": 0, "warn": 1, "info": 2, "ok": 3}
    findings.sort(key=lambda f: order.get(f.severity, 9))

    return DoctorReport(
        findings=findings,
        total_calls=sum(c.calls for c in models),
        total_prompt_tokens=total_prompt,
        total_cost_usd=round(logger.stats(limit=limit)["total_cost_usd"], 6),
        estimated_overspend_usd=round(total_overspend, 6),
        target_hit_rate=target,
        models=models,
    )
