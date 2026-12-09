"""Approximate per-model token pricing.

Single source of truth for the $/1M input-token estimates used by
`contextops.optimizer` (and available to the CLI, reports, or other future
consumers). These are ballpark figures for cost-savings *estimates*, not
authoritative billing data — providers change pricing frequently.
Refresh quarterly.

Model lookup is forgiving: `price_per_million()` normalizes the model ID
(lowercasing, stripping provider prefixes like `openai/` or `azure/`, and
unifying `.`/`_` to `-`) and then finds the longest table key that matches
as a prefix. This means dated snapshot IDs (`gpt-4o-2024-08-06`), OpenRouter
IDs (`openai/gpt-4o`), and dotted variants (`claude-haiku-4.5`) all resolve
to the same entry instead of silently falling back to the default price.
"""

from __future__ import annotations

from functools import lru_cache

# $/1M tokens (input). Keys are pre-normalized (lowercase, `-` separators).
PRICING: dict[str, float] = {
    # --- OpenAI ---
    "gpt-5": 5.00,
    "gpt-4o": 2.50,
    "gpt-4o-mini": 0.15,
    "gpt-4-1": 2.00,        # gpt-4.1
    "gpt-4-1-mini": 0.40,   # gpt-4.1-mini
    "gpt-4-turbo": 10.00,
    "gpt-4": 30.00,
    "gpt-3-5-turbo": 0.50,
    "o4-mini": 1.10,
    "o3": 2.00,
    "o3-mini": 1.10,
    # --- Anthropic ---
    "claude-opus-4-6": 15.00,
    "claude-sonnet-4-6": 3.00,
    "claude-haiku-4-5": 1.00,
    "claude-opus-4": 15.00,
    "claude-sonnet-4": 3.00,
    "claude-3-7-sonnet": 3.00,
    "claude-3-5-sonnet": 3.00,
    "claude-3-5-haiku": 0.80,
    "claude-3-opus": 15.00,
    "claude-3-haiku": 0.25,
    # --- Google ---
    "gemini-2-5-pro": 1.25,
    "gemini-2-5-flash-lite": 0.10,
    "gemini-2-5-flash": 0.30,
    "gemini-2-0-flash": 0.10,
    # --- DeepSeek ---
    "deepseek-chat": 0.27,
    "deepseek-reasoner": 0.55,
    # --- Open-weight / other hosted ---
    "llama-3-1-70b": 0.59,
    "llama-3-1-8b": 0.06,
    "qwen3-30b": 0.20,
    "qwen-2-5-72b": 0.40,
    "gigachat": 0.10,
    "yandexgpt": 0.10,
}

# Fallback $/1M price for unknown models — conservative middle-of-the-road
# estimate so savings numbers aren't wildly wrong for unlisted models.
DEFAULT_PRICE_PER_M = 1.0

# Cache reads are estimated at ~10% of a full-price input token across
# providers (exact discounts vary — see contextops_bench/clients.py for
# provider-specific cache_read/cache_write multipliers used in real billing).
CACHE_READ_DISCOUNT = 0.1


def _normalize_model(model: str) -> str:
    """Normalize a model ID for pricing lookup.

    - lowercases and strips whitespace
    - strips provider prefixes (`openai/gpt-4o` -> `gpt-4o`,
      `openrouter/anthropic/claude-sonnet-4.6` -> `claude-sonnet-4-6`)
    - unifies `.` and `_` to `-` so `gpt-4.1` == `gpt-4-1`,
      `claude-haiku-4.5` == `claude-haiku-4-5`
    """
    m = model.strip().lower()
    if "/" in m:
        m = m.rsplit("/", 1)[-1]
    return m.replace(".", "-").replace("_", "-")


# Normalized key -> price, built once at import. If two keys normalize to
# the same string, the later one in PRICING wins (keep the table unambiguous).
_NORMALIZED_PRICING: dict[str, float] = {_normalize_model(k): v for k, v in PRICING.items()}

# Match keys sorted longest-first so prefix matching is a single pass:
# `gpt-4o-mini-2024-07-18` hits `gpt-4o-mini` before `gpt-4o`.
_SORTED_KEYS: tuple[str, ...] = tuple(sorted(_NORMALIZED_PRICING, key=len, reverse=True))


@lru_cache(maxsize=512)
def price_per_million(model: str) -> float:
    """$/1M input tokens for `model`, falling back to a conservative default.

    Matches the longest known model key that is a prefix of the normalized
    model ID, where the remainder (if any) must start with `-` or `:`. So
    `gpt-4o-2024-08-06` matches `gpt-4o`, but `gpt-4o` does not match `gpt-4`.
    """
    norm = _normalize_model(model)
    for key in _SORTED_KEYS:
        if norm == key or norm.startswith(key) and norm[len(key)] in "-:":
            return _NORMALIZED_PRICING[key]
    return DEFAULT_PRICE_PER_M


@lru_cache(maxsize=512)
def is_known_model(model: str) -> bool:
    """True if `model` resolves to a real pricing-table entry (vs the default).

    Same matching rule as `price_per_million` — used by `contextops doctor`
    to flag cost estimates that are based on the fallback price.
    """
    norm = _normalize_model(model)
    for key in _SORTED_KEYS:
        if norm == key or norm.startswith(key) and norm[len(key)] in "-:":
            return True
    return False
