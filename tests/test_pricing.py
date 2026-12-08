"""Tests for contextops.pricing model-ID normalization and prefix matching."""

from __future__ import annotations

import pytest

from contextops.pricing import (
    DEFAULT_PRICE_PER_M,
    PRICING,
    _normalize_model,
    price_per_million,
)


class TestNormalizeModel:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("gpt-4o", "gpt-4o"),
            ("  GPT-4o  ", "gpt-4o"),
            ("openai/gpt-4o", "gpt-4o"),
            ("openrouter/anthropic/claude-sonnet-4.6", "claude-sonnet-4-6"),
            ("azure/gpt-4o", "gpt-4o"),
            ("claude-haiku-4.5", "claude-haiku-4-5"),
            ("gpt_4o", "gpt-4o"),
            ("", ""),
        ],
    )
    def test_normalize(self, raw: str, expected: str) -> None:
        assert _normalize_model(raw) == expected


class TestPricePerMillion:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            # Exact keys.
            ("gpt-4o", 2.50),
            ("gpt-4o-mini", 0.15),
            ("gpt-5", 5.00),
            # Dated snapshot IDs resolve to the base model's price.
            ("gpt-4o-2024-08-06", 2.50),
            ("gpt-4o-mini-2024-07-18", 0.15),
            ("claude-3-5-sonnet-20241022", 3.00),
            ("claude-3-haiku-20240307", 0.25),
            # Dotted version variants.
            ("claude-haiku-4.5", 1.00),
            ("claude-opus-4.6", 15.00),
            ("gpt-4.1", 2.00),
            ("gpt-4.1-mini-2025-04-14", 0.40),
            ("gemini-2.5-flash", 0.30),
            ("gemini-2.5-pro-preview-06-05", 1.25),
            # Provider-prefixed IDs (OpenRouter / Azure style).
            ("openai/gpt-4o", 2.50),
            ("openrouter/anthropic/claude-sonnet-4.6", 3.00),
            ("azure/gpt-4o-mini", 0.15),
            # Open-weight hosted models.
            ("meta-llama/llama-3.1-70b-instruct", 0.59),
            ("qwen/qwen-2.5-72b-instruct", 0.40),
            ("deepseek-chat", 0.27),
        ],
    )
    def test_known_models(self, model: str, expected: float) -> None:
        assert price_per_million(model) == expected

    def test_longest_prefix_wins(self) -> None:
        # "gpt-4o-mini" must win over "gpt-4o"; "gpt-4.1" over "gpt-4".
        assert price_per_million("gpt-4o-mini-2024-07-18") == PRICING["gpt-4o-mini"]
        assert price_per_million("gpt-4.1-mini") == PRICING["gpt-4-1-mini"]
        assert price_per_million("gpt-4.1") == PRICING["gpt-4-1"]
        assert price_per_million("gemini-2.5-flash-lite") == PRICING["gemini-2-5-flash-lite"]

    def test_no_cross_family_match(self) -> None:
        # "gpt-4o" must NOT fall into the "gpt-4" bucket.
        assert price_per_million("gpt-4o") == PRICING["gpt-4o"]
        # "o3-mini" must not match "o3".
        assert price_per_million("o3-mini") == PRICING["o3-mini"]

    @pytest.mark.parametrize(
        "model",
        ["", "totally-unknown-model", "mystery-llm-9000", "gpt5-ultra", "claude"],
    )
    def test_unknown_models_fall_back(self, model: str) -> None:
        assert price_per_million(model) == DEFAULT_PRICE_PER_M

    def test_case_and_whitespace_insensitive(self) -> None:
        assert price_per_million("  OpenAI/GPT-4O ") == 2.50

    def test_all_pricing_keys_resolve_to_themselves(self) -> None:
        # Every table key must round-trip through normalization and match
        # its own price (guards against key collisions after normalization).
        for key, price in PRICING.items():
            assert price_per_million(key) == price
