"""Tests for contextops.calibrate — observed-hit-rate calibration."""

from __future__ import annotations

import json

from click.testing import CliRunner

from contextops.calibrate import (
    MIN_CALLS,
    calibrate,
    match_model,
    observed_hit_rates,
)
from contextops.cli import main
from contextops.logger import Logger
from contextops.models import CallLog, Prompt
from contextops.optimizer import DEFAULT_CONFIG, estimate_cache_hit, optimize


def _log_calls(logger: Logger, model: str, n: int, *, prompt: int, cached: int) -> None:
    for i in range(n):
        logger.log(
            CallLog(
                timestamp=f"2026-08-0{i % 9 + 1}T00:00:00",
                model=model,
                prompt_tokens=prompt,
                completion_tokens=50,
                cached_tokens=cached,
                cost_usd=0.001,
            )
        )


def _logger(tmp_path) -> Logger:
    return Logger(tmp_path / "calls.db")


class TestObservedHitRates:
    def test_token_weighted_vs_per_call_mean(self, tmp_path):
        logger = _logger(tmp_path)
        # One big call with 50% cached, one small call with 100% cached.
        _log_calls(logger, "gpt-4o", 1, prompt=1000, cached=500)
        _log_calls(logger, "gpt-4o", 1, prompt=100, cached=100)
        rates = observed_hit_rates(logger)
        cal = rates["gpt-4o"]
        assert cal.calls == 2
        # Token-weighted: 600/1100 — dominated by the big call.
        assert abs(cal.token_weighted_hit_rate - 600 / 1100) < 1e-3
        # Per-call mean: (0.5 + 1.0) / 2.
        assert abs(cal.mean_call_hit_rate - 0.75) < 1e-3

    def test_groups_by_model(self, tmp_path):
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", 3, prompt=100, cached=50)
        _log_calls(logger, "claude-sonnet-4-6", 2, prompt=200, cached=0)
        rates = observed_hit_rates(logger)
        assert set(rates) == {"gpt-4o", "claude-sonnet-4-6"}
        assert rates["claude-sonnet-4-6"].token_weighted_hit_rate == 0.0

    def test_empty_db(self, tmp_path):
        assert observed_hit_rates(_logger(tmp_path)) == {}

    def test_zero_prompt_tokens_no_division_error(self, tmp_path):
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", 2, prompt=0, cached=0)
        rates = observed_hit_rates(logger)
        assert rates["gpt-4o"].token_weighted_hit_rate == 0.0
        assert rates["gpt-4o"].mean_call_hit_rate == 0.0


class TestMatchModel:
    def test_exact_match_wins(self):
        obs = {m: None for m in ("gpt-4o", "gpt-4o-2024-08-06")}
        assert match_model("gpt-4o", obs) is None  # exact → the None value
        assert match_model("gpt-4o-2024-08-06", obs) is None

    def test_snapshot_matches_base_and_vice_versa(self, tmp_path):
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o-2024-08-06", 5, prompt=100, cached=50)
        rates = observed_hit_rates(logger)
        # Requesting the base model matches the logged snapshot...
        assert match_model("gpt-4o", rates) is rates["gpt-4o-2024-08-06"]
        # ...and requesting the snapshot matches a logged base model.
        logger2 = _logger(tmp_path / "b")
        _log_calls(logger2, "gpt-4o", 5, prompt=100, cached=50)
        rates2 = observed_hit_rates(logger2)
        assert match_model("gpt-4o-2024-08-06", rates2) is rates2["gpt-4o"]

    def test_no_cross_family_match(self):
        obs = {"gpt-4o": "x"}
        assert match_model("gpt-4", obs) is None  # boundary: 'o' is not '-' or ':'

    def test_unknown_model(self):
        assert match_model("mystery-llm", {"gpt-4o": "x"}) is None


class TestCalibrate:
    def test_insufficient_data_returns_base_config(self, tmp_path):
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", MIN_CALLS - 1, prompt=1000, cached=900)
        result = calibrate("gpt-4o", logger=logger)
        assert not result.calibrated
        assert result.calibration is None
        assert result.config == DEFAULT_CONFIG

    def test_unknown_model_returns_base_config(self, tmp_path):
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", 50, prompt=1000, cached=900)
        result = calibrate("claude-sonnet-4-6", logger=logger)
        assert not result.calibrated
        assert result.config == DEFAULT_CONFIG

    def test_calibrated_ceiling_matches_observed(self, tmp_path):
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", 30, prompt=1000, cached=600)  # 60% hit rate
        result = calibrate("gpt-4o", logger=logger)
        assert result.calibrated
        assert result.config.optimized_hit_rate == 0.6

    def test_full_prompt_estimates_observed_rate(self, tmp_path):
        """A fully cache-friendly prompt should estimate ≈ the observed rate,
        not just be capped by it — the bonuses must scale too."""
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", 30, prompt=1000, cached=600)
        result = calibrate("gpt-4o", logger=logger)
        p = Prompt(
            system="s", tools="t", role="r", context="c",
            documents="d", history=[{"role": "user", "content": "hi"}],
            query="q", model="gpt-4o",
        )
        optimized_p = optimize(p, config=result.config)
        assert abs(optimized_p.estimated_cache_hit_rate - 0.6) < 0.01

    def test_partial_order_estimates_proportionally_less(self, tmp_path):
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", 30, prompt=1000, cached=600)
        result = calibrate("gpt-4o", logger=logger)
        full = Prompt(
            system="s", tools="t", role="r", context="c",
            documents="d", history=[{"role": "user", "content": "hi"}],
            query="q", model="gpt-4o",
        )
        partial = Prompt(system="s", query="q", model="gpt-4o")  # 2 sections only
        from contextops.optimizer import reorder
        full_rate = estimate_cache_hit(reorder(full, result.config), reordered=True,
                                       config=result.config)
        partial_rate = estimate_cache_hit(reorder(partial, result.config), reordered=True,
                                          config=result.config)
        assert partial_rate < full_rate

    def test_observed_below_baseline_reports_honestly(self, tmp_path):
        """If the workload caches worse than the baseline constant, the
        calibrated estimator must not pretend otherwise."""
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", 30, prompt=1000, cached=10)  # 1% hit rate
        result = calibrate("gpt-4o", logger=logger)
        assert result.config.optimized_hit_rate == 0.01
        assert all(b == 0.0 for _, b in result.config.section_bonuses)
        p = Prompt(
            system="s", tools="t", query="q", model="gpt-4o",
        )
        from contextops.optimizer import reorder
        rate = estimate_cache_hit(reorder(p, result.config), reordered=True,
                                  config=result.config)
        assert rate <= 0.05  # capped at the observed rate, not the 0.78 default

    def test_observed_rate_clamped_to_one(self, tmp_path):
        logger = _logger(tmp_path)
        # cached > prompt shouldn't happen, but a weird provider report must
        # not produce a >100% estimate.
        _log_calls(logger, "gpt-4o", 30, prompt=100, cached=150)
        result = calibrate("gpt-4o", logger=logger)
        assert result.config.optimized_hit_rate == 1.0

    def test_min_calls_override(self, tmp_path):
        logger = _logger(tmp_path)
        _log_calls(logger, "gpt-4o", 5, prompt=1000, cached=500)
        assert not calibrate("gpt-4o", logger=logger).calibrated
        assert calibrate("gpt-4o", logger=logger, min_calls=5).calibrated

    def test_db_path_argument(self, tmp_path):
        db = tmp_path / "custom.db"
        logger = Logger(db)
        _log_calls(logger, "gpt-4o", 30, prompt=1000, cached=500)
        result = calibrate("gpt-4o", db_path=db)
        assert result.calibrated


class TestCalibrateCLI:
    def test_empty_db_message(self, tmp_path):
        runner = CliRunner()
        result = runner.invoke(main, ["calibrate", "--db", str(tmp_path / "calls.db")])
        assert result.exit_code == 0
        assert "No logged calls" in result.output

    def test_table_output(self, tmp_path):
        db = tmp_path / "calls.db"
        _log_calls(Logger(db), "gpt-4o", 30, prompt=1000, cached=600)
        _log_calls(Logger(db), "rare-model", 3, prompt=100, cached=0)
        runner = CliRunner()
        result = runner.invoke(main, ["calibrate", "--db", str(db)], env={"COLUMNS": "200"})
        assert result.exit_code == 0
        assert "gpt-4o" in result.output
        assert "60.0%" in result.output
        assert "calibratable" in result.output
        assert "need 17 more calls" in result.output

    def test_json_output(self, tmp_path):
        db = tmp_path / "calls.db"
        _log_calls(Logger(db), "gpt-4o", 30, prompt=1000, cached=600)
        runner = CliRunner()
        result = runner.invoke(main, ["calibrate", "--db", str(db), "--json"])
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload["models"][0]["model"] == "gpt-4o"
        assert payload["models"][0]["token_weighted_hit_rate"] == 0.6
        assert payload["models"][0]["calibratable"] is True

    def test_model_filter_unknown(self, tmp_path):
        db = tmp_path / "calls.db"
        _log_calls(Logger(db), "gpt-4o", 30, prompt=1000, cached=600)
        runner = CliRunner()
        result = runner.invoke(main, ["calibrate", "--db", str(db), "--model", "mystery"])
        assert result.exit_code == 0
        assert "No logged calls for model" in result.output

    def test_model_filter_under_min_calls(self, tmp_path):
        db = tmp_path / "calls.db"
        _log_calls(Logger(db), "gpt-4o", 3, prompt=1000, cached=600)
        runner = CliRunner()
        result = runner.invoke(main, ["calibrate", "--db", str(db), "--model", "gpt-4o"])
        assert result.exit_code == 0
        assert "not enough data" in result.output

    def test_model_filter_shows_only_that_model(self, tmp_path):
        db = tmp_path / "calls.db"
        _log_calls(Logger(db), "gpt-4o", 30, prompt=1000, cached=600)
        _log_calls(Logger(db), "other-model", 30, prompt=1000, cached=100)
        runner = CliRunner()
        result = runner.invoke(main, ["calibrate", "--db", str(db), "--model", "gpt-4o"])
        assert result.exit_code == 0
        assert "gpt-4o" in result.output
        assert "other-model" not in result.output
