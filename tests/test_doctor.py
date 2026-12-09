"""Tests for contextops.doctor — cache-health diagnosis from the call log."""

from __future__ import annotations

import json

from click.testing import CliRunner

from contextops.calibrate import MIN_CALLS
from contextops.cli import main
from contextops.doctor import diagnose
from contextops.logger import Logger
from contextops.models import CallLog


def _log(logger: Logger, model: str, n: int, *, prompt: int, cached: int,
         cost: float = 0.001) -> None:
    for i in range(n):
        logger.log(CallLog(
            timestamp=f"2026-12-0{i % 9 + 1}T00:00:00",
            model=model,
            prompt_tokens=prompt,
            completion_tokens=50,
            cached_tokens=cached,
            cost_usd=cost,
        ))


def _severities(report, title_part: str = "") -> list[str]:
    return [f.severity for f in report.findings if title_part in f.title]


class TestDiagnose:
    def test_empty_db_gives_onboarding_finding(self, tmp_path):
        report = diagnose(Logger(tmp_path / "calls.db"))
        assert report.total_calls == 0
        assert len(report.findings) == 1
        assert report.findings[0].severity == "info"
        assert "No logged calls" in report.findings[0].title
        assert "patch" in report.findings[0].fix  # actionable onboarding

    def test_zero_hit_rate_is_critical(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "gpt-4o", 30, prompt=3000, cached=0)
        report = diagnose(logger)
        crit = [f for f in report.findings if f.severity == "critical"]
        assert len(crit) == 1
        assert "never engaged" in crit[0].title
        assert not report.healthy

    def test_low_hit_rate_is_warn_with_overspend(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        # 10% hit rate on gpt-4o ($2.50/1M): gap to 0.78 target = 0.68,
        # overspend = 0.68 * 90k tokens * 2.5/1M * 0.9 = $0.1377.
        _log(logger, "gpt-4o", 30, prompt=3000, cached=300)
        report = diagnose(logger)
        assert _severities(report, "low cache hit rate") == ["warn"]
        assert abs(report.estimated_overspend_usd - 0.1377) < 0.001

    def test_healthy_hit_rate_is_ok_and_no_overspend(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "gpt-4o", 30, prompt=3000, cached=2700)  # 90%
        report = diagnose(logger)
        assert _severities(report, "healthy cache hit rate") == ["ok"]
        assert report.estimated_overspend_usd == 0.0
        assert report.healthy

    def test_small_sample_is_info_not_overspend(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "gpt-4o", MIN_CALLS - 1, prompt=3000, cached=0)
        report = diagnose(logger)
        assert _severities(report, "not enough data") == ["info"]
        assert report.estimated_overspend_usd == 0.0  # no claims on thin data

    def test_below_cache_minimum_warns(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "gpt-4o", 30, prompt=300, cached=0)  # tiny prompts
        report = diagnose(logger)
        assert _severities(report, "below the cache minimum") == ["warn"]

    def test_unknown_model_pricing_flagged(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "mystery-llm-9000", 30, prompt=3000, cached=2700)
        report = diagnose(logger)
        assert _severities(report, "unknown pricing") == ["info"]

    def test_known_model_not_flagged_for_pricing(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "gpt-4o-2024-08-06", 30, prompt=3000, cached=2700)
        report = diagnose(logger)
        assert _severities(report, "unknown pricing") == []

    def test_findings_sorted_by_severity(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "model-a", 30, prompt=3000, cached=2700)   # ok
        _log(logger, "model-b", 30, prompt=3000, cached=0)      # critical
        report = diagnose(logger)
        sevs = [f.severity for f in report.findings]
        assert sevs == sorted(sevs, key=["critical", "warn", "info", "ok"].index)

    def test_totals(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "gpt-4o", 10, prompt=1000, cached=500, cost=0.002)
        _log(logger, "gpt-4o-mini", 10, prompt=2000, cached=1000, cost=0.001)
        report = diagnose(logger)
        assert report.total_calls == 20
        assert report.total_prompt_tokens == 30_000
        assert abs(report.total_cost_usd - 0.03) < 1e-6

    def test_custom_target_hit_rate(self, tmp_path):
        logger = Logger(tmp_path / "c.db")
        _log(logger, "gpt-4o", 30, prompt=3000, cached=1500)  # 50%
        # Against a 50% target there's no gap → ok verdict, zero overspend.
        report = diagnose(logger, target_hit_rate=0.5)
        assert report.estimated_overspend_usd == 0.0
        # Against the default 0.78 there is.
        report2 = diagnose(logger)
        assert report2.estimated_overspend_usd > 0


class TestDoctorCLI:
    def test_empty_db(self, tmp_path):
        runner = CliRunner()
        result = runner.invoke(main, ["doctor", "--db", str(tmp_path / "c.db")])
        assert result.exit_code == 0
        assert "No logged calls" in result.output

    def test_critical_output_and_overspend_footer(self, tmp_path):
        db = tmp_path / "c.db"
        _log(Logger(db), "gpt-4o", 30, prompt=3000, cached=0)
        runner = CliRunner()
        result = runner.invoke(main, ["doctor", "--db", str(db)], env={"COLUMNS": "120"})
        assert result.exit_code == 0
        assert "never engaged" in result.output
        assert "Estimated overspend" in result.output

    def test_healthy_output(self, tmp_path):
        db = tmp_path / "c.db"
        _log(Logger(db), "gpt-4o", 30, prompt=3000, cached=2700)
        runner = CliRunner()
        result = runner.invoke(main, ["doctor", "--db", str(db)], env={"COLUMNS": "120"})
        assert result.exit_code == 0
        assert "cache is healthy" in result.output

    def test_json_output(self, tmp_path):
        db = tmp_path / "c.db"
        _log(Logger(db), "gpt-4o", 30, prompt=3000, cached=0)
        runner = CliRunner()
        result = runner.invoke(main, ["doctor", "--db", str(db), "--json"])
        assert result.exit_code == 0
        payload = json.loads(result.output)
        assert payload["healthy"] is False
        assert payload["total_calls"] == 30
        assert payload["findings"][0]["severity"] == "critical"
