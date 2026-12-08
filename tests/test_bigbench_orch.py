from __future__ import annotations

import csv


from contextops_bench.bigbench import (
    BigBenchRow,
    render_bigbench_summary,
    run_bigbench_batch,
    run_single_humaneval_item,
    run_single_humaneval_item_paired,
    save_bigbench_csv,
    summarize_bigbench,
)
from contextops_bench.bigbench_datasets import load_humaneval_fixture
from contextops_bench.clients import CompletionResponse, EchoClient


def _fake_client_with_text(text: str):
    class _Fake:
        PROVIDER = "fake"

        def complete(self, **kwargs):
            return CompletionResponse(
                text=text,
                prompt_tokens=10,
                completion_tokens=20,
                cached_tokens=0,
                cost_usd=0.0001,
                model="fake-model",
                raw={"_latency_ms": 1.5},
            )

    return _Fake()


def test_run_single_with_echo_scores_zero():
    items = load_humaneval_fixture()
    row = run_single_humaneval_item(items[0], EchoClient(), "echo-model", 256)
    assert row.task_id == items[0].task_id
    assert row.arm == "single"
    assert row.score == 0.0
    assert row.error == ""
    assert row.prompt_tokens > 0


def test_run_single_with_correct_solution_scores_one():
    items = load_humaneval_fixture()
    it = items[0]
    code = f"```python\n{it.canonical_solution}\n```"
    client = _fake_client_with_text(code)
    row = run_single_humaneval_item(it, client, "fake-model", 256)
    assert row.score == 1.0
    assert row.extracted_code == it.canonical_solution
    assert row.error == ""


def test_paired_run_with_correct_solution_both_pass():
    items = load_humaneval_fixture()
    it = items[0]
    code = f"```python\n{it.canonical_solution}\n```"
    client = _fake_client_with_text(code)
    opt, base = run_single_humaneval_item_paired(it, client, "fake-model", 256)
    assert opt.arm == "optimized"
    assert base.arm == "baseline"
    assert opt.task_id == it.task_id
    assert base.task_id == it.task_id
    assert opt.score == 1.0
    assert base.score == 1.0


def test_batch_returns_two_rows_per_item_and_calls_progress():
    items = load_humaneval_fixture()[:3]
    client = EchoClient()
    progress_calls = []

    def on_progress(done, total):
        progress_calls.append((done, total))

    rows = run_bigbench_batch(items, client, "echo-model", 128, on_progress=on_progress)
    assert len(rows) == 6
    assert all(isinstance(r, BigBenchRow) for r in rows)
    assert len(progress_calls) == 3
    assert progress_calls == [(1, 3), (2, 3), (3, 3)]


def test_save_bigbench_csv_roundtrip(tmp_path):
    rows = [
        BigBenchRow(
            task_id="t1", arm="optimized", response_text="a", extracted_code="b",
            score=1.0, cost_usd=0.1, prompt_tokens=5, completion_tokens=3,
            latency_ms=10.0, error="", model="m",
        ),
        BigBenchRow(
            task_id="t1", arm="baseline", response_text="c", extracted_code="d",
            score=0.0, cost_usd=0.2, prompt_tokens=6, completion_tokens=4,
            latency_ms=12.0, error="", model="m",
        ),
    ]
    path = tmp_path / "out.csv"
    save_bigbench_csv(rows, path)
    assert path.exists()

    with path.open() as f:
        reader = csv.DictReader(f)
        loaded = list(reader)
    assert len(loaded) == 2
    assert loaded[0]["task_id"] == "t1"
    assert loaded[0]["arm"] == "optimized"
    assert float(loaded[0]["score"]) == 1.0


def test_summarize_computes_pass_rate_and_ci():
    rows = [
        BigBenchRow(
            task_id="t1", arm="optimized", response_text="", extracted_code="",
            score=1.0, cost_usd=0.01, prompt_tokens=10, completion_tokens=5,
            latency_ms=1.0, error="", model="m",
        ),
        BigBenchRow(
            task_id="t1", arm="baseline", response_text="", extracted_code="",
            score=0.0, cost_usd=0.02, prompt_tokens=10, completion_tokens=5,
            latency_ms=1.0, error="", model="m",
        ),
        BigBenchRow(
            task_id="t2", arm="optimized", response_text="", extracted_code="",
            score=1.0, cost_usd=0.01, prompt_tokens=10, completion_tokens=5,
            latency_ms=1.0, error="", model="m",
        ),
        BigBenchRow(
            task_id="t2", arm="baseline", response_text="", extracted_code="",
            score=1.0, cost_usd=0.02, prompt_tokens=10, completion_tokens=5,
            latency_ms=1.0, error="", model="m",
        ),
    ]
    summary = summarize_bigbench(rows)
    assert summary["n"] == 2
    assert summary["optimized"]["pass_rate"] == 1.0
    assert summary["baseline"]["pass_rate"] == 0.5
    assert summary["delta"]["pass_rate_delta"] == 0.5
    assert "pass_rate_delta_ci_low" in summary["delta"]
    assert "cost_delta_ci_low_usd" in summary["delta"]
    assert "cost_delta_effect_size_pct" in summary["delta"]
    text = render_bigbench_summary(summary, "test")
    assert "optimized" in text
    assert "pass rate" in text
