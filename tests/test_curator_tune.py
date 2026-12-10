"""Tests for CuratorConfig weight renormalization and --tune threshold selection."""

from __future__ import annotations

import json
import time

import pytest
from click.testing import CliRunner

from contextops.cli import main
from contextops.curator import (
    CuratorConfig,
    DocumentChunk,
    best_threshold,
    score_chunk,
    tune_threshold,
)


class TestWeightRenormalization:
    def test_similarity_only_defaults_to_pure_similarity(self):
        chunk = DocumentChunk(text="a", similarity=0.17)
        assert score_chunk(chunk, CuratorConfig()) == pytest.approx(0.17)

    def test_missing_recency_and_trust_put_no_free_floor(self):
        # With the old neutral-1.0 rule, any chunk without metadata scored
        # >= 0.40 under default weights, so --threshold 0.05 dropped nothing.
        chunks = [DocumentChunk(text="junk", similarity=0.01)]
        from contextops.curator import curate
        assert curate(chunks, CuratorConfig(threshold=0.05)).kept == []

    def test_partial_signals_redistribute_proportionally(self):
        now = time.time()
        # Recency only (trust absent): weights 0.6/0.2/0.2 → 75% sim / 25% recency.
        chunk = DocumentChunk(text="a", similarity=0.8, updated_at=now)
        expected = (0.6 * 0.8 + 0.2 * 1.0) / 0.8
        assert score_chunk(chunk, CuratorConfig(), now=now) == pytest.approx(expected)

    def test_all_signals_present_keeps_raw_weights(self):
        now = time.time()
        chunk = DocumentChunk(text="a", similarity=0.8, updated_at=now, trust_score=0.5)
        expected = (0.6 * 0.8 + 0.2 * 1.0 + 0.2 * 0.5) / 1.0
        assert score_chunk(chunk, CuratorConfig(), now=now) == pytest.approx(expected)

    def test_no_active_signals_raises(self):
        chunk = DocumentChunk(text="a", similarity=0.8)
        with pytest.raises(ValueError, match="No present signals"):
            score_chunk(chunk, CuratorConfig(weights={"similarity": 0.0, "recency": 1.0, "trust": 0.0}))


def _labeled_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(text="gold one", similarity=0.9, metadata={"is_supporting": True}),
        DocumentChunk(text="gold two", similarity=0.8, metadata={"is_supporting": True}),
        DocumentChunk(text="near gold", similarity=0.7, metadata={"is_supporting": True}),
        DocumentChunk(text="dist one", similarity=0.4, metadata={"is_supporting": False}),
        DocumentChunk(text="dist two", similarity=0.3, metadata={"is_supporting": False}),
        DocumentChunk(text="dist three", similarity=0.2, metadata={"is_supporting": False}),
    ]


class TestTuneThreshold:
    def test_sweep_picks_best_f1_in_gap(self):
        rows = tune_threshold([_labeled_chunks()])
        best = best_threshold(rows)
        # The clean gap is between 0.7 and 0.4 → thresholds 0.40 .. 0.70
        # (inclusive: a chunk scoring 0.70 is kept at threshold 0.70).
        assert 0.40 <= best.threshold <= 0.70
        assert best.f1 == 1.0
        assert best.gold_recall == 1.0
        assert best.distractor_drop_rate == 1.0

    def test_target_recall_respected(self):
        # Deliberately choose a threshold where recall must stay >= 0.85;
        # the tuner must not sacrifice gold recall below the target.
        rows = tune_threshold([_labeled_chunks()])
        best = best_threshold(rows, target_recall=0.85)
        assert best.gold_recall >= 0.85

    def test_unlabeled_group_is_handled(self):
        chunks = [DocumentChunk(text="x", similarity=0.5)]
        rows = tune_threshold([chunks])
        assert rows  # vacuous recall=1.0, no crash

    def test_best_threshold_empty_raises(self):
        with pytest.raises(ValueError):
            best_threshold([])


class TestTuneCLI:
    def test_flat_chunks(self, tmp_path):
        path = tmp_path / "chunks.json"
        path.write_text(json.dumps([
            {"text": c.text, "similarity": c.similarity, "metadata": c.metadata}
            for c in _labeled_chunks()
        ]))
        runner = CliRunner()
        result = runner.invoke(main, ["curate", "--chunks", str(path), "--tune"],
                               env={"COLUMNS": "160"})
        assert result.exit_code == 0
        assert "Best threshold:" in result.output

    def test_multi_query_dataset(self, tmp_path):
        path = tmp_path / "dataset.json"
        path.write_text(json.dumps([
            {"query": "q1", "chunks": [
                {"text": c.text, "similarity": c.similarity, "metadata": c.metadata}
                for c in _labeled_chunks()
            ]},
        ]))
        runner = CliRunner()
        result = runner.invoke(main, ["curate", "--chunks", str(path), "--tune", "--target-recall", "0.8"],
                               env={"COLUMNS": "160"})
        assert result.exit_code == 0
        assert "Best threshold:" in result.output
        assert "Run:" in result.output
