"""Tests for the curator's v0.5 selection improvements:
min_chunks floor, relative threshold mode, and MMR diversity selection."""

from __future__ import annotations

import pytest

from contextops.curator import CuratorConfig, DocumentChunk, curate

_SIM_ONLY = {"similarity": 1.0, "recency": 0.0, "trust": 0.0}


def _chunk(text: str, sim: float) -> DocumentChunk:
    return DocumentChunk(text=text, similarity=sim)


def _cfg(**kw) -> CuratorConfig:
    kw.setdefault("weights", _SIM_ONLY)
    kw.setdefault("dedup_threshold", 0.9)
    return CuratorConfig(**kw)


class TestMinChunks:
    def test_backfills_best_below_threshold(self):
        chunks = [
            _chunk("alpha one", 0.9),
            _chunk("beta two", 0.4),
            _chunk("gamma three", 0.3),
            _chunk("delta four", 0.1),
        ]
        result = curate(chunks, _cfg(threshold=0.6, min_chunks=3))
        assert [c.text for c in result.kept] == ["alpha one", "beta two", "gamma three"]
        # Only the un-backfilled chunk carries a drop reason.
        assert len(result.dropped) == 1
        assert "below threshold" in result.dropped[0][1]

    def test_no_backfill_when_enough_survivors(self):
        chunks = [_chunk(f"t{i}", 0.9 - i * 0.01) for i in range(5)]
        result = curate(chunks, _cfg(threshold=0.5, min_chunks=2))
        assert len(result.kept) == 5

    def test_backfill_skips_near_duplicates(self):
        chunks = [
            _chunk("the quick brown fox jumps", 0.9),
            _chunk("the quick brown fox jumps", 0.4),  # exact dup, below threshold
            _chunk("something entirely different", 0.3),
        ]
        result = curate(chunks, _cfg(threshold=0.6, min_chunks=2))
        texts = [c.text for c in result.kept]
        assert "something entirely different" in texts
        assert texts.count("the quick brown fox jumps") == 1

    def test_min_chunks_larger_than_input(self):
        chunks = [_chunk("only one", 0.1)]
        result = curate(chunks, _cfg(threshold=0.9, min_chunks=5))
        assert len(result.kept) == 1  # can't invent chunks

    def test_zero_floor_is_default_behavior(self):
        chunks = [_chunk("low", 0.1)]
        result = curate(chunks, _cfg(threshold=0.9))
        assert result.kept == []


class TestRelativeThreshold:
    def test_relative_cutoff_scales_with_top_score(self):
        # Scores live on a low scale (like TF-IDF): absolute 0.6 would drop
        # everything; relative 0.5 × top (0.4) = 0.2 keeps the top two.
        chunks = [
            _chunk("best", 0.4),
            _chunk("good", 0.25),
            _chunk("meh", 0.15),
            _chunk("junk", 0.05),
        ]
        result = curate(chunks, _cfg(threshold_mode="relative", relative_threshold=0.5))
        assert [c.text for c in result.kept] == ["best", "good"]

    def test_scale_invariance(self):
        # Same relative shape at two different absolute scales → same decisions.
        shape = [1.0, 0.6, 0.4, 0.1]
        for scale in (0.3, 0.9):
            chunks = [_chunk(f"c{i}", s * scale) for i, s in enumerate(shape)]
            result = curate(
                chunks, _cfg(threshold_mode="relative", relative_threshold=0.5)
            )
            assert [c.text for c in result.kept] == ["c0", "c1"]

    def test_empty_input(self):
        result = curate([], _cfg(threshold_mode="relative"))
        assert result.kept == [] and result.dropped == []

    def test_reason_string_shows_computed_cutoff(self):
        chunks = [_chunk("best", 0.4), _chunk("junk", 0.05)]
        result = curate(chunks, _cfg(threshold_mode="relative", relative_threshold=0.5))
        assert "< 0.20" in result.dropped[0][1]

    def test_invalid_mode_raises(self):
        with pytest.raises(ValueError, match="threshold_mode"):
            curate([_chunk("x", 0.5)], _cfg(threshold_mode="banana"))


class TestMMRSelection:
    def _two_clusters(self):
        # Cluster A: three near-identical high scorers. Cluster B: one
        # lower-scored chunk about a different aspect. Raw top-2 by score
        # would take two A-chunks; MMR should take one A + the B chunk.
        return [
            _chunk("paris france capital city europe", 0.90),
            _chunk("paris france capital city in europe", 0.88),
            _chunk("paris france capital of the country", 0.86),
            _chunk("eiffel tower iron lattice structure gustave", 0.70),
        ]

    def test_mmr_diversifies_under_cap(self):
        result = curate(
            self._two_clusters(),
            _cfg(threshold=0.5, selection="mmr", mmr_lambda=0.5, max_chunks=2),
        )
        texts = [c.text for c in result.kept]
        assert "paris france capital city europe" in texts  # best overall first
        assert "eiffel tower iron lattice structure gustave" in texts  # diverse pick

    def test_threshold_selection_takes_raw_topk(self):
        result = curate(
            self._two_clusters(),
            _cfg(threshold=0.5, selection="threshold", max_chunks=2),
        )
        assert [c.text for c in result.kept] == [
            "paris france capital city europe",
            "paris france capital city in europe",
        ]

    def test_lambda_one_is_pure_relevance(self):
        result = curate(
            self._two_clusters(),
            _cfg(threshold=0.5, selection="mmr", mmr_lambda=1.0),
        )
        assert [c.text for c in result.kept] == [
            "paris france capital city europe",
            "paris france capital city in europe",
            "paris france capital of the country",
            "eiffel tower iron lattice structure gustave",
        ]

    def test_mmr_deterministic(self):
        a = curate(self._two_clusters(), _cfg(threshold=0.5, selection="mmr"))
        b = curate(self._two_clusters(), _cfg(threshold=0.5, selection="mmr"))
        assert [c.text for c in a.kept] == [c.text for c in b.kept]

    def test_mmr_preserves_partition(self):
        result = curate(
            self._two_clusters(),
            _cfg(threshold=0.5, selection="mmr", max_chunks=3),
        )
        assert len(result.kept) + len(result.dropped) == 4
        assert len(result.scores) == len(result.kept)

    def test_invalid_selection_raises(self):
        with pytest.raises(ValueError, match="selection"):
            curate([_chunk("x", 0.5)], _cfg(selection="banana"))


class TestCombined:
    def test_full_pipeline_relative_min_mmr_cap(self):
        chunks = [
            _chunk("alpha aspect one detail", 0.40),
            _chunk("alpha aspect one detail extra", 0.38),
            _chunk("beta aspect two info", 0.30),
            _chunk("gamma aspect three note", 0.25),
            _chunk("junk unrelated words here", 0.05),
        ]
        result = curate(
            chunks,
            _cfg(
                threshold_mode="relative", relative_threshold=0.5,  # cutoff 0.20
                min_chunks=2,
                selection="mmr", mmr_lambda=0.5,
                max_chunks=2,
            ),
        )
        assert len(result.kept) == 2
        # The junk chunk is dropped with a threshold reason.
        assert any("junk unrelated words here" == c.text for c, _ in result.dropped)
        assert len(result.kept) + len(result.dropped) == 5
