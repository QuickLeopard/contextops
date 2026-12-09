"""Tests for contextops_bench.public_datasets — HotpotQA conversion + gold recall.

All offline: raw HotpotQA rows are inline fixtures; the network-fetching
`fetch_hotpotqa_rows` is only tested for its paging logic via a stubbed
urlopen.
"""

from __future__ import annotations

import json
from unittest.mock import patch

import pytest

from contextops.curator import CuratorConfig
from contextops_bench.curator_bench import load_curation_dataset
from contextops_bench.public_datasets import (
    fetch_hotpotqa_rows,
    gold_chunk_recall,
    hotpotqa_row_to_item,
    hotpotqa_rows_to_items,
    save_curation_dataset,
)


def _row(question: str, answer: str, paras: list[tuple[str, str, bool]]) -> dict:
    """Build a raw HotpotQA-style row. `paras` = (title, text, is_gold)."""
    return {
        "id": "test-id",
        "question": question,
        "answer": answer,
        "type": "comparison",
        "level": "easy",
        "supporting_facts": {
            "title": [t for t, _, gold in paras if gold],
            "sent_id": [0] * sum(1 for _, _, gold in paras if gold),
        },
        "context": {
            "title": [t for t, _, _ in paras],
            "sentences": [[text] for _, text, _ in paras],
        },
    }


ROWS = [
    _row(
        "Were Scott Derrickson and Ed Wood of the same nationality?",
        "yes",
        [
            ("Scott Derrickson", "Scott Derrickson is an American filmmaker born in Denver.", True),
            ("Ed Wood", "Ed Wood was an American filmmaker and actor.", True),
            ("Barack Obama", "Barack Obama was the 44th president of the United States.", False),
            ("Tokyo Tower", "Tokyo Tower is a communications and observation tower in Japan.", False),
        ],
    ),
    _row(
        "Which city hosts the Eiffel Tower?",
        "Paris",
        [
            ("Eiffel Tower", "The Eiffel Tower is a wrought-iron lattice tower in Paris, France.", True),
            ("Berlin Wall", "The Berlin Wall divided East and West Berlin until 1989.", False),
            ("Great Wall", "The Great Wall of China is a series of fortifications.", False),
        ],
    ),
]


class TestRowConversion:
    def test_schema_and_gold_tagging(self):
        item = hotpotqa_row_to_item(ROWS[0])
        assert item["query"] == ROWS[0]["question"]
        assert item["expected"] == "yes"
        assert len(item["chunks"]) == 4
        gold = [c for c in item["chunks"] if c["metadata"]["is_supporting"]]
        assert {c["metadata"]["title"] for c in gold} == {"Scott Derrickson", "Ed Wood"}

    def test_similarity_is_real_and_bounded(self):
        item = hotpotqa_row_to_item(ROWS[0])
        sims = {c["metadata"]["title"]: c["similarity"] for c in item["chunks"]}
        for s in sims.values():
            assert 0.0 <= s <= 1.0
        # The gold paragraphs share vocabulary with the question; the
        # off-topic distractors should score lower.
        assert sims["Scott Derrickson"] > sims["Tokyo Tower"]
        assert sims["Ed Wood"] > sims["Barack Obama"]

    def test_deterministic(self):
        assert hotpotqa_row_to_item(ROWS[0]) == hotpotqa_row_to_item(ROWS[0])

    def test_empty_paragraph_survives(self):
        row = _row("q?", "a", [("Empty", "", True), ("Full", "some text here", False)])
        item = hotpotqa_row_to_item(row)
        assert item["chunks"][0]["text"] == ""
        assert item["chunks"][0]["similarity"] == 0.0


class TestRoundTrip:
    def test_saved_file_loads_via_load_curation_dataset(self, tmp_path):
        items = hotpotqa_rows_to_items(ROWS)
        path = tmp_path / "sample.json"
        save_curation_dataset(items, path)
        loaded = load_curation_dataset(str(path))
        assert len(loaded) == 2
        assert loaded[0].query == ROWS[0]["question"]
        assert loaded[0].expected == "yes"
        # metadata (incl. is_supporting) must survive the round trip.
        gold = [c for c in loaded[0].chunks if (c.metadata or {}).get("is_supporting")]
        assert len(gold) == 2


class TestGoldRecall:
    def test_perfect_separation(self, tmp_path):
        # With a threshold below all similarities but dedup disabled,
        # everything is kept; the counts and bounds must be coherent.
        path = tmp_path / "d.json"
        save_curation_dataset(hotpotqa_rows_to_items(ROWS), path)
        bench_items = load_curation_dataset(str(path))
        result = gold_chunk_recall(bench_items, CuratorConfig(threshold=0.0, dedup_threshold=1.1))
        assert result.n_items == 2
        assert result.n_gold == 3
        assert result.n_distractor == 4
        assert 0.0 <= result.gold_recall <= 1.0
        assert 0.0 <= result.distractor_drop_rate <= 1.0

    def test_threshold_one_drops_everything(self, tmp_path):
        path = tmp_path / "d.json"
        save_curation_dataset(hotpotqa_rows_to_items(ROWS), path)
        loaded = load_curation_dataset(str(path))
        result = gold_chunk_recall(loaded, CuratorConfig(threshold=1.01))
        assert result.gold_recall == 0.0
        assert result.distractor_drop_rate == 1.0

    def test_threshold_zero_keeps_everything(self, tmp_path):
        path = tmp_path / "d.json"
        save_curation_dataset(hotpotqa_rows_to_items(ROWS), path)
        loaded = load_curation_dataset(str(path))
        result = gold_chunk_recall(loaded, CuratorConfig(threshold=0.0, dedup_threshold=1.1))
        assert result.gold_recall == 1.0
        assert result.distractor_drop_rate == 0.0

    def test_unlabeled_dataset_is_vacuous(self, tmp_path):
        items = hotpotqa_rows_to_items(ROWS)
        for item in items:
            for chunk in item["chunks"]:
                chunk["metadata"] = {}
        path = tmp_path / "d.json"
        save_curation_dataset(items, path)
        loaded = load_curation_dataset(str(path))
        result = gold_chunk_recall(loaded, CuratorConfig(threshold=0.5))
        assert result.n_gold == 0
        assert result.gold_recall == 1.0  # vacuous


class TestParseWeights:
    def test_parses_key_value_pairs(self):
        from contextops_bench.__main__ import _parse_weights
        assert _parse_weights("similarity=1.0,recency=0,trust=0") == {
            "similarity": 1.0, "recency": 0.0, "trust": 0.0,
        }

    def test_default_string_matches_curator_defaults(self):
        from contextops_bench.__main__ import _parse_weights
        assert _parse_weights("similarity=0.6,recency=0.2,trust=0.2") == CuratorConfig().weights

    def test_rejects_malformed_entry(self):
        from contextops_bench.__main__ import _parse_weights
        with pytest.raises(ValueError, match="key=value"):
            _parse_weights("similarity")


class TestFetchPaging:
    def _fake_payload(self, offset: int, length: int) -> dict:
        return {
            "rows": [
                {"row": _row(f"q{offset + i}?", "a", [("T", "text", True)])}
                for i in range(length)
            ]
        }

    def test_paging_across_100_row_pages(self):
        calls: list[str] = []

        class FakeResp:
            def __init__(self, payload):
                self._payload = payload

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps(self._payload).encode()

        def fake_urlopen(url, timeout=30.0):
            calls.append(url)
            offset = int(url.split("offset=")[1].split("&")[0])
            length = int(url.split("length=")[1].split("&")[0])
            return FakeResp(self._fake_payload(offset, length))

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            rows = fetch_hotpotqa_rows(150)
        assert len(rows) == 150
        assert len(calls) == 2  # 100 + 50
        assert "offset=0" in calls[0] and "length=100" in calls[0]
        assert "offset=100" in calls[1] and "length=50" in calls[1]

    def test_stops_when_split_exhausted(self):
        class FakeResp:
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

            def read(self):
                return json.dumps({"rows": []}).encode()

        with patch("urllib.request.urlopen", return_value=FakeResp()):
            assert fetch_hotpotqa_rows(10) == []
