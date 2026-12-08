from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from contextops.models import Prompt


@dataclass(frozen=True)
class HumanEvalItem:
    task_id: str
    prompt: str
    entry_point: str
    test: str
    canonical_solution: str


DEFAULT_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "fixtures"
    / "humaneval_sample.jsonl"
)

SYSTEM_INSTRUCTION = (
    "Write a correct Python function that satisfies the description below. "
    "Output only the function code. Do not include explanations or test code."
)


def _load_fixture_records(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"HumanEval fixture not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _record_to_item(record: dict) -> HumanEvalItem:
    required = {"task_id", "prompt", "entry_point", "test", "canonical_solution"}
    missing = required - set(record.keys())
    if missing:
        raise ValueError(f"Malformed HumanEval record: missing {sorted(missing)}")
    for key in required:
        if not isinstance(record[key], str) or not record[key].strip():
            raise ValueError(f"Empty or invalid {key} in HumanEval record {record.get('task_id')!r}")
    return HumanEvalItem(
        task_id=record["task_id"],
        prompt=record["prompt"],
        entry_point=record["entry_point"],
        test=record["test"],
        canonical_solution=record["canonical_solution"],
    )


def load_humaneval_fixture(
    path: Path | str | None = DEFAULT_FIXTURE,
) -> list[HumanEvalItem]:
    if path is None:
        path = DEFAULT_FIXTURE
    path = Path(path)
    records = _load_fixture_records(path)
    return [_record_to_item(r) for r in records]


def humaneval_item_to_prompt(item: HumanEvalItem) -> Prompt:
    return Prompt(
        system=SYSTEM_INSTRUCTION,
        query=item.prompt,
    )
