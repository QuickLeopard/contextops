from __future__ import annotations


from contextops.models import Prompt
from contextops_bench.bigbench_datasets import (
    HumanEvalItem,
    load_humaneval_fixture,
    humaneval_item_to_prompt,
)
from contextops_bench.bigbench_scorers import (
    ExecutionResult,
    extract_code_block,
    run_python_tests,
    score_pass_at_1,
)


def test_load_humaneval_fixture_returns_five_valid_items():
    items = load_humaneval_fixture()
    assert len(items) == 5
    for it in items:
        assert isinstance(it, HumanEvalItem)
        assert it.task_id
        assert it.prompt
        assert it.entry_point
        assert it.test
        assert it.canonical_solution


def test_humaneval_item_to_prompt_maps_sections():
    items = load_humaneval_fixture()
    prompt = humaneval_item_to_prompt(items[0])
    assert isinstance(prompt, Prompt)
    assert "Write a correct Python function" in prompt.system
    assert prompt.query == items[0].prompt
    assert not prompt.context
    assert not prompt.documents
    assert not prompt.history


def test_extract_code_block_strips_python_fences():
    raw = "```python\ndef add_one(x):\n    return x + 1\n```"
    assert extract_code_block(raw) == "def add_one(x):\n    return x + 1"


def test_extract_code_block_returns_unfenced_text_trimmed():
    raw = "  def add_one(x):\n    return x + 1  "
    assert extract_code_block(raw) == "def add_one(x):\n    return x + 1"


def test_extract_code_block_empty_input():
    assert extract_code_block("") == ""
    assert extract_code_block("   \n\n  ") == ""


def test_extract_code_block_first_fenced_block_wins():
    raw = "```python\nfirst\n```\nprose\n```python\nsecond\n```"
    assert extract_code_block(raw) == "first"


def test_run_python_tests_passes_with_canonical_solution():
    items = load_humaneval_fixture()
    it = items[0]
    result = run_python_tests(it.canonical_solution, it.test, it.entry_point)
    assert result.passed is True
    assert result.timed_out is False
    assert result.exception is None


def test_run_python_tests_fails_with_wrong_solution():
    it = load_humaneval_fixture()[0]
    wrong = "def add_one(x):\n    return x"
    result = run_python_tests(wrong, it.test, it.entry_point)
    assert result.passed is False
    assert result.exception


def test_run_python_tests_times_out_infinite_loop():
    code = "def add_one(x):\n    while True:\n        pass\n    return x + 1"
    it = load_humaneval_fixture()[0]
    result = run_python_tests(code, it.test, it.entry_point, timeout_s=0.2)
    assert result.timed_out is True
    assert result.passed is False


def test_run_python_tests_fails_on_syntax_error():
    code = "def add_one(x):\n    return x +"
    it = load_humaneval_fixture()[0]
    result = run_python_tests(code, it.test, it.entry_point)
    assert result.passed is False
    assert result.exception


def test_score_pass_at_1_mapping():
    assert score_pass_at_1(ExecutionResult(passed=True, stdout="", stderr="", timed_out=False, exception=None)) == 1.0
    assert score_pass_at_1(ExecutionResult(passed=False, stdout="", stderr="", timed_out=False, exception="err")) == 0.0
