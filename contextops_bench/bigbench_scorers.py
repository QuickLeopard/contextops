from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass


@dataclass(frozen=True)
class ExecutionResult:
    passed: bool
    stdout: str
    stderr: str
    timed_out: bool
    exception: str | None


def extract_code_block(response_text: str) -> str:
    if not response_text or not response_text.strip():
        return ""
    pattern = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)
    match = pattern.search(response_text)
    if match:
        return match.group(1).strip()
    return response_text.strip()


def run_python_tests(
    candidate_code: str,
    test_code: str,
    entry_point: str,
    timeout_s: float = 5.0,
) -> ExecutionResult:
    combined = f"{candidate_code}\n\n{test_code}"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", combined],
            timeout=timeout_s,
            capture_output=True,
            text=True,
        check=False,
        )
        passed = proc.returncode == 0
        stderr = proc.stderr or ""
        exception = None
        if not passed:
            lines = stderr.strip().splitlines()
            exception = lines[-1] if lines else "non-zero exit"
        return ExecutionResult(
            passed=passed,
            stdout=proc.stdout or "",
            stderr=stderr,
            timed_out=False,
            exception=exception,
        )
    except subprocess.TimeoutExpired:
        return ExecutionResult(
            passed=False,
            stdout="",
            stderr="",
            timed_out=True,
            exception="timeout",
        )
    except Exception as e:  # noqa: BLE001 — record the error, return a result
        return ExecutionResult(
            passed=False,
            stdout="",
            stderr=str(e),
            timed_out=False,
            exception=str(e)[:200],
        )


def score_pass_at_1(execution_result: ExecutionResult) -> float:
    return 1.0 if execution_result.passed else 0.0
