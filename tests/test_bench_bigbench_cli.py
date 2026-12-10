from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_bigbench_cli_echo_n2(tmp_path):
    out_dir = tmp_path / "out"
    cmd = [
        sys.executable, "-m", "contextops_bench",
        "bigbench",
        "--provider", "echo",
        "--n", "2",
        "--output-dir", str(out_dir),
        "--label", "test",
    ]
    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    check=False,
    )
    assert result.returncode == 0, result.stderr

    csv_path = out_dir / "test.bigbench.csv"
    summary_path = out_dir / "test.bigbench.summary.json"
    assert csv_path.exists()
    assert summary_path.exists()

    text = summary_path.read_text()
    summary = json.loads(text)
    assert summary["n"] == 2
    assert "optimized" in summary
    assert "baseline" in summary
    assert "delta" in summary
