import json
import subprocess
import sys
from pathlib import Path

from logstats import summarize


def test_counts_per_level():
    log = "INFO: boot\nERROR: disk full\nINFO: ready\nERROR: disk full\nWARN: low mem"
    s = summarize(log)
    assert s["counts"] == {"INFO": 2, "ERROR": 2, "WARN": 1}


def test_top_messages():
    log = "ERROR: a\nERROR: b\nERROR: a\nERROR: a\nERROR: c"
    s = summarize(log)
    assert s["top_errors"][0] == ["a", 3]


def test_levels_sorted_by_count():
    s = summarize("DEBUG: x\nINFO: a\nINFO: b\nINFO: c")
    assert list(s["counts"].keys()) == ["INFO", "DEBUG"]


def test_unknown_level_lumped():
    s = summarize("TRACE: t\nINFO: i")
    assert s["counts"]["OTHER"] == 1


def test_empty_input():
    assert summarize("") == {"counts": {}, "top_errors": []}


def test_cli_json_output(tmp_path):
    src = tmp_path / "app.log"
    src.write_text("ERROR: boom\nINFO: ok")
    out = tmp_path / "report.json"
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent.parent / "logstats.py"),
         str(src), "-o", str(out), "--format", "json"],
        capture_output=True, text=True,
    check=False,
    )
    assert proc.returncode == 0, proc.stderr
    data = json.loads(out.read_text())
    assert data["counts"]["ERROR"] == 1


def test_cli_bad_args_exit_2():
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent.parent / "logstats.py")],
        capture_output=True, text=True,
    check=False,
    )
    assert proc.returncode == 2
