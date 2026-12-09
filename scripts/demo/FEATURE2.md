# Task 2: logstats — a log summarizer with CLI

Add `logstats.py` (importable module + CLI). Do not touch md2html.py or the
md2html tests. A new test file tests/test_logstats.py is ALREADY WRITTEN.

## summarize(log_text: str) -> dict

Parse lines of the form `LEVEL: message` (level is the text before the
first `: `, uppercased; anything not in INFO/WARN/ERROR/DEBUG is lumped
under `OTHER`). Returns:
- "counts": dict level -> count, ordered by count descending (ties: first
  seen first)
- "top_errors": the up-to-3 most frequent ERROR messages as
  [[message, count], ...], most frequent first

Empty input -> {"counts": {}, "top_errors": []}.

## CLI

`python logstats.py INPUT.log -o OUTPUT --format {json,text}`

- json: the summarize() result as JSON.
- text: one `LEVEL: count` line per level, then `TOP ERRORS:` and the
  top_errors lines as `  Nx message`.
- Bad/missing args -> exit code 2. Stdlib only, deterministic.
