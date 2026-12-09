# Task: md2html — a minimal markdown-to-HTML converter with CLI

Deliverables:
1. `md2html.py` — an importable module (no side effects on import) that also works as a CLI.
2. `tests/test_md2html.py` is ALREADY WRITTEN (do not modify it). Your implementation must make it pass.

## `render_markdown(text: str) -> str`

Convert markdown text to an HTML fragment. Supported constructs:

- **ATX headings**: lines starting with 1-6 `#` followed by a space → `<h1>`..`<h6>`.
  Trailing `#`s (closed ATX) are NOT required to be supported.
- **Fenced code blocks**: ``` fenced blocks → `<pre><code>...</code></pre>`.
  The content is HTML-escaped (`&`, `<`, `>`) and is NOT inline-formatted.
- **Unordered lists**: consecutive lines starting with `- ` → one `<ul>` with
  `<li>` items. A list ends at the first non-list line (blank lines do not
  extend it). `<ul>` and `</ul>` on their own lines.
- **Paragraphs**: runs of non-blank lines not matching the above → `<p>...</p>`
  with the lines joined by a single space.
- **Inline formatting**, applied to paragraph, heading, and list-item text,
  in THIS precedence order (code first, then bold, then italic):
  - `` `code` `` → `<code>code</code>` (content HTML-escaped, no other formatting inside)
  - `**bold**` → `<strong>bold</strong>`
  - `*italic*` → `<em>italic</em>`
- **HTML escaping**: `&`, `<`, `>` in regular text are escaped to `&amp;`,
  `&lt;`, `&gt;`.

Blank lines separate blocks. Empty input → empty string.

## CLI

`python md2html.py INPUT.md -o OUTPUT.html`

- Reads INPUT.md, writes a complete HTML5 document: doctype, `<html>`, `<head>`
  with `<meta charset>`, `<title>`, and `<body>` containing the rendered fragment.
- `<title>` is the first `# `-heading's text if present, else the input file's
  basename without extension.
- `-o` is required; missing/invalid args → exit code 2 with a usage line on stderr.

## Constraints

- Python 3.10+, standard library only.
- No third-party packages. No network access. Deterministic output.
