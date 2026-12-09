import subprocess
import sys
from pathlib import Path

import pytest

from md2html import render_markdown


def test_heading_levels():
    assert render_markdown("# Title") == "<h1>Title</h1>"
    assert render_markdown("### Sub") == "<h3>Sub</h3>"
    assert render_markdown("###### Deep") == "<h6>Deep</h6>"


def test_paragraphs_join_and_split():
    out = render_markdown("one\ntwo\n\nthree")
    assert out == "<p>one two</p>\n<p>three</p>"


def test_inline_bold_italic_code():
    out = render_markdown("a **b** and *c*")
    assert out == "<p>a <strong>b</strong> and <em>c</em></p>"


def test_inline_code_escapes_and_wins():
    out = render_markdown("use `x < y & **z**` here")
    assert out == "<p>use <code>x &lt; y &amp; **z**</code> here</p>"


def test_text_escaping():
    assert render_markdown("1 < 2 & 4 > 3") == "<p>1 &lt; 2 &amp; 4 &gt; 3</p>"


def test_fenced_code_block_escaped_not_formatted():
    out = render_markmarkdown = render_markdown("```\nif a < b && c:\n    **x**\n```")
    assert out == "<pre><code>if a &lt; b &amp;&amp; c:\n    **x**</code></pre>"


def test_unordered_list_single_block():
    out = render_markdown("- a\n- b\n- c")
    assert out == "<ul>\n<li>a</li>\n<li>b</li>\n<li>c</li>\n</ul>"


def test_list_does_not_swallow_following_paragraph():
    out = render_markdown("- a\n- b\n\nafter")
    assert "<ul>" in out and "<p>after</p>" in out and out.index("</ul>") < out.index("<p>after</p>")


def test_heading_with_inline():
    assert render_markdown("# The **bold** title") == "<h1>The <strong>bold</strong> title</h1>"


def test_empty_input():
    assert render_markdown("") == ""


def test_cli_end_to_end(tmp_path):
    src = tmp_path / "page.md"
    src.write_text("# Hello\n\nWorld **wide** web")
    out = tmp_path / "page.html"
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent.parent / "md2html.py"),
         str(src), "-o", str(out)],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, proc.stderr
    html = out.read_text()
    assert "<html>" in html and "<h1>Hello</h1>" in html and "<title>Hello</title>" in html
    assert "<strong>wide</strong>" in html


def test_cli_bad_args_exit_2(tmp_path):
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve().parent.parent / "md2html.py")],
        capture_output=True, text=True,
    )
    assert proc.returncode == 2
