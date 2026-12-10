"""Coding-tasks A/B bench: does ContextOps (via the proxy) change real
harness outcomes?

Runs small coding tasks ("implement X so the pytest gate passes") through
two arms that differ ONLY in how requests reach the provider:

- **direct** — the baseline: raw Anthropic-shaped calls with NO
  `cache_control` marker, which is how many harnesses call the API today.
  Without the marker, Anthropic/Zen caching never engages — every call
  pays full input price. This is the realistic "tool without ContextOps".
- **proxy** — the tool-under-test: the SAME harness-shaped requests (system
  message wherever the harness put it) go through `contextops proxy`,
  which hoists the system prompt, applies the cache marker, and logs.

Measured per task per arm: wall-clock build time, iterations to green,
token usage (incl. cache reads/creations), estimated cost, and the gate
outcome (pytest pass/fail). The quality claim under test: **test outcomes
are identical across arms** — ContextOps changes cost/latency, never
answers.

Tasks are self-contained (spec + pytest gate, no network), so the loop is
fully unit-testable with a fake caller.

NOTE on realism: real agent harnesses (Pi, OpenCode, Claude Code) carry
system prompts of several THOUSAND tokens, and Anthropic caches only
prefixes >= 1024 tokens (2048 for Haiku). The system prompt below is
padded to that realistic size on purpose — with a 300-token system prompt
the honest result would be "caching can't engage" (see README "When this
doesn't help", case 1), which is true but not illustrative.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from contextops.proxy import DEFAULT_PORT, estimate_cost_usd, messages_url

MAX_ITERS = 6

# Shared across all tasks and calls — this is the stable prefix that the
# proxy's cache marker makes cheap. Sized like a real harness system prompt.
SYSTEM_PROMPT = """You are an expert Python engineer working in a fresh repository.
Your job: implement the requested function/class EXACTLY to specification so that
the provided pytest suite passes on the first or a later attempt.

Rules:
- Respond with exactly one ```python code block containing the COMPLETE implementation.
- No explanations, no prose outside the code block.
- Only use the Python standard library.
- Do not include tests, do not modify the test file, do not read external files.
- The code block must define every name the tests import from the solution module.
- Keep the implementation minimal and deterministic — no randomness, no network,
  no wall-clock dependence. Deterministic code is a hard requirement because the
  test suite asserts exact behavior.
- Pay attention to edge cases: empty inputs, boundary values, and error paths.
- If the tests fail, you will receive the failure output. Fix the implementation
  and respond again with one complete code block. Never give up — iterate until green.
"""

# Realistic agent-harness "engineering playbook" appendix — the kind of stable
# operating-instructions block real coding agents carry in every request.
# Pushes the system prompt past Haiku's 2048-token cache minimum so the A/B
# measures actual caching behavior rather than the below-minimum case.
SYSTEM_PROMPT_PADDING = """
Engineering playbook (stable operating instructions — always in effect):

## Testing philosophy
- Tests are the executable specification. Write code that satisfies the
  tests exactly, not code that approximately matches the prose.
- Read each test's intent: boundary values, empty inputs, and error paths
  are usually where implementations diverge.
- Never weaken a failing test, never skip, never monkeypatch the test's
  assertions into triviality.
- Determinism: no randomness unless seeded, no wall-clock unless injectable,
  no global mutable state unless the spec demands it.

## Error handling
- Raise ValueError for invalid arguments (bad capacity, non-positive TTLs,
  empty required strings, out-of-range indices) unless the spec says otherwise.
- Raise TypeError for wrong types. Do not silently coerce obviously wrong
  types like "3" into 3.
- Error messages should name the parameter and the violated constraint.
- Catch exceptions only when you can add information; never swallow.

## Data structure choices
- Prefer plain dicts and lists unless the spec names a class.
- A class should encapsulate its invariants; expose behavior, not state.
- For LRU/LFU eviction semantics, an ordered dict (or insertion-ordered
  plain dict) beats re-sorting on every access.

## String handling
- Normalize whitespace deliberately: decide whether internal runs of spaces
  collapse, and apply that rule at exactly one layer.
- Quote-aware parsing requires a small state machine over characters, not
  split() on the delimiter.
- Slicing long tokens mid-word is acceptable when no boundary exists; the
  spec's examples are the tiebreaker for ambiguous cases.

## Performance expectations
- These tasks are small: clarity beats micro-optimization. O(n) passes are
  fine; nested rescans that turn into O(n^2) on inputs of a few thousand
  elements are not.
- Avoid repeated concatenation of immutable strings inside loops; collect
  parts in a list and join once.

## Naming and structure
- Match the spec's names EXACTLY — the tests import those names.
- Helper functions may be private (leading underscore) and may appear in
  any order.
- No dead code, no commented-out alternatives, no TODO markers.

## Common pitfalls checklist (review before responding)
- Off-by-one on inclusive/exclusive bounds.
- Mutating a collection while iterating over it.
- Forgetting that empty input is a case the tests will exercise.
- Assuming input is already normalized (it usually is not).
- Returning a generator where a list is expected.

## Response discipline
- Exactly one python code block. The first block is extracted mechanically;
  prose before or after it is ignored.
- The block must be importable on its own: every import it needs is inside it.

## Working style
- Think briefly, then commit to an implementation. When it fails, read the
  failure literally: the assertion tells you the expected and actual values.
- A red test after your change means your last change made things worse;
  revert that specific change mentally before adding more.
- When two readings of the spec conflict, trust the tests — they are the
  contract.
- Keep functions short enough to hold in your head; if you need more than
  three nested levels, restructure.

## Security and safety
- Never execute or construct network calls, subprocesses, or file writes
  outside the working directory.
- Treat all inputs as untrusted: validate before use.

## API design guidance
- Functions should do one thing; if the name needs "and" to describe it,
  split it.
- Arguments: required positional parameters first, then optional keyword
  parameters with explicit defaults. Avoid *args unless the spec requires
  variadic input.
- Return values: prefer the simplest structure that carries the result;
  a tuple only when the caller genuinely needs two things at once.
- Boolean flags in signatures are a smell; prefer an enum or two methods.

## Concurrency and state
- Assume single-threaded callers unless the spec says otherwise; do not
  add locking that serializes everything "just in case".
- Timeouts and deadlines belong at I/O boundaries, not inside pure logic.
- Lazy evaluation is fine (expiry checked on access) unless eager behavior
  is explicitly specified.

## Debugging workflow (when a test fails)
1. Reproduce mentally from the assertion: expected vs actual.
2. Identify the smallest input that distinguishes the two.
3. Form one hypothesis; change one thing; re-run.
4. If two changes are needed, land them in separate iterations so a new
   failure can be attributed correctly.

## Code review checklist (self-review before responding)
- Does every public name match the spec's spelling exactly?
- Are all error paths reachable and tested by the given suite?
- Is there any dead branch the tests cannot justify?
- Does the code read top-to-bottom without scrolling back for definitions?
- Would a reviewer see why each non-obvious choice was made, either from
  the code structure or a short comment?

## Documentation standards
- Docstrings: one-line summary, then Args/Returns/Raises if non-obvious.
- Comments explain WHY, never WHAT — the code says what.
- No commented-out code in the final response.

## Refactoring heuristics
- Three similar lines: leave them. Six: extract a helper.
- A function longer than one screen: find its paragraph structure and
  split at the seams.
- Repeated conditionals: consider a lookup table.

## Versioning and compatibility
- Target the Python version in the environment; avoid bleeding-edge syntax
  that the runner may not support.
- Standard library only. If the spec mentions a library, re-read: it almost
  always says "using only the stdlib".

## Estimation and decomposition
- Before writing, name the core algorithm in one sentence ("scan once,
  carrying a current chunk; flush on overflow").
- If that sentence has more than two clauses, decompose further.
- Estimate the trickiest test first and design around it.

## Handoff discipline
- The response is consumed by an automated extractor: one code block,
  no ambiguity about which block is the answer.
- If the previous attempt failed, the failure output is ground truth;
  argue with the spec, never with the test's observed behavior.

## Extended examples of the bar (style reference, not tasks)
- chunking: "the quick brown fox" at width 9 yields ["the quick", "brown fox"]
  because a chunk may hold "the quick" (9 chars) but appending " brown"
  would make 15; the next chunk starts fresh at "brown".
- parsing: "a=1; b='x;y'; c=3" yields {"a": "1", "b": "x;y", "c": "3"} — the
  quoted semicolon never splits the segment.
- caching: set-then-get within TTL returns the value; after TTL it returns
  None exactly once (the entry is then forgotten); capacity eviction drops
  the least-recently-SET key, not the least-recently-used one, unless the
  spec says LRU.

## Iteration budget awareness
- You have a limited number of attempts; spend the first response on the
  most defensible complete implementation, not a sketch.
- A partial implementation that fails three tests is worth more than a
  clever one that fails one test in a way you cannot see.

## Precision reminders
- "at most N" means N is allowed. "fewer than N" means N-1 is the max.
- "first" means lowest index; "last" means highest; "earliest" refers to
  insertion or time — keep these straight.
- Round only when the spec says; floats compare with tolerance only when
  the test does.

## On ambiguity resolution
- The tests outrank the prose spec, and the prose spec outranks examples.
  When all three conflict, satisfy the union if possible; otherwise the
  tests, then the prose.
- An example that contradicts the prose is a documentation bug; follow the
  prose and note it only if asked.
- "Reasonable" means: a competent reviewer reading the code would predict
  the same behavior the test asserts.

## Final pre-response checklist
1. Every name the tests import is defined at module top level.
2. No print() calls, no input() calls, no network, no file I/O outside the
   declared contract.
3. Imports at the top of the block; stdlib only.
4. The code block is complete and self-contained — partial snippets fail
   to import.
5. One last read of the failing test's assertion line, character by
   character, if this is a retry.

## Tone and scope discipline
- Implement exactly what is asked; resist adding convenience features the
  tests do not cover — extra behavior is extra risk.
- If the obvious implementation has a known trap (mutating while
  iterating, for example), name the trap in a comment and show the safe
  pattern.

## Appendix: worked walkthrough of a refactoring decision
Suppose a helper is needed in two places with slightly different inputs.
The disciplined move is: name the common core, give it the strictest of the
two input contracts, and let each caller adapt its input first. This keeps
one source of truth for the invariant. When the spec mentions an ordering
constraint (eviction order, tie-breaking, first-vs-last), encode that
constraint in exactly one place — typically as the comparison or the
insertion strategy — and never re-derive it at call sites. Duplicated
policy drifts; single-sourced policy stays honest. When in doubt about
where a rule belongs, ask: "if this rule changed, how many edits should
the fix require?" The answer is almost always one. This discipline matters
more than any single algorithm choice, because the tests you cannot see
are the ones that probe the seams between components, not the components
themselves. A codebase (or a single response) that keeps its policies
single-sourced is measurably easier to repair under a failing test, and
that repair speed — not cleverness — is what the iteration budget actually
buys.

## Appendix: how to read a failing assertion
The assertion line carries four facts: which test, expected value, actual
value, and the comparison. Begin at the comparison: equality failures mean
the shape is right but a value is wrong; type failures mean the shape
itself is wrong; length failures mean an element was dropped or duplicated.
Then localize by shrinking: if a parametrized test fails, identify which
parameter row from the values; if a loop is involved, reproduce the first
iteration where expected and actual diverge. Only then change code.

## Style reference: annotated tradeoffs
- Join-then-split vs accumulate: when building a string piece by piece,
  prefer collecting parts and joining once. The exception is a single
  conditional prefix, where concatenation is clearer.
- Early return vs nested ifs: early returns flatten code and reduce the
  working state a reader must track. Use them unless the language's idiom
  strongly favors the nested form.
- Guard clauses at the top: validate everything cheap first (empties,
  bounds, types) and return or raise before the main logic.
- Loop with index vs iterator: reach for the iterator; use enumerate when
  the position matters; use zip when two sequences advance together.
- isinstance vs duck typing: in library-style code with external callers,
  isinstance beats assuming; in internal helpers, duck typing keeps
  signatures small.
- Recursion vs iteration: prefer iteration unless the problem is naturally
  recursive; Python's recursion limit and lack of TCO make deep recursion
  a liability.
- Regex vs manual scan: for one simple delimiter, a manual scan is more
  debuggable; for nested structure, reach for a compiled pattern.

## Error taxonomy quick reference
- ValueError: a value is the right type but out of contract.
- TypeError: the argument is the wrong kind of thing entirely.
- KeyError/IndexError: translate to None or a default at the boundary so
  callers never see them from public getters.
- StopIteration: an internal iterator signal, never part of a public API.

## Review vocabulary (use precisely)
- "invariant": a condition that holds before and after every public call.
- "contract": the spec + tests together — the full set of promises.
- "seam": a place the implementation could change without the contract
  noticing; seams are where bugs hide.
- "surface": the set of names a caller can see; keep it minimal.

## Notes on determinism
- Sorting with a key is deterministic; sorting by an unstable comparison
  is not. Always pass a key or use an ordered structure.
- Dict iteration order is insertion order — rely on it only when insertion
  order is part of the contract, and say so in a comment.
- Floating point: compare with exact equality only for values constructed
  by identical operations; otherwise compare with a tolerance the test
  implies.
- Hash randomization affects set/dict iteration across runs; never let
  iteration order of an unordered collection leak into asserted output.

## When the spec is silent
- Choose the behavior the tests imply; if no test covers the case, choose
  what a careful reader would predict from the function's name.
- When two defensible behaviors exist, prefer raising on bad input over
  guessing.
- Document the choice with a one-line comment; silent choices read as
  oversights to a reviewer.

## Closing reminder
The tests are the contract, the spec is the commentary, and your response
is the deliverable. One complete, importable, deterministic code block —
that is the whole job.

## Case study library (patterns worth internalizing)

Case study: word-boundary chunking. The naive approach appends words to a
buffer until the next word would overflow, then flushes. The subtlety is
the mid-word split: a word longer than the limit must be broken into
limit-sized pieces immediately, BEFORE the buffer logic resumes, and any
pending buffer must flush first so pieces never merge across the break.
Getting this wrong produces chunks that silently exceed the limit at word
boundaries.

Case study: quote-aware splitting. Splitting "a=1; b='x;y'" on semicolons
requires tracking whether the scanner is inside quotes. A one-character
state machine — toggle on single-quote, split on semicolon only when
outside — replaces what looks like a job for regex and is far easier to
verify against the tests. The state machine also extends naturally to
escaped quotes if the spec ever grows them.

Case study: capacity eviction. "Evict oldest when full" interacts with
update semantics: setting an EXISTING key must not count as filling a new
slot. The disciplined pattern is delete-then-insert for updates, which
also refreshes recency in one move, plus an explicit eviction loop that
runs before insertion when the store is at capacity.

Case study: lazy expiry. Storing an absolute expiry timestamp computed at
set-time (now + ttl) makes get a pure comparison — no arithmetic drift,
no need for background cleanup, and tests can fake the clock by
monkeypatching the single monotonic() call site.

Case study: error paths as first-class tests. Every raise in the public
API deserves a test that asserts the exception TYPE, not just that an
exception occurred. A test that catches the wrong exception type passes
for the wrong reason and hides regressions.

Case study: the empty input. Almost every collection task has an empty
input case, and almost every first implementation forgets it. Decide the
behavior from the spec (raise, empty result, or identity element) before
writing the loop, and write the empty-case test FIRST when it raises.

Case study: monkeypatched clocks. When tests fake time, they patch the
module-level name the implementation actually calls. Importing `from time
import monotonic` binds early and breaks patching; `import time` plus
`time.monotonic()` keeps the seam open. Prefer the patchable form in any
code that might be tested with a fake clock.

Case study: partition-then-validate. For parsers, separating "split into
raw segments" from "validate each segment" lets the error message name
the offending segment exactly, and lets the tests target validation
independently of tokenization. Combined stages produce errors that
mention the wrong segment.

Case study: the final self-review. Before responding, read the code once
as if you were the test runner: import it mentally, call each public name
with the smallest test input, compare against the expected value. This
fifteen-second habit catches the majority of first-attempt failures.

Case study: boundary arithmetic. "At most max_chars" means the limit is
inclusive; "fewer than" means exclusive. Write the comparison as the spec
phrases it, then check the boundary by hand: a chunk of exactly the limit
must be accepted, one over must be rejected. Most off-by-one bugs live at
exactly this seam and most of them survive a casual read.

Case study: ordered vs unordered iteration. When output order matters,
iterate an ordered structure or sort explicitly; when it does not, say so
in a comment so the next reader does not add spurious ordering. Half of
"flaky" tests are unordered output compared in order.

Case study: the spec's exact names. The tests import `chunk_text`, not
`chunkText` or `chunk`. Before responding, scan the test file's import
lines one more time and confirm every imported name appears at module top
level of the response, spelled identically.

Case study: reading failure output. Pytest prints "Expected" and "Got"
(or E   assert ...). The most useful line is usually the assert with its
operands; the traceback above it is noise for logic errors. Read bottom-up.

Case study: when two tests conflict. A later, more specific test usually
refines an earlier, general one. Satisfy the union where possible; where
impossible, the more specific test wins, and the general one likely needs
the behavior its NAME describes rather than the behavior its body asserts.
"""

SYSTEM_PROMPT_FULL = SYSTEM_PROMPT + SYSTEM_PROMPT_PADDING

# ---------------------------------------------------------------------------
# Task definitions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CodingTask:
    name: str
    spec: str
    solution_filename: str
    test_filename: str
    test_source: str


TASKS: list[CodingTask] = [
    CodingTask(
        name="chunk_text",
        spec=(
            "def chunk_text(text: str, max_chars: int) -> list[str]:\n"
            "Split `text` into consecutive chunks, each at most `max_chars` characters long.\n"
            "Chunks must break on word boundaries: a chunk ends at a space, and the next chunk\n"
            "starts at the following word (the space is not included in either chunk).\n"
            "A single word longer than max_chars is split mid-word into max_chars pieces.\n"
            "Multiple consecutive spaces collapse to one separator.\n"
            "Raises ValueError if text is empty or max_chars < 1.\n"
            "Example: chunk_text('the quick brown fox', 9) == ['the quick', 'brown fox']"
        ),
        solution_filename="solution.py",
        test_filename="tests/test_chunk_text.py",
        test_source='''import pytest

from solution import chunk_text


def test_basic_word_boundaries():
    assert chunk_text("the quick brown fox", 9) == ["the quick", "brown fox"]


def test_exact_fit_keeps_words():
    assert chunk_text("aa bb cc", 5) == ["aa bb", "cc"]


def test_long_word_split_midword():
    assert chunk_text("abcdefghij", 4) == ["abcd", "efgh", "ij"]


def test_collapses_multiple_spaces():
    assert chunk_text("a  b", 10) == ["a b"]


def test_single_word():
    assert chunk_text("hello", 10) == ["hello"]


def test_empty_raises():
    with pytest.raises(ValueError):
        chunk_text("", 5)


def test_zero_max_raises():
    with pytest.raises(ValueError):
        chunk_text("hello", 0)
''',
    ),
    CodingTask(
        name="parse_kv",
        spec=(
            "def parse_kv(spec: str) -> dict[str, str]:\n"
            "Parse a semicolon-separated key=value spec string into a dict.\n"
            "Keys are trimmed of whitespace; keys are case-sensitive.\n"
            "Values may be single-quoted ('...') to contain semicolons or spaces; inner\n"
            "quotes are not unescaped.\n"
            "Empty segments (between consecutive semicolons or trailing) are ignored.\n"
            "Duplicate keys: the LAST value wins.\n"
            "Raises ValueError if any non-empty segment lacks '='.\n"
            "Example: parse_kv(\"host=localhost; port='8080'\") == {'host': 'localhost', 'port': '8080'}"
        ),
        solution_filename="solution.py",
        test_filename="tests/test_parse_kv.py",
        test_source='''import pytest

from solution import parse_kv


def test_basic():
    assert parse_kv("a=1; b=2") == {"a": "1", "b": "2"}


def test_quoted_value_with_semicolon():
    assert parse_kv("msg='hello; world'") == {"msg": "hello; world"}


def test_trims_key_whitespace():
    assert parse_kv("  k  =v") == {"k": "v"}


def test_duplicate_keys_last_wins():
    assert parse_kv("a=1; a=2") == {"a": "2"}


def test_empty_segments_ignored():
    assert parse_kv("a=1;; b=2;") == {"a": "1", "b": "2"}


def test_missing_equals_raises():
    with pytest.raises(ValueError):
        parse_kv("a=1; bogus")
''',
    ),
    CodingTask(
        name="ttl_cache",
        spec=(
            "class TTLCache:\n"
            "A minimal in-memory key/value cache with per-entry TTL, using only the stdlib.\n"
            "TTLCache(capacity: int) raises ValueError if capacity < 1.\n"
            "set(key: str, value: object, ttl_seconds: float) stores the value; ttl_seconds\n"
            "must be > 0, else ValueError. Evicts the least-recently-SET entry when over capacity.\n"
            "get(key: str) returns the value if present and not expired, else None.\n"
            "Expiry is evaluated lazily on get (no background timers).\n"
            "Use time.monotonic() for expiry math so tests can monkeypatch it."
        ),
        solution_filename="solution.py",
        test_filename="tests/test_ttl_cache.py",
        test_source='''import solution


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now


def make_cache(capacity, clock):
    c = solution.TTLCache(capacity)
    c._clock = clock  # implementation detail: read via module-level time.monotonic binding
    return c, clock


def test_set_and_get(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(solution.time, "monotonic", clock.monotonic)
    c = solution.TTLCache(2)
    c.set("a", 1, 10)
    assert c.get("a") == 1


def test_expiry(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(solution.time, "monotonic", clock.monotonic)
    c = solution.TTLCache(2)
    c.set("a", 1, 5)
    clock.now = 6.0
    assert c.get("a") is None


def test_capacity_evicts_oldest_set(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(solution.time, "monotonic", clock.monotonic)
    c = solution.TTLCache(2)
    c.set("a", 1, 100)
    c.set("b", 2, 100)
    c.set("c", 3, 100)  # evicts 'a'
    assert c.get("a") is None
    assert c.get("c") == 3


def test_invalid_capacity():
    import pytest
    with pytest.raises(ValueError):
        solution.TTLCache(0)


def test_invalid_ttl(monkeypatch):
    import pytest
    clock = FakeClock()
    monkeypatch.setattr(solution.time, "monotonic", clock.monotonic)
    c = solution.TTLCache(1)
    with pytest.raises(ValueError):
        c.set("a", 1, 0)
''',
    ),
]

# ---------------------------------------------------------------------------
# Callers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0


# A caller takes the full message list (system included as a message, harness-style)
# and returns (assistant_text, Usage).
Caller = Callable[..., tuple[str, Usage]]


def direct_caller(*, base_url: str, api_key: str, model: str,
                  upstream: str = "zen") -> Caller:
    """Baseline: raw Anthropic call with NO cache_control marker.

    Sends the same `User-Agent` as the bench's Zen client (Cloudflare WAF
    blocks urllib's default) — the ONLY difference vs the proxy arm is the
    absence of cache markers/ordering, which is the point of the A/B.
    """
    def call(messages: list[dict], *, max_tokens: int = 2048) -> tuple[str, Usage]:
        import os as _os

        system_msgs = [m for m in messages if m["role"] == "system"]
        convo = [m for m in messages if m["role"] != "system"]
        payload: dict[str, Any] = {
            "model": model, "messages": convo, "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if system_msgs:
            payload["system"] = "\n\n".join(str(m.get("content", "")) for m in system_msgs)
        req = urllib.request.Request(
            messages_url(base_url, upstream), data=json.dumps(payload).encode(),
            method="POST",
            headers={"Content-Type": "application/json", "x-api-key": api_key,
                     "anthropic-version": "2023-06-01",
                     "User-Agent": _os.environ.get("ZEN_USER_AGENT", "opencode-cli/0.5.0")},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            raw = json.loads(resp.read().decode())
        text = "".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text")
        u = raw.get("usage", {})
        return text, Usage(
            input_tokens=u.get("input_tokens", 0), output_tokens=u.get("output_tokens", 0),
            cache_read_tokens=u.get("cache_read_input_tokens", 0),
            cache_creation_tokens=u.get("cache_creation_input_tokens", 0),
        )
    return call


def proxy_caller(*, port: int = DEFAULT_PORT, model: str = "default") -> Caller:
    """Tool-under-test: same harness-shaped request through contextops proxy.

    `model="default"` exercises the proxy's model fallback (harnesses often
    omit or placeholder the model; the proxy substitutes its configured
    default) — pass a real model to pin one.
    """
    def call(messages: list[dict], *, max_tokens: int = 2048) -> tuple[str, Usage]:
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens,
                   "temperature": 0.0}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/messages", data=json.dumps(payload).encode(),
            method="POST", headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp:
            raw = json.loads(resp.read().decode())
        text = "".join(b.get("text", "") for b in raw.get("content", []) if b.get("type") == "text")
        u = raw.get("usage", {})
        return text, Usage(
            input_tokens=u.get("input_tokens", 0), output_tokens=u.get("output_tokens", 0),
            cache_read_tokens=u.get("cache_read_input_tokens", 0),
            cache_creation_tokens=u.get("cache_creation_input_tokens", 0),
        )
    return call


# ---------------------------------------------------------------------------
# Task loop
# ---------------------------------------------------------------------------


_CODE_RE = re.compile(r"```python\s*\n(.*?)```", re.DOTALL)


def extract_code(text: str) -> str:
    m = _CODE_RE.search(text)
    return m.group(1).strip() if m else text.strip()


@dataclass
class TaskRunResult:
    task: str
    arm: str
    gate_passed: bool
    iterations: int
    wall_s: float
    calls: int
    usage: Usage = field(default_factory=Usage)
    cost_usd: float = 0.0
    final_output_tail: str = ""


def run_task(task: CodingTask, caller: Caller, *, arm: str,
             workdir: Path, max_iters: int = MAX_ITERS) -> TaskRunResult:
    (workdir / "tests").mkdir(parents=True, exist_ok=True)
    (workdir / task.test_filename).write_text(task.test_source)
    (workdir / "__init__.py").touch()

    # Harness-shaped message list: system NOT first (generic harnesses put it
    # wherever) — the proxy's job is to hoist it; the direct arm sends it as-is.
    messages: list[dict] = [
        {"role": "user", "content": f"Implement this specification in {task.solution_filename}:\n\n{task.spec}"},
        {"role": "system", "content": SYSTEM_PROMPT_FULL},
    ]

    t0 = time.time()
    usage_total = Usage()
    calls = 0
    gate_passed = False
    output_tail = ""
    iters = 0

    for iters in range(1, max_iters + 1):
        text, usage = caller(messages, max_tokens=2048)
        calls += 1
        usage_total = Usage(
            input_tokens=usage_total.input_tokens + usage.input_tokens,
            output_tokens=usage_total.output_tokens + usage.output_tokens,
            cache_read_tokens=usage_total.cache_read_tokens + usage.cache_read_tokens,
            cache_creation_tokens=usage_total.cache_creation_tokens + usage.cache_creation_tokens,
        )
        messages.append({"role": "assistant", "content": text})
        code = extract_code(text)
        (workdir / task.solution_filename).write_text(code + "\n")

        proc = subprocess.run(
            [sys.executable, "-m", "pytest", task.test_filename, "-x", "-q"],
            cwd=workdir, capture_output=True, text=True, timeout=120,
        check=False,
        )
        output_tail = (proc.stdout + proc.stderr).strip()[-600:]
        if proc.returncode == 0:
            gate_passed = True
            break
        messages.append({"role": "user", "content":
                         f"pytest failed with:\n\n{proc.stdout[-1500:]}\n\n"
                         "Fix the implementation. Respond with one complete ```python code block."})

    wall = time.time() - t0

    # Review pass: real harnesses make more than one call per task (summary,
    # self-review, commit message, ...). A second call over the full
    # conversation exercises within-session caching on a long stable prefix —
    # without it, single-iteration tasks would never cache mid-task.
    if gate_passed:
        messages.append({"role": "user", "content":
                         "The tests pass. In 2-3 sentences, summarize what your "
                         "implementation does and which edge case you found most "
                         "subtle. Plain text, no code block."})
        try:
            text, usage = caller(messages, max_tokens=512)
            calls += 1
            usage_total = Usage(
                input_tokens=usage_total.input_tokens + usage.input_tokens,
                output_tokens=usage_total.output_tokens + usage.output_tokens,
                cache_read_tokens=usage_total.cache_read_tokens + usage.cache_read_tokens,
                cache_creation_tokens=usage_total.cache_creation_tokens
                + usage.cache_creation_tokens,
            )
        except Exception:  # noqa: BLE001, S110 — review is telemetry, not a gate
            pass

    cost = estimate_cost_usd(
        model="claude-haiku-4-5",  # pricing anchor for both arms (same model class)
        input_tokens=usage_total.input_tokens, output_tokens=usage_total.output_tokens,
        cache_read_tokens=usage_total.cache_read_tokens,
        cache_creation_tokens=usage_total.cache_creation_tokens,
    )
    return TaskRunResult(
        task=task.name, arm=arm, gate_passed=gate_passed, iterations=iters,
        wall_s=round(wall, 2), calls=calls, usage=usage_total, cost_usd=cost,
        final_output_tail=output_tail[-200:],
    )


def compare_arms(results: list[TaskRunResult]) -> str:
    """Render the A/B comparison as markdown."""
    lines = [
        "| Task | Arm | Gate | Iters | Wall (s) | Calls | In tok | Cached | Cost |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(results, key=lambda r: (r.task, r.arm != "proxy")):
        lines.append(
            f"| {r.task} | {r.arm} | {'✅ pass' if r.gate_passed else '❌ FAIL'} | "
            f"{r.iterations} | {r.wall_s:.1f} | {r.calls} | "
            f"{r.usage.input_tokens:,} | {r.usage.cache_read_tokens:,} | ${r.cost_usd:.5f} |"
        )
    direct = [r for r in results if r.arm == "direct"]
    proxy_r = [r for r in results if r.arm == "proxy"]
    if direct and proxy_r:
        d_cost = sum(r.cost_usd for r in direct)
        p_cost = sum(r.cost_usd for r in proxy_r)
        d_wall = sum(r.wall_s for r in direct)
        p_wall = sum(r.wall_s for r in proxy_r)
        d_gate = all(r.gate_passed for r in direct)
        p_gate = all(r.gate_passed for r in proxy_r)
        d_cached = sum(r.usage.cache_read_tokens for r in direct)
        p_cached = sum(r.usage.cache_read_tokens for r in proxy_r)
        lines += ["", "### Totals", ""]
        lines.append("| Arm | Gate (all tasks) | Wall total | Cached tokens | Cost total |")
        lines.append("|---|---|---|---|---|")
        lines.append(f"| direct | {'✅' if d_gate else '❌'} | {d_wall:.1f}s | {d_cached:,} | ${d_cost:.5f} |")
        lines.append(f"| proxy (ContextOps) | {'✅' if p_gate else '❌'} | {p_wall:.1f}s | {p_cached:,} | ${p_cost:.5f} |")
        if d_cost > 0:
            lines.append("")
            lines.append(
                f"**Cost Δ: {100 * (p_cost - d_cost) / d_cost:+.1f}%** · "
                f"**Wall Δ: {100 * (p_wall - d_wall) / max(d_wall, 0.01):+.1f}%** · "
                f"Quality gates identical: {d_gate == p_gate}"
            )
    return "\n".join(lines)
