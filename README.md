# ContextOps

[![CI](https://github.com/QuickLeopard/contextops/actions/workflows/ci.yml/badge.svg)](https://github.com/QuickLeopard/contextops/actions)
[![PyPI](https://img.shields.io/pypi/v/contextops-tool.svg)](https://pypi.org/project/contextops-tool/)
[![Python](https://img.shields.io/pypi/pyversions/contextops-tool.svg)](https://pypi.org/project/contextops-tool/)
[![Dashboard](https://img.shields.io/badge/dashboard-live-success)](https://quickleopard.github.io/contextops/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**Cache-aware prompt structure optimizer + LLM-as-judge eval + local cost/usage logger.**

Stop paying for the same tokens twice. ContextOps reorders your prompt
sections so stable content (system prompt, tools) sits at the top — and
variable content (query, history) sits at the bottom — maximizing cache
hit rate on Anthropic / OpenAI / DeepSeek / any provider that does
prefix caching.

No cloud, no SaaS, no SDK lock-in. Just `pip install contextops-tool` and go.

---

## ⚡ Quickstart

```bash
pip install contextops-tool
```

```python
from contextops import optimize, Prompt

p = Prompt(
    query="What's the weather in Berlin?",
    history=[{"role": "user", "content": "Hi!"}],
    documents="Berlin weather API docs...",
    system="You are a helpful weather assistant.",
    tools='[{"name": "get_weather"}]',
    model="gpt-4o",
)

result = optimize(p)
print(result.diff())                            # history → documents → ... → query
print(f"Cache hit: {result.estimated_cache_hit_rate:.1%}")
print(f"Saves ~${result.estimated_cost_savings_usd:.4f} per 1k calls")
```

Output:

```
Section order: history → documents → ... → system → ... → query
Cache hit: 71.0%
Saves ~$0.1006 per 1k calls
```

That's it. Same prompt, same tokens. The numbers above are the built-in
*estimator* — what you actually save depends on your workload. See
[Measured results](#-measured-results-real-api-runs) for real numbers from
real API runs, and [When this doesn't help](#-when-this-doesnt-help) for
the cases where reordering saves nothing (or costs more).

---

## 🤔 Why?

LLM providers (Anthropic, OpenAI, DeepSeek, Google) cache the **prefix**
of your prompt. If the prefix is stable across calls, you pay 10% of the
cached-token price instead of the full price.

The trick: keep the prefix stable by **putting variable content (query,
history) at the end**.

ContextOps knows the canonical ordering by stability:

```
system → tools → role → context → documents → history → query
  ↑ stable                                                ↑ variable
```

Impact is workload-dependent. The optimizer's built-in estimator uses
conservative empirical constants (~5% baseline / ~78% optimized hit rate)
— useful for relative comparisons, but they are *estimates*. For measured
numbers from real API runs, see below.

## 📊 Measured results (real API runs)

Paired baseline-vs-optimized runs through real provider APIs
(n=30–50 calls per arm, raw data in [`bench/results/`](bench/results/),
visualized in the auto-generated
dashboard — **live at [quickleopard.github.io/contextops](https://quickleopard.github.io/contextops/)**,
source at [`docs/dashboard/index.html`](docs/dashboard/index.html)):

| Provider run | Cache hit rate | Cost per call Δ | Statistically verified? |
|---|---|---|---|
| OpenCode Zen (Anthropic pass-through) · Claude Haiku 4.5 | 0% → **94.6%** | **−87.5%**¹ | ✅ (n=50, 95% CI excludes zero) |
| OpenCode Zen (Anthropic pass-through) · Claude Sonnet 4.6 | 0% → **86.9%** | **−90.2%**¹ | ✅ (n=50, 95% CI excludes zero) |
| OpenAI direct · gpt-4o-mini | 0% → **39.4%** | **−78.9%**¹ | ✅ (95% CI excludes zero) |
| Gemini direct · 2.5 Flash | 0% → 5.5% | −5.0%² | ❌ not significant |

¹ Median paired per-call effect (`effect_size_pct` in the summary JSON) —
the same statistic the dashboard displays.
² Older summary format without per-call pairing — plain mean cost ratio.

Read this table honestly:

- **When caching engages, the savings are large and real** — 78–90% cost
  reductions with bootstrap confidence intervals that exclude zero.
- **It doesn't always engage.** The Gemini run shows a partial-engagement
  case (5.5% hits, no significant cost delta). Earlier direct-Anthropic
  runs fared worse — 0% hits, and one run *paid +70% more* per call from
  the cache-write surcharge — because the bench preset rotated the cache
  key and sat below Haiku's 2048-token cache minimum. Those runs are
  superseded (see [git history](https://github.com/QuickLeopard/contextops)
  and the [postmortem](docs/POSTMORTEM_realistic_cache.md)); with the
  fixed preset, Anthropic caching engages at 87–95%.
- Every run is gated: the dashboard only marks a result "verified" when
  n ≥ 20, the error rate is ≤ 15%, and the 95% CI on the cost delta
  excludes zero. Unverified runs stay visible — we don't hide them.

### Coding-harness A/B: real tasks through the proxy (2026-12-09)

The strongest evidence isn't synthetic: three small coding tasks ("implement
X so the pytest gate passes"), each run twice — once against the provider
directly (no cache markers, as many harnesses call the API today), once
through `contextops proxy` — with `claude-haiku-4-5` via Zen:

| Task | direct gate | proxy gate | direct cost | proxy cost |
|---|---|---|---|---|
| chunk_text | ✅ pass | ✅ pass | $0.01296 | $0.01006 |
| parse_kv | ✅ pass | ✅ pass | $0.01282 | $0.00481 |
| ttl_cache | ✅ pass | ✅ pass | $0.01364 | $0.00563 |
| **Total** | **3/3 pass** | **3/3 pass** | **$0.03942** | **$0.02051 (−48%)** |

Wall-clock parity (15.9s → 15.7s), 22,245 tokens served from cache in the
proxy arm vs 0 direct, and **identical quality gates in both arms** — the
tool changed cost, never answers. Reproduce: `python -m contextops_bench
coding --provider zen --model claude-haiku-4-5 --via both`. The same run
also produced a measured correction to the documented cache minimums (see
"When this doesn't help" #1).

### RAG Curator on real retrieval noise (HotpotQA)

The curator is also validated on **real data**, not just the synthetic
generator: 50 HotpotQA (distractor) questions — each with 2 gold
"supporting fact" paragraphs and ~8 adversarially-similar distractors —
with real TF-IDF similarities (fetch + reproduce:
[`scripts/fetch_hotpotqa.py`](scripts/fetch_hotpotqa.py), dataset:
[`bench/data/hotpotqa_sample.json`](bench/data/hotpotqa_sample.json)).
Run: `claude-haiku-4-5` via Zen, self-judged, similarity-only weights,
threshold 0.10.

| Metric | Raw (all chunks) | Curated | Delta |
|---|---|---|---|
| Prompt tokens / call | 1,566 | 1,091 | **−30%** |
| Cost / call | $0.00206 | $0.00157 | **−24%** |
| Context precision | 18.4% | 25.6% | +7.2 pt |
| Judge: relevance | 0.757 | 0.710 | −0.047 (not significant) |
| Judge: completeness | 0.845 | 0.621 | **−0.224 (significant)** |

Read this one honestly too: on adversarial multi-hop retrieval, aggressive
similarity-only curation cut cost 24% but **measurably hurt completeness**
— at threshold 0.10 the curator kept 77% of gold paragraphs while dropping
33% of distractors, and HotpotQA questions need *both* gold paragraphs to
answer fully. That's the real precision/recall tradeoff of chunk filtering
(HotpotQA distractors are designed to be lexically close to gold — the
hard case, mirroring the synthetic `adversarial_noise` style).

**Follow-up (v0.5 selection improvements):** that measured weakness
motivated three new `CuratorConfig` knobs — `min_chunks` (a floor that
backfills the best below-threshold chunks), `threshold_mode="relative"`
(cutoff as a fraction of the *best* chunk's score — robust to any
retriever's score scale), and `selection="mmr"` (Maximal Marginal
Relevance: diversity-aware ordering so a `max_chunks` cap keeps a diverse
set instead of near-identical top-scorers). Deterministically, MMR raised
the fraction of items keeping **all** their gold paragraphs from 24% → 34%
at the same cap. Re-running the same bench with the new knobs:

| Config | Tokens Δ | Cost Δ | Relevance Δ | Completeness Δ |
|---|---|---|---|---|
| v1: absolute t=0.10 | −30% | −24% | −0.047 (n.s.) | **−0.224 (significant)** |
| v2 recall: relative 0.4 + min_chunks 3 | −16% | −13% | +0.023 (n.s.) | −0.062 (n.s.) — **regression eliminated** |
| v2 budget: relative 0.5 + min_chunks 3 + MMR + cap 4 | −57% | −42% | −0.188 (significant) | −0.304 (significant) |

The honest takeaways: (1) the v2 "recall" config achieves **statistical
quality parity** while still cutting cost — the completeness regression is
gone; (2) an aggressive 4-chunk cap on multi-hop data damages quality no
matter how cleverly you select — the harness flags it as verified-harmful,
which is exactly what it's for. Pick your point on the curve per workload
and measure it: `scripts/fetch_hotpotqa.py --offline` prints the
threshold-tradeoff table on real data in seconds, no LLM required.

## ⚠️ When this doesn't help

Prefix caching is not free money. Reordering won't save you anything —
and on some providers can *cost* you — when:

1. **Your prompt is below the provider's cache minimum.** Anthropic
   requires ≥1024 tokens (≥2048 for Haiku) in the cached prefix; OpenAI
   requires ≥1024. A 300-token prompt never caches, no matter the order.
   **Measured addendum (2026-12-09, OpenCode Zen + Haiku):** the real
   threshold on that path is **~4096 tokens** — probes at 2260/3260/4010
tokens never cached, 4102+ did. If your Zen caching silently does
nothing, measure your actual threshold with `python -m contextops_bench`
and pad or trim accordingly.
2. **Your "stable" prefix isn't actually byte-identical across calls.**
   Timestamps, request IDs, randomized few-shot examples, or a rotating
   `role` string in the prefix invalidate the cache every call. We know —
   [our own bench had this bug](docs/POSTMORTEM_realistic_cache.md).
3. **Calls are too far apart.** Anthropic's ephemeral cache TTL is ~5
   minutes. A nightly batch job gets zero hits.
4. **Your hit rate is below the surcharge break-even (Anthropic).**
   Anthropic charges **1.25×** for cache *writes* and 0.1× for cache
   *reads*, so the expected cost multiplier is
   `1.25·(1 − h) + 0.1·h`, which only beats 1.0 when **hit rate h > ~22%**.
   Below that, adding cache markers makes you *more* expensive than no
   caching at all — that's what an earlier direct-Anthropic run in this
   repo hit exactly: 18.8% hit rate, **+70% cost per call** (since
   superseded — see [git history](https://github.com/QuickLeopard/contextops)
   and the [postmortem](docs/POSTMORTEM_realistic_cache.md)). OpenAI (50%
   read discount) and Gemini (90% read discount) cache
   automatically with no write surcharge, so the worst case there is $0
   saved, never negative.
5. **You only make each call once.** Caching rewards repetition across
   calls. If every prompt is unique (one-off batch generation), there is
   no prefix to reuse.

The flip side: on providers with automatic caching and no write surcharge,
reordering is strictly downside-free — same tokens, same content, and the
worst case is "no savings". To know which regime *you're* in, measure:
run `contextops doctor` after logging some traffic (one-line SDK patch —
it tells you your hit rate, whether caching ever engaged, and what the
missed cache is costing you), run `python -m contextops_bench` against
your provider, or feed your observed rates back into the estimator with
`contextops calibrate` (see [Usage §5](#5-calibrate-the-estimator-from-your-own-logs)).

---

## 🧰 What's in the box

| Feature | Description |
|---|---|
| **Cache-aware reordering** | Moves stable sections to the top, variable to the bottom. Same total tokens, much higher cache hit rate. |
| **Token counting** | tiktoken-based, model-aware (`gpt-4o`, `claude-*`, `qwen*`, fallback to `cl100k_base`). |
| **Cost estimation** | Per-model pricing baked in; estimates $/1k calls before vs after reorder. |
| **LLM-as-judge eval** | Built-in metrics: `faithfulness`, `relevance`, `completeness`, `conciseness`, `safety`, `format_compliance`. |
| **A/B testing** | Run two prompts over a golden dataset, get structural + quality deltas. |
| **Local SQLite logger** | Every LLM call goes to `~/.contextops/calls.db`. Zero cloud. |
| **Dataset loaders** | `.json`, `.jsonl`, `.csv` golden QA datasets. |
| **RAG Curator** | Multi-signal filtering (similarity + recency + trust + dedup) of retrieved chunks before they reach the optimizer. |
| **Rich CLI** | `optimize / doctor / calibrate / curate / stats / recent / audit / compare / eval / reset` with tables and progress bars. |
| **Cache-health doctor** | `contextops doctor` diagnoses your logged traffic: per-model hit rates, below-minimum prompts, and an estimated $ overspend — diagnosis before integration. |
| **Estimator calibration** | `contextops calibrate` replaces the built-in hit-rate estimate with the rate *observed* in your own call log (token-weighted, per model, refuses below 20 calls). |
| **LiteLLM auto-log (opt)** | One line to auto-log every litellm call. `pip install "contextops[integrations]"` |
| **OpenAI SDK patch (opt)** | One line to reorder + log every `openai.OpenAI().chat.completions.create` call. |
| **Anthropic SDK patch** | One line to hoist system prompts, apply `cache_control`, and log every `anthropic.Anthropic().messages.create` call. |
| **Local proxy mode** | `contextops proxy` — an Anthropic/OpenAI-compatible endpoint any harness can point its base URL at (Pi `models.json`, OpenCode config, `*_BASE_URL` env vars): reordering + cache markers + logging with zero code changes in the tool. |
| **Caching canary** | Weekly automated probe (`.github/workflows/cache-monitor.yml`) that re-verifies provider caching behavior against stored state and files an issue if it silently changes. Recipes: [`docs/recipes.md`](docs/recipes.md). |
| **Public benchmark dashboard** | Auto-generated HTML dashboard from `bench/results/*.summary.json` (cache/cost) and `*.curator_summary.json` (RAG curator: token/quality impact). Published at **https://quickleopard.github.io/contextops/** (see [Dashboard hosting](#-dashboard-hosting)). |
| **Access-aware context + audit trail** | Tag prompt sections with required roles, redact before reordering, and log inclusion/redaction decisions to local SQLite (hashes only). |
| **Bench harness** | 1000+ prompts through Ollama, LM Studio, vLLM, TGI, OpenRouter, or direct APIs (Anthropic / OpenAI / Gemini / OpenCode-ZEN). |

---

## 📦 Install

```bash
# Core (optimizer + logger + eval + CLI)
pip install contextops-tool

# With LiteLLM auto-callback for real LLM logging
pip install "contextops-tool[integrations]"

# With dev tooling (pytest, ruff, mypy)
pip install "contextops-tool[dev]"

# Everything
pip install "contextops-tool[all]"
```

From source:

```bash
git clone https://github.com/QuickLeopard/contextops.git
cd contextops
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,integrations]"
pytest                                          # 350+ tests
python -m contextops_bench smoke               # offline smoke
```

Requires **Python 3.10+**.

### macOS / Linux gotcha: `python` not found

If you see `zsh: command not found: python`, use `python3` instead. Or install
Python 3.12 via Homebrew and add it to PATH:

```bash
brew install python@3.12
export PATH="/opt/homebrew/opt/python@3.12/bin:$PATH"
python --version   # should print 3.12.x
```

If you want a fully automated setup, run the bootstrap script after cloning:

```bash
git clone https://github.com/QuickLeopard/contextops.git
cd contextops
./scripts/bootstrap.sh   # installs Python, creates venv, runs tests + smoke
```

### No `python -m venv`?

Some Linux distros ship Python without `venv`:

```bash
# Debian / Ubuntu
sudo apt install python3.12-venv

# Fedora
sudo dnf install python3.12-venv

# Or use virtualenv instead
pip install virtualenv
virtualenv .venv
```

---

## 📖 Usage

### 1. Optimize a prompt (Python)

```python
from contextops import optimize, Prompt

p = Prompt(
    query="What's the weather in Berlin?",
    documents="API docs...",
    system="You are a helpful weather assistant.",
    tools="[]",
    model="gpt-4o",
)

result = optimize(p)
print(result.diff())                  # before → after
print(result.optimized_sections)      # [(Section, content), ...]
```

### 2. Compare two prompts (Python)

```python
from contextops.eval import compare

report = compare(baseline=bad_prompt, optimized=good_prompt)
print(report["delta"])
# {"tokens": 0, "cache_hit_rate": 0.65, "cost_savings_per_1k_usd": 4.21}
```

### 3. A/B eval with LLM-as-judge

```python
from contextops import evaluate_ab, load_dataset, Prompt, LiteLLMJudge

dataset = load_dataset("evals/sample_dataset.jsonl")

baseline = Prompt(system="...", query="", documents="{ctx}", model="gpt-4o-mini")
optimized = Prompt(system="...", documents="{ctx}", query="", model="gpt-4o-mini")

def my_llm(prompt_str: str) -> str:
    return call_my_llm(prompt_str)

report = evaluate_ab(
    baseline, optimized,
    run_fn=my_llm,
    dataset=dataset,
    metrics=["faithfulness", "relevance", "completeness"],
    judge=LiteLLMJudge(),
    on_render=lambda p, item: p.system.replace("{ctx}", item.context),
)

print(report["structural"])   # tokens / cache / cost deltas
print(report["quality"])      # per-metric judge deltas
```

### 4. RAG Curator — filter retrieved chunks before they hit the optimizer

```python
from contextops.curator import DocumentChunk, CuratorConfig, curate
from contextops.models import Prompt

# Your retriever's top-K results — you supply `similarity`, curator doesn't
# force a specific vector DB or embedding model.
chunks = [
    DocumentChunk(text="Berlin's average July temp is 19°C.", similarity=0.91),
    DocumentChunk(text="Unrelated: Berlin Wall fell in 1989.", similarity=0.42),
    DocumentChunk(text="Berlin's average July temp is 19°C.", similarity=0.88),  # near-dup
]

config = CuratorConfig(threshold=0.6, dedup_threshold=0.9)
result = curate(chunks, config)

for chunk, reason in result.dropped:
    print(f"dropped ({reason}): {chunk.text[:40]}")

# Build a Prompt straight from curated chunks — `documents` is the join of
# `result.kept`; optimize()/reorder() need zero changes.
prompt = Prompt.from_chunks(chunks, config, query="What's the weather in Berlin?")
```

Deterministic "context precision" (did the LLM actually use what you kept?)
is available without an extra LLM call, and plugs straight into `evaluate()`:

```python
from contextops.eval import evaluate

report = evaluate(
    prompt, run_fn=my_llm, dataset=dataset, metrics=["relevance"],
    curated_chunks=[result.kept] * len(dataset),  # one list per dataset row
)
print(report["aggregate"]["context_precision"])
```

### 5. Calibrate the estimator from your own logs

The optimizer's built-in hit-rate constants (~5% baseline / ~78% optimized)
are estimates. Once you've logged some real traffic (via the OpenAI SDK
patch or LiteLLM callback), replace them with what your workload actually
achieves:

```bash
contextops calibrate            # observed hit rate per model, vs the default estimate
contextops calibrate --json     # machine-readable
```

```python
from contextops import optimize
from contextops.calibrate import calibrate

result = calibrate("gpt-4o")          # reads ~/.contextops/calls.db
optimize(p, config=result.config)     # estimates now anchored to your data

if not result.calibrated:             # <20 logged calls for this model →
    ...                               # default config returned unchanged
```

Calibration scales the estimator's section bonuses so a fully
cache-friendly prompt estimates ≈ your observed rate — and if your
observed rate is *worse* than the built-in baseline, the estimator
honestly says so instead of promising savings you won't get.

### 6. CLI

```bash
# Optimize a prompt inline
contextops optimize \
    --system "You are a weather assistant." \
    --query "What's the weather in Berlin?" \
    --documents "API docs..." \
    --model gpt-4o

# Load a prompt from a JSON file
contextops optimize --from-json my_prompt.json

# Filter retrieved RAG chunks before optimizing
contextops curate --chunks retrieved_chunks.json --threshold 0.6

# Tune the threshold against labeled chunks (metadata.is_supporting)
contextops curate --chunks labeled_chunks.json --tune --target-recall 0.85

# Side-by-side comparison
contextops compare baseline.json optimized.json

# A/B eval with offline echo judge
contextops eval \
    --baseline evals/baseline_prompt.json \
    --optimized evals/optimized_prompt.json \
    --dataset evals/sample_dataset.jsonl \
    --metrics relevance,completeness,faithfulness \
    --echo --run-fn echo \
    --output report.json

# Real LLM-as-judge
pip install "contextops[integrations]"
contextops eval \
    --baseline evals/baseline_prompt.json \
    --dataset evals/sample_dataset.jsonl \
    --judge-model gpt-4o-mini \
    --metrics relevance,completeness,faithfulness,conciseness

# Local call stats
contextops stats
contextops recent --limit 50

# Reset the local database
contextops reset
```

### 7. Auto-log every LiteLLM call

```python
from contextops.integrations import install_callback
install_callback()

import litellm
litellm.completion(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
# → automatically logged to ~/.contextops/calls.db
```

### 8. Patch the OpenAI SDK for automatic reorder + logging

```python
import openai
from contextops.integrations.openai import patch

client = openai.OpenAI()
patch(client)

# Every completion is reordered so system/tool content is first,
# then logged to ~/.contextops/calls.db.
client.chat.completions.create(
    model="gpt-4o",
    messages=[
        {"role": "user", "content": "Hello!"},
        {"role": "system", "content": "You are helpful."},
    ],
)
```

To unpatch:

```python
from contextops.integrations.openai import unpatch
unpatch(client)
```

### 8b. Patch the Anthropic SDK for automatic cache-marking + logging

The Anthropic equivalent — native API users don't need the proxy:

```python
import anthropic
from contextops.integrations.anthropic import patch

client = anthropic.Anthropic()
patch(client)

# Generic harnesses often append system last — the patch hoists it into
# the top-level `system` field and applies `cache_control` (the switch
# Anthropic requires before prompt caching can engage).
client.messages.create(
    model="claude-haiku-4-5",
    max_tokens=512,
    messages=[
        {"role": "user", "content": "What's the weather in Berlin?"},
        {"role": "system", "content": "You are a weather assistant."},
    ],
)
# Logged with TRUE prompt volume (input + cache_read + cache_creation),
# so `contextops doctor` / `calibrate` see your real cache hit rate.
```

Tool-use conversations (`tool_use` / `tool_result` blocks) are passed
through verbatim — never flattened into text. Unpatch with
`from contextops.integrations.anthropic import unpatch; unpatch(client)`.
Scope: synchronous non-streaming `messages.create` (matching the OpenAI
patch).

### 9. Proxy mode — point any harness at ContextOps (no code changes)

`contextops proxy` runs a local Anthropic/OpenAI-compatible endpoint that
reorders prompts, applies cache markers, and logs every call:

```bash
contextops proxy --upstream zen --model claude-haiku-4-5 --port 8377
```

Then point your tool's custom provider at it. Pi (`~/.pi/agent/models.json`):

```json
{
  "providers": {
    "contextops": {
      "baseUrl": "http://127.0.0.1:8377",
      "api": "anthropic-messages",
      "models": [{ "id": "claude-haiku-4-5", "name": "Haiku via ContextOps" }]
    }
  }
}
```

OpenCode and anything reading `ANTHROPIC_BASE_URL`/`OPENAI_BASE_URL` work
the same way. The proxy hoists system prompts out of harness-shaped message
lists into the cache-marked top-level `system` field, forwards responses
untouched (streaming included), and writes usage to the local log — so
`contextops doctor` and `contextops calibrate` see your real harness
traffic. The endpoint also speaks a chat-only OpenAI shape (`/v1/chat/completions`)
for `api: "openai-completions"` providers.

**Verified live with Pi (2026-12-09):** the exact `models.json` above, one
real task (*"implement md2html per SPEC.md until the 12-test pytest gate
passes"*, claude-haiku-4-5 via Zen) — Pi iterated to green through the
proxy, serving **59.4% of 149k prompt tokens from cache** and cutting the
session's cost **−35%** vs uncached, with zero changes to Pi. The proxy
ignores the caller's API key (it authenticates upstream with its own), so
the harness needs no real credential.

Watch the full session (Pi runs two real tasks through the proxy; 19/19
tests green, doctor reports **64.4% cache hit rate** on the live traffic):

![ContextOps proxy: Pi live demo](docs/demo/pi_proxy_demo.gif)

Reproduce or re-record: `bash scripts/demo/pi_proxy_demo.sh`
(raw cast: [`docs/demo/pi_proxy_demo.cast`](docs/demo/pi_proxy_demo.cast))

Recipes for other tools (OpenCode, LangChain, raw Anthropic SDK, LiteLLM) —
all smoke-tested live: [`docs/recipes.md`](docs/recipes.md).

---

## 🆚 Comparison

Full page (with "when to use *them* instead"): [`docs/comparison.md`](docs/comparison.md).

| Tool | What it does | Where ContextOps is different |
|---|---|---|
| **DSPy** | Auto-rewrites prompt *text* using a dataset | We **reorder sections** — no dataset, no model rewrite |
| **RAGAS / DeepEval** | Evaluate answer quality via LLM-judge | We measure **structure + cost**, complementary not competing |
| **Langfuse** | Cloud LLM observability | We stay **local-first**: SQLite, no signup |
| **prompt-cache / token-optimizer** | Cache responses, compress tokens | We focus on **provider cache** (Anthropic / OpenAI), not response cache |
| **vaibkumr/prompt-optimizer** | Compress text (LLMLingua-style) | We **reorder**, never change tokens or text |

---

## 🧪 Bench harness

1000+ prompts through Ollama, LM Studio, vLLM, TGI, OpenRouter, or direct APIs:

```bash
# Smoke (10 prompts, <30s, no LLM, for CI)
python -m contextops_bench smoke

# Local (100 prompts via Ollama)
python -m contextops_bench local --provider ollama --model llama3.1:8b --n 100

# Self-hosted inference servers (vLLM / TGI) — token/latency only, no cost/cache
python -m contextops_bench local --provider vllm --model llama-3.1-8b --n 100
python -m contextops_bench local --provider tgi --n 100

# Cloud via OpenRouter, multi-model, parallel
export OPENROUTER_API_KEY=sk-or-v1-...
python -m contextops_bench cloud --provider openrouter \
    --model openai/gpt-4o-mini,anthropic/claude-3.5-haiku,meta-llama/llama-3.1-8b-instruct \
    --n 1000 --parallel 4

# Direct APIs (bypasses OpenRouter translation — definitive cache signal).
# Pick the provider that matches your target's cache mechanics:
export ZEN_API_KEY=...            # or ANTHROPIC_API_KEY / OPENAI_API_KEY / GOOGLE_API_KEY
python -m contextops_bench cloud --provider direct_anthropic \
    --model claude-sonnet-4-6 --preset-agent realistic --n 30   # explicit cache_control markers
python -m contextops_bench cloud --provider direct_openai \
    --model gpt-4o-mini --preset-agent realistic --n 30          # automatic caching, 50% off
python -m contextops_bench cloud --provider direct_google \
    --model google/gemini-2.5-flash --preset-agent realistic --n 30  # implicit caching, 10% off

# RAG Curator bench: synthetic noisy-retrieval dataset, raw vs curated chunks,
# real LLM, measures token/cost savings AND answer-quality impact
# (judge metrics + deterministic context_precision), gated by a bootstrap-CI
# significance check on the quality deltas (n>=20 required to "verify").
# By default it self-judges using the SAME client/key as the model under
# test (no separate judge credential needed) — pass --judge-model to have
# a different model on the same provider judge instead. Offline smoke:
python -m contextops_bench curator --provider echo --echo-judge --n 20
# Real run (self-judged, real quality-gate CI):
python -m contextops_bench curator --provider ollama --model llama3.1:8b \
    --n 50 --noise-ratio 0.7 --metrics relevance,completeness
# --litellm-judge opts into a separate litellm-compatible judge credential
# instead of self-judging; --max-tokens controls answer length (default 200).

# --prompt-style diversifies the synthetic dataset beyond short fact Q&A:
# qa_short (default), long_document, code, structured, multilingual,
# multi_turn, adversarial_noise (see contextops_bench.curator_bench.PROMPT_STYLES).
python -m contextops_bench curator --provider echo --echo-judge --n 20 \
    --prompt-style adversarial_noise

# --embedder computes REAL cosine similarity (query vs chunk) instead of the
# default synthetic uniform-range similarity: 'tfidf' (offline, free) or
# 'openai' (requires OPENAI_API_KEY, costs a small amount per run).
# IMPORTANT: TF-IDF/embedding cosine similarity is on a much lower numeric
# scale than the default synthetic range (0.03-0.15 typical vs. 0.10-0.98) —
# lower --threshold/--dedup-threshold accordingly, or the default 0.6
# threshold will drop everything.
python -m contextops_bench curator --provider echo --echo-judge --n 20 \
    --embedder tfidf --threshold 0.05

# --dataset ingests real production data instead of generating synthetic
# data: a JSON file, list of {query, expected?, chunks:[{text,similarity,...}]}
# (same chunk schema as `contextops curate --chunks`). Mutually exclusive
# with --noise-ratio/--chunks-per-item/--dup-rate/--seed/--prompt-style/
# --embedder (real data already has its own similarity scores).
python -m contextops_bench curator --provider echo --echo-judge \
    --dataset my_production_export.json
```

**About `--preset-agent`:** the bench needs a stable system prompt + tool schema + role across all calls for cache hits to be non-zero. `--preset-agent realistic` pins all three. On cache-bearing providers (OpenRouter + the four `direct_*`), the bench auto-applies `realistic` if you don't pass a preset — with a loud warning explaining why. Use `--preset-agent none` to opt out and use randomized prompts.

Each run writes:

- `bench/results/<label>.csv` — every observation (prompt_id, model, tokens, cache hit, cost, latency, error, section order)
- `bench/results/<label>.summary.json` — aggregated stats with optimized vs baseline deltas
- `bench/results/<label>.curator_summary.json` (curator subcommand only) — raw vs curated stats, quality deltas, context precision

**Local/self-hosted providers (ollama, vllm, tgi, lmstudio):** cost is always
reported as $0.00, so the quality gate verifies them on statistically
significant *token-count* or *latency* deltas instead of cost. The summary
includes paired bootstrap CIs for both. If a local run still shows
"unverified", the optimized and baseline orderings produced no measurable
difference in tokens or latency for that model/prompt set.

**Troubleshooting cache reads showing 0?** Read [`docs/POSTMORTEM_realistic_cache.md`](docs/POSTMORTEM_realistic_cache.md) — it covers the realistic-preset cache key regression, why OpenRouter drops `cache_control` markers during translation, and why EchoClient (used in unit tests) hides the bug.

See [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md) for the formal pass criteria.

### 🌐 Dashboard hosting

The dashboard is a single self-contained HTML file (`docs/dashboard/index.html`),
regenerated by `.github/workflows/dashboard.yml` on every push to bench
results. To publish it publicly, enable GitHub Pages **once** in the repo:

1. GitHub repo → **Settings → Pages**.
2. **Source**: "Deploy from a branch".
3. **Branch**: `main`, **folder**: `/docs`, **Save**.

GitHub Pages rebuilds automatically on every push, so the dashboard stays
current with zero extra tooling. The page is then live at
**https://quickleopard.github.io/contextops/** — self-contained (no
external JS/CSS), safe for `Content-Security-Policy`-strict deployments.

---

## 🔐 Access control (v1.0 Track B, in progress)

Tag prompt sections with required roles and ContextOps will redact disallowed
content *before* optimizing or sending anything to the LLM:

```bash
contextops optimize \
  --context "Public company summary" \
  --documents "Q3 board deck financials" \
  --access-tags '{"documents": ["executive"]}' \
  --principal-role support
```

Because `support` lacks the `executive` role, the `documents` section is dropped,
the prompt is optimized without it, and the decision is written to the local
SQLite audit log (`access_audit` table) with a content hash only — never the raw
text.

Then run `contextops audit` to inspect the decisions, or `contextops audit --principal alice` to filter by caller.

For library use, see `contextops.access.apply_access_policy()` and
`contextops.logger.Logger.log_access()`.

---

## 🗺️ Roadmap

- ✅ **v0.1** — reorder, token count, SQLite logger, CLI
- ✅ **v0.2** — LLM-as-judge eval + A/B testing + dataset loaders
- ✅ **v0.3** — realistic-preset cache-key regression fix + direct providers (Anthropic / Zen / OpenAI / Gemini) + CI bench regression gate + safety-net auto-default on cache-bearing providers + deterministic bench quality gates (confidence scoring, error classification, run timestamps). See [`docs/POSTMORTEM_realistic_cache.md`](docs/POSTMORTEM_realistic_cache.md).
- ✅ **v0.4** — RAG curator (multi-signal retrieval + strict threshold) + real-LLM bench (raw vs curated: token/cost + answer-quality impact) + public dashboard integration + hardened curator testing (property-based fuzzing, diverse prompt styles, pluggable real-embedding similarity, production-data ingestion) + bench/dashboard maturity (confidence-based sorting, CI data-quality gate, local-provider verification on token/latency deltas)
- ✅ **v0.5** — the "proof" release: estimator calibration from your own logs (`contextops calibrate`) + measured-results README (verified cache benches, honest failure modes) + curator validated on real HotpotQA data (published negative result → MMR/relative-threshold/min-chunks fixes, re-verified) + HumanEval pass@1 bigbench + transient-error hardening + pricing model-ID normalization. See [`CHANGELOG.md`](CHANGELOG.md).
- ✅ **v0.5.1** — the "works with your tools" release: local proxy mode (Pi/OpenCode/any base-URL harness, zero code changes) + `contextops doctor` cache-health diagnostic + coding-tasks A/B bench + recorded live Pi demo + GitHub Pages dashboard hosting.
- 🔜 **v1.0** — Access-aware context + audit trail (on-prem / enterprise)

See [`ROADMAP.md`](ROADMAP.md) for a detailed, implementation-ready breakdown of every upcoming track (RAG curator, access-aware context, bench/dashboard maturity, new providers/metrics) — written to be actionable for a junior engineer picking up any item.

---

## 📚 Documentation

- [`ROADMAP.md`](ROADMAP.md) — detailed, implementation-ready plan for upcoming tracks
- [`docs/ACCEPTANCE.md`](docs/ACCEPTANCE.md) — formal pass/fail criteria
- [`docs/POSTMORTEM_realistic_cache.md`](docs/POSTMORTEM_realistic_cache.md) — cache-key regression postmortem; required reading for provider cache mechanics (write surcharges, TTLs, marker translation)
- [`CHANGELOG.md`](CHANGELOG.md) — version history
- [`CONTRIBUTING.md`](CONTRIBUTING.md) — how to contribute
- [`SECURITY.md`](SECURITY.md) — how to report vulnerabilities
- [`evals/`](evals/) — sample datasets and prompts

---

## 🤝 Contributing

PRs welcome. See [`CONTRIBUTING.md`](CONTRIBUTING.md) for workflow, conventions, and release process.

Good first contributions:

- New `metric` in `contextops/judge.py` (`safety` and `format_compliance` shipped — try `toxicity`, `tone`, etc.)
- New `provider` in `contextops_bench/clients.py` (`vllm` and `tgi` shipped — try `sglang`, `bedrock`, etc.)
- Better pricing tables for non-USD regions
- Translations of `docs/` and `README.md`

---

## 📜 License

[MIT](LICENSE).

---

## ✨ Credits

Built with:

- [pydantic](https://docs.pydantic.dev/) for prompt modeling
- [tiktoken](https://github.com/openai/tiktoken) for token counting
- [click](https://click.palletsprojects.com/) + [rich](https://rich.readthedocs.io/) for the CLI
- [litellm](https://github.com/BerriAI/litellm) for the optional auto-callback