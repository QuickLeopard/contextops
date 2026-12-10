# How ContextOps compares

ContextOps does **one thing**: it makes your LLM prompts cheaper by maximizing
provider **prefix caching** — stable content (system prompt, tools) first,
variable content (query, history) last, so the expensive prefix is served
from the provider's cache at ~10% of the price. Everything is measured,
published, and re-verified weekly (see the [canary](../bench/monitor/state.json)).

Most tools people compare us with operate on a *different axis*. This page
says plainly what each is for, where ContextOps fits, and — just as
importantly — **when to use them instead of us**. If a tool below does what
you need, use it; several complement ContextOps directly.

---

## Langfuse

**What it's for:** full LLM observability — request traces, debugging,
prompt management, evaluation, a web platform (self-hosted or SaaS).

**Where ContextOps fits:** Langfuse shows you *what happened*; ContextOps
changes *what you pay*. We don't trace, debug, or manage prompts — we
reorder sections, apply cache markers, and log usage to a local SQLite
file. If you want a tracing platform, Langfuse is the right tool; many
teams run both (Langfuse for visibility, ContextOps for the bill).

**Use Langfuse instead when** you need distributed traces, prompt versioning
with rollback, or team dashboards. **Use ContextOps when** you already know
your prompts and want to stop paying full price for the same prefix on every
call.

## promptfoo

**What it's for:** testing prompts — golden datasets, assertions,
LLM-as-judge scoring, CI integration. Answers "is my prompt *good*?"

**Where ContextOps fits:** a different axis entirely — "is my prompt
*cheap*?" Our built-in judge metrics overlap slightly with promptfoo's, but
promptfoo is far deeper for testing workflows. Keep promptfoo for quality
gates; add ContextOps for the cost axis. They don't conflict.

**Use promptfoo instead when** your problem is quality assurance across
prompt versions. **Use ContextOps when** quality is settled and cost is the
target.

## LiteLLM

**What it's for:** a gateway/router — one API for 100+ providers, load
balancing, budgets, fallbacks.

**This is the comparison that confuses people, so let's be precise about
caching.** There are two different caches in this ecosystem:

| | Response caching | Prefix caching |
|---|---|---|
| **What it remembers** | The *answer* to a question | The *instructions* prefix |
| **Hit when** | the same question repeats | any call shares a stable prefix |
| **Example** | "What's 2+2?" → cached answer | Your 3,000-token system prompt, call #2..N at ~10% price |
| **Who does it** | LiteLLM's cache, most gateways | The *provider* (Anthropic/OpenAI/Gemini); ContextOps makes your prompts hit it reliably |

LiteLLM can pass through provider-side caching, but it doesn't reorder your
prompt to make the prefix stable — and an unstable prefix means the
provider's cache silently misses. That's the gap ContextOps fills. We're
also not a gateway: no routing, no provider abstraction.

**Use LiteLLM instead when** you need one API across many providers or
budget enforcement. **Use ContextOps (alongside it, via the
[proxy](recipes.md) or SDK patches) when** calls already reach a provider
and you want the prefix cache to actually hit. Check LiteLLM's current docs
— caching features evolve; as of writing, their cache is response/output
caching.

## DSPy

**What it's for:** automatically *optimizing* prompt content (and few-shot
selection) against a metric, with a compiler-style pipeline.

**Where ContextOps fits:** DSPy rewrites what your prompt *says*; we reorder
where its *sections sit*. No dataset or metric is needed for ContextOps —
it's a deterministic transform, not a learning process. They compose: DSPy
for content, ContextOps for placement.

**Use DSPy instead when** you have a dataset + metric and want the model to
search prompt variants. **Use ContextOps when** the prompt content is
already right and you want zero-risk, zero-training cost reduction.

## LangChain / LlamaIndex

**What they're for:** frameworks for *building* LLM applications —
chains, agents, retrieval pipelines.

**Where ContextOps fits:** we're not a framework and don't want to be. If
you build on LangChain, the [proxy](recipes.md) or the LiteLLM callback
sits next to it; nothing about your app changes. (One note: frameworks that
assemble messages dynamically are exactly the pipelines that accidentally
break prefix stability — a `contextops doctor` run on their traffic usually
finds 0% hit rates. That's the problem we exist for.)

## Agent harnesses (Pi, OpenCode, Claude Code, …)

Not competitors — **clients**. These tools generate heavy fixed prefixes
(system prompt + tool schemas, often thousands of tokens) and mostly don't
set the cache markers providers require. Point their base URL at the
[`contextops proxy`](recipes.md) (verified recipes for Pi and OpenCode) and
their sessions get cache-reordered and logged with zero code changes.

---

## Quick decision table

| You want… | Reach for |
|---|---|
| Traces, debugging, prompt management | Langfuse |
| Prompt quality testing in CI | promptfoo |
| One API for many providers | LiteLLM |
| Automatically optimized prompt *content* | DSPy |
| A framework to build the app itself | LangChain / LlamaIndex |
| **Cheaper calls via provider prefix caching** | **ContextOps** |

Last row's the whole product. Everything we claim is measured on the
[public dashboard](https://quickleopard.github.io/contextops/) — including
the runs where optimization *didn't* pay off.
