"""CLI: `contextops optimize / calibrate / stats / recent / compare / eval`.

Built with Click + Rich for nice tables.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, cast

import click
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from contextops import __version__
from contextops.access import Principal, TaggedContent, apply_access_policy
from contextops.calibrate import (
    MIN_CALLS,
    match_model,
    observed_hit_rates,
)
from contextops.calibrate import (
    calibrate as calibrate_model,
)
from contextops.clients import EchoJudge, LiteLLMJudge
from contextops.curator import (
    CuratorConfig,
    DocumentChunk,
    best_threshold,
    tune_threshold,
)
from contextops.curator import curate as run_curate
from contextops.dataset import DatasetItem
from contextops.dataset import load as load_dataset
from contextops.doctor import diagnose as run_diagnose
from contextops.eval import compare as compare_prompts
from contextops.eval import evaluate_ab
from contextops.judge import list_metrics
from contextops.logger import DEFAULT_DB_PATH, Logger
from contextops.models import Prompt
from contextops.optimizer import DEFAULT_CONFIG
from contextops.proxy import DEFAULT_PORT as PROXY_DEFAULT_PORT
from contextops.proxy import serve as serve_proxy

console = Console()


@click.group()
@click.version_option(__version__, prog_name="contextops")
def main() -> None:
    """ContextOps — cache-aware prompt optimizer + local cost logger."""


@main.command()
@click.option("--system", default="", help="System prompt")
@click.option("--tools", default="", help="Tool definitions")
@click.option("--role", default="", help="Role / persona")
@click.option("--context", default="", help="Static context")
@click.option("--documents", default="", help="Retrieved documents")
@click.option("--history-file", type=click.Path(exists=True), default=None,
              help="JSONL file with {role, content} messages")
@click.option("--query", default="", help="User query")
@click.option("--model", default="gpt-4o", help="Target model")
@click.option("--goal", default="cache_friendly",
              type=click.Choice(["cache_friendly", "balanced", "quality"]))
@click.option("--from-json", "from_json", type=click.Path(exists=True), default=None,
              help="Load prompt from a JSON file")
@click.option("--principal-id", default="anonymous",
              help="Identity of the caller for access filtering")
@click.option("--principal-role", "principal_roles", multiple=True, default=None,
              help="Comma-separated role(s) the caller has (can be given multiple times)")
@click.option("--access-tags", default=None,
              help='JSON mapping section names to required roles, e.g. {"documents": ["executive"]}')
def optimize(
    system: str,
    tools: str,
    role: str,
    context: str,
    documents: str,
    history_file: str | None,
    query: str,
    model: str,
    goal: str,
    from_json: str | None,
    principal_id: str,
    principal_roles: tuple[str, ...],
    access_tags: str | None,
) -> None:
    """Optimize a prompt's section order for cache friendliness."""
    if from_json:
        data = json.loads(Path(from_json).read_text())
        p = Prompt(**data)
    else:
        history = []
        if history_file:
            for line in Path(history_file).read_text().splitlines():
                line = line.strip()
                if line:
                    history.append(json.loads(line))
        p = Prompt(
            system=system,
            tools=tools,
            role=role,
            context=context,
            documents=documents,
            history=history,
            query=query,
            model=model,
            goal=cast(Literal["cache_friendly", "balanced", "quality"], goal),
        )

    from contextops.optimizer import optimize as run_optimize

    if access_tags:
        tags = json.loads(access_tags)
        principal = Principal(
            id=principal_id,
            roles={r.strip() for part in principal_roles for r in part.split(",") if r.strip()},
        )
        contents = _tagged_from_prompt(p, tags)
        redaction = apply_access_policy(contents, principal)
        p = redaction.prompt
        if redaction.redacted:
            logger = Logger()
            logger.log_access(redaction.decisions)
            console.print(
                f"[yellow]Redacted {len(redaction.redacted)} section(s) due to access policy.[/yellow]"
            )

    result = run_optimize(p)
    if access_tags and redaction.redacted:
        result.notes.append(f"Access policy redacted {len(redaction.redacted)} section(s)")
    _render_optimization(result)


def _tagged_from_prompt(prompt: Prompt, tags: dict) -> list[TaggedContent]:
    """Convert a Prompt into TaggedContent for access filtering."""

    contents: list[TaggedContent] = []
    for section_name, text in prompt.sections():
        required = set(tags.get(section_name, []))
        contents.append(
            TaggedContent(text=text, section=section_name, required_roles=required)
        )
    return contents


def _render_optimization(result) -> None:
    table = Table(title="ContextOps Optimization", show_lines=False)
    table.add_column("Metric", style="bold")
    table.add_column("Original", justify="right")
    table.add_column("Optimized", justify="right")

    original_order = [s[0] for s in result.original_sections]
    optimized_order = [s[0] for s in result.optimized_sections]

    table.add_row(
        "Section order",
        " → ".join(original_order) or "(empty)",
        " → ".join(optimized_order) or "(empty)",
    )
    table.add_row("Tokens", str(result.original_tokens), str(result.optimized_tokens))
    table.add_row(
        "Cache hit rate (est)",
        f"{DEFAULT_CONFIG.baseline_hit_rate:.1%}",
        f"{result.estimated_cache_hit_rate:.1%}",
    )
    table.add_row(
        "Cost savings / 1k calls",
        "$0.00",
        f"${result.estimated_cost_savings_usd:.4f}",
    )

    console.print(table)
    if result.notes:
        console.print("\n[bold]Notes:[/bold]")
        for note in result.notes:
            console.print(f"  • {note}")


@main.command()
@click.option("--limit", default=100, help="How many recent calls to summarize")
@click.option("--db", type=click.Path(), default=None, help="Custom DB path")
def stats(limit: int, db: str | None) -> None:
    """Show aggregate stats from the local logger."""
    logger = Logger(Path(db) if db else None)
    s = logger.stats(limit=limit)

    table = Table(title=f"ContextOps Stats (last {s['limit']} calls)")
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    table.add_row("Total calls", str(s["total_calls"]))
    table.add_row("Prompt tokens", f"{s['total_prompt_tokens']:,}")
    table.add_row("Completion tokens", f"{s['total_completion_tokens']:,}")
    table.add_row("Cached tokens", f"{s['total_cached_tokens']:,}")
    table.add_row("Cache hit rate", f"{s['cache_hit_rate']:.1%}")
    table.add_row("Total cost (USD)", f"${s['total_cost_usd']:.4f}")
    table.add_row("Avg latency (ms)", f"{s['avg_latency_ms']:.1f}")

    console.print(table)

    if s["by_model"]:
        mtable = Table(title="By model")
        mtable.add_column("Model", style="bold")
        mtable.add_column("Calls", justify="right")
        mtable.add_column("Cost (USD)", justify="right")
        for row in s["by_model"]:
            mtable.add_row(row["model"], str(row["n"]), f"${row['cost']:.4f}")
        console.print(mtable)


@main.command()
@click.option("--limit", default=1000, help="How many recent calls to aggregate")
@click.option("--min-calls", default=MIN_CALLS, show_default=True,
              help="Minimum logged calls per model before calibration is trusted")
@click.option("--model", default=None, help="Show calibration detail for one model only")
@click.option("--db", type=click.Path(), default=None, help="Custom DB path")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON")
def calibrate(limit: int, min_calls: int, model: str | None, db: str | None,
              as_json: bool) -> None:
    """Calibrate the optimizer's cache-hit estimate from your own call log.

    Aggregates the observed cache hit rate per model from the local SQLite
    log (cached_tokens / prompt_tokens, token-weighted) and shows how it
    compares to the built-in estimate. Use the calibrated config in code:

        from contextops.calibrate import calibrate
        result = calibrate("gpt-4o")
        optimize(p, config=result.config)
    """
    logger = Logger(Path(db) if db else None)
    observed = observed_hit_rates(logger, limit=limit)

    if model is not None:
        result = calibrate_model(
            model, logger=logger, limit=limit, min_calls=min_calls
        )
        cal = result.calibration
        matched = cal.model if cal else None
        if not observed:
            console.print(
                "[yellow]No logged calls found.[/yellow] Log some traffic first "
                "(e.g. via the OpenAI SDK patch or LiteLLM callback), then re-run."
            )
            return
        if matched is None:
            # Distinguish "unknown model" from "known but under min_calls".
            candidate = match_model(model, observed)
            if candidate is None:
                console.print(
                    f"[yellow]No logged calls for model [bold]{model}[/bold].[/yellow] "
                    f"Logged models: {', '.join(observed)}"
                )
            else:
                console.print(
                    f"[yellow]{candidate.calls} logged calls for "
                    f"[bold]{candidate.model}[/bold] < min_calls={min_calls}[/yellow] "
                    "— not enough data to calibrate; the default estimate stays in effect."
                )
            return
        observed = {matched: observed[matched]}

    if as_json:
        payload = {
            "limit": limit,
            "min_calls": min_calls,
            "default_estimate": DEFAULT_CONFIG.optimized_hit_rate,
            "models": [
                {
                    "model": c.model,
                    "calls": c.calls,
                    "prompt_tokens": c.prompt_tokens,
                    "cached_tokens": c.cached_tokens,
                    "token_weighted_hit_rate": c.token_weighted_hit_rate,
                    "mean_call_hit_rate": c.mean_call_hit_rate,
                    "calibratable": c.calls >= min_calls,
                }
                for c in observed.values()
            ],
        }
        console.print_json(json.dumps(payload))
        return

    if not observed:
        console.print(
            "[yellow]No logged calls found.[/yellow] Log some traffic first "
            "(e.g. via the OpenAI SDK patch or LiteLLM callback), then re-run."
        )
        return

    table = Table(title=f"Observed cache hit rates (last {limit} calls)")
    table.add_column("Model", style="bold")
    table.add_column("Calls", justify="right")
    table.add_column("Prompt tokens", justify="right")
    table.add_column("Cached tokens", justify="right")
    table.add_column("Observed hit rate", justify="right")
    table.add_column("Per-call mean", justify="right")
    table.add_column("Status")

    for c in observed.values():
        if c.calls >= min_calls:
            status = "[green]calibratable[/green]"
        else:
            status = f"[yellow]need {min_calls - c.calls} more calls[/yellow]"
        table.add_row(
            c.model,
            str(c.calls),
            f"{c.prompt_tokens:,}",
            f"{c.cached_tokens:,}",
            f"{c.token_weighted_hit_rate:.1%}",
            f"{c.mean_call_hit_rate:.1%}",
            status,
        )
    console.print(table)

    console.print(
        f"\nBuilt-in estimate: [bold]{DEFAULT_CONFIG.optimized_hit_rate:.0%}[/bold] "
        "(hardcoded). To use your observed rates instead:"
    )
    console.print(
        "  [dim]from contextops.calibrate import calibrate\n"
        '  result = calibrate("<model>")\n'
        "  optimize(p, config=result.config)[/dim]"
    )


@main.command()
@click.option("--limit", default=1000, help="How many recent calls to analyze")
@click.option("--target-hit-rate", default=None, type=float,
              help="Hit-rate bar to compare against (default: the optimizer's 0.78)")
@click.option("--db", type=click.Path(), default=None, help="Custom DB path")
@click.option("--json", "as_json", is_flag=True, help="Emit machine-readable JSON")
def doctor(limit: int, target_hit_rate: float | None, db: str | None, as_json: bool) -> None:
    """Diagnose your LLM cache health from the local call log.

    Answers "am I overpaying, and why?" — reads ~/.contextops/calls.db and
    reports per-model cache hit rates, below-minimum prompts, and an
    estimated overspend vs a cache-friendly target hit rate.
    """
    logger = Logger(Path(db) if db else None)
    report = run_diagnose(logger, limit=limit, target_hit_rate=target_hit_rate)

    if as_json:
        console.print_json(json.dumps({
            "total_calls": report.total_calls,
            "total_prompt_tokens": report.total_prompt_tokens,
            "total_cost_usd": report.total_cost_usd,
            "estimated_overspend_usd": report.estimated_overspend_usd,
            "target_hit_rate": report.target_hit_rate,
            "healthy": report.healthy,
            "findings": [
                {"severity": f.severity, "title": f.title,
                 "detail": f.detail, "fix": f.fix}
                for f in report.findings
            ],
        }))
        return

    if report.total_calls:
        console.print(
            f"[bold]Analyzed {report.total_calls:,} calls[/bold] "
            f"({report.total_prompt_tokens:,} prompt tokens, "
            f"${report.total_cost_usd:.4f} logged cost) "
            f"— target hit rate {report.target_hit_rate:.0%}\n"
        )

    icons = {"critical": "[red]✗[/red]", "warn": "[yellow]⚠[/yellow]",
             "info": "[blue]ℹ[/blue]", "ok": "[green]✓[/green]"}
    for f in report.findings:
        console.print(f"{icons.get(f.severity, '•')} [bold]{f.title}[/bold]")
        console.print(f"  {f.detail}")
        if f.fix:
            console.print(f"  [dim]Fix: {f.fix}[/dim]")
        console.print()

    if report.estimated_overspend_usd > 0:
        per_1k = (
            report.estimated_overspend_usd / report.total_calls * 1000
            if report.total_calls else 0.0
        )
        console.print(
            f"[yellow]Estimated overspend: ~${report.estimated_overspend_usd:.4f} "
            f"over the analyzed window (~${per_1k:.2f} per 1k calls at the current mix).[/yellow]"
        )
    elif report.total_calls and report.healthy:
        console.print("[green]No issues found — your cache is healthy.[/green]")


@main.command()
@click.option("--upstream", default="zen", type=click.Choice(["zen", "anthropic"]),
              help="Real provider to forward to (API key read from env)")
@click.option("--model", default=None, required=True, help="Default model to forward")
@click.option("--port", default=PROXY_DEFAULT_PORT, type=int, help="Local port to listen on")
@click.option("--host", default="127.0.0.1", help="Local interface to bind")
@click.option("--db", type=click.Path(), default=None,
              help="Custom log DB path (default ~/.contextops/calls.db)")
def proxy(upstream: str, model: str, port: int, host: str, db: str | None) -> None:
    """Run a local Anthropic/OpenAI-compatible endpoint that reorders prompts
    for cache friendliness and logs every call.

    Point your harness's custom-provider base URL at
    http://127.0.0.1:<port> — Pi models.json, OpenCode provider config,
    or anything reading ANTHROPIC_BASE_URL — no code changes needed.
    """
    serve_proxy(upstream=upstream, model=model, port=port, host=host,
                db_path=Path(db) if db else None)


@main.command()
@click.option("--limit", default=20, help="Number of recent calls to show")
@click.option("--db", type=click.Path(), default=None, help="Custom DB path")
def recent(limit: int, db: str | None) -> None:
    """Show recent logged calls."""
    logger = Logger(Path(db) if db else None)
    rows = logger.recent(limit=limit)

    table = Table(title=f"Last {len(rows)} calls")
    table.add_column("Timestamp", style="dim")
    table.add_column("Model")
    table.add_column("P tokens", justify="right")
    table.add_column("C tokens", justify="right")
    table.add_column("Cached", justify="right")
    table.add_column("Cost", justify="right")
    table.add_column("Latency", justify="right")

    for r in rows:
        table.add_row(
            r["timestamp"],
            r["model"],
            f"{r['prompt_tokens']:,}",
            f"{r['completion_tokens']:,}",
            f"{r['cached_tokens']:,}",
            f"${r['cost_usd']:.4f}",
            f"{r['latency_ms']:.0f}ms" if r["latency_ms"] else "-",
        )
    console.print(table)


@main.command()
@click.argument("baseline_json", type=click.Path(exists=True))
@click.argument("optimized_json", type=click.Path(exists=True), required=False)
def compare(baseline_json: str, optimized_json: str | None) -> None:
    """Compare two prompt JSON files (or auto-optimize the baseline)."""
    baseline = Prompt(**json.loads(Path(baseline_json).read_text()))
    optimized = None
    if optimized_json:
        optimized = Prompt(**json.loads(Path(optimized_json).read_text()))
    report = compare_prompts(baseline, optimized)
    console.print_json(data=report)


@main.command()
@click.option("--chunks", "chunks_json", type=click.Path(exists=True), required=True,
              help='JSON file: list of {"text", "similarity", "updated_at"?, "trust_score"?}')
@click.option("--weights", default="similarity=0.6,recency=0.2,trust=0.2",
              help="Comma-separated key=value weights")
@click.option("--threshold", default=0.6, type=float, help="Strict cutoff score")
@click.option("--dedup-threshold", default=0.9, type=float,
              help="Jaccard similarity above which chunks are considered duplicates")
@click.option("--max-chunks", default=None, type=int, help="Optional hard cap on kept chunks")
@click.option("--min-chunks", default=0, type=int,
              help="Floor: backfill best below-threshold chunks up to this many")
@click.option("--threshold-mode", default="absolute",
              type=click.Choice(["absolute", "relative"]),
              help="'relative' uses --relative-threshold × the best chunk's score as the cutoff")
@click.option("--relative-threshold", default=0.5, type=float,
              help="Relative mode: keep chunks scoring >= this fraction of the top score")
@click.option("--selection", default="threshold", type=click.Choice(["threshold", "mmr"]),
              help="'mmr' = diversity-aware order, so --max-chunks keeps a diverse set")
@click.option("--mmr-lambda", default=0.5, type=float,
              help="MMR tradeoff: 1.0 = pure relevance, 0.0 = pure diversity")
@click.option("--tune", "tune_mode", is_flag=True,
              help="Sweep thresholds against metadata.is_supporting labels instead of filtering one list")
@click.option("--target-recall", default=0.0, type=float,
              help="With --tune: prefer highest-F1 threshold keeping >= this fraction of gold chunks")
def curate(
    chunks_json: str,
    weights: str,
    threshold: float,
    dedup_threshold: float,
    max_chunks: int | None,
    min_chunks: int,
    threshold_mode: str,
    relative_threshold: float,
    selection: str,
    mmr_lambda: float,
    tune_mode: bool,
    target_recall: float,
) -> None:
    """Filter retrieved RAG chunks down to the ones worth paying tokens for.

    With --tune: reads labeled chunks (either a flat chunk list or a list of
    {query, chunks} items) whose `metadata.is_supporting` marks gold chunks,
    sweeps thresholds, and prints the threshold with the best F1 (optionally
    subject to --target-recall).
    """
    raw = json.loads(Path(chunks_json).read_text())

    parsed_weights: dict[str, float] = {}
    for pair in weights.split(","):
        key, _, value = pair.partition("=")
        if not key or not value:
            raise click.BadParameter(f"Invalid weights entry: {pair!r}. Use key=value.")
        parsed_weights[key.strip()] = float(value)

    config = CuratorConfig(
        weights=parsed_weights,
        threshold=threshold,
        dedup_threshold=dedup_threshold,
        max_chunks=max_chunks,
        min_chunks=min_chunks,
        threshold_mode=threshold_mode,
        relative_threshold=relative_threshold,
        selection=selection,
        mmr_lambda=mmr_lambda,
    )

    if tune_mode:
        if raw and isinstance(raw[0], dict) and "chunks" in raw[0]:
            groups = [[DocumentChunk(**c) for c in item["chunks"]] for item in raw]
        else:
            groups = [[DocumentChunk(**c) for c in raw]]
        rows = tune_threshold(groups, config)
        best = best_threshold(rows, target_recall=target_recall)
        met = best.gold_recall >= target_recall

        table = Table(title="Threshold sweep (labeled chunks)")
        for col in ("Threshold", "Gold recall", "Distractor drop", "F1", "Kept"):
            table.add_column(col, justify="right")
        for r in rows:
            style = "bold green" if r.threshold == best.threshold else None
            table.add_row(
                f"{r.threshold:.2f}", f"{r.gold_recall:.1%}",
                f"{r.distractor_drop_rate:.1%}", f"{r.f1:.3f}", str(r.kept_chunks),
                style=style,
            )
        console.print(table)
        console.print(
            f"Best threshold: [bold green]{best.threshold:.2f}[/bold green] "
            f"(F1 {best.f1:.3f}, gold recall {best.gold_recall:.1%}, "
            f"distractor drop {best.distractor_drop_rate:.1%})"
        )
        if not met:
            console.print(
                f"[yellow]Warning: no threshold reached --target-recall={target_recall:.0%}; "
                "showing best-F1 overall.[/yellow]"
            )
        console.print(f"Run: [dim]contextops curate --chunks {chunks_json} --threshold {best.threshold:.2f}[/dim]")
        return

    chunks = [DocumentChunk(**c) for c in raw]
    result = run_curate(chunks, config)

    kept_table = Table(title=f"Kept ({len(result.kept)})", show_lines=False)
    kept_table.add_column("Score", justify="right")
    kept_table.add_column("Text")
    for chunk, score in zip(result.kept, result.scores):
        preview = chunk.text if len(chunk.text) <= 80 else chunk.text[:77] + "..."
        kept_table.add_row(f"{score:.3f}", preview)
    console.print(kept_table)

    if result.dropped:
        dropped_table = Table(title=f"Dropped ({len(result.dropped)})", show_lines=False)
        dropped_table.add_column("Reason")
        dropped_table.add_column("Text")
        for chunk, reason in result.dropped:
            preview = chunk.text if len(chunk.text) <= 80 else chunk.text[:77] + "..."
            dropped_table.add_row(reason, preview)
        console.print(dropped_table)


@main.command(name="eval")
@click.option("--baseline", "baseline_json", type=click.Path(exists=True), required=True,
              help="Baseline prompt JSON")
@click.option("--optimized", "optimized_json", type=click.Path(exists=True), default=None,
              help="Optimized prompt JSON (auto-generated if omitted)")
@click.option("--dataset", "dataset_path", type=click.Path(exists=True), required=True,
              help="Golden dataset (.json/.jsonl/.csv)")
@click.option("--metrics", default="relevance,completeness,faithfulness",
              help=f"Comma-separated metrics. Available: {', '.join(list_metrics())}")
@click.option("--judge-model", default="gpt-4o-mini",
              help="Model used as judge")
@click.option("--echo", is_flag=True,
              help="Use offline echo judge (for demos/CI)")
@click.option("--run-fn", "run_fn_choice",
              type=click.Choice(["echo", "echo-fixed", "stub"]), default="echo",
              help="Which stub run_fn to use for the demo")
@click.option("--output", "output_path", type=click.Path(), default=None,
              help="Write full JSON report here")
@click.option("--parallel", "max_workers", default=1, type=int,
              help="Max concurrent judge calls (1 = serial)")
def eval(
    baseline_json: str,
    optimized_json: str | None,
    dataset_path: str,
    metrics: str,
    judge_model: str,
    echo: bool,
    run_fn_choice: str,
    output_path: str | None,
    max_workers: int,
) -> None:
    """Run an A/B eval: two prompts over a dataset, judged by LLM-as-judge."""
    baseline = Prompt(**json.loads(Path(baseline_json).read_text()))
    if optimized_json:
        optimized = Prompt(**json.loads(Path(optimized_json).read_text()))
    else:
        from contextops.optimizer import reorder
        optimized = reorder(baseline)

    dataset = load_dataset(dataset_path)
    metric_list = [m.strip() for m in metrics.split(",") if m.strip()]
    for m in metric_list:
        if m not in list_metrics():
            raise click.BadParameter(f"Unknown metric: {m}. Available: {list_metrics()}")

    judge = EchoJudge() if echo else _pick_real_judge()
    if isinstance(judge, LiteLLMJudge):
        console.print(f"[dim]Using real judge: {judge_model}[/dim]")
    else:
        console.print("[yellow]Using offline echo judge (no API calls)[/yellow]")

    run_fn = _pick_run_fn(run_fn_choice, dataset)

    # Total units = (respond + judge-per-metric) for each of baseline/optimized.
    # `evaluate_ab` reports a single monotonically increasing count across both
    # sides and both phases — see its `progress_offset`/`progress_total` wiring.
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(
            "Running A/B eval...", total=len(dataset) * (1 + len(metric_list)) * 2
        )

        def _progress_wrapper(i: int, n: int, phase: str) -> None:
            progress.update(task, completed=i, total=n, description=f"[cyan]{phase}[/cyan]")

        report = evaluate_ab(
            baseline,
            optimized,
            run_fn=run_fn,
            dataset=dataset,
            metrics=metric_list,
            judge=judge,
            judge_model=judge_model,
            on_progress=_progress_wrapper,
            max_workers=max_workers,
        )

    _render_eval_report(report)
    if output_path:
        Path(output_path).write_text(json.dumps(report, indent=2, ensure_ascii=False))
        console.print(f"\n[dim]Report written to {output_path}[/dim]")


def _pick_real_judge():
    try:
        return LiteLLMJudge()
    except RuntimeError:
        console.print(
            "[yellow]litellm not installed — falling back to offline EchoJudge. "
            "Install with: pip install 'contextops[integrations]'[/yellow]"
        )
        return EchoJudge()


def _pick_run_fn(choice: str, dataset: list[DatasetItem]):
    """Pick a stub run_fn. In a real app, the user passes their own LLM client."""
    if choice == "echo":
        # Pretend the model returns the expected answer with high accuracy.
        def run_fn(prompt_str: str) -> str:
            for item in dataset:
                if item.query and item.query in prompt_str:
                    return item.expected or "I don't know."
            return "I don't know."

        return run_fn
    if choice == "echo-fixed":
        # Pretend the model always returns a fixed, mediocre answer.
        def run_fn(prompt_str: str) -> str:
            return "Here is a generic answer."

        return run_fn
    if choice == "stub":
        def run_fn(prompt_str: str) -> str:
            return ""
        return run_fn
    raise ValueError(f"Unknown run_fn: {choice}")


def _render_eval_report(report: dict) -> None:
    """Render an A/B eval report."""
    console.rule("[bold]A/B Eval Report")

    # Structural deltas
    s = report["structural"]
    stable = Table(title="Structural deltas", show_lines=False)
    stable.add_column("Metric", style="bold")
    stable.add_column("Value", justify="right")
    stable.add_row("Tokens (Δ)", str(s["tokens"]))
    stable.add_row("Cache hit rate (Δ)", f"{s['cache_hit_rate']:+.1%}")
    stable.add_row("Cost savings / 1k calls (Δ)", f"${s['cost_savings_per_1k_usd']:+.4f}")
    console.print(stable)

    # Quality deltas
    quality_table = Table(title="Quality deltas (judge scores)", show_lines=False)
    quality_table.add_column("Metric", style="bold")
    quality_table.add_column("Baseline", justify="right")
    quality_table.add_column("Optimized", justify="right")
    quality_table.add_column("Δ", justify="right")
    quality_table.add_column("N (base/opt)", justify="right")

    for metric, d in report["quality"].items():
        b = f"{d['baseline_mean']:.3f}" if d.get("baseline_mean") is not None else "-"
        o = f"{d['optimized_mean']:.3f}" if d.get("optimized_mean") is not None else "-"
        delta = d["delta"]
        delta_str = f"{delta:+.3f}"
        if delta > 0.05:
            delta_str = f"[green]{delta_str}[/green]"
        elif delta < -0.05:
            delta_str = f"[red]{delta_str}[/red]"
        n_str = f"{d.get('n_baseline', 0)}/{d.get('n_optimized', 0)}"
        quality_table.add_row(metric, b, o, delta_str, n_str)
    console.print(quality_table)


@main.command()
@click.option("--limit", default=20, help="Number of recent access decisions to show")
@click.option("--principal", default=None, help="Filter to a specific principal id")
@click.option("--db", type=click.Path(), default=None, help="Custom DB path")
def audit(limit: int, principal: str | None, db: str | None) -> None:
    """Show recent access-control decisions from the local audit log."""
    logger = Logger(Path(db) if db else None)
    rows = logger.audit_query(principal_id=principal, limit=limit)

    table = Table(title=f"Last {len(rows)} access decisions")
    table.add_column("Timestamp", style="dim")
    table.add_column("Principal")
    table.add_column("Call ID", justify="right")
    table.add_column("Section")
    table.add_column("Action")
    table.add_column("Reason")
    table.add_column("Content Hash", style="dim")

    for r in rows:
        table.add_row(
            r["timestamp"],
            r["principal_id"],
            str(r["call_id"]) if r["call_id"] is not None else "-",
            r["section"],
            r["action"],
            r["reason"] or "-",
            r["content_hash"][:16] + "...",
        )
    console.print(table)


@main.command()
@click.option("--db", type=click.Path(), default=None, help="Custom DB path")
@click.confirmation_option(prompt="Are you sure you want to delete all logs?")
def reset(db: str | None) -> None:
    """Delete the local SQLite database."""
    path = Path(db) if db else DEFAULT_DB_PATH
    if path.exists():
        path.unlink()
        console.print(f"[red]Deleted {path}[/red]")
    else:
        console.print(f"Nothing to delete at {path}")


if __name__ == "__main__":
    main()