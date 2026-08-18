"""Command-line entry point for literature-radar."""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime

import typer
from dotenv import load_dotenv
from rich.console import Console

from literature_radar.analysis.pipeline import run_analysis
from literature_radar.config import ConfigError, load_config
from literature_radar.daily import run_daily
from literature_radar.database import Database
from literature_radar.generation.markdown import write_digest
from literature_radar.ranking.pipeline import run_ranking
from literature_radar.retrieval.search import run_search

app = typer.Typer(
    name="literature-radar",
    help="Personal AI Literature Radar — daily scientific literature digest generator.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_CONFIG_PATH = "config/topics.yaml"
DEFAULT_DB_PATH = "data/literature.db"

CONFIG_OPTION = typer.Option(DEFAULT_CONFIG_PATH, "--config", "-c", help="Path to the YAML config file.")
DB_OPTION = typer.Option(DEFAULT_DB_PATH, "--db", help="Path to the SQLite database file.")


def _setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


@app.callback()
def main() -> None:
    load_dotenv()
    _setup_logging()


@app.command()
def status(config: str = CONFIG_OPTION, db: str = DB_OPTION) -> None:
    """Show configuration summary and database statistics."""
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    database = Database(db)
    database.init_schema()

    console.print(f"[bold]Project:[/bold] {cfg.project.name}")
    console.print(f"[bold]Timezone:[/bold] {cfg.project.timezone}")
    console.print(f"[bold]Topics configured:[/bold] {len(cfg.topics)}")
    console.print(f"[bold]Authors configured:[/bold] {len(cfg.authors)}")
    enabled_sources = [
        s for s in ("openalex", "pubmed", "arxiv", "crossref", "google_scholar")
        if getattr(cfg.sources, s).enabled
    ]
    console.print(f"[bold]Enabled sources:[/bold] {', '.join(enabled_sources) or 'none'}")
    console.print(f"[bold]Database:[/bold] {db}")
    console.print(f"[bold]Papers stored:[/bold] {database.count_papers()}")
    console.print(f"[bold]Digests generated:[/bold] {database.count_digest_runs()}")


@app.command()
def search(
    config: str = CONFIG_OPTION,
    db: str = DB_OPTION,
    dry_run: bool = typer.Option(False, "--dry-run", help="Do not write to the database."),
) -> None:
    """Search configured literature sources for new candidate papers."""
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    database = Database(db)
    database.init_schema()

    summary = run_search(cfg, database, dry_run=dry_run)

    console.print("Search completed.")
    console.print(f"Found {summary.raw_candidates} papers.")
    console.print(f"Unique: {summary.unique_candidates}")
    if dry_run:
        console.print("[yellow](dry run: nothing was written to the database)[/yellow]")
    else:
        console.print(f"Stored: {summary.stored}")


@app.command()
def analyze(
    config: str = CONFIG_OPTION,
    db: str = DB_OPTION,
    dry_run: bool = typer.Option(False, "--dry-run", help="Do not call the LLM or write results."),
) -> None:
    """Run deterministic filtering, LLM relevance scoring, and structured
    abstract analysis on stored candidates."""
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    database = Database(db)
    database.init_schema()

    ranking_summary = run_ranking(cfg, database, dry_run=dry_run)

    console.print("Analysis completed.")
    console.print(f"Candidates considered: {ranking_summary.considered}")
    console.print(f"Passed Stage 1 (deterministic): {ranking_summary.stage1_passed}")
    if dry_run:
        console.print("[yellow](dry run: no LLM calls made, nothing written)[/yellow]")
        return

    console.print(f"Scored by LLM: {ranking_summary.llm_scored}")
    if ranking_summary.llm_errors:
        console.print(f"[yellow]LLM errors: {ranking_summary.llm_errors}[/yellow]")
    console.print(f"Relevant (>= {cfg.ranking.minimum_relevance_score}): {ranking_summary.relevant}")
    console.print(
        f"Highly important (>= {cfg.ranking.high_priority_score}): {ranking_summary.highly_important}"
    )

    analysis_summary = run_analysis(cfg, database, dry_run=dry_run)
    console.print(f"Full abstract analysis: {analysis_summary.analyzed} of {analysis_summary.considered}")
    if analysis_summary.errors:
        console.print(f"[yellow]Analysis errors: {analysis_summary.errors}[/yellow]")
    if analysis_summary.analyzed:
        console.print(f"Fact-check passed: {analysis_summary.fact_check_passed}")
        if analysis_summary.regenerated:
            console.print(f"Regenerated after failed fact-check: {analysis_summary.regenerated}")
        if analysis_summary.fact_check_failed:
            console.print(
                f"[yellow]Fact-check failed (even after regeneration): "
                f"{analysis_summary.fact_check_failed}[/yellow]"
            )


@app.command()
def generate(
    config: str = CONFIG_OPTION,
    db: str = DB_OPTION,
    date_str: str = typer.Option(None, "--date", help="Digest date (YYYY-MM-DD). Defaults to today."),
) -> None:
    """Generate the Markdown digest from analyzed papers already in the database."""
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    database = Database(db)
    database.init_schema()

    try:
        target_date = date.fromisoformat(date_str) if date_str else datetime.now(UTC).date()
    except ValueError as exc:
        console.print(f"[red]Invalid --date:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    path, stats = write_digest(cfg, database, target_date)

    console.print("Markdown generated:")
    console.print(str(path))
    console.print(f"Papers discovered: {stats.discovered}")
    console.print(f"Unique papers: {stats.unique}")
    console.print(f"Highly relevant: {stats.highly_relevant}")
    console.print(f"Essential: {stats.essential}")


@app.command()
def daily(
    config: str = CONFIG_OPTION,
    db: str = DB_OPTION,
    date_str: str = typer.Option(
        None, "--date", help="Digest date (YYYY-MM-DD). Defaults to the search window's end date."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Run the full pipeline without calling the LLM or writing files."
    ),
) -> None:
    """Run the full daily pipeline: search -> dedupe -> rank -> analyze -> fact-check -> generate."""
    try:
        cfg = load_config(config)
    except ConfigError as exc:
        console.print(f"[red]Configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    database = Database(db)
    database.init_schema()

    try:
        target_date = date.fromisoformat(date_str) if date_str else None
    except ValueError as exc:
        console.print(f"[red]Invalid --date:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    summary = run_daily(cfg, database, target_date=target_date, dry_run=dry_run)

    console.print("Daily run completed.")
    console.print(
        f"Search: found {summary.search.raw_candidates}, "
        f"unique {summary.search.unique_candidates}, stored {summary.search.stored}"
    )
    console.print(
        f"Ranking: considered {summary.ranking.considered}, "
        f"passed Stage 1 {summary.ranking.stage1_passed}, scored {summary.ranking.llm_scored}"
    )
    console.print(f"Analysis: {summary.analysis.analyzed} of {summary.analysis.considered} fully analyzed")
    if summary.analysis.analyzed:
        console.print(f"Fact-check passed: {summary.analysis.fact_check_passed}")

    if dry_run:
        console.print("[yellow](dry run: no LLM calls made, nothing written)[/yellow]")
    else:
        console.print("Markdown generated:")
        console.print(str(summary.digest_path))
        console.print(f"Highly relevant: {summary.digest_stats.highly_relevant}")
        console.print(f"Essential: {summary.digest_stats.essential}")


if __name__ == "__main__":
    app()
