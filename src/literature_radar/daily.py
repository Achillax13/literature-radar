"""The full daily pipeline: search -> dedupe -> rank -> analyze ->
fact-check -> generate Markdown.

This is literature-radar's main production entry point — the PRD's
"Definition of Done" (section 30). It doesn't implement any new logic
itself; it chains the existing per-stage pipelines, each of which is
already idempotent (search dedup, ranking/analysis skip already-processed
papers, digest generation upserts `digest_runs`), so running this twice
for the same date does not create duplicate papers or repeat LLM calls
on papers already scored/analyzed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from literature_radar.analysis.pipeline import AnalysisSummary, run_analysis
from literature_radar.config import AppConfig
from literature_radar.database import Database
from literature_radar.generation.markdown import DigestStats, write_digest
from literature_radar.ranking.pipeline import RankingSummary, run_ranking
from literature_radar.retrieval.search import SearchSummary, run_search

logger = logging.getLogger("literature_radar.daily")


@dataclass
class DailySummary:
    search: SearchSummary
    ranking: RankingSummary
    analysis: AnalysisSummary
    digest_path: Path | None
    digest_stats: DigestStats | None


def run_daily(
    cfg: AppConfig,
    database: Database,
    target_date: date | None = None,
    dry_run: bool = False,
) -> DailySummary:
    logger.info("Daily run started%s", " (dry run)" if dry_run else "")

    search_summary = run_search(cfg, database, dry_run=dry_run)
    ranking_summary = run_ranking(cfg, database, dry_run=dry_run)
    analysis_summary = run_analysis(cfg, database, dry_run=dry_run)

    digest_path: Path | None = None
    digest_stats: DigestStats | None = None
    if not dry_run:
        # Reuse the search window's end date rather than recomputing
        # "today" a second time, avoiding a midnight-boundary mismatch
        # between the two.
        resolved_date = target_date or search_summary.until
        digest_path, digest_stats = write_digest(cfg, database, resolved_date)

    logger.info("Daily run completed")
    return DailySummary(
        search=search_summary,
        ranking=ranking_summary,
        analysis=analysis_summary,
        digest_path=digest_path,
        digest_stats=digest_stats,
    )
