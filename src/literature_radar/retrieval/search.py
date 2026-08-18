"""Search orchestration: run enabled sources over configured topics/authors,
deduplicate, and store the resulting candidates.

In-batch cross-source duplicates (e.g. the same paper found via both
OpenAlex and PubMed in one run) are merged by `retrieval.deduplicate`.
Cross-run duplicates are additionally caught by the database's identity
lookup in `Database.upsert_paper`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from literature_radar.config import AppConfig
from literature_radar.database import Database
from literature_radar.models import Paper
from literature_radar.retrieval.deduplicate import deduplicate
from literature_radar.sources.arxiv import ArxivSource
from literature_radar.sources.base import LiteratureSource
from literature_radar.sources.openalex import OpenAlexSource
from literature_radar.sources.pubmed import PubmedSource

logger = logging.getLogger("literature_radar.retrieval")


@dataclass
class SearchSummary:
    since: date
    until: date
    raw_candidates: int
    unique_candidates: int
    stored: int


def calculate_date_range(lookback_days: int, today: date | None = None) -> tuple[date, date]:
    today = today or datetime.now(UTC).date()
    since = today - timedelta(days=lookback_days)
    return since, today


def build_sources(cfg: AppConfig) -> list[LiteratureSource]:
    sources: list[LiteratureSource] = []
    if cfg.sources.openalex.enabled:
        sources.append(OpenAlexSource())
    if cfg.sources.pubmed.enabled:
        sources.append(PubmedSource())
    if cfg.sources.arxiv.enabled:
        sources.append(ArxivSource())
    # Crossref joins here in a later phase, behind the same
    # LiteratureSource interface.
    return sources


def run_search(cfg: AppConfig, database: Database, dry_run: bool = False) -> SearchSummary:
    since, until = calculate_date_range(cfg.search.lookback_days)
    logger.info("Search started (window %s to %s)", since, until)

    sources = build_sources(cfg)
    if not sources:
        logger.warning("No enabled literature sources configured")

    keywords = [kw for topic in cfg.topics for kw in topic.keywords]
    author_names = [a.name for a in cfg.authors if a.enabled]

    candidates: list[Paper] = []
    for source in sources:
        if keywords:
            candidates.extend(_safe_call(source, "keyword", source.search_keywords, keywords, since, until))
        if author_names:
            candidates.extend(_safe_call(source, "author", source.search_authors, author_names, since, until))

    logger.info("Raw candidates: %d", len(candidates))

    deduped = deduplicate(candidates)
    logger.info("After deduplication: %d", len(deduped))

    stored = 0
    if not dry_run:
        for paper in deduped:
            database.upsert_paper(paper)
            stored += 1
        database.record_search_run(
            lookback_days=cfg.search.lookback_days,
            raw_candidates=len(candidates),
            unique_candidates=len(deduped),
        )
        logger.info("Stored candidates: %d", stored)
    else:
        logger.info("Dry run: skipped storing %d candidates", len(deduped))

    return SearchSummary(
        since=since,
        until=until,
        raw_candidates=len(candidates),
        unique_candidates=len(deduped),
        stored=stored,
    )


def _safe_call(source: LiteratureSource, kind: str, fn, terms, since, until) -> list[Paper]:
    try:
        return fn(terms, since, until)
    except Exception:
        logger.exception("[%s] %s search failed; continuing with other sources", source.name, kind)
        return []
