"""Stage 1 + Stage 2 relevance ranking pipeline for stored candidates
that don't have a relevance assessment yet.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from literature_radar.config import AppConfig
from literature_radar.database import Database
from literature_radar.llm.provider import get_llm_client
from literature_radar.models import RelevanceAssessment
from literature_radar.ranking.deterministic import evaluate
from literature_radar.ranking.llm_ranker import assess

logger = logging.getLogger("literature_radar.ranking")

STAGE1_REJECTED_REASON = "Did not match any configured topic, keyword, or author (Stage 1 filter)."


@dataclass
class RankingSummary:
    considered: int
    stage1_passed: int
    llm_scored: int
    llm_errors: int
    relevant: int
    highly_important: int


def run_ranking(cfg: AppConfig, database: Database, dry_run: bool = False) -> RankingSummary:
    candidates = database.list_papers_for_ranking()
    logger.info("Candidates considered: %d", len(candidates))

    stage1_passed = []
    stage1_rejected_ids = []
    for paper_id, paper in candidates:
        match = evaluate(paper, cfg)
        if match.passed:
            stage1_passed.append((paper_id, paper))
        else:
            stage1_rejected_ids.append(paper_id)

    logger.info("Passed Stage 1: %d", len(stage1_passed))

    if dry_run:
        logger.info("Dry run: skipping LLM calls and database writes")
        return RankingSummary(
            considered=len(candidates),
            stage1_passed=len(stage1_passed),
            llm_scored=0,
            llm_errors=0,
            relevant=0,
            highly_important=0,
        )

    for paper_id in stage1_rejected_ids:
        database.save_relevance(
            paper_id,
            RelevanceAssessment(
                relevance_score=0,
                importance_score=0,
                reason=STAGE1_REJECTED_REASON,
                matched_topics=[],
            ),
        )

    llm_scored = 0
    llm_errors = 0
    relevant = 0
    highly_important = 0

    if stage1_passed:
        try:
            llm_client = get_llm_client()
        except Exception:
            logger.exception("Could not initialize LLM client, skipping Stage 2")
            llm_client = None

        if llm_client is not None:
            for paper_id, paper in stage1_passed:
                assessment = assess(paper, cfg, llm_client)
                if assessment is None:
                    llm_errors += 1
                    continue
                database.save_relevance(paper_id, assessment)
                llm_scored += 1
                if assessment.relevance_score >= cfg.ranking.minimum_relevance_score:
                    relevant += 1
                if assessment.importance_score >= cfg.ranking.high_priority_score:
                    highly_important += 1

    logger.info("Scored by LLM: %d (errors: %d)", llm_scored, llm_errors)

    return RankingSummary(
        considered=len(candidates),
        stage1_passed=len(stage1_passed),
        llm_scored=llm_scored,
        llm_errors=llm_errors,
        relevant=relevant,
        highly_important=highly_important,
    )
