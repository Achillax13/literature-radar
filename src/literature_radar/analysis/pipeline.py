"""Structured abstract analysis pipeline.

Runs `LLMClient.analyze_paper` on papers that already have a Stage 2
relevance score at or above the configured minimum, and don't yet have a
full structured analysis. Papers that never cleared Stage 2 are not
considered here — a paper's abstract is only worth a full analysis call
once it's known to be relevant.

Each analysis is then fact-checked against the paper's original title
and abstract. On failure, one regeneration attempt is made with the
fact-check issues fed back into the prompt (per the PRD's "regenerate
the summary with the identified issues" instruction) — not looped
further, to bound cost and avoid the run hanging on a stubborn paper.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from literature_radar.analysis.analyzer import analyze, regenerate
from literature_radar.analysis.fact_checker import fact_check
from literature_radar.config import AppConfig
from literature_radar.database import Database
from literature_radar.llm.base import LLMClient
from literature_radar.llm.provider import get_llm_client
from literature_radar.models import Paper, PaperAnalysis

logger = logging.getLogger("literature_radar.analysis")


@dataclass
class AnalysisSummary:
    considered: int
    analyzed: int
    errors: int
    fact_check_passed: int
    fact_check_failed: int
    regenerated: int


def run_analysis(cfg: AppConfig, database: Database, dry_run: bool = False) -> AnalysisSummary:
    candidates = database.list_papers_for_full_analysis(cfg.ranking.minimum_relevance_score)
    logger.info("Candidates for full analysis: %d", len(candidates))

    if dry_run:
        logger.info("Dry run: skipping LLM calls and database writes")
        return AnalysisSummary(
            considered=len(candidates),
            analyzed=0,
            errors=0,
            fact_check_passed=0,
            fact_check_failed=0,
            regenerated=0,
        )

    analyzed = 0
    errors = 0
    fc_passed = 0
    fc_failed = 0
    regenerated = 0

    if candidates:
        try:
            llm_client = get_llm_client()
        except Exception:
            logger.exception("Could not initialize LLM client, skipping abstract analysis")
            llm_client = None

        if llm_client is not None:
            for paper_id, paper in candidates:
                result = analyze(paper, llm_client)
                if result is None:
                    errors += 1
                    continue

                passed, result, was_regenerated = _fact_check_and_maybe_regenerate(
                    paper, result, llm_client
                )
                if was_regenerated:
                    regenerated += 1
                if passed is True:
                    fc_passed += 1
                elif passed is False:
                    fc_failed += 1

                database.save_analysis(paper_id, result, fact_check_passed=passed)
                analyzed += 1

    logger.info(
        "Analyzed: %d (errors: %d, fact-check passed: %d, failed: %d, regenerated: %d)",
        analyzed,
        errors,
        fc_passed,
        fc_failed,
        regenerated,
    )
    return AnalysisSummary(
        considered=len(candidates),
        analyzed=analyzed,
        errors=errors,
        fact_check_passed=fc_passed,
        fact_check_failed=fc_failed,
        regenerated=regenerated,
    )


def _fact_check_and_maybe_regenerate(
    paper: Paper, result: PaperAnalysis, llm_client: LLMClient
) -> tuple[bool | None, PaperAnalysis, bool]:
    fc_result = fact_check(paper, result, llm_client)
    if fc_result is None:
        return None, result, False  # fact-check itself failed; analysis kept unverified

    if fc_result.passed:
        return True, result, False

    logger.warning('Fact check failed for "%s": %s', paper.title, fc_result.issues)
    feedback = "; ".join(fc_result.issues) or "The generated summary did not accurately reflect the abstract."
    revised = regenerate(paper, llm_client, feedback)
    if revised is None:
        return False, result, False

    revised_fc = fact_check(paper, revised, llm_client)
    if revised_fc is None:
        return None, revised, True
    return revised_fc.passed, revised, True
