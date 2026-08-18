"""Fact-checking a generated PaperAnalysis against the paper's original
title/abstract, per PRD section 20."""

from __future__ import annotations

import logging

from literature_radar.llm.base import LLMClient
from literature_radar.models import FactCheckResult, Paper, PaperAnalysis

logger = logging.getLogger("literature_radar.analysis")


def fact_check(paper: Paper, analysis: PaperAnalysis, llm_client: LLMClient) -> FactCheckResult | None:
    """Returns None (rather than raising) on any LLM failure, so a
    fact-check failure never aborts the run — the analysis is kept
    unverified rather than discarded."""
    try:
        return llm_client.fact_check(paper, analysis)
    except Exception:
        logger.exception('Fact check failed for "%s"', paper.title)
        return None
