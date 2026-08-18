"""Structured abstract analysis for papers that passed relevance scoring."""

from __future__ import annotations

import logging

from literature_radar.llm.base import LLMClient
from literature_radar.models import Paper, PaperAnalysis

logger = logging.getLogger("literature_radar.analysis")


def analyze(paper: Paper, llm_client: LLMClient) -> PaperAnalysis | None:
    """Returns None (rather than raising) on any LLM failure — timeout,
    malformed JSON, missing required fields — so one paper's failure
    never aborts the run."""
    try:
        return llm_client.analyze_paper(paper)
    except Exception:
        logger.exception('LLM abstract analysis failed for "%s"', paper.title)
        return None


def regenerate(paper: Paper, llm_client: LLMClient, feedback: str) -> PaperAnalysis | None:
    """Re-runs analysis with fact-check issues fed back in, per the PRD's
    "regenerate the summary with the identified issues" instruction."""
    try:
        return llm_client.analyze_paper(paper, feedback=feedback)
    except Exception:
        logger.exception('LLM regeneration failed for "%s"', paper.title)
        return None
