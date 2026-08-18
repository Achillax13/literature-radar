"""Stage 2 — LLM relevance scoring for papers that passed Stage 1."""

from __future__ import annotations

import logging

from literature_radar.config import AppConfig
from literature_radar.llm.base import LLMClient
from literature_radar.models import Paper, RelevanceAssessment

logger = logging.getLogger("literature_radar.ranking")


def assess(paper: Paper, cfg: AppConfig, llm_client: LLMClient) -> RelevanceAssessment | None:
    """Returns None (rather than raising) on any LLM failure — timeout,
    malformed JSON, out-of-range scores — so one paper's failure never
    aborts the run."""
    topic_names = [t.name for t in cfg.topics]
    try:
        return llm_client.assess_relevance(paper, topic_names)
    except Exception:
        logger.exception('LLM relevance assessment failed for "%s"', paper.title)
        return None
