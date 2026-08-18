"""Stage 1 — cheap deterministic filtering, before any LLM call.

Eliminates papers that don't match any configured topic keyword or
enabled author, so Stage 2 (LLM relevance scoring) only spends API
calls on papers with at least a plausible signal.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from literature_radar.config import AppConfig
from literature_radar.models import Paper


@dataclass
class DeterministicMatch:
    passed: bool
    matched_topics: list[str] = field(default_factory=list)
    matched_keywords: list[str] = field(default_factory=list)
    matched_author: str | None = None


def _contains(haystack: str | None, needle: str) -> bool:
    """Word-boundary, case-insensitive match. Plain substring containment
    would let short keywords like "V1" match inside unrelated tokens
    (e.g. "AV1 codec", "v1.2") — a cheap, high-recall Stage 1 filter
    should still avoid that easy class of false positive; genuinely
    ambiguous whole-word matches (e.g. "V1" the visual area vs. "RECIST
    v1" a scoring-criteria version) are left for Stage 2's LLM judgment,
    which is what that stage exists for."""
    if not haystack:
        return False
    pattern = r"\b" + re.escape(needle) + r"\b"
    return re.search(pattern, haystack, re.IGNORECASE) is not None


def evaluate(paper: Paper, cfg: AppConfig) -> DeterministicMatch:
    matched_topics: list[str] = []
    matched_keywords: list[str] = []

    for topic in cfg.topics:
        topic_hit = False
        for keyword in topic.keywords:
            if _contains(paper.title, keyword) or _contains(paper.abstract, keyword):
                matched_keywords.append(keyword)
                topic_hit = True
        if topic_hit:
            matched_topics.append(topic.name)

    matched_author = _match_author(paper, cfg)

    return DeterministicMatch(
        passed=bool(matched_topics) or matched_author is not None,
        matched_topics=matched_topics,
        matched_keywords=matched_keywords,
        matched_author=matched_author,
    )


def _match_author(paper: Paper, cfg: AppConfig) -> str | None:
    enabled_authors = [a.name for a in cfg.authors if a.enabled]
    if not enabled_authors or not paper.authors:
        return None

    paper_authors_lower = [a.lower() for a in paper.authors]
    for author in enabled_authors:
        author_lower = author.lower()
        for paper_author in paper_authors_lower:
            if author_lower in paper_author or paper_author in author_lower:
                return author
    return None
