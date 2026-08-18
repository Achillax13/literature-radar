"""Canonical data models for the literature radar pipeline.

All external API results are converted into these models before entering
the rest of the pipeline. Downstream code must not depend on any
source-specific representation.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from enum import Enum

from pydantic import BaseModel, Field


class SourceName(str, Enum):
    OPENALEX = "openalex"
    PUBMED = "pubmed"
    ARXIV = "arxiv"
    CROSSREF = "crossref"
    GOOGLE_SCHOLAR = "google_scholar"


class Paper(BaseModel):
    """Canonical representation of a single paper, independent of source."""

    title: str
    authors: list[str] = Field(default_factory=list)
    abstract: str | None = None
    publication_date: date | None = None

    journal: str | None = None

    doi: str | None = None
    pmid: str | None = None
    arxiv_id: str | None = None
    openalex_id: str | None = None

    url: str | None = None

    citation_count: int | None = None

    source: SourceName
    source_id: str

    retrieved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class RelevanceAssessment(BaseModel):
    """Structured output of Stage 2 LLM relevance scoring."""

    relevance_score: int = Field(ge=0, le=100)
    importance_score: int = Field(ge=0, le=100)
    reason: str
    matched_topics: list[str] = Field(default_factory=list)


class PaperAnalysis(BaseModel):
    """Structured output of LLM abstract analysis."""

    research_question: str
    methods: str
    main_findings: str
    novelty: str
    limitations: str
    why_it_matters: str
    relevance_to_configured_topics: str
    relevance_score: int = Field(ge=0, le=100)
    importance_score: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0)


class FactCheckResult(BaseModel):
    """Output of the lightweight fact-checking verifier."""

    passed: bool
    issues: list[str] = Field(default_factory=list)
