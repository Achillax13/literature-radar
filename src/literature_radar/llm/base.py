"""Provider-agnostic LLM client interface.

The rest of the application must depend only on this interface, never on
a specific provider's SDK. Concrete providers are implemented in later
phases (Phase 6+) under this package.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from literature_radar.models import FactCheckResult, Paper, PaperAnalysis, RelevanceAssessment


class LLMClient(ABC):
    @abstractmethod
    def assess_relevance(self, paper: Paper, topics: list[str]) -> RelevanceAssessment:
        """Stage 2 relevance/importance scoring against configured topics."""

    @abstractmethod
    def analyze_paper(self, paper: Paper, feedback: str | None = None) -> PaperAnalysis:
        """Structured abstract analysis for papers that pass the relevance
        filter. `feedback` carries fact-check issues from a prior attempt,
        for regeneration — implementations should fold it into the prompt
        when present."""

    @abstractmethod
    def fact_check(self, paper: Paper, analysis: PaperAnalysis) -> FactCheckResult:
        """Verify a generated analysis against the original title/abstract."""
