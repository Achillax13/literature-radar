"""Source interface that every literature provider must implement.

Concrete sources (OpenAlex, PubMed, arXiv, Crossref, and eventually
Google Scholar) are implemented in later phases under this package. The
retrieval pipeline depends only on this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import date

from literature_radar.models import Paper


class LiteratureSource(ABC):
    """Common interface for all literature discovery sources."""

    name: str

    @abstractmethod
    def search_keywords(self, keywords: list[str], since: date, until: date) -> list[Paper]:
        """Search by keyword/topic within a publication date range."""

    @abstractmethod
    def search_authors(self, authors: list[str], since: date, until: date) -> list[Paper]:
        """Search by author name within a publication date range."""
