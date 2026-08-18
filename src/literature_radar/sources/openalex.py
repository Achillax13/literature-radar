"""OpenAlex literature source.

Uses the public OpenAlex Works API (https://api.openalex.org/works).
No authentication is required; an optional `OPENALEX_EMAIL` env var puts
requests in OpenAlex's "polite pool" for higher rate limits.
"""

from __future__ import annotations

import logging
import os
from datetime import date

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from literature_radar.models import Paper, SourceName
from literature_radar.sources.base import LiteratureSource

logger = logging.getLogger("literature_radar.sources.openalex")

BASE_URL = "https://api.openalex.org/works"


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return False


class OpenAlexSource(LiteratureSource):
    """Queries OpenAlex once per keyword / author name, as required by the
    structured logging spec (one `[OpenAlex] Query: ...` / `Found: ...`
    pair per search term)."""

    name = "OpenAlex"

    def __init__(self, client: httpx.Client | None = None, per_page: int = 50):
        self._client = client
        self.per_page = per_page

    def search_keywords(self, keywords: list[str], since: date, until: date) -> list[Paper]:
        return self._run(keywords, since, until, mode="keyword")

    def search_authors(self, authors: list[str], since: date, until: date) -> list[Paper]:
        return self._run(authors, since, until, mode="author")

    def _run(self, terms: list[str], since: date, until: date, mode: str) -> list[Paper]:
        client = self._client or self._new_client()
        papers: list[Paper] = []
        try:
            for term in terms:
                if mode == "keyword":
                    papers.extend(self._search_one(client, since, until, search=term))
                else:
                    papers.extend(
                        self._search_one(
                            client, since, until, filter_extra=f"raw_author_name.search:{term}"
                        )
                    )
        finally:
            if self._client is None:
                client.close()
        return papers

    def _new_client(self) -> httpx.Client:
        email = os.environ.get("OPENALEX_EMAIL")
        params = {"mailto": email} if email else {}
        headers = {"User-Agent": "literature-radar (personal research tool)"}
        return httpx.Client(base_url=BASE_URL, headers=headers, params=params, timeout=30.0)

    def _search_one(
        self,
        client: httpx.Client,
        since: date,
        until: date,
        search: str | None = None,
        filter_extra: str | None = None,
    ) -> list[Paper]:
        label = search if search is not None else filter_extra
        logger.info('[OpenAlex] Query: "%s"', label)

        filters = [
            f"from_publication_date:{since.isoformat()}",
            f"to_publication_date:{until.isoformat()}",
        ]
        if filter_extra:
            filters.append(filter_extra)

        params: dict[str, str] = {"filter": ",".join(filters), "per_page": str(self.per_page)}
        if search:
            params["search"] = search

        try:
            data = self._request(client, params)
        except httpx.HTTPError as exc:
            logger.warning('[OpenAlex] Request failed for "%s": %s', label, exc)
            return []
        except ValueError as exc:  # malformed JSON
            logger.warning('[OpenAlex] Malformed response for "%s": %s', label, exc)
            return []

        results = data.get("results", []) if isinstance(data, dict) else []
        papers = [p for p in (self._to_paper(item) for item in results) if p is not None]
        logger.info("[OpenAlex] Found: %d papers", len(papers))
        return papers

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_is_retryable),
    )
    def _request(self, client: httpx.Client, params: dict[str, str]) -> dict:
        response = client.get(BASE_URL, params=params)
        response.raise_for_status()
        return response.json()

    @staticmethod
    def _to_paper(item: dict) -> Paper | None:
        try:
            openalex_id = _short_id(item.get("id"))
            title = item.get("display_name") or item.get("title")
            if not openalex_id or not title:
                return None

            authors = [
                authorship.get("author", {}).get("display_name")
                for authorship in (item.get("authorships") or [])
            ]
            authors = [a for a in authors if a]

            primary_location = item.get("primary_location") or {}
            source_info = primary_location.get("source") or {}
            journal = source_info.get("display_name")

            ids = item.get("ids") or {}
            doi = _strip_prefix(item.get("doi") or ids.get("doi"), "https://doi.org/")
            pmid = _strip_prefix(ids.get("pmid"), "https://pubmed.ncbi.nlm.nih.gov/")

            url = (
                primary_location.get("landing_page_url")
                or (f"https://doi.org/{doi}" if doi else None)
                or f"https://openalex.org/{openalex_id}"
            )

            return Paper(
                title=title,
                authors=authors,
                abstract=_reconstruct_abstract(item.get("abstract_inverted_index")),
                publication_date=_parse_date(item.get("publication_date")),
                journal=journal,
                doi=doi,
                pmid=pmid,
                openalex_id=openalex_id,
                url=url,
                citation_count=item.get("cited_by_count"),
                source=SourceName.OPENALEX,
                source_id=openalex_id,
            )
        except Exception:
            logger.exception("[OpenAlex] Failed to normalize result: %r", item.get("id"))
            return None


def _short_id(full_id: str | None) -> str | None:
    return full_id.rsplit("/", 1)[-1] if full_id else None


def _strip_prefix(value: str | None, prefix: str) -> str | None:
    if not value:
        return None
    return value.removeprefix(prefix)


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _reconstruct_abstract(inverted_index: dict[str, list[int]] | None) -> str | None:
    if not inverted_index:
        return None
    positions: dict[int, str] = {}
    for word, idxs in inverted_index.items():
        for idx in idxs:
            positions[idx] = word
    if not positions:
        return None
    return " ".join(positions[i] for i in sorted(positions))
