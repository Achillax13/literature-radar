"""arXiv literature source, using the official arXiv API (Atom XML).

No HTML scraping. arXiv's usage guidelines ask API consumers to wait at
least 3 seconds between requests on a shared connection, so this source
self-throttles between successive calls.
"""

from __future__ import annotations

import logging
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from literature_radar.models import Paper, SourceName
from literature_radar.sources.base import LiteratureSource

logger = logging.getLogger("literature_radar.sources.arxiv")

API_URL = "https://export.arxiv.org/api/query"

ATOM_NS = "{http://www.w3.org/2005/Atom}"
ARXIV_NS = "{http://arxiv.org/schemas/atom}"

MIN_REQUEST_INTERVAL_SECONDS = 3.0


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return False


class ArxivSource(LiteratureSource):
    """Queries arXiv once per keyword / author name, matching the same
    structured logging convention as the other sources."""

    name = "arXiv"

    def __init__(
        self,
        client: httpx.Client | None = None,
        per_page: int = 50,
        min_request_interval_seconds: float = MIN_REQUEST_INTERVAL_SECONDS,
    ):
        self._client = client
        self.per_page = per_page
        self._min_request_interval_seconds = min_request_interval_seconds
        self._last_request_at: float | None = None

    def search_keywords(self, keywords: list[str], since: date, until: date) -> list[Paper]:
        return self._run(keywords, since, until, field="keyword")

    def search_authors(self, authors: list[str], since: date, until: date) -> list[Paper]:
        return self._run(authors, since, until, field="author")

    def _run(self, terms: list[str], since: date, until: date, field: str) -> list[Paper]:
        client = self._client or self._new_client()
        papers: list[Paper] = []
        try:
            for term in terms:
                if field == "keyword":
                    query = f'(ti:"{term}" OR abs:"{term}")'
                else:
                    query = f'au:"{term}"'
                query += f" AND {_date_range_clause(since, until)}"
                papers.extend(self._search_one(client, term, query))
        finally:
            if self._client is None:
                client.close()
        return papers

    def _new_client(self) -> httpx.Client:
        headers = {"User-Agent": "literature-radar (personal research tool)"}
        return httpx.Client(headers=headers, timeout=30.0, follow_redirects=True)

    def _search_one(self, client: httpx.Client, label: str, search_query: str) -> list[Paper]:
        logger.info('[arXiv] Query: "%s"', label)

        params = {
            "search_query": search_query,
            "start": "0",
            "max_results": str(self.per_page),
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }

        try:
            xml_text = self._get_text(client, params)
        except httpx.HTTPError as exc:
            logger.warning('[arXiv] Request failed for "%s": %s', label, exc)
            return []

        papers = _parse_feed(xml_text)
        logger.info("[arXiv] Found: %d papers", len(papers))
        return papers

    def _throttle(self) -> None:
        if self._last_request_at is not None:
            elapsed = time.monotonic() - self._last_request_at
            remaining = self._min_request_interval_seconds - elapsed
            if remaining > 0:
                time.sleep(remaining)
        self._last_request_at = time.monotonic()

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_is_retryable),
    )
    def _get_text(self, client: httpx.Client, params: dict[str, str]) -> str:
        self._throttle()
        response = client.get(API_URL, params=params)
        response.raise_for_status()
        return response.text


def _date_range_clause(since: date, until: date) -> str:
    since_str = since.strftime("%Y%m%d0000")
    until_str = until.strftime("%Y%m%d2359")
    return f"submittedDate:[{since_str} TO {until_str}]"


def _parse_feed(xml_text: str) -> list[Paper]:
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError as exc:
        logger.warning("[arXiv] Malformed feed XML: %s", exc)
        return []

    papers: list[Paper] = []
    for entry in root.findall(f"{ATOM_NS}entry"):
        paper = _entry_to_paper(entry)
        if paper is not None:
            papers.append(paper)
    return papers


def _entry_to_paper(entry) -> Paper | None:
    try:
        id_text = entry.findtext(f"{ATOM_NS}id")
        title = entry.findtext(f"{ATOM_NS}title")
        if not id_text or not title:
            return None

        arxiv_id = id_text.rsplit("/abs/", 1)[-1]
        title = " ".join(title.split())

        summary = entry.findtext(f"{ATOM_NS}summary")
        abstract = " ".join(summary.split()) if summary else None

        authors = [
            " ".join(name.split())
            for name in (
                author.findtext(f"{ATOM_NS}name")
                for author in entry.findall(f"{ATOM_NS}author")
            )
            if name
        ]

        publication_date = _parse_arxiv_date(entry.findtext(f"{ATOM_NS}published"))

        doi = entry.findtext(f"{ARXIV_NS}doi")

        url = None
        for link in entry.findall(f"{ATOM_NS}link"):
            if link.get("rel") == "alternate":
                url = link.get("href")
                break
        if not url:
            url = f"https://arxiv.org/abs/{arxiv_id}"

        return Paper(
            title=title,
            authors=authors,
            abstract=abstract,
            publication_date=publication_date,
            journal=None,
            doi=doi,
            arxiv_id=arxiv_id,
            url=url,
            source=SourceName.ARXIV,
            source_id=arxiv_id,
        )
    except Exception:
        logger.exception("[arXiv] Failed to normalize entry")
        return None


def _parse_arxiv_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value).date()
    except ValueError:
        return None
