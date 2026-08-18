"""PubMed literature source, using the official NCBI E-utilities API.

Two calls per search term:
  1. esearch — resolve the term + date range to a list of PMIDs
  2. efetch  — fetch full records (title, authors, abstract, journal, DOI)
              for those PMIDs as XML

No HTML scraping. An optional `NCBI_API_KEY` env var raises the rate
limit from 3 to 10 requests/second.
"""

from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from datetime import date

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from literature_radar.models import Paper, SourceName
from literature_radar.sources.base import LiteratureSource

logger = logging.getLogger("literature_radar.sources.pubmed")

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6,
    "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
}


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return False


class PubmedSource(LiteratureSource):
    """Queries PubMed once per keyword / author name, matching the same
    structured logging convention as the other sources."""

    name = "PubMed"

    def __init__(self, client: httpx.Client | None = None, per_page: int = 50):
        self._client = client
        self.per_page = per_page

    def search_keywords(self, keywords: list[str], since: date, until: date) -> list[Paper]:
        return self._run(keywords, since, until, field=None)

    def search_authors(self, authors: list[str], since: date, until: date) -> list[Paper]:
        return self._run(authors, since, until, field="Author")

    def _run(self, terms: list[str], since: date, until: date, field: str | None) -> list[Paper]:
        client = self._client or self._new_client()
        papers: list[Paper] = []
        try:
            for term in terms:
                query = f"{term}[{field}]" if field else term
                papers.extend(self._search_one(client, query, since, until))
        finally:
            if self._client is None:
                client.close()
        return papers

    def _new_client(self) -> httpx.Client:
        headers = {"User-Agent": "literature-radar (personal research tool)"}
        return httpx.Client(headers=headers, timeout=30.0)

    def _api_key_params(self) -> dict[str, str]:
        key = os.environ.get("NCBI_API_KEY")
        return {"api_key": key} if key else {}

    def _search_one(self, client: httpx.Client, term: str, since: date, until: date) -> list[Paper]:
        logger.info('[PubMed] Query: "%s"', term)

        params = {
            "db": "pubmed",
            "term": term,
            "retmode": "json",
            "datetype": "pdat",
            "mindate": since.strftime("%Y/%m/%d"),
            "maxdate": until.strftime("%Y/%m/%d"),
            "retmax": str(self.per_page),
            **self._api_key_params(),
        }

        try:
            search_data = self._get_json(client, ESEARCH_URL, params)
        except httpx.HTTPError as exc:
            logger.warning('[PubMed] esearch failed for "%s": %s', term, exc)
            return []
        except ValueError as exc:
            logger.warning('[PubMed] Malformed esearch response for "%s": %s', term, exc)
            return []

        pmids = search_data.get("esearchresult", {}).get("idlist", [])
        if not pmids:
            logger.info("[PubMed] Found: 0 papers")
            return []

        try:
            xml_text = self._get_text(
                client,
                EFETCH_URL,
                {
                    "db": "pubmed",
                    "id": ",".join(pmids),
                    "rettype": "abstract",
                    "retmode": "xml",
                    **self._api_key_params(),
                },
            )
        except httpx.HTTPError as exc:
            logger.warning('[PubMed] efetch failed for "%s": %s', term, exc)
            return []

        papers = self._parse_efetch_xml(xml_text)
        logger.info("[PubMed] Found: %d papers", len(papers))
        return papers

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_is_retryable),
    )
    def _get_json(self, client: httpx.Client, url: str, params: dict[str, str]) -> dict:
        response = client.get(url, params=params)
        response.raise_for_status()
        return response.json()

    @retry(
        reraise=True,
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        retry=retry_if_exception(_is_retryable),
    )
    def _get_text(self, client: httpx.Client, url: str, params: dict[str, str]) -> str:
        response = client.get(url, params=params)
        response.raise_for_status()
        return response.text

    @classmethod
    def _parse_efetch_xml(cls, xml_text: str) -> list[Paper]:
        try:
            root = ET.fromstring(xml_text)
        except ET.ParseError as exc:
            logger.warning("[PubMed] Malformed efetch XML: %s", exc)
            return []

        papers: list[Paper] = []
        for article_elem in root.findall(".//PubmedArticle"):
            paper = cls._article_to_paper(article_elem)
            if paper is not None:
                papers.append(paper)
        return papers

    @classmethod
    def _article_to_paper(cls, article_elem: ET.Element) -> Paper | None:
        try:
            medline = article_elem.find("MedlineCitation")
            if medline is None:
                return None

            pmid = medline.findtext("PMID")
            article = medline.find("Article")
            if not pmid or article is None:
                return None

            title = article.findtext("ArticleTitle")
            if not title:
                return None

            abstract_texts = article.findall("Abstract/AbstractText")
            abstract = (
                " ".join(t.text for t in abstract_texts if t.text) if abstract_texts else None
            )

            journal = article.findtext("Journal/Title")

            authors = []
            for author_elem in article.findall("AuthorList/Author"):
                collective = author_elem.findtext("CollectiveName")
                if collective:
                    authors.append(collective)
                    continue
                last = author_elem.findtext("LastName")
                initials = author_elem.findtext("Initials")
                if last:
                    authors.append(f"{last} {initials}".strip() if initials else last)

            pub_date = _parse_pub_date(article.find("Journal/JournalIssue/PubDate"))

            doi = None
            for eloc in article.findall("ELocationID"):
                if eloc.get("EIdType") == "doi":
                    doi = eloc.text
                    break
            if not doi:
                for article_id in article_elem.findall(".//ArticleIdList/ArticleId"):
                    if article_id.get("IdType") == "doi":
                        doi = article_id.text
                        break

            return Paper(
                title=title,
                authors=authors,
                abstract=abstract,
                publication_date=pub_date,
                journal=journal,
                doi=doi,
                pmid=pmid,
                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                source=SourceName.PUBMED,
                source_id=pmid,
            )
        except Exception:
            logger.exception("[PubMed] Failed to normalize article")
            return None


def _parse_pub_date(pub_date_elem: ET.Element | None) -> date | None:
    if pub_date_elem is None:
        return None

    year_text = pub_date_elem.findtext("Year")
    if not year_text or not year_text.isdigit():
        return None
    year = int(year_text)

    month_text = pub_date_elem.findtext("Month")
    month = 1
    if month_text:
        if month_text.isdigit():
            month = int(month_text)
        else:
            month = _MONTHS.get(month_text[:3].lower(), 1)

    day_text = pub_date_elem.findtext("Day")
    day = int(day_text) if day_text and day_text.isdigit() else 1

    try:
        return date(year, month, day)
    except ValueError:
        return date(year, 1, 1)
