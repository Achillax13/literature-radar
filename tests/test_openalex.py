from datetime import date

import httpx

from literature_radar.models import SourceName
from literature_radar.sources.openalex import OpenAlexSource, _reconstruct_abstract

SAMPLE_WORK = {
    "id": "https://openalex.org/W7202333408",
    "doi": "https://doi.org/10.1000/xyz123",
    "title": "Visual Imagery and the Brain",
    "display_name": "Visual Imagery and the Brain",
    "publication_date": "2026-08-10",
    "cited_by_count": 3,
    "ids": {
        "openalex": "https://openalex.org/W7202333408",
        "pmid": "https://pubmed.ncbi.nlm.nih.gov/12345678",
    },
    "primary_location": {
        "landing_page_url": "https://example.org/paper",
        "source": {"display_name": "NeuroJournal"},
    },
    "authorships": [
        {"author": {"display_name": "A. Researcher"}},
        {"author": {"display_name": "B. Researcher"}},
    ],
    "abstract_inverted_index": {"Visual": [0], "imagery": [1], "engages": [2], "V1.": [3]},
}


def _client_returning(payload: dict, status_code: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code, json=payload)

    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport, base_url="https://api.openalex.org/works")


def test_reconstruct_abstract_orders_by_position():
    assert _reconstruct_abstract(SAMPLE_WORK["abstract_inverted_index"]) == (
        "Visual imagery engages V1."
    )


def test_reconstruct_abstract_handles_none():
    assert _reconstruct_abstract(None) is None
    assert _reconstruct_abstract({}) is None


def test_to_paper_normalizes_sample_work():
    paper = OpenAlexSource._to_paper(SAMPLE_WORK)
    assert paper is not None
    assert paper.title == "Visual Imagery and the Brain"
    assert paper.authors == ["A. Researcher", "B. Researcher"]
    assert paper.publication_date == date(2026, 8, 10)
    assert paper.journal == "NeuroJournal"
    assert paper.doi == "10.1000/xyz123"
    assert paper.pmid == "12345678"
    assert paper.openalex_id == "W7202333408"
    assert paper.source == SourceName.OPENALEX
    assert paper.source_id == "W7202333408"
    assert paper.citation_count == 3
    assert paper.abstract == "Visual imagery engages V1."


def test_to_paper_returns_none_when_title_missing():
    broken = dict(SAMPLE_WORK)
    broken.pop("title")
    broken.pop("display_name")
    assert OpenAlexSource._to_paper(broken) is None


def test_to_paper_survives_missing_optional_fields():
    minimal = {"id": "https://openalex.org/W1", "title": "Minimal Paper"}
    paper = OpenAlexSource._to_paper(minimal)
    assert paper is not None
    assert paper.authors == []
    assert paper.abstract is None
    assert paper.doi is None


def test_search_keywords_queries_once_per_keyword_and_parses_results():
    client = _client_returning({"results": [SAMPLE_WORK]})
    source = OpenAlexSource(client=client)

    papers = source.search_keywords(
        ["visual imagery", "V1"], date(2026, 8, 10), date(2026, 8, 18)
    )

    # one page of results per keyword => 2 keywords * 1 result each
    assert len(papers) == 2
    assert all(p.title == "Visual Imagery and the Brain" for p in papers)


def test_search_handles_http_error_gracefully():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="https://api.openalex.org/works")
    source = OpenAlexSource(client=client)

    papers = source.search_keywords(["visual imagery"], date(2026, 8, 10), date(2026, 8, 18))

    assert papers == []


def test_search_handles_malformed_json_gracefully():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"not json")

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="https://api.openalex.org/works")
    source = OpenAlexSource(client=client)

    papers = source.search_keywords(["visual imagery"], date(2026, 8, 10), date(2026, 8, 18))

    assert papers == []


def test_search_authors_uses_raw_author_name_filter():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["filter"] = request.url.params.get("filter")
        return httpx.Response(200, json={"results": []})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport, base_url="https://api.openalex.org/works")
    source = OpenAlexSource(client=client)

    source.search_authors(["Jane Doe"], date(2026, 8, 10), date(2026, 8, 18))

    assert "raw_author_name.search:Jane Doe" in captured["filter"]
