from datetime import date

import httpx

from literature_radar.models import SourceName
from literature_radar.sources.arxiv import (
    ArxivSource,
    _date_range_clause,
    _parse_arxiv_date,
    _parse_feed,
)

SAMPLE_FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom"
      xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2608.14378v1</id>
    <title>  Visual Imagery
     and the Brain  </title>
    <updated>2026-08-14T15:17:56Z</updated>
    <published>2026-08-14T15:17:56Z</published>
    <link href="https://arxiv.org/abs/2608.14378v1" rel="alternate" type="text/html"/>
    <link href="https://arxiv.org/pdf/2608.14378v1" rel="related" type="application/pdf" title="pdf"/>
    <summary>  This study investigates
    visual imagery in V1.  </summary>
    <category term="q-bio.NC" scheme="http://arxiv.org/schemas/atom"/>
    <arxiv:primary_category term="q-bio.NC"/>
    <author><name>A. Researcher</name></author>
    <author><name>B. Researcher</name></author>
  </entry>
</feed>
"""

EMPTY_FEED = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom"></feed>
"""


def _mock_client(feed_text: str, capture: dict | None = None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if capture is not None:
            capture.setdefault("requests", []).append(request)
        return httpx.Response(200, text=feed_text)

    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport)


def test_date_range_clause_format():
    clause = _date_range_clause(date(2026, 8, 10), date(2026, 8, 18))
    assert clause == "submittedDate:[202608100000 TO 202608182359]"


def test_parse_arxiv_date():
    assert _parse_arxiv_date("2026-08-14T15:17:56Z") == date(2026, 8, 14)
    assert _parse_arxiv_date(None) is None
    assert _parse_arxiv_date("not-a-date") is None


def test_parse_feed_normalizes_entry():
    papers = _parse_feed(SAMPLE_FEED)
    assert len(papers) == 1
    paper = papers[0]
    assert paper.title == "Visual Imagery and the Brain"
    assert paper.abstract == "This study investigates visual imagery in V1."
    assert paper.authors == ["A. Researcher", "B. Researcher"]
    assert paper.publication_date == date(2026, 8, 14)
    assert paper.arxiv_id == "2608.14378v1"
    assert paper.source == SourceName.ARXIV
    assert paper.source_id == "2608.14378v1"
    assert paper.url == "https://arxiv.org/abs/2608.14378v1"
    assert paper.journal is None


def test_parse_feed_handles_no_entries():
    assert _parse_feed(EMPTY_FEED) == []


def test_parse_feed_handles_garbage():
    assert _parse_feed("not xml") == []


def test_search_keywords_builds_ti_abs_query_with_date_range():
    capture: dict = {}
    client = _mock_client(SAMPLE_FEED, capture)
    source = ArxivSource(client=client, min_request_interval_seconds=0)

    papers = source.search_keywords(
        ["visual imagery"], date(2026, 8, 10), date(2026, 8, 18)
    )

    assert len(papers) == 1
    query = capture["requests"][0].url.params.get("search_query")
    assert 'ti:"visual imagery"' in query
    assert 'abs:"visual imagery"' in query
    assert "submittedDate:[202608100000 TO 202608182359]" in query


def test_search_authors_builds_au_query():
    capture: dict = {}
    client = _mock_client(SAMPLE_FEED, capture)
    source = ArxivSource(client=client, min_request_interval_seconds=0)

    source.search_authors(["Jane Doe"], date(2026, 8, 10), date(2026, 8, 18))

    query = capture["requests"][0].url.params.get("search_query")
    assert 'au:"Jane Doe"' in query


def test_multiple_keywords_each_produce_one_request():
    capture: dict = {}
    client = _mock_client(SAMPLE_FEED, capture)
    source = ArxivSource(client=client, min_request_interval_seconds=0)

    papers = source.search_keywords(
        ["visual imagery", "V1"], date(2026, 8, 10), date(2026, 8, 18)
    )

    assert len(capture["requests"]) == 2
    assert len(papers) == 2


def test_search_handles_http_error_gracefully():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="error")

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    source = ArxivSource(client=client, min_request_interval_seconds=0)

    papers = source.search_keywords(["visual imagery"], date(2026, 8, 10), date(2026, 8, 18))

    assert papers == []
