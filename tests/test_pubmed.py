import xml.etree.ElementTree as ET
from datetime import date

import httpx

from literature_radar.models import SourceName
from literature_radar.sources.pubmed import PubmedSource, _parse_pub_date

SAMPLE_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
<PubmedArticle>
  <MedlineCitation>
    <PMID>42607418</PMID>
    <Article>
      <Journal>
        <Title>NeuroJournal</Title>
        <JournalIssue><PubDate><Year>2026</Year><Month>Aug</Month><Day>17</Day></PubDate></JournalIssue>
      </Journal>
      <ArticleTitle>Visual Imagery and the Brain.</ArticleTitle>
      <ELocationID EIdType="doi" ValidYN="Y">10.1000/xyz123</ELocationID>
      <Abstract>
        <AbstractText>This study investigates visual imagery in V1.</AbstractText>
      </Abstract>
      <AuthorList CompleteYN="Y">
        <Author ValidYN="Y"><LastName>Researcher</LastName><ForeName>Ann</ForeName><Initials>A</Initials></Author>
        <Author ValidYN="Y"><LastName>Researcher</LastName><ForeName>Ben</ForeName><Initials>B</Initials></Author>
      </AuthorList>
    </Article>
  </MedlineCitation>
  <PubmedData>
    <ArticleIdList>
      <ArticleId IdType="pubmed">42607418</ArticleId>
      <ArticleId IdType="doi">10.1000/xyz123</ArticleId>
    </ArticleIdList>
  </PubmedData>
</PubmedArticle>
</PubmedArticleSet>
"""

MALFORMED_TITLE_XML = """<?xml version="1.0" ?>
<PubmedArticleSet>
<PubmedArticle>
  <MedlineCitation>
    <PMID>1</PMID>
    <Article><Journal><Title>X</Title></Journal></Article>
  </MedlineCitation>
</PubmedArticle>
</PubmedArticleSet>
"""


def _mock_client(esearch_payload: dict, efetch_text: str, capture: dict | None = None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if capture is not None:
            capture.setdefault("requests", []).append(request)
        if "esearch" in str(request.url):
            return httpx.Response(200, json=esearch_payload)
        return httpx.Response(200, text=efetch_text)

    transport = httpx.MockTransport(handler)
    return httpx.Client(transport=transport)


def test_parse_pub_date_numeric_month():
    elem = ET.fromstring("<PubDate><Year>2026</Year><Month>08</Month><Day>17</Day></PubDate>")
    assert _parse_pub_date(elem) == date(2026, 8, 17)


def test_parse_pub_date_named_month():
    elem = ET.fromstring("<PubDate><Year>2026</Year><Month>Aug</Month><Day>17</Day></PubDate>")
    assert _parse_pub_date(elem) == date(2026, 8, 17)


def test_parse_pub_date_year_only():
    elem = ET.fromstring("<PubDate><Year>2026</Year></PubDate>")
    assert _parse_pub_date(elem) == date(2026, 1, 1)


def test_parse_pub_date_missing_year_returns_none():
    elem = ET.fromstring("<PubDate><MedlineDate>2026 Aug-Sep</MedlineDate></PubDate>")
    assert _parse_pub_date(elem) is None


def test_parse_efetch_xml_normalizes_article():
    papers = PubmedSource._parse_efetch_xml(SAMPLE_XML)
    assert len(papers) == 1
    paper = papers[0]
    assert paper.title == "Visual Imagery and the Brain."
    assert paper.authors == ["Researcher A", "Researcher B"]
    assert paper.abstract == "This study investigates visual imagery in V1."
    assert paper.journal == "NeuroJournal"
    assert paper.publication_date == date(2026, 8, 17)
    assert paper.doi == "10.1000/xyz123"
    assert paper.pmid == "42607418"
    assert paper.source == SourceName.PUBMED
    assert paper.source_id == "42607418"
    assert paper.url == "https://pubmed.ncbi.nlm.nih.gov/42607418/"


def test_parse_efetch_xml_skips_article_without_title():
    papers = PubmedSource._parse_efetch_xml(MALFORMED_TITLE_XML)
    assert papers == []


def test_parse_efetch_xml_handles_garbage():
    assert PubmedSource._parse_efetch_xml("not xml at all") == []


def test_search_keywords_esearch_then_efetch():
    esearch_payload = {"esearchresult": {"idlist": ["42607418"]}}
    capture: dict = {}
    client = _mock_client(esearch_payload, SAMPLE_XML, capture)
    source = PubmedSource(client=client)

    papers = source.search_keywords(["visual imagery"], date(2026, 8, 10), date(2026, 8, 18))

    assert len(papers) == 1
    assert papers[0].title == "Visual Imagery and the Brain."
    # esearch then efetch
    urls = [str(r.url) for r in capture["requests"]]
    assert any("esearch" in u for u in urls)
    assert any("efetch" in u for u in urls)


def test_search_keywords_no_results_skips_efetch():
    capture: dict = {}
    client = _mock_client({"esearchresult": {"idlist": []}}, SAMPLE_XML, capture)
    source = PubmedSource(client=client)

    papers = source.search_keywords(["nonexistent topic"], date(2026, 8, 10), date(2026, 8, 18))

    assert papers == []
    urls = [str(r.url) for r in capture["requests"]]
    assert not any("efetch" in u for u in urls)


def test_search_authors_appends_author_field():
    capture: dict = {}
    client = _mock_client({"esearchresult": {"idlist": []}}, SAMPLE_XML, capture)
    source = PubmedSource(client=client)

    source.search_authors(["Jane Doe"], date(2026, 8, 10), date(2026, 8, 18))

    urls = [str(r.url) for r in capture["requests"]]
    assert any("Jane+Doe%5BAuthor%5D" in u or "Jane Doe[Author]" in u for u in urls)


def test_search_handles_esearch_http_error_gracefully():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "boom"})

    transport = httpx.MockTransport(handler)
    client = httpx.Client(transport=transport)
    source = PubmedSource(client=client)

    papers = source.search_keywords(["visual imagery"], date(2026, 8, 10), date(2026, 8, 18))

    assert papers == []
