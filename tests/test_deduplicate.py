from datetime import date

from literature_radar.models import Paper, SourceName
from literature_radar.retrieval.deduplicate import deduplicate, identity_key


def openalex_paper(**overrides) -> Paper:
    defaults = {
        "title": "Visual Imagery and the Brain",
        "authors": ["Ann Researcher", "Ben Researcher"],
        "abstract": "Short abstract.",
        "publication_date": date(2026, 8, 17),
        "journal": "NeuroJournal",
        "doi": "10.1000/xyz123",
        "openalex_id": "W123",
        "citation_count": 5,
        "source": SourceName.OPENALEX,
        "source_id": "W123",
    }
    defaults.update(overrides)
    return Paper(**defaults)


def pubmed_paper(**overrides) -> Paper:
    defaults = {
        "title": "Visual imagery and the brain.",  # slightly different formatting
        "authors": ["Researcher A"],
        "abstract": "A considerably longer abstract with more methodological detail than the short one.",
        "publication_date": date(2026, 8, 17),
        "journal": None,
        "doi": "https://doi.org/10.1000/XYZ123",  # same DOI, different casing/format
        "pmid": "99999999",
        "citation_count": None,
        "source": SourceName.PUBMED,
        "source_id": "99999999",
    }
    defaults.update(overrides)
    return Paper(**defaults)


def test_identity_key_prefers_doi_over_other_ids():
    paper = openalex_paper()
    assert identity_key(paper) == ("doi", "10.1000/xyz123")


def test_identity_key_falls_back_to_pmid():
    paper = pubmed_paper(doi=None)
    assert identity_key(paper) == ("pmid", "99999999")


def test_identity_key_falls_back_to_arxiv_id():
    paper = Paper(title="X", source=SourceName.ARXIV, source_id="1234.5678", arxiv_id="1234.5678")
    assert identity_key(paper) == ("arxiv_id", "1234.5678")


def test_identity_key_falls_back_to_openalex_id():
    paper = Paper(title="X", source=SourceName.OPENALEX, source_id="W1", openalex_id="W1")
    assert identity_key(paper) == ("openalex_id", "w1")


def test_identity_key_falls_back_to_title_author_year():
    paper = Paper(
        title="Some Paper",
        authors=["Jane Doe"],
        publication_date=date(2026, 1, 1),
        source=SourceName.OPENALEX,
        source_id="W1",
    )
    assert identity_key(paper) == ("title", "some paper|jane doe|2026")


def test_identity_key_none_when_no_signal_available():
    paper = Paper(title="Some Paper", source=SourceName.OPENALEX, source_id="W1")
    assert identity_key(paper) is None


def test_deduplicate_merges_same_doi_across_sources():
    a = openalex_paper()
    b = pubmed_paper()

    merged = deduplicate([a, b])

    assert len(merged) == 1
    paper = merged[0]
    # primary (first-seen) title/source kept
    assert paper.title == "Visual Imagery and the Brain"
    assert paper.source == SourceName.OPENALEX
    # identifiers merged from both sources
    assert paper.doi == "10.1000/xyz123"
    assert paper.openalex_id == "W123"
    assert paper.pmid == "99999999"
    # richer abstract wins
    assert paper.abstract == b.abstract
    # citation count kept from the source that had one
    assert paper.citation_count == 5


def test_deduplicate_keeps_distinct_papers_separate():
    a = openalex_paper(doi="10.1000/aaa", openalex_id="W1", source_id="W1")
    b = openalex_paper(
        title="A Completely Different Paper",
        doi="10.1000/bbb",
        openalex_id="W2",
        source_id="W2",
    )

    merged = deduplicate([a, b])

    assert len(merged) == 2


def test_deduplicate_passes_through_unkeyed_papers():
    unkeyed_1 = Paper(title="No identifiers 1", source=SourceName.OPENALEX, source_id="X1")
    unkeyed_2 = Paper(title="No identifiers 2", source=SourceName.OPENALEX, source_id="X2")

    merged = deduplicate([unkeyed_1, unkeyed_2])

    assert len(merged) == 2


def test_deduplicate_three_way_duplicate_merges_into_one():
    a = openalex_paper()
    b = pubmed_paper()
    c = openalex_paper(doi="10.1000/xyz123", source_id="W123-dup")  # same doi, different source_id

    merged = deduplicate([a, b, c])

    assert len(merged) == 1
