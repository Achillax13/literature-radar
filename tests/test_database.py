from datetime import date

from literature_radar.database import Database, normalize_title
from literature_radar.models import Paper, SourceName


def make_paper(source_id: str = "W1", **overrides) -> Paper:
    defaults = {
        "title": "Visual Imagery and the Brain",
        "authors": ["A. Researcher", "B. Researcher"],
        "abstract": "An abstract about visual imagery.",
        "publication_date": date(2026, 8, 18),
        "journal": "NeuroJournal",
        "doi": "10.1000/xyz123",
        "source": SourceName.OPENALEX,
        "source_id": source_id,
    }
    defaults.update(overrides)
    return Paper(**defaults)


def test_normalize_title_is_case_and_whitespace_insensitive():
    assert normalize_title("Visual Imagery and the Brain") == normalize_title(
        "  visual   imagery and the brain  "
    )


def test_init_schema_is_idempotent(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    db.init_schema()  # must not raise
    assert db.count_papers() == 0


def test_upsert_paper_inserts_once(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    first_id = db.upsert_paper(make_paper())
    second_id = db.upsert_paper(make_paper())  # same source/source_id

    assert first_id == second_id
    assert db.count_papers() == 1


def test_upsert_paper_distinct_source_ids_and_dois(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    db.upsert_paper(make_paper(source_id="W1"))
    db.upsert_paper(
        make_paper(source_id="W2", doi="10.1000/different", title="A Totally Different Paper")
    )

    assert db.count_papers() == 2


def test_upsert_paper_same_doi_different_source_id_merges(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    first_id = db.upsert_paper(make_paper(source_id="W1"))
    second_id = db.upsert_paper(make_paper(source_id="W1-alt"))  # same doi, different source_id

    assert first_id == second_id
    assert db.count_papers() == 1


def test_upsert_paper_matches_across_sources_by_doi(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    openalex_id = db.upsert_paper(
        Paper(
            title="Visual Imagery and the Brain",
            doi="10.1000/xyz123",
            openalex_id="W1",
            source=SourceName.OPENALEX,
            source_id="W1",
        )
    )
    pubmed_id = db.upsert_paper(
        Paper(
            title="Visual imagery and the brain.",
            doi="https://doi.org/10.1000/XYZ123",  # same DOI, different case/format
            pmid="12345",
            source=SourceName.PUBMED,
            source_id="12345",
        )
    )

    assert openalex_id == pubmed_id
    assert db.count_papers() == 1


def test_upsert_paper_matches_by_pmid(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    first_id = db.upsert_paper(
        Paper(title="A Paper", pmid="555", source=SourceName.PUBMED, source_id="555")
    )
    second_id = db.upsert_paper(
        Paper(title="A Paper (reindexed)", pmid="555", source=SourceName.OPENALEX, source_id="W9")
    )

    assert first_id == second_id
    assert db.count_papers() == 1


def test_upsert_paper_falls_back_to_title_author_year(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    first_id = db.upsert_paper(
        Paper(
            title="A Preprint With No Identifiers",
            authors=["Jane Doe"],
            publication_date=date(2026, 1, 1),
            source=SourceName.OPENALEX,
            source_id="W1",
        )
    )
    second_id = db.upsert_paper(
        Paper(
            title="a preprint with no identifiers",
            authors=["jane doe"],
            publication_date=date(2026, 1, 15),  # same year, different day
            source=SourceName.PUBMED,
            source_id="P1",
        )
    )

    assert first_id == second_id
    assert db.count_papers() == 1


def test_upsert_paper_does_not_merge_different_papers_with_similar_titles(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    db.upsert_paper(
        Paper(
            title="A Preprint",
            authors=["Jane Doe"],
            publication_date=date(2026, 1, 1),
            source=SourceName.OPENALEX,
            source_id="W1",
        )
    )
    db.upsert_paper(
        Paper(
            title="A Preprint",
            authors=["John Smith"],  # different first author
            publication_date=date(2026, 1, 1),
            source=SourceName.PUBMED,
            source_id="P1",
        )
    )

    assert db.count_papers() == 2


def test_upsert_paper_records_contributing_sources(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    db.upsert_paper(
        Paper(
            title="Visual Imagery and the Brain",
            doi="10.1000/xyz123",
            source=SourceName.OPENALEX,
            source_id="W1",
        )
    )
    db.upsert_paper(
        Paper(
            title="Visual Imagery and the Brain",
            doi="10.1000/xyz123",
            source=SourceName.PUBMED,
            source_id="P1",
        )
    )

    with db.connect() as conn:
        rows = conn.execute("SELECT source, source_id FROM sources ORDER BY source").fetchall()

    assert [(r["source"], r["source_id"]) for r in rows] == [
        ("openalex", "W1"),
        ("pubmed", "P1"),
    ]
