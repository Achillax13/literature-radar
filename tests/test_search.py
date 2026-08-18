from datetime import date

import literature_radar.retrieval.search as search_mod
from literature_radar.config import AppConfig, AuthorConfig, TopicConfig
from literature_radar.database import Database
from literature_radar.models import Paper, SourceName
from literature_radar.retrieval.search import calculate_date_range, run_search
from literature_radar.sources.base import LiteratureSource


class FakeSource(LiteratureSource):
    name = "Fake"

    def __init__(self, keyword_papers=None, author_papers=None, fail_keywords=False):
        self.keyword_papers = keyword_papers or []
        self.author_papers = author_papers or []
        self.fail_keywords = fail_keywords
        self.keyword_calls = []
        self.author_calls = []

    def search_keywords(self, keywords, since, until):
        self.keyword_calls.append((keywords, since, until))
        if self.fail_keywords:
            raise RuntimeError("source is down")
        return self.keyword_papers

    def search_authors(self, authors, since, until):
        self.author_calls.append((authors, since, until))
        return self.author_papers


def make_paper(source_id: str, **overrides) -> Paper:
    defaults = {
        "title": f"Paper {source_id}",
        "source": SourceName.OPENALEX,
        "source_id": source_id,
    }
    defaults.update(overrides)
    return Paper(**defaults)


def test_calculate_date_range():
    since, until = calculate_date_range(2, today=date(2026, 8, 18))
    assert since == date(2026, 8, 16)
    assert until == date(2026, 8, 18)


def test_run_search_stores_candidates(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    cfg = AppConfig(
        topics=[TopicConfig(name="Topic", keywords=["visual imagery"])],
        authors=[AuthorConfig(name="Jane Doe", enabled=True)],
    )

    source = FakeSource(
        keyword_papers=[make_paper("K1")],
        author_papers=[make_paper("A1")],
    )

    monkeypatch.setattr(search_mod, "build_sources", lambda _cfg: [source])

    summary = run_search(cfg, db)

    assert summary.raw_candidates == 2
    assert summary.unique_candidates == 2
    assert summary.stored == 2
    assert db.count_papers() == 2
    assert source.keyword_calls[0][0] == ["visual imagery"]
    assert source.author_calls[0][0] == ["Jane Doe"]


def test_run_search_deduplicates_candidates_across_sources(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    cfg = AppConfig(topics=[TopicConfig(name="Topic", keywords=["visual imagery"])])

    duplicate = make_paper("K1", doi="10.1000/xyz123")
    same_paper_other_source = make_paper("K2", doi="10.1000/xyz123")
    source = FakeSource(keyword_papers=[duplicate, same_paper_other_source])

    monkeypatch.setattr(search_mod, "build_sources", lambda _cfg: [source])

    summary = run_search(cfg, db)

    assert summary.raw_candidates == 2
    assert summary.unique_candidates == 1
    assert summary.stored == 1
    assert db.count_papers() == 1


def test_run_search_dry_run_does_not_store(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    cfg = AppConfig(topics=[TopicConfig(name="Topic", keywords=["visual imagery"])])
    source = FakeSource(keyword_papers=[make_paper("K1")])

    monkeypatch.setattr(search_mod, "build_sources", lambda _cfg: [source])

    summary = run_search(cfg, db, dry_run=True)

    assert summary.raw_candidates == 1
    assert summary.stored == 0
    assert db.count_papers() == 0


def test_run_search_continues_after_source_failure(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    cfg = AppConfig(topics=[TopicConfig(name="Topic", keywords=["visual imagery"])])
    failing_source = FakeSource(fail_keywords=True)

    monkeypatch.setattr(search_mod, "build_sources", lambda _cfg: [failing_source])

    summary = run_search(cfg, db)

    assert summary.raw_candidates == 0
    assert summary.stored == 0
