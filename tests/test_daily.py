from datetime import date

import literature_radar.analysis.pipeline as analysis_pipeline
import literature_radar.ranking.pipeline as ranking_pipeline
import literature_radar.retrieval.search as search_mod
from literature_radar.config import AppConfig, TopicConfig
from literature_radar.daily import run_daily
from literature_radar.database import Database
from literature_radar.llm.base import LLMClient
from literature_radar.models import (
    FactCheckResult,
    Paper,
    PaperAnalysis,
    RelevanceAssessment,
    SourceName,
)
from literature_radar.sources.base import LiteratureSource


class FakeSource(LiteratureSource):
    name = "Fake"

    def __init__(self, papers):
        self.papers = papers

    def search_keywords(self, keywords, since, until):
        return self.papers

    def search_authors(self, authors, since, until):
        return []


class FakeLLMClient(LLMClient):
    def __init__(self):
        self.analyze_calls = 0

    def assess_relevance(self, paper, topics):
        return RelevanceAssessment(
            relevance_score=90, importance_score=88, reason="on-topic", matched_topics=topics[:1]
        )

    def analyze_paper(self, paper, feedback=None):
        self.analyze_calls += 1
        return PaperAnalysis(
            research_question="Q",
            methods="M",
            main_findings="F",
            novelty="N",
            limitations="L",
            why_it_matters="W",
            relevance_to_configured_topics="R",
            relevance_score=90,
            importance_score=88,
            confidence=0.8,
        )

    def fact_check(self, paper, analysis):
        return FactCheckResult(passed=True, issues=[])


def make_cfg(output_dir) -> AppConfig:
    return AppConfig(
        topics=[TopicConfig(name="Visual Imagery", keywords=["visual imagery"])],
        ranking={"minimum_relevance_score": 60, "high_priority_score": 85},
        output={"directory": str(output_dir)},
    )


def make_paper(source_id: str) -> Paper:
    return Paper(
        title="A study of visual imagery",
        abstract="We investigate visual imagery.",
        source=SourceName.OPENALEX,
        source_id=source_id,
    )


def test_run_daily_full_pipeline(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    source = FakeSource([make_paper("W1")])
    monkeypatch.setattr(search_mod, "build_sources", lambda _cfg: [source])

    fake_llm = FakeLLMClient()
    monkeypatch.setattr(ranking_pipeline, "get_llm_client", lambda: fake_llm)
    monkeypatch.setattr(analysis_pipeline, "get_llm_client", lambda: fake_llm)

    cfg = make_cfg(tmp_path / "out")
    summary = run_daily(cfg, db, target_date=date(2026, 8, 18))

    assert summary.search.stored == 1
    assert summary.ranking.stage1_passed == 1
    assert summary.ranking.llm_scored == 1
    assert summary.analysis.analyzed == 1
    assert summary.analysis.fact_check_passed == 1
    assert summary.digest_path is not None
    assert summary.digest_path.exists()
    assert summary.digest_path.name == "2026-08-18-literature-digest.md"
    assert summary.digest_stats.highly_relevant == 1

    content = summary.digest_path.read_text()
    assert "A study of visual imagery" in content


def test_run_daily_dry_run_writes_nothing(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    source = FakeSource([make_paper("W1")])
    monkeypatch.setattr(search_mod, "build_sources", lambda _cfg: [source])

    fake_llm = FakeLLMClient()
    monkeypatch.setattr(ranking_pipeline, "get_llm_client", lambda: fake_llm)
    monkeypatch.setattr(analysis_pipeline, "get_llm_client", lambda: fake_llm)

    cfg = make_cfg(tmp_path / "out")
    summary = run_daily(cfg, db, dry_run=True)

    assert summary.search.stored == 0
    assert summary.digest_path is None
    assert summary.digest_stats is None
    assert db.count_papers() == 0
    assert db.count_digest_runs() == 0


def test_run_daily_twice_is_idempotent(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    source = FakeSource([make_paper("W1")])
    monkeypatch.setattr(search_mod, "build_sources", lambda _cfg: [source])

    fake_llm = FakeLLMClient()
    monkeypatch.setattr(ranking_pipeline, "get_llm_client", lambda: fake_llm)
    monkeypatch.setattr(analysis_pipeline, "get_llm_client", lambda: fake_llm)

    cfg = make_cfg(tmp_path / "out")
    run_daily(cfg, db, target_date=date(2026, 8, 18))
    run_daily(cfg, db, target_date=date(2026, 8, 18))

    assert db.count_papers() == 1
    assert db.count_digest_runs() == 1
    # The paper was already fully analyzed on the first run, so the
    # second run's analyze stage should have nothing left to score.
    assert fake_llm.analyze_calls == 1


def test_run_daily_defaults_digest_date_to_search_window_end(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    source = FakeSource([make_paper("W1")])
    monkeypatch.setattr(search_mod, "build_sources", lambda _cfg: [source])

    fake_llm = FakeLLMClient()
    monkeypatch.setattr(ranking_pipeline, "get_llm_client", lambda: fake_llm)
    monkeypatch.setattr(analysis_pipeline, "get_llm_client", lambda: fake_llm)

    cfg = make_cfg(tmp_path / "out")
    summary = run_daily(cfg, db)  # no target_date

    assert summary.digest_path is not None
    assert summary.digest_path.name == f"{summary.search.until.isoformat()}-literature-digest.md"
