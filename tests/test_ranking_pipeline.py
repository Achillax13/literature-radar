import literature_radar.ranking.pipeline as pipeline_mod
from literature_radar.config import AppConfig, AuthorConfig, TopicConfig
from literature_radar.database import Database
from literature_radar.llm.base import LLMClient
from literature_radar.models import Paper, RelevanceAssessment, SourceName
from literature_radar.ranking.pipeline import run_ranking


class FakeLLMClient(LLMClient):
    def __init__(self, scores_by_title: dict):
        self.scores_by_title = scores_by_title
        self.calls = []

    def assess_relevance(self, paper, topics):
        self.calls.append(paper.title)
        if paper.title not in self.scores_by_title:
            raise RuntimeError(f"unexpected paper: {paper.title}")
        relevance, importance = self.scores_by_title[paper.title]
        return RelevanceAssessment(
            relevance_score=relevance, importance_score=importance, reason="test", matched_topics=[]
        )

    def analyze_paper(self, paper):
        raise NotImplementedError

    def fact_check(self, paper, analysis):
        raise NotImplementedError


def make_cfg() -> AppConfig:
    return AppConfig(
        topics=[TopicConfig(name="Visual Imagery", keywords=["visual imagery"])],
        authors=[AuthorConfig(name="Jane Doe", enabled=True)],
        ranking={"minimum_relevance_score": 60, "high_priority_score": 85},
    )


def test_run_ranking_scores_matching_papers_and_rejects_others(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    matching_id = db.upsert_paper(
        Paper(title="A study of visual imagery", source=SourceName.OPENALEX, source_id="W1")
    )
    unrelated_id = db.upsert_paper(
        Paper(title="Something about tax policy", source=SourceName.OPENALEX, source_id="W2")
    )

    fake_llm = FakeLLMClient({"A study of visual imagery": (92, 88)})
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    summary = run_ranking(make_cfg(), db)

    assert summary.considered == 2
    assert summary.stage1_passed == 1
    assert summary.llm_scored == 1
    assert summary.relevant == 1
    assert summary.highly_important == 1
    assert fake_llm.calls == ["A study of visual imagery"]

    with db.connect() as conn:
        rows = {
            r["paper_id"]: (r["relevance_score"], r["importance_score"])
            for r in conn.execute("SELECT paper_id, relevance_score, importance_score FROM paper_analysis")
        }
    assert rows[matching_id] == (92, 88)
    assert rows[unrelated_id] == (0, 0)


def test_run_ranking_dry_run_makes_no_llm_calls_and_writes_nothing(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    db.upsert_paper(
        Paper(title="A study of visual imagery", source=SourceName.OPENALEX, source_id="W1")
    )

    fake_llm = FakeLLMClient({"A study of visual imagery": (92, 88)})
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    summary = run_ranking(make_cfg(), db, dry_run=True)

    assert summary.considered == 1
    assert summary.stage1_passed == 1
    assert summary.llm_scored == 0
    assert fake_llm.calls == []

    with db.connect() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM paper_analysis").fetchone()["n"]
    assert count == 0


def test_run_ranking_skips_already_analyzed_papers(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(
        Paper(title="A study of visual imagery", source=SourceName.OPENALEX, source_id="W1")
    )
    db.save_relevance(
        paper_id,
        RelevanceAssessment(relevance_score=70, importance_score=70, reason="already scored"),
    )

    fake_llm = FakeLLMClient({})
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    summary = run_ranking(make_cfg(), db)

    assert summary.considered == 0
    assert fake_llm.calls == []


def test_run_ranking_llm_client_unavailable_logs_and_continues(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    db.upsert_paper(
        Paper(title="A study of visual imagery", source=SourceName.OPENALEX, source_id="W1")
    )

    def raise_no_key():
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(pipeline_mod, "get_llm_client", raise_no_key)

    summary = run_ranking(make_cfg(), db)

    assert summary.stage1_passed == 1
    assert summary.llm_scored == 0
    assert summary.llm_errors == 0


def test_run_ranking_llm_error_on_one_paper_does_not_block_others(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    db.upsert_paper(
        Paper(title="A study of visual imagery", source=SourceName.OPENALEX, source_id="W1")
    )
    db.upsert_paper(
        Paper(title="Jane Doe on visual imagery too", source=SourceName.OPENALEX, source_id="W2")
    )

    fake_llm = FakeLLMClient({"A study of visual imagery": (70, 70)})
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    summary = run_ranking(make_cfg(), db)

    assert summary.stage1_passed == 2
    assert summary.llm_scored == 1
    assert summary.llm_errors == 1
