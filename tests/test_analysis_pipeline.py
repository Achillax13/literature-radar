import literature_radar.analysis.pipeline as pipeline_mod
from literature_radar.analysis.pipeline import run_analysis
from literature_radar.config import AppConfig
from literature_radar.database import Database
from literature_radar.llm.base import LLMClient
from literature_radar.models import (
    FactCheckResult,
    Paper,
    PaperAnalysis,
    RelevanceAssessment,
    SourceName,
)


class FakeLLMClient(LLMClient):
    def __init__(self, analyses_by_title: dict):
        self.analyses_by_title = analyses_by_title
        self.calls = []

    def assess_relevance(self, paper, topics):
        raise NotImplementedError

    def analyze_paper(self, paper):
        self.calls.append(paper.title)
        if paper.title not in self.analyses_by_title:
            raise RuntimeError(f"unexpected paper: {paper.title}")
        return self.analyses_by_title[paper.title]

    def fact_check(self, paper, analysis):
        raise NotImplementedError


def make_analysis(**overrides) -> PaperAnalysis:
    defaults = {
        "research_question": "Q",
        "methods": "M",
        "main_findings": "F",
        "novelty": "N",
        "limitations": "L",
        "why_it_matters": "W",
        "relevance_to_configured_topics": "R",
        "relevance_score": 90,
        "importance_score": 85,
        "confidence": 0.9,
    }
    defaults.update(overrides)
    return PaperAnalysis(**defaults)


def test_run_analysis_analyzes_qualifying_papers(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="Relevant Paper", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=80, importance_score=80, reason="x"))

    fake_llm = FakeLLMClient({"Relevant Paper": make_analysis()})
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    cfg = AppConfig(ranking={"minimum_relevance_score": 60, "high_priority_score": 85})
    summary = run_analysis(cfg, db)

    assert summary.considered == 1
    assert summary.analyzed == 1
    assert summary.errors == 0
    assert fake_llm.calls == ["Relevant Paper"]

    assert db.list_papers_for_full_analysis(60) == []


def test_run_analysis_excludes_below_threshold_papers(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="Weak Paper", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=30, importance_score=30, reason="x"))

    fake_llm = FakeLLMClient({})
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    cfg = AppConfig(ranking={"minimum_relevance_score": 60, "high_priority_score": 85})
    summary = run_analysis(cfg, db)

    assert summary.considered == 0
    assert fake_llm.calls == []


def test_run_analysis_dry_run_makes_no_llm_calls(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="Relevant Paper", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=80, importance_score=80, reason="x"))

    fake_llm = FakeLLMClient({"Relevant Paper": make_analysis()})
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    cfg = AppConfig(ranking={"minimum_relevance_score": 60, "high_priority_score": 85})
    summary = run_analysis(cfg, db, dry_run=True)

    assert summary.considered == 1
    assert summary.analyzed == 0
    assert fake_llm.calls == []


def test_run_analysis_llm_unavailable_degrades_gracefully(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="Relevant Paper", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=80, importance_score=80, reason="x"))

    def raise_no_key():
        raise RuntimeError("ANTHROPIC_API_KEY is not set")

    monkeypatch.setattr(pipeline_mod, "get_llm_client", raise_no_key)

    cfg = AppConfig(ranking={"minimum_relevance_score": 60, "high_priority_score": 85})
    summary = run_analysis(cfg, db)

    assert summary.considered == 1
    assert summary.analyzed == 0
    assert summary.errors == 0


def test_run_analysis_one_paper_error_does_not_block_others(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    good_id = db.upsert_paper(Paper(title="Good Paper", source=SourceName.OPENALEX, source_id="W1"))
    bad_id = db.upsert_paper(Paper(title="Bad Paper", source=SourceName.OPENALEX, source_id="W2"))
    db.save_relevance(good_id, RelevanceAssessment(relevance_score=80, importance_score=80, reason="x"))
    db.save_relevance(bad_id, RelevanceAssessment(relevance_score=80, importance_score=80, reason="x"))

    fake_llm = FakeLLMClient({"Good Paper": make_analysis()})
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    cfg = AppConfig(ranking={"minimum_relevance_score": 60, "high_priority_score": 85})
    summary = run_analysis(cfg, db)

    assert summary.considered == 2
    assert summary.analyzed == 1
    assert summary.errors == 1


class FakeFactCheckingLLMClient(LLMClient):
    """Supports the fact-check/regeneration path: analyze_paper returns a
    different (better) analysis when called with feedback."""

    def __init__(self, fact_check_results: list, first_analysis: PaperAnalysis, revised_analysis=None):
        self.fact_check_results = list(fact_check_results)
        self.first_analysis = first_analysis
        self.revised_analysis = revised_analysis
        self.analyze_calls = []
        self.fact_check_calls = 0

    def assess_relevance(self, paper, topics):
        raise NotImplementedError

    def analyze_paper(self, paper, feedback=None):
        self.analyze_calls.append(feedback)
        if feedback is not None and self.revised_analysis is not None:
            return self.revised_analysis
        return self.first_analysis

    def fact_check(self, paper, analysis):
        self.fact_check_calls += 1
        return self.fact_check_results.pop(0)


def test_run_analysis_fact_check_pass_no_regeneration(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="Good Paper", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=80, importance_score=80, reason="x"))

    fake_llm = FakeFactCheckingLLMClient(
        fact_check_results=[FactCheckResult(passed=True, issues=[])],
        first_analysis=make_analysis(),
    )
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    cfg = AppConfig(ranking={"minimum_relevance_score": 60, "high_priority_score": 85})
    summary = run_analysis(cfg, db)

    assert summary.analyzed == 1
    assert summary.fact_check_passed == 1
    assert summary.fact_check_failed == 0
    assert summary.regenerated == 0
    assert fake_llm.analyze_calls == [None]  # only the initial call, no regeneration

    with db.connect() as conn:
        row = conn.execute(
            "SELECT fact_check_passed FROM paper_analysis WHERE paper_id = ?", (paper_id,)
        ).fetchone()
    assert row["fact_check_passed"] == 1


def test_run_analysis_regenerates_once_on_fact_check_failure(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="Flawed Paper", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=80, importance_score=80, reason="x"))

    revised = make_analysis(main_findings="Corrected finding")
    fake_llm = FakeFactCheckingLLMClient(
        fact_check_results=[
            FactCheckResult(passed=False, issues=["Claims causation not supported."]),
            FactCheckResult(passed=True, issues=[]),
        ],
        first_analysis=make_analysis(main_findings="Overclaimed finding"),
        revised_analysis=revised,
    )
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    cfg = AppConfig(ranking={"minimum_relevance_score": 60, "high_priority_score": 85})
    summary = run_analysis(cfg, db)

    assert summary.analyzed == 1
    assert summary.regenerated == 1
    assert summary.fact_check_passed == 1
    assert fake_llm.analyze_calls == [None, "Claims causation not supported."]
    assert fake_llm.fact_check_calls == 2

    with db.connect() as conn:
        row = conn.execute(
            "SELECT analysis_json, fact_check_passed FROM paper_analysis WHERE paper_id = ?", (paper_id,)
        ).fetchone()
    assert "Corrected finding" in row["analysis_json"]
    assert row["fact_check_passed"] == 1


def test_run_analysis_still_failing_after_regeneration_is_recorded(tmp_path, monkeypatch):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="Stubborn Paper", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=80, importance_score=80, reason="x"))

    fake_llm = FakeFactCheckingLLMClient(
        fact_check_results=[
            FactCheckResult(passed=False, issues=["Wrong sample size."]),
            FactCheckResult(passed=False, issues=["Still wrong."]),
        ],
        first_analysis=make_analysis(),
        revised_analysis=make_analysis(main_findings="Still not quite right"),
    )
    monkeypatch.setattr(pipeline_mod, "get_llm_client", lambda: fake_llm)

    cfg = AppConfig(ranking={"minimum_relevance_score": 60, "high_priority_score": 85})
    summary = run_analysis(cfg, db)

    # Only one regeneration attempt is made, even though it's still failing.
    assert summary.regenerated == 1
    assert summary.fact_check_failed == 1
    assert fake_llm.fact_check_calls == 2

    with db.connect() as conn:
        row = conn.execute(
            "SELECT fact_check_passed FROM paper_analysis WHERE paper_id = ?", (paper_id,)
        ).fetchone()
    assert row["fact_check_passed"] == 0
