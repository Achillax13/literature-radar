from datetime import UTC, date, datetime

from literature_radar.database import Database
from literature_radar.models import Paper, PaperAnalysis, RelevanceAssessment, SourceName


def make_full_analysis(**overrides) -> PaperAnalysis:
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


def test_list_papers_for_full_analysis_excludes_below_threshold(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    low_id = db.upsert_paper(Paper(title="Low", source=SourceName.OPENALEX, source_id="W1"))
    high_id = db.upsert_paper(Paper(title="High", source=SourceName.OPENALEX, source_id="W2"))
    db.save_relevance(low_id, RelevanceAssessment(relevance_score=30, importance_score=30, reason="x"))
    db.save_relevance(high_id, RelevanceAssessment(relevance_score=90, importance_score=90, reason="x"))

    candidates = db.list_papers_for_full_analysis(min_relevance_score=60)

    assert [pid for pid, _ in candidates] == [high_id]


def test_list_papers_for_full_analysis_excludes_already_analyzed(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="P", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=90, importance_score=90, reason="x"))

    assert len(db.list_papers_for_full_analysis(60)) == 1

    db.save_analysis(paper_id, make_full_analysis())

    assert db.list_papers_for_full_analysis(60) == []


def test_save_analysis_updates_scores_and_json(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="P", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=70, importance_score=70, reason="x"))
    db.save_analysis(paper_id, make_full_analysis(relevance_score=95, importance_score=92))

    with db.connect() as conn:
        row = conn.execute(
            "SELECT relevance_score, importance_score, analysis_json FROM paper_analysis WHERE paper_id = ?",
            (paper_id,),
        ).fetchone()

    assert row["relevance_score"] == 95
    assert row["importance_score"] == 92
    assert "research_question" in row["analysis_json"]


def test_record_and_query_search_run(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    today = datetime.now(UTC).date()
    db.record_search_run(lookback_days=2, raw_candidates=100, unique_candidates=80)

    stats = db.latest_search_run_stats(today)

    assert stats == (100, 80)


def test_latest_search_run_stats_returns_none_when_missing(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    assert db.latest_search_run_stats(date(2000, 1, 1)) is None


def test_list_analyzed_papers_for_date(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="P", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=70, importance_score=70, reason="x"))
    db.save_analysis(paper_id, make_full_analysis())

    today = datetime.now(UTC).date()
    records = db.list_analyzed_papers_for_date(today)

    assert len(records) == 1
    assert records[0]["paper"].title == "P"
    assert records[0]["analysis"].research_question == "Q"

    assert db.list_analyzed_papers_for_date(date(2000, 1, 1)) == []


def test_list_analyzed_papers_for_date_excludes_relevance_only_rows(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    paper_id = db.upsert_paper(Paper(title="P", source=SourceName.OPENALEX, source_id="W1"))
    db.save_relevance(paper_id, RelevanceAssessment(relevance_score=90, importance_score=90, reason="x"))

    assert db.list_analyzed_papers_for_date(datetime.now(UTC).date()) == []


def test_list_excluded_papers_for_date(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    stage1_rejected_id = db.upsert_paper(
        Paper(title="Stage1 rejected", source=SourceName.OPENALEX, source_id="W1")
    )
    stage2_excluded_id = db.upsert_paper(
        Paper(title="Stage2 excluded", source=SourceName.OPENALEX, source_id="W2")
    )
    included_id = db.upsert_paper(Paper(title="Included", source=SourceName.OPENALEX, source_id="W3"))

    db.save_relevance(
        stage1_rejected_id, RelevanceAssessment(relevance_score=0, importance_score=0, reason="stage1")
    )
    db.save_relevance(
        stage2_excluded_id, RelevanceAssessment(relevance_score=40, importance_score=40, reason="borderline")
    )
    db.save_relevance(
        included_id, RelevanceAssessment(relevance_score=90, importance_score=90, reason="great")
    )

    excluded = db.list_excluded_papers_for_date(datetime.now(UTC).date(), min_relevance_score=60)

    assert [e["title"] for e in excluded] == ["Stage2 excluded"]
    assert excluded[0]["reason"] == "borderline"


def test_save_and_count_digest_run(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    assert db.count_digest_runs() == 0

    today = datetime.now(UTC).date()
    db.save_digest_run(
        target_date=today,
        output_path="output/daily/x.md",
        papers_discovered=10,
        papers_unique=8,
        papers_relevant=3,
        papers_essential=1,
    )

    assert db.count_digest_runs() == 1

    # Re-running for the same date upserts rather than duplicating.
    db.save_digest_run(
        target_date=today,
        output_path="output/daily/x.md",
        papers_discovered=12,
        papers_unique=9,
        papers_relevant=4,
        papers_essential=2,
    )

    assert db.count_digest_runs() == 1
