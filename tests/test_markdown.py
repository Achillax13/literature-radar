from datetime import UTC, date, datetime

from literature_radar.config import AppConfig, TopicConfig
from literature_radar.database import Database
from literature_radar.generation.markdown import generate_digest, write_digest
from literature_radar.models import Paper, PaperAnalysis, RelevanceAssessment, SourceName


def make_analysis(**overrides) -> PaperAnalysis:
    defaults = {
        "research_question": "Does V1 support imagery?",
        "methods": "7T fMRI in 20 participants.",
        "main_findings": "Imagery evoked V1 activity.",
        "novelty": "First at layer resolution.",
        "limitations": "Small sample.",
        "why_it_matters": "Clarifies imagery mechanisms.",
        "relevance_to_configured_topics": "Directly on visual imagery and V1.",
        "relevance_score": 90,
        "importance_score": 92,
        "confidence": 0.85,
    }
    defaults.update(overrides)
    return PaperAnalysis(**defaults)


def make_cfg() -> AppConfig:
    return AppConfig(
        topics=[TopicConfig(name="Visual Imagery", keywords=["visual imagery"])],
        ranking={"minimum_relevance_score": 60, "high_priority_score": 85},
    )


def add_analyzed_paper(db: Database, title: str, importance_score: int, relevance_score: int = 90, **paper_overrides):
    defaults = {"title": title, "source": SourceName.OPENALEX, "source_id": title, "doi": f"10.1000/{title}"}
    defaults.update(paper_overrides)
    paper_id = db.upsert_paper(Paper(**defaults))
    db.save_relevance(
        paper_id, RelevanceAssessment(relevance_score=relevance_score, importance_score=importance_score, reason="x")
    )
    db.save_analysis(paper_id, make_analysis(relevance_score=relevance_score, importance_score=importance_score))
    return paper_id


def test_generate_digest_places_papers_in_correct_tiers(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    add_analyzed_paper(db, "Essential Paper", importance_score=95)
    add_analyzed_paper(db, "Highly Important Paper", importance_score=82)
    add_analyzed_paper(db, "Relevant Paper", importance_score=72)

    content, stats = generate_digest(make_cfg(), db, datetime.now(UTC).date())

    assert "## 🔥 Most Important Papers" in content
    assert "Essential Paper" in content
    assert "## ⭐ Other Highly Relevant Papers" in content
    assert "Highly Important Paper" in content
    assert "## 🟡 Additional Papers Worth Knowing" in content
    assert "Relevant Paper" in content
    assert stats.essential == 1
    assert stats.highly_important == 1
    assert stats.relevant_or_peripheral == 1
    assert stats.highly_relevant == 2


def test_generate_digest_includes_frontmatter(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    target = date(2026, 8, 18)
    add_analyzed_paper(db, "Essential Paper", importance_score=95)

    content, _ = generate_digest(make_cfg(), db, target)

    assert content.startswith("---\n")
    assert 'title: "Daily Literature Digest — August 18, 2026"' in content
    assert "pubDate: 2026-08-18" in content
    assert "visual-imagery" in content


def test_generate_digest_includes_links(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    add_analyzed_paper(db, "Linked Paper", importance_score=95, doi="10.1000/xyz")

    content, _ = generate_digest(make_cfg(), db, datetime.now(UTC).date())

    assert "https://doi.org/10.1000/xyz" in content


def test_generate_digest_no_papers_shows_placeholder(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    content, stats = generate_digest(make_cfg(), db, datetime.now(UTC).date())

    assert "No papers met the relevance threshold today." in content
    assert stats.essential == 0


def test_generate_digest_shows_excluded_section(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()

    add_analyzed_paper(db, "Included Paper", importance_score=95)
    excluded_id = db.upsert_paper(
        Paper(title="Borderline Paper", source=SourceName.OPENALEX, source_id="Borderline")
    )
    db.save_relevance(
        excluded_id, RelevanceAssessment(relevance_score=40, importance_score=40, reason="Too tangential")
    )
    stage1_id = db.upsert_paper(Paper(title="Irrelevant", source=SourceName.OPENALEX, source_id="Irrelevant"))
    db.save_relevance(stage1_id, RelevanceAssessment(relevance_score=0, importance_score=0, reason="stage1"))

    content, _ = generate_digest(make_cfg(), db, datetime.now(UTC).date())

    assert "## Papers Monitored but Excluded" in content
    assert "Borderline Paper" in content
    assert "Too tangential" in content
    assert "Irrelevant" not in content  # stage1 rejections are not shown


def test_generate_digest_uses_search_run_stats_when_available(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    add_analyzed_paper(db, "Essential Paper", importance_score=95)
    db.record_search_run(lookback_days=2, raw_candidates=50, unique_candidates=40)

    _, stats = generate_digest(make_cfg(), db, datetime.now(UTC).date())

    assert stats.discovered == 50
    assert stats.unique == 40


def test_write_digest_creates_file_and_records_digest_run(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    add_analyzed_paper(db, "Essential Paper", importance_score=95)
    target = date(2026, 8, 18)

    path, stats = write_digest(make_cfg(), db, target, output_dir=tmp_path / "out")

    assert path.exists()
    assert path.name == "2026-08-18-literature-digest.md"
    assert stats.essential == 1
    assert db.count_digest_runs() == 1


def test_write_digest_rerun_overwrites_not_duplicates(tmp_path):
    db = Database(tmp_path / "test.db")
    db.init_schema()
    add_analyzed_paper(db, "Essential Paper", importance_score=95)
    target = date(2026, 8, 18)

    write_digest(make_cfg(), db, target, output_dir=tmp_path / "out")
    write_digest(make_cfg(), db, target, output_dir=tmp_path / "out")

    assert db.count_digest_runs() == 1
