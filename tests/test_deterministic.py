from literature_radar.config import AppConfig, AuthorConfig, TopicConfig
from literature_radar.models import Paper, SourceName
from literature_radar.ranking.deterministic import evaluate


def make_cfg(**overrides) -> AppConfig:
    defaults = {
        "topics": [TopicConfig(name="Visual Imagery", keywords=["visual imagery", "V1"])],
        "authors": [AuthorConfig(name="Jane Doe", enabled=True)],
    }
    defaults.update(overrides)
    return AppConfig(**defaults)


def make_paper(**overrides) -> Paper:
    defaults = {
        "title": "Something unrelated",
        "authors": [],
        "abstract": None,
        "source": SourceName.OPENALEX,
        "source_id": "W1",
    }
    defaults.update(overrides)
    return Paper(**defaults)


def test_matches_on_title_keyword():
    cfg = make_cfg()
    paper = make_paper(title="A study of visual imagery in humans")

    result = evaluate(paper, cfg)

    assert result.passed
    assert "Visual Imagery" in result.matched_topics
    assert "visual imagery" in result.matched_keywords


def test_matches_on_abstract_keyword():
    cfg = make_cfg()
    paper = make_paper(title="Unrelated title", abstract="We investigate V1 responses.")

    result = evaluate(paper, cfg)

    assert result.passed
    assert "Visual Imagery" in result.matched_topics


def test_matches_are_case_insensitive():
    cfg = make_cfg()
    paper = make_paper(title="VISUAL IMAGERY and cognition")

    result = evaluate(paper, cfg)

    assert result.passed


def test_matches_on_enabled_author():
    cfg = make_cfg()
    paper = make_paper(authors=["Jane Doe", "Someone Else"])

    result = evaluate(paper, cfg)

    assert result.passed
    assert result.matched_author == "Jane Doe"


def test_disabled_author_does_not_match():
    cfg = make_cfg(authors=[AuthorConfig(name="Jane Doe", enabled=False)])
    paper = make_paper(authors=["Jane Doe"])

    result = evaluate(paper, cfg)

    assert not result.passed
    assert result.matched_author is None


def test_no_match_fails():
    cfg = make_cfg()
    paper = make_paper(title="Completely unrelated economics paper", authors=["Someone Else"])

    result = evaluate(paper, cfg)

    assert not result.passed
    assert result.matched_topics == []


def test_short_keyword_does_not_match_inside_unrelated_token():
    cfg = make_cfg()
    paper = make_paper(
        title="A codec comparison", abstract="We benchmark the AV1 codec against alternatives."
    )

    result = evaluate(paper, cfg)

    assert not result.passed


def test_short_keyword_matches_as_standalone_word():
    cfg = make_cfg()
    paper = make_paper(title="Feedback signals in V1 during imagery")

    result = evaluate(paper, cfg)

    assert result.passed
    assert "V1" in result.matched_keywords


def test_multiple_topics_all_recorded():
    cfg = make_cfg(
        topics=[
            TopicConfig(name="Visual Imagery", keywords=["visual imagery"]),
            TopicConfig(name="NeuroAI", keywords=["NeuroAI"]),
        ]
    )
    paper = make_paper(title="NeuroAI approaches to visual imagery")

    result = evaluate(paper, cfg)

    assert result.passed
    assert set(result.matched_topics) == {"Visual Imagery", "NeuroAI"}
