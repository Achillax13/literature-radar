import json

import pytest
from pydantic import ValidationError

from literature_radar.llm.anthropic_client import AnthropicLLMClient
from literature_radar.models import Paper, PaperAnalysis, SourceName


class FakeBlock:
    def __init__(self, type: str, text: str):
        self.type = type
        self.text = text


class FakeResponse:
    def __init__(self, text: str):
        self.content = [FakeBlock("text", text)]


class FakeMessages:
    def __init__(self, response_text: str):
        self.response_text = response_text
        self.last_kwargs = None

    def create(self, **kwargs):
        self.last_kwargs = kwargs
        return FakeResponse(self.response_text)


class FakeAnthropicSDKClient:
    def __init__(self, response_text: str):
        self.messages = FakeMessages(response_text)


def make_paper() -> Paper:
    return Paper(
        title="Visual Imagery and the Brain",
        abstract="An abstract about visual imagery.",
        source=SourceName.OPENALEX,
        source_id="W1",
    )


def test_assess_relevance_parses_valid_json():
    fake = FakeAnthropicSDKClient(
        '{"relevance_score": 92, "importance_score": 80, '
        '"reason": "Directly on-topic.", "matched_topics": ["Visual Imagery"]}'
    )
    client = AnthropicLLMClient(client=fake)

    assessment = client.assess_relevance(make_paper(), ["Visual Imagery"])

    assert assessment.relevance_score == 92
    assert assessment.importance_score == 80
    assert assessment.matched_topics == ["Visual Imagery"]


def test_assess_relevance_extracts_json_wrapped_in_prose():
    fake = FakeAnthropicSDKClient(
        "Sure! Here is the result:\n"
        '{"relevance_score": 10, "importance_score": 5, "reason": "Not related.", "matched_topics": []}\n'
        "Hope that helps."
    )
    client = AnthropicLLMClient(client=fake)

    assessment = client.assess_relevance(make_paper(), [])

    assert assessment.relevance_score == 10


def test_assess_relevance_raises_on_no_json_found():
    fake = FakeAnthropicSDKClient("not json at all")
    client = AnthropicLLMClient(client=fake)

    with pytest.raises(ValueError):
        client.assess_relevance(make_paper(), [])


def test_assess_relevance_raises_on_out_of_range_scores():
    fake = FakeAnthropicSDKClient(
        '{"relevance_score": 150, "importance_score": 50, "reason": "x", "matched_topics": []}'
    )
    client = AnthropicLLMClient(client=fake)

    with pytest.raises(ValidationError):
        client.assess_relevance(make_paper(), [])


def test_prompt_includes_title_and_topics():
    fake = FakeAnthropicSDKClient(
        '{"relevance_score": 1, "importance_score": 1, "reason": "x", "matched_topics": []}'
    )
    client = AnthropicLLMClient(client=fake)

    client.assess_relevance(make_paper(), ["Visual Imagery", "NeuroAI"])

    prompt = fake.messages.last_kwargs["messages"][0]["content"]
    assert "Visual Imagery and the Brain" in prompt
    assert "Visual Imagery" in prompt
    assert "NeuroAI" in prompt


def test_init_raises_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    with pytest.raises(RuntimeError):
        AnthropicLLMClient()


def test_analyze_paper_parses_valid_json():
    fake = FakeAnthropicSDKClient(
        json.dumps(
            {
                "research_question": "Does V1 support imagery?",
                "methods": "7T fMRI in 20 participants.",
                "main_findings": "Imagery evoked V1 activity.",
                "novelty": "First to show this at layer resolution.",
                "limitations": "Small sample.",
                "why_it_matters": "Clarifies imagery mechanisms.",
                "relevance_to_configured_topics": "Directly on visual imagery and V1.",
                "relevance_score": 90,
                "importance_score": 85,
                "confidence": 0.8,
            }
        )
    )
    client = AnthropicLLMClient(client=fake)

    analysis = client.analyze_paper(make_paper())

    assert analysis.research_question == "Does V1 support imagery?"
    assert analysis.relevance_score == 90
    assert analysis.confidence == 0.8


def test_analyze_paper_raises_on_malformed_json():
    fake = FakeAnthropicSDKClient("not json at all")
    client = AnthropicLLMClient(client=fake)

    with pytest.raises(ValueError):
        client.analyze_paper(make_paper())


def test_analyze_paper_raises_on_missing_required_field():
    fake = FakeAnthropicSDKClient('{"research_question": "x"}')
    client = AnthropicLLMClient(client=fake)

    with pytest.raises(ValidationError):
        client.analyze_paper(make_paper())


def make_paper_analysis(**overrides) -> PaperAnalysis:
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


def test_fact_check_parses_passing_result():
    fake = FakeAnthropicSDKClient('{"passed": true, "issues": []}')
    client = AnthropicLLMClient(client=fake)

    result = client.fact_check(make_paper(), make_paper_analysis())

    assert result.passed is True
    assert result.issues == []


def test_fact_check_parses_failing_result_with_issues():
    fake = FakeAnthropicSDKClient(
        '{"passed": false, "issues": ["Claims causation not supported by the abstract."]}'
    )
    client = AnthropicLLMClient(client=fake)

    result = client.fact_check(make_paper(), make_paper_analysis())

    assert result.passed is False
    assert result.issues == ["Claims causation not supported by the abstract."]


def test_fact_check_prompt_includes_original_and_generated_content():
    fake = FakeAnthropicSDKClient('{"passed": true, "issues": []}')
    client = AnthropicLLMClient(client=fake)

    client.fact_check(make_paper(), make_paper_analysis(research_question="Does X cause Y?"))

    prompt = fake.messages.last_kwargs["messages"][0]["content"]
    assert "Visual Imagery and the Brain" in prompt
    assert "Does X cause Y?" in prompt


def test_fact_check_raises_on_malformed_json():
    fake = FakeAnthropicSDKClient("not json")
    client = AnthropicLLMClient(client=fake)

    with pytest.raises(ValueError):
        client.fact_check(make_paper(), make_paper_analysis())


def test_analyze_paper_includes_feedback_when_regenerating():
    fake = FakeAnthropicSDKClient(
        '{"research_question": "x", "methods": "x", "main_findings": "x", "novelty": "x", '
        '"limitations": "x", "why_it_matters": "x", "relevance_to_configured_topics": "x", '
        '"relevance_score": 1, "importance_score": 1, "confidence": 0.1}'
    )
    client = AnthropicLLMClient(client=fake)

    client.analyze_paper(make_paper(), feedback="Sample size was fabricated.")

    prompt = fake.messages.last_kwargs["messages"][0]["content"]
    assert "Sample size was fabricated." in prompt
