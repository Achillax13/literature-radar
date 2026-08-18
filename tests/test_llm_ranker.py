from literature_radar.config import AppConfig, TopicConfig
from literature_radar.llm.base import LLMClient
from literature_radar.models import Paper, RelevanceAssessment, SourceName
from literature_radar.ranking.llm_ranker import assess


class FakeLLMClient(LLMClient):
    def __init__(self, assessment=None, raises=False):
        self._assessment = assessment
        self._raises = raises
        self.calls = []

    def assess_relevance(self, paper, topics):
        self.calls.append((paper, topics))
        if self._raises:
            raise RuntimeError("LLM timeout")
        return self._assessment

    def analyze_paper(self, paper):
        raise NotImplementedError

    def fact_check(self, paper, analysis):
        raise NotImplementedError


def make_paper() -> Paper:
    return Paper(title="A Paper", source=SourceName.OPENALEX, source_id="W1")


def test_assess_returns_assessment_on_success():
    expected = RelevanceAssessment(relevance_score=90, importance_score=80, reason="on-topic")
    client = FakeLLMClient(assessment=expected)
    cfg = AppConfig(topics=[TopicConfig(name="Visual Imagery", keywords=["x"])])

    result = assess(make_paper(), cfg, client)

    assert result is expected
    assert client.calls[0][1] == ["Visual Imagery"]


def test_assess_returns_none_on_llm_failure():
    client = FakeLLMClient(raises=True)
    cfg = AppConfig()

    result = assess(make_paper(), cfg, client)

    assert result is None
