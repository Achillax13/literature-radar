from literature_radar.analysis.analyzer import analyze
from literature_radar.llm.base import LLMClient
from literature_radar.models import Paper, PaperAnalysis, SourceName


class FakeLLMClient(LLMClient):
    def __init__(self, analysis=None, raises=False):
        self._analysis = analysis
        self._raises = raises
        self.calls = []

    def assess_relevance(self, paper, topics):
        raise NotImplementedError

    def analyze_paper(self, paper):
        self.calls.append(paper)
        if self._raises:
            raise RuntimeError("LLM timeout")
        return self._analysis

    def fact_check(self, paper, analysis):
        raise NotImplementedError


def make_paper() -> Paper:
    return Paper(title="A Paper", source=SourceName.OPENALEX, source_id="W1")


def make_analysis() -> PaperAnalysis:
    return PaperAnalysis(
        research_question="Q",
        methods="M",
        main_findings="F",
        novelty="N",
        limitations="L",
        why_it_matters="W",
        relevance_to_configured_topics="R",
        relevance_score=90,
        importance_score=85,
        confidence=0.9,
    )


def test_analyze_returns_analysis_on_success():
    expected = make_analysis()
    client = FakeLLMClient(analysis=expected)

    result = analyze(make_paper(), client)

    assert result is expected
    assert len(client.calls) == 1


def test_analyze_returns_none_on_llm_failure():
    client = FakeLLMClient(raises=True)

    result = analyze(make_paper(), client)

    assert result is None
