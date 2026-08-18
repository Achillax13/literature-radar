from literature_radar.analysis.fact_checker import fact_check
from literature_radar.llm.base import LLMClient
from literature_radar.models import FactCheckResult, Paper, PaperAnalysis, SourceName


class FakeLLMClient(LLMClient):
    def __init__(self, result=None, raises=False):
        self._result = result
        self._raises = raises
        self.calls = []

    def assess_relevance(self, paper, topics):
        raise NotImplementedError

    def analyze_paper(self, paper, feedback=None):
        raise NotImplementedError

    def fact_check(self, paper, analysis):
        self.calls.append((paper, analysis))
        if self._raises:
            raise RuntimeError("LLM timeout")
        return self._result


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


def test_fact_check_returns_result_on_success():
    expected = FactCheckResult(passed=True, issues=[])
    client = FakeLLMClient(result=expected)

    result = fact_check(make_paper(), make_analysis(), client)

    assert result is expected


def test_fact_check_returns_none_on_llm_failure():
    client = FakeLLMClient(raises=True)

    result = fact_check(make_paper(), make_analysis(), client)

    assert result is None
