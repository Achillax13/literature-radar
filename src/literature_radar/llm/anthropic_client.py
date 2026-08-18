"""Anthropic Claude implementation of the LLMClient interface.

The `anthropic` package is only imported when actually constructing a
client against the real API, so the rest of the application (and its
tests) never need it installed. A fake `client` can be injected for
testing, matching just the `.messages.create(...)` shape this class
uses.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any

from literature_radar.llm.base import LLMClient
from literature_radar.models import FactCheckResult, Paper, PaperAnalysis, RelevanceAssessment

logger = logging.getLogger("literature_radar.llm.anthropic")

DEFAULT_MODEL = "claude-sonnet-4-5"
MAX_TOKENS = 1024


class AnthropicLLMClient(LLMClient):
    def __init__(
        self,
        api_key: str | None = None,
        model: str = DEFAULT_MODEL,
        client: Any = None,
    ):
        self._model = model
        if client is not None:
            self._client = client
            return

        key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            raise RuntimeError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file to enable LLM ranking."
            )
        import anthropic

        self._client = anthropic.Anthropic(api_key=key)

    def assess_relevance(self, paper: Paper, topics: list[str]) -> RelevanceAssessment:
        prompt = _relevance_prompt(paper, topics)
        raw = self._complete(prompt)
        data = _extract_json(raw)
        return RelevanceAssessment.model_validate(data)

    def analyze_paper(self, paper: Paper, feedback: str | None = None) -> PaperAnalysis:
        prompt = _analysis_prompt(paper, feedback=feedback)
        raw = self._complete(prompt)
        data = _extract_json(raw)
        return PaperAnalysis.model_validate(data)

    def fact_check(self, paper: Paper, analysis: PaperAnalysis) -> FactCheckResult:
        prompt = _fact_check_prompt(paper, analysis)
        raw = self._complete(prompt)
        data = _extract_json(raw)
        return FactCheckResult.model_validate(data)

    def _complete(self, prompt: str) -> str:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in response.content if block.type == "text")


def _relevance_prompt(paper: Paper, topics: list[str]) -> str:
    return f"""You are assisting a neuroscience researcher's personal literature monitoring system.

Assess how relevant the following paper is to these configured research topics:
{", ".join(topics) or "(no topics configured)"}

Title: {paper.title}
Authors: {", ".join(paper.authors) or "unknown"}
Abstract: {paper.abstract or "(no abstract available)"}

Rules:
- Do not invent information not present in the title/abstract.
- Do not infer results the abstract does not support.
- Be scientifically conservative; do not exaggerate relevance.

Return ONLY a JSON object with exactly this shape, no other text:
{{
  "relevance_score": <integer 0-100, how well this matches the configured topics>,
  "importance_score": <integer 0-100, how significant/worth-reading this paper is>,
  "reason": "<one or two sentences explaining the scores>",
  "matched_topics": [<subset of the configured topic names above that this paper actually matches>]
}}"""


def _analysis_prompt(paper: Paper, feedback: str | None = None) -> str:
    prompt = f"""You are assisting a neuroscience researcher's personal literature monitoring system.

Analyze the following paper's abstract and produce a structured summary.

Title: {paper.title}
Authors: {", ".join(paper.authors) or "unknown"}
Journal: {paper.journal or "unknown"}
Abstract: {paper.abstract or "(no abstract available)"}

Rules (follow strictly):
1. Do not invent information not present in the title/abstract.
2. Do not infer experimental results the abstract does not support.
3. Clearly distinguish findings from interpretation.
4. Preserve scientific terminology; do not oversimplify into popular-science language.
5. Do not claim causality when the abstract only supports correlation.
6. If the abstract does not contain enough information for a field, write exactly:
   "The abstract does not provide enough information to determine this."
7. Do not fabricate sample sizes, brain regions, methods, statistical results, or conclusions.

Return ONLY a JSON object with exactly this shape, no other text:
{{
  "research_question": "<string>",
  "methods": "<string>",
  "main_findings": "<string>",
  "novelty": "<string>",
  "limitations": "<string>",
  "why_it_matters": "<string>",
  "relevance_to_configured_topics": "<string>",
  "relevance_score": <integer 0-100>,
  "importance_score": <integer 0-100>,
  "confidence": <float 0.0-1.0, your confidence in this analysis given the abstract's completeness>
}}"""
    if feedback:
        prompt += f"""

A fact-checking pass found issues with your previous attempt at this
analysis. Correct them in this revision, staying strictly within what
the abstract actually supports:
{feedback}"""
    return prompt


def _fact_check_prompt(paper: Paper, analysis: PaperAnalysis) -> str:
    return f"""You are verifying a generated summary of a scientific paper against its
original title and abstract, for a personal literature monitoring system.

Original title: {paper.title}
Original authors: {", ".join(paper.authors) or "unknown"}
Original abstract: {paper.abstract or "(no abstract available)"}

Generated summary:
- Research question: {analysis.research_question}
- Methods: {analysis.methods}
- Main findings: {analysis.main_findings}
- Novelty: {analysis.novelty}
- Limitations: {analysis.limitations}
- Why it matters: {analysis.why_it_matters}
- Relevance to configured topics: {analysis.relevance_to_configured_topics}

Check the generated summary against the original title and abstract for:
- title accuracy
- author accuracy
- method accuracy
- finding accuracy
- causal language not supported by the abstract (correlation claimed as causation)
- sample size accuracy
- brain-region / anatomical accuracy
- no hallucinated details not present in the original

Return ONLY a JSON object with exactly this shape, no other text:
{{
  "passed": <true or false>,
  "issues": [<short string per issue found; empty list if none>]
}}"""


def _extract_json(text: str) -> dict:
    text = text.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in LLM response: {text[:200]!r}")
    return json.loads(text[start : end + 1])
