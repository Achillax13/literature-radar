# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`literature-radar` is a personal CLI that runs a daily pipeline: search (OpenAlex/PubMed/arXiv) -> dedupe -> rank -> analyze -> fact-check -> generate a Markdown digest. `literature-radar daily` is the main entry point.

## Running commands

- Activate the venv first: `source .venv/bin/activate`
- Install with the `anthropic` extra to enable ranking/analysis: `pip install -e ".[dev,anthropic]"`
- Lint: `ruff check .` — some fixes require `ruff check . --unsafe-fixes --fix` (e.g. `dict()` -> literal rewrites)
- Tests: `pytest -q`

## Testing rule (hard requirement)

Tests must never call live external APIs (OpenAlex, PubMed, arXiv, Anthropic). Use `httpx.MockTransport` for HTTP sources and inject a fake `LLMClient` for LLM-dependent code — see any `tests/test_*.py` for the pattern. `AnthropicLLMClient` accepts an injected `client=` for exactly this reason. `ArxivSource` accepts `min_request_interval_seconds=0` in tests to bypass its real 3-second self-throttle.

## Architecture principle

"Retrieval is deterministic, reasoning is probabilistic." Bibliographic facts (title, authors, date, DOI, abstract) only ever come from `sources/*`; the LLM (`llm/*`) is used only for relevance scoring, importance ranking, summarization, and fact-checking — never as a source of bibliographic truth. New sources implement `sources.base.LiteratureSource`; new LLM providers implement `llm.base.LLMClient`.

## Deduplication (two layers — keep both)

- In-batch merge (`retrieval/deduplicate.py`): priority chain DOI -> PMID -> arXiv ID -> OpenAlex ID -> normalized title + first author + year.
- Cross-run identity check (`database.py` `Database.upsert_paper`): re-applies the same chain against already-stored rows, so the same paper appearing from a different source on a later day still doesn't duplicate.

## Analysis state has no schema flag

`paper_analysis.analysis_json` holds either a relevance-only `RelevanceAssessment` or a full `PaperAnalysis`. The two are distinguished by the presence of a `"research_question"` key (`database._has_full_analysis`), not a boolean column. If you touch `list_papers_for_ranking` or `list_papers_for_full_analysis`, keep this in sync.

## Fact-checking is bounded

On a failed fact-check, the analysis is regenerated **once** with the issues fed back into the prompt (`analysis/pipeline.py`) and never looped further — this bounds LLM cost per paper intentionally.

## Live runs are slow and noisy by design

arXiv self-throttles to 1 request/3 seconds per its API usage guidelines. OpenAlex/PubMed `429`s during rapid repeated manual testing are expected and auto-retried with backoff — not a bug.

## Local test artifacts

`data/literature.db` and `output/daily/*.md` are gitignored and generated. Clean them up after manual/live smoke-test runs so they don't pollute local state between sessions.
