# Personal AI Literature Radar

A personal, LLM-assisted literature monitoring tool. It searches academic
APIs (OpenAlex, PubMed, arXiv, Crossref) for papers matching configured
topics and authors, deduplicates and scores them, analyzes relevant
abstracts with an LLM, and writes a daily Markdown digest to
`output/daily/`.

Design principle: **retrieval is deterministic, reasoning is probabilistic.**
Bibliographic facts (title, authors, date, DOI, abstract) come only from
the source APIs. The LLM is used only for relevance scoring, importance
ranking, and summarization — never as a source of bibliographic truth.

## Status

**Version 1 is complete.** `literature-radar daily` runs the full
pipeline end to end: search -> dedupe -> rank -> analyze -> fact-check ->
generate. All phases below are done; only Crossref (metadata enrichment)
and Google Scholar remain future work per the PRD.

- Phase 1 (project skeleton): done — configuration, data models, SQLite
  persistence, CLI command surface.
- Phase 2 (OpenAlex): done — `literature-radar search` queries OpenAlex
  per keyword/author, normalizes results into the canonical `Paper`
  model, and stores them (deduplicated by `source` + `source_id`).
- Phase 3 (PubMed): done — same interface, added via NCBI E-utilities
  (esearch + efetch), no scraping. Set `NCBI_API_KEY` in `.env` to raise
  the rate limit from 3 to 10 requests/second.
- Phase 4 (arXiv): done — same interface, added via the official arXiv
  Atom API. Self-throttles to one request per 3 seconds per run, per
  arXiv's API usage guidelines.
- Phase 5 (deduplication): done — candidates are merged within a run by
  `retrieval.deduplicate` (DOI -> PMID -> arXiv ID -> OpenAlex ID ->
  normalized title + first author + year), and `Database.upsert_paper`
  applies the same priority chain against already-stored papers, so the
  same paper surfacing from a different source on a later run does not
  create a duplicate row. Contributing sources are recorded in the
  `sources` table.
- Phase 6 (ranking): done — `literature-radar analyze` runs Stage 1
  (deterministic title/abstract/author keyword matching, no LLM calls)
  then Stage 2 (LLM relevance + importance scoring via Claude) on
  whatever passes. Papers that fail Stage 1 are recorded with a score of
  0 so they aren't re-evaluated on the next run. If no `ANTHROPIC_API_KEY`
  is configured, Stage 2 is skipped with a clear log message rather than
  crashing the run — Stage 1 results and any config/database errors still
  surface normally.
- Phase 7 (structured abstract analysis): done — `literature-radar
  analyze` now also runs a third stage after ranking: for papers that
  cleared the relevance threshold, it asks Claude for a structured
  analysis (research question, methods, findings, novelty, limitations,
  why it matters, confidence) following the PRD's conservatism rules (no
  invented facts, no unsupported causal language, explicit "not enough
  information" when the abstract is thin). Stored in `paper_analysis`;
  already-analyzed papers are skipped on the next run.
- Phase 8 (Markdown generation): done — `literature-radar generate
  [--date YYYY-MM-DD]` builds `output/daily/YYYY-MM-DD-literature-digest.md`
  from structured database records only (never raw API responses).
  Papers are bucketed into 🔥 Essential / ⭐ Highly Important / 🟡
  Relevant-or-Peripheral by importance score, with an optional "Papers
  Monitored but Excluded" section for papers that were Stage-2-scored
  but fell below the relevance threshold. Re-running for the same date
  overwrites rather than duplicating the `digest_runs` record.
- Phase 9 (fact checking): done — each structured analysis is now
  verified against the paper's original title/abstract for title,
  author, method, and finding accuracy, unsupported causal language,
  sample-size/brain-region accuracy, and hallucinated detail. On failure
  the analysis is regenerated once with the fact-check issues fed back
  into the prompt (not looped further); the outcome is persisted in
  `paper_analysis.fact_check_passed` and surfaced by `analyze`.
- Phase 10 (daily command): done — `literature-radar daily [--date
  YYYY-MM-DD] [--dry-run]` chains search, ranking, full analysis, and
  digest generation into the single production command. Every stage is
  independently idempotent (search dedup, ranking/analysis skip
  already-processed papers, digest generation upserts `digest_runs`), so
  running `daily` twice for the same date never creates duplicate papers
  or repeats LLM calls on papers already scored/analyzed — verified live
  against real API data.

Crossref (metadata enrichment) and Google Scholar are the PRD's
remaining "future architecture compatibility" items — the
`LiteratureSource` interface already supports adding them without
touching existing sources.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,anthropic]"

cp .env.example .env
# fill in .env with your API keys (ANTHROPIC_API_KEY is required for `analyze`)
```

## Usage

```bash
literature-radar --help
literature-radar status
literature-radar daily          # the main command: search -> rank -> analyze -> fact-check -> generate
literature-radar daily --dry-run

# or run each stage independently:
literature-radar search
literature-radar analyze
literature-radar generate
```

Configuration lives in `config/topics.yaml` — edit topics, keywords,
authors, enabled sources, and ranking thresholds there; no code changes
needed.

## Development

```bash
pytest
ruff check .
```

## Project layout

```text
src/literature_radar/
    cli.py            command-line entry point
    daily.py           full pipeline orchestration (search -> rank -> analyze -> generate)
    config.py           YAML config loading (Pydantic)
    models.py            canonical Paper / analysis data models
    database.py           SQLite schema + persistence
    sources/             literature provider implementations (per-source)
    retrieval/            search orchestration, normalization, dedup
    ranking/              deterministic filtering + LLM relevance scoring
    analysis/             LLM abstract analysis + fact checking
    generation/           Markdown digest generation
    llm/                  provider-agnostic LLM client interface
```

## Data model

All API results are normalized into a single `Paper` model
(`src/literature_radar/models.py`) before entering the pipeline, so
downstream code never needs to know which source a paper came from.

## Database

SQLite at `data/literature.db` (path configurable via `--db`). Tables:
`papers`, `sources`, `search_runs`, `paper_analysis`, `digest_runs`. This
lets repeated runs avoid re-discovering or re-analyzing the same paper.
