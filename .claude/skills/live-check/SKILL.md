---
name: live-check
description: Run a live smoke test of the literature-radar pipeline against the real OpenAlex/PubMed/arXiv APIs, using an injected fake LLM client so no ANTHROPIC_API_KEY or API spend is required. Use after changing anything in sources/, retrieval/, ranking/, analysis/, generation/, or daily.py to confirm it still works end to end against real data, not just mocks.
---

Verify the pipeline works against live data without spending API credit or leaving stale local state behind.

1. **Activate the venv**: `source .venv/bin/activate` (from the repo root).

2. **Clean any stale artifacts first**: `rm -f data/literature.db` and `rm -f output/daily/*.md` (ignore errors if they don't exist). Stale state from a previous run skews counts and makes results hard to interpret.

3. **Cheap check — dry run against real APIs**: `literature-radar search --dry-run` (or `literature-radar daily --dry-run` for the full pipeline). This hits the real search APIs and prints counts but writes nothing. Confirm it completes without errors and returns a plausible candidate count. Background this — arXiv self-throttles to 1 request/3 seconds, so it takes a couple of minutes.

4. **Deeper check — full pipeline with a fake LLM**: when ranking/analysis/fact-check/generation logic needs exercising against real stored papers (not synthetic fixtures), run a short Python script that monkeypatches the LLM factory rather than requiring a real API key:

   ```python
   from datetime import date
   from literature_radar.config import load_config
   from literature_radar.database import Database
   from literature_radar.daily import run_daily
   from literature_radar.llm.base import LLMClient
   from literature_radar.models import RelevanceAssessment, PaperAnalysis, FactCheckResult
   import literature_radar.ranking.pipeline as ranking_pipeline
   import literature_radar.analysis.pipeline as analysis_pipeline

   class FakeLLM(LLMClient):
       def assess_relevance(self, paper, topics):
           return RelevanceAssessment(relevance_score=90, importance_score=88, reason="on-topic", matched_topics=topics[:1])
       def analyze_paper(self, paper, feedback=None):
           return PaperAnalysis(
               research_question="Q", methods="M", main_findings="F", novelty="N",
               limitations="L", why_it_matters="W", relevance_to_configured_topics="R",
               relevance_score=90, importance_score=88, confidence=0.8,
           )
       def fact_check(self, paper, analysis):
           return FactCheckResult(passed=True, issues=[])

   cfg = load_config("config/topics.yaml")
   db = Database("data/literature.db")
   fake = FakeLLM()
   ranking_pipeline.get_llm_client = lambda: fake
   analysis_pipeline.get_llm_client = lambda: fake

   summary = run_daily(cfg, db, target_date=date.today())
   print(summary)
   ```

   Adjust the fake's return values to exercise specific paths (e.g. a `FactCheckResult(passed=False, issues=[...])` on the first call to test the regenerate-once path).

5. **Verify idempotency when relevant**: re-run the same script/command a second time and confirm counts that should be stable (papers stored, digests generated) don't change — this is the project's core correctness guarantee (PRD "Definition of Done").

6. **Read the output**: check `output/daily/*.md` renders correctly if generation was exercised.

7. **Clean up**: `rm -f data/literature.db` and `rm -f output/daily/*.md` again before finishing, so the smoke test doesn't leave artifacts in the working tree.
