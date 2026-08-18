"""Daily Markdown digest generation.

Consumes only structured database records (papers + their persisted
relevance/importance scores and full analyses) — never raw API
responses — per the PRD's "generator should consume structured database
records rather than raw API responses" requirement.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from literature_radar.config import AppConfig
from literature_radar.database import Database
from literature_radar.models import Paper

# Importance-score bands from the PRD's "Initial labels" table (section 15).
ESSENTIAL_MIN = 90
HIGHLY_IMPORTANT_MIN = 80
RELEVANT_MIN = 70


def _tier(importance_score: int) -> tuple[str, str]:
    if importance_score >= ESSENTIAL_MIN:
        return "🔥", "Essential"
    if importance_score >= HIGHLY_IMPORTANT_MIN:
        return "⭐", "Highly Important"
    if importance_score >= RELEVANT_MIN:
        return "🟡", "Relevant"
    return "⚪", "Peripheral"


@dataclass
class DigestStats:
    discovered: int
    unique: int
    essential: int
    highly_important: int
    relevant_or_peripheral: int

    @property
    def highly_relevant(self) -> int:
        return self.essential + self.highly_important


def _links(paper: Paper) -> list[str]:
    links = []
    if paper.doi:
        links.append(f"- DOI: https://doi.org/{paper.doi}")
    if paper.pmid:
        links.append(f"- PubMed: https://pubmed.ncbi.nlm.nih.gov/{paper.pmid}/")
    if paper.arxiv_id:
        links.append(f"- arXiv: https://arxiv.org/abs/{paper.arxiv_id}")
    if paper.openalex_id:
        links.append(f"- OpenAlex: https://openalex.org/{paper.openalex_id}")
    if not links and paper.url:
        links.append(f"- Source: {paper.url}")
    return links


def _paper_section(index: int, record: dict) -> str:
    paper: Paper = record["paper"]
    analysis = record["analysis"]
    emoji, label = _tier(record["importance_score"])

    lines = [
        f"### {index}. {paper.title}",
        "",
        f"**Authors:** {', '.join(paper.authors) or 'Unknown'}",
        "",
        f"**Journal:** {paper.journal or 'N/A'}",
        "",
        f"**Published:** {paper.publication_date.isoformat() if paper.publication_date else 'Unknown'}",
        "",
        f"**Topics:** {analysis.relevance_to_configured_topics}",
        "",
        f"**Importance:** {emoji} {label}",
        "",
        "#### Why this matters",
        "",
        analysis.why_it_matters,
        "",
        "#### What the researchers did",
        "",
        analysis.methods,
        "",
        "#### Main finding",
        "",
        analysis.main_findings,
        "",
        "#### Why I think it is interesting",
        "",
        analysis.novelty,
        "",
        "**Links:**",
        "",
        *_links(paper),
        "",
        "---",
    ]
    return "\n".join(lines)


def _frontmatter(cfg: AppConfig, target_date: date) -> str:
    topic_names = sorted({t.name for t in cfg.topics})
    lines = [
        "---",
        f'title: "Daily Literature Digest — {target_date.strftime("%B")} {target_date.day}, {target_date.year}"',
        f'description: "New research relevant to {", ".join(topic_names) or "configured topics"}."',
        f"pubDate: {target_date.isoformat()}",
        "tags:",
        "  - literature",
        *(f"  - {name.lower().replace(' ', '-')}" for name in topic_names),
        "---",
    ]
    return "\n".join(lines)


def generate_digest(cfg: AppConfig, database: Database, target_date: date) -> tuple[str, DigestStats]:
    records = database.list_analyzed_papers_for_date(target_date)
    excluded = database.list_excluded_papers_for_date(target_date, cfg.ranking.minimum_relevance_score)
    run_stats = database.latest_search_run_stats(target_date)

    essential = [r for r in records if _tier(r["importance_score"])[1] == "Essential"]
    highly_important = [r for r in records if _tier(r["importance_score"])[1] == "Highly Important"]
    rest = [r for r in records if _tier(r["importance_score"])[1] in ("Relevant", "Peripheral")]

    discovered, unique = run_stats if run_stats else (len(records) + len(excluded), len(records) + len(excluded))
    stats = DigestStats(
        discovered=discovered,
        unique=unique,
        essential=len(essential),
        highly_important=len(highly_important),
        relevant_or_peripheral=len(rest),
    )

    parts = [_frontmatter(cfg, target_date), "", "# Daily Literature Digest", "", "## Executive Summary", ""]
    if records:
        parts.append(
            f"{len(records)} paper(s) were analyzed today; "
            f"{stats.essential} rated essential and {stats.highly_important} highly important."
        )
    else:
        parts.append("No papers met the relevance threshold today.")
    parts.append("")

    if essential:
        parts += ["## 🔥 Most Important Papers", ""]
        for i, record in enumerate(essential, start=1):
            parts += [_paper_section(i, record), ""]

    if highly_important:
        parts += ["## ⭐ Other Highly Relevant Papers", ""]
        for i, record in enumerate(highly_important, start=1):
            parts += [_paper_section(i, record), ""]

    if rest:
        parts += ["## 🟡 Additional Papers Worth Knowing", ""]
        for i, record in enumerate(rest, start=1):
            parts += [_paper_section(i, record), ""]

    if excluded:
        parts += ["## Papers Monitored but Excluded", ""]
        for item in excluded:
            parts.append(f"- **{item['title']}** (relevance: {item['relevance_score']}) — {item['reason']}")
        parts.append("")

    parts += [
        "## Statistics",
        "",
        f"- Papers discovered: {stats.discovered}",
        f"- Unique papers: {stats.unique}",
        f"- Highly relevant: {stats.highly_relevant}",
        f"- Essential: {stats.essential}",
    ]

    return "\n".join(parts) + "\n", stats


def write_digest(
    cfg: AppConfig, database: Database, target_date: date, output_dir: str | Path | None = None
) -> tuple[Path, DigestStats]:
    content, stats = generate_digest(cfg, database, target_date)

    directory = Path(output_dir or cfg.output.directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{target_date.isoformat()}-literature-digest.md"
    path.write_text(content, encoding="utf-8")

    database.save_digest_run(
        target_date=target_date,
        output_path=str(path),
        papers_discovered=stats.discovered,
        papers_unique=stats.unique,
        papers_relevant=stats.highly_relevant,
        papers_essential=stats.essential,
    )

    return path, stats
