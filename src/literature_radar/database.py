"""SQLite persistence layer.

Papers are deduplicated on write using the same priority chain as
`retrieval.deduplicate`: DOI -> PMID -> arXiv ID -> OpenAlex ID ->
normalized title + first author + year. This catches duplicates across
runs (e.g. a paper seen via OpenAlex today and via PubMed tomorrow)
that in-batch deduplication cannot see. When a paper already exists,
the existing row is kept as-is and a `sources` row records that this
source also returned it.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path

from literature_radar.models import Paper, PaperAnalysis, RelevanceAssessment, SourceName
from literature_radar.retrieval.normalize import normalize_author, normalize_doi, normalize_title

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    normalized_title TEXT NOT NULL,
    authors TEXT NOT NULL DEFAULT '[]',
    abstract TEXT,
    publication_date TEXT,
    journal TEXT,
    doi TEXT,
    pmid TEXT,
    arxiv_id TEXT,
    openalex_id TEXT,
    url TEXT,
    citation_count INTEGER,
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    first_seen_at TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE (source, source_id)
);

CREATE INDEX IF NOT EXISTS idx_papers_doi ON papers (doi);
CREATE INDEX IF NOT EXISTS idx_papers_pmid ON papers (pmid);
CREATE INDEX IF NOT EXISTS idx_papers_arxiv_id ON papers (arxiv_id);
CREATE INDEX IF NOT EXISTS idx_papers_openalex_id ON papers (openalex_id);
CREATE INDEX IF NOT EXISTS idx_papers_normalized_title ON papers (normalized_title);

CREATE TABLE IF NOT EXISTS sources (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id INTEGER NOT NULL REFERENCES papers (id),
    source TEXT NOT NULL,
    source_id TEXT NOT NULL,
    UNIQUE (paper_id, source)
);

CREATE TABLE IF NOT EXISTS search_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL DEFAULT (datetime('now')),
    completed_at TEXT,
    lookback_days INTEGER,
    raw_candidates INTEGER,
    unique_candidates INTEGER,
    status TEXT NOT NULL DEFAULT 'running'
);

CREATE TABLE IF NOT EXISTS paper_analysis (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    paper_id INTEGER NOT NULL REFERENCES papers (id) UNIQUE,
    relevance_score INTEGER,
    importance_score INTEGER,
    analysis_json TEXT,
    fact_check_passed INTEGER,
    analyzed_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS digest_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    digest_date TEXT NOT NULL UNIQUE,
    output_path TEXT,
    papers_discovered INTEGER,
    papers_unique INTEGER,
    papers_relevant INTEGER,
    papers_essential INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""

_IDENTITY_COLUMNS = ("doi", "pmid", "arxiv_id", "openalex_id")

# A relevance-only row's analysis_json only has RelevanceAssessment fields
# (relevance_score/importance_score/reason/matched_topics). A full
# PaperAnalysis row additionally has this field, so its presence marks
# "already fully analyzed."
_FULL_ANALYSIS_MARKER_FIELD = "research_question"


def _has_full_analysis(analysis_json: str | None) -> bool:
    if not analysis_json:
        return False
    return _FULL_ANALYSIS_MARKER_FIELD in json.loads(analysis_json)


class Database:
    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(SCHEMA)

    def upsert_paper(self, paper: Paper) -> int:
        """Insert a paper if no existing row matches its identity, or
        return the existing row id (unmodified) if one does. Either way,
        record that `paper.source` returned this paper in the `sources`
        table.

        Identity is resolved via the DOI -> PMID -> arXiv ID -> OpenAlex
        ID -> normalized title + first author + year priority chain, not
        just exact (source, source_id) equality, so the same paper
        surfacing from a different source on a later run does not create
        a duplicate row.
        """
        with self.connect() as conn:
            existing_id = self._find_existing_id(conn, paper)
            if existing_id is not None:
                paper_id = existing_id
            else:
                paper_id = self._insert_paper(conn, paper)

            conn.execute(
                "INSERT OR IGNORE INTO sources (paper_id, source, source_id) VALUES (?, ?, ?)",
                (paper_id, paper.source.value, paper.source_id),
            )
            return paper_id

    def _find_existing_id(self, conn: sqlite3.Connection, paper: Paper) -> int | None:
        cur = conn.execute(
            "SELECT id FROM papers WHERE source = ? AND source_id = ?",
            (paper.source.value, paper.source_id),
        )
        row = cur.fetchone()
        if row:
            return int(row["id"])

        identity_values = {
            "doi": normalize_doi(paper.doi),
            "pmid": paper.pmid.strip() if paper.pmid else None,
            "arxiv_id": paper.arxiv_id.strip().lower() if paper.arxiv_id else None,
            "openalex_id": paper.openalex_id.strip().lower() if paper.openalex_id else None,
        }
        for column in _IDENTITY_COLUMNS:
            value = identity_values[column]
            if not value:
                continue
            cur = conn.execute(
                f"SELECT id FROM papers WHERE {column} IS NOT NULL AND LOWER({column}) = ?",
                (value,),
            )
            row = cur.fetchone()
            if row:
                return int(row["id"])

        if paper.authors and paper.publication_date:
            return self._find_by_title_author_year(conn, paper)
        return None

    def _find_by_title_author_year(self, conn: sqlite3.Connection, paper: Paper) -> int | None:
        first_author = normalize_author(paper.authors[0])
        year = paper.publication_date.year
        cur = conn.execute(
            "SELECT id, authors, publication_date FROM papers WHERE normalized_title = ?",
            (normalize_title(paper.title),),
        )
        for candidate in cur.fetchall():
            candidate_authors = json.loads(candidate["authors"])
            if not candidate_authors:
                continue
            if normalize_author(candidate_authors[0]) != first_author:
                continue
            if not candidate["publication_date"]:
                continue
            if date.fromisoformat(candidate["publication_date"]).year != year:
                continue
            return int(candidate["id"])
        return None

    def _insert_paper(self, conn: sqlite3.Connection, paper: Paper) -> int:
        cur = conn.execute(
            """
            INSERT INTO papers (
                title, normalized_title, authors, abstract, publication_date,
                journal, doi, pmid, arxiv_id, openalex_id, url,
                citation_count, source, source_id, retrieved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                paper.title,
                normalize_title(paper.title),
                json.dumps(paper.authors),
                paper.abstract,
                paper.publication_date.isoformat() if paper.publication_date else None,
                paper.journal,
                paper.doi,
                paper.pmid,
                paper.arxiv_id,
                paper.openalex_id,
                paper.url,
                paper.citation_count,
                paper.source.value,
                paper.source_id,
                paper.retrieved_at.isoformat(),
            ),
        )
        return int(cur.lastrowid)

    def list_papers_for_ranking(self) -> list[tuple[int, Paper]]:
        """Papers that don't yet have a relevance assessment or analysis
        row, i.e. candidates for Stage 1 / Stage 2 ranking."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                SELECT p.* FROM papers p
                LEFT JOIN paper_analysis pa ON pa.paper_id = p.id
                WHERE pa.id IS NULL
                ORDER BY p.id
                """
            )
            return [(int(row["id"]), _row_to_paper(row)) for row in cur.fetchall()]

    def save_relevance(self, paper_id: int, assessment: RelevanceAssessment) -> None:
        """Persist a Stage 1 or Stage 2 relevance assessment. Upserts, so
        re-running ranking on an already-scored paper replaces its score
        rather than creating a second row."""
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO paper_analysis
                    (paper_id, relevance_score, importance_score, analysis_json, analyzed_at)
                VALUES (?, ?, ?, ?, datetime('now'))
                ON CONFLICT(paper_id) DO UPDATE SET
                    relevance_score = excluded.relevance_score,
                    importance_score = excluded.importance_score,
                    analysis_json = excluded.analysis_json,
                    analyzed_at = excluded.analyzed_at
                """,
                (
                    paper_id,
                    assessment.relevance_score,
                    assessment.importance_score,
                    assessment.model_dump_json(),
                ),
            )

    def list_papers_for_full_analysis(self, min_relevance_score: int) -> list[tuple[int, Paper]]:
        """Papers that cleared Stage 2 relevance scoring at or above
        `min_relevance_score` but don't have a full structured analysis
        (`PaperAnalysis`) yet — as opposed to just a relevance-only row."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                SELECT p.*, pa.analysis_json FROM papers p
                JOIN paper_analysis pa ON pa.paper_id = p.id
                WHERE pa.relevance_score >= ?
                """,
                (min_relevance_score,),
            )
            results = []
            for row in cur.fetchall():
                if _has_full_analysis(row["analysis_json"]):
                    continue
                results.append((int(row["id"]), _row_to_paper(row)))
            return results

    def save_analysis(
        self, paper_id: int, analysis: PaperAnalysis, fact_check_passed: bool | None = None
    ) -> None:
        """Replace a paper's relevance-only row with its full structured
        analysis. Requires `save_relevance` to have run first (Stage 2
        must have created the `paper_analysis` row). `fact_check_passed`
        is None when fact-checking wasn't run or itself failed to
        complete (LLM error) — distinct from an explicit pass/fail."""
        with self.connect() as conn:
            conn.execute(
                """
                UPDATE paper_analysis
                SET relevance_score = ?,
                    importance_score = ?,
                    analysis_json = ?,
                    fact_check_passed = ?,
                    analyzed_at = datetime('now')
                WHERE paper_id = ?
                """,
                (
                    analysis.relevance_score,
                    analysis.importance_score,
                    analysis.model_dump_json(),
                    None if fact_check_passed is None else int(fact_check_passed),
                    paper_id,
                ),
            )

    def record_search_run(self, lookback_days: int, raw_candidates: int, unique_candidates: int) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO search_runs
                    (lookback_days, raw_candidates, unique_candidates, completed_at, status)
                VALUES (?, ?, ?, datetime('now'), 'completed')
                """,
                (lookback_days, raw_candidates, unique_candidates),
            )

    def latest_search_run_stats(self, target_date: date) -> tuple[int, int] | None:
        """(raw_candidates, unique_candidates) for the most recent
        completed search run started on `target_date`, or None."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                SELECT raw_candidates, unique_candidates FROM search_runs
                WHERE date(started_at) = ? AND status = 'completed'
                ORDER BY id DESC LIMIT 1
                """,
                (target_date.isoformat(),),
            )
            row = cur.fetchone()
            if not row:
                return None
            return (row["raw_candidates"], row["unique_candidates"])

    def list_analyzed_papers_for_date(self, target_date: date) -> list[dict]:
        """Papers first seen on `target_date` that have a completed full
        analysis, richest-first (by importance then relevance)."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                SELECT p.*, pa.relevance_score, pa.importance_score, pa.analysis_json
                FROM papers p
                JOIN paper_analysis pa ON pa.paper_id = p.id
                WHERE date(p.first_seen_at) = ?
                ORDER BY pa.importance_score DESC, pa.relevance_score DESC
                """,
                (target_date.isoformat(),),
            )
            results = []
            for row in cur.fetchall():
                if not _has_full_analysis(row["analysis_json"]):
                    continue
                results.append(
                    {
                        "paper": _row_to_paper(row),
                        "relevance_score": row["relevance_score"],
                        "importance_score": row["importance_score"],
                        "analysis": PaperAnalysis.model_validate(json.loads(row["analysis_json"])),
                    }
                )
            return results

    def list_excluded_papers_for_date(
        self, target_date: date, min_relevance_score: int
    ) -> list[dict]:
        """Papers first seen on `target_date` that were Stage 2 scored but
        fell below the relevance threshold (excludes Stage-1 rejections,
        which are recorded with relevance_score=0 and would otherwise
        flood this list)."""
        with self.connect() as conn:
            cur = conn.execute(
                """
                SELECT p.title, pa.relevance_score, pa.analysis_json
                FROM papers p
                JOIN paper_analysis pa ON pa.paper_id = p.id
                WHERE date(p.first_seen_at) = ?
                  AND pa.relevance_score < ?
                  AND pa.relevance_score > 0
                ORDER BY pa.relevance_score DESC
                """,
                (target_date.isoformat(), min_relevance_score),
            )
            results = []
            for row in cur.fetchall():
                reason = ""
                if row["analysis_json"]:
                    reason = json.loads(row["analysis_json"]).get("reason", "")
                results.append(
                    {"title": row["title"], "relevance_score": row["relevance_score"], "reason": reason}
                )
            return results

    def save_digest_run(
        self,
        target_date: date,
        output_path: str,
        papers_discovered: int,
        papers_unique: int,
        papers_relevant: int,
        papers_essential: int,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO digest_runs
                    (digest_date, output_path, papers_discovered, papers_unique,
                     papers_relevant, papers_essential)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(digest_date) DO UPDATE SET
                    output_path = excluded.output_path,
                    papers_discovered = excluded.papers_discovered,
                    papers_unique = excluded.papers_unique,
                    papers_relevant = excluded.papers_relevant,
                    papers_essential = excluded.papers_essential,
                    created_at = datetime('now')
                """,
                (
                    target_date.isoformat(),
                    output_path,
                    papers_discovered,
                    papers_unique,
                    papers_relevant,
                    papers_essential,
                ),
            )

    def count_papers(self) -> int:
        with self.connect() as conn:
            cur = conn.execute("SELECT COUNT(*) AS n FROM papers")
            return int(cur.fetchone()["n"])

    def count_digest_runs(self) -> int:
        with self.connect() as conn:
            cur = conn.execute("SELECT COUNT(*) AS n FROM digest_runs")
            return int(cur.fetchone()["n"])


def _row_to_paper(row: sqlite3.Row) -> Paper:
    return Paper(
        title=row["title"],
        authors=json.loads(row["authors"]),
        abstract=row["abstract"],
        publication_date=date.fromisoformat(row["publication_date"])
        if row["publication_date"]
        else None,
        journal=row["journal"],
        doi=row["doi"],
        pmid=row["pmid"],
        arxiv_id=row["arxiv_id"],
        openalex_id=row["openalex_id"],
        url=row["url"],
        citation_count=row["citation_count"],
        source=SourceName(row["source"]),
        source_id=row["source_id"],
        retrieved_at=datetime.fromisoformat(row["retrieved_at"]),
    )
