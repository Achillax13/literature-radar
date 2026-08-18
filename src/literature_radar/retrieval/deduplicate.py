"""In-batch deduplication of candidate papers from possibly multiple
sources.

Uses the priority chain from the PRD:

    DOI -> PMID -> arXiv ID -> OpenAlex ID -> normalized title + first author + year

Papers that share an identity key are merged into a single record that
keeps the richest available data from all contributors (e.g. a paper
found via both OpenAlex and PubMed keeps both the OpenAlex ID and the
PMID, rather than arbitrarily discarding one).

This only catches duplicates within the batch passed in. Cross-run
duplicates (the same paper appearing in a later search run) are caught
separately in `database.Database.upsert_paper`.
"""

from __future__ import annotations

from literature_radar.models import Paper
from literature_radar.retrieval.normalize import normalize_author, normalize_doi, normalize_title

IdentityKey = tuple[str, str]


def identity_key(paper: Paper) -> IdentityKey | None:
    doi = normalize_doi(paper.doi)
    if doi:
        return ("doi", doi)
    if paper.pmid:
        return ("pmid", paper.pmid.strip())
    if paper.arxiv_id:
        return ("arxiv_id", paper.arxiv_id.strip().lower())
    if paper.openalex_id:
        return ("openalex_id", paper.openalex_id.strip().lower())
    if paper.authors and paper.publication_date:
        key = (
            f"{normalize_title(paper.title)}|"
            f"{normalize_author(paper.authors[0])}|"
            f"{paper.publication_date.year}"
        )
        return ("title", key)
    return None


def deduplicate(papers: list[Paper]) -> list[Paper]:
    """Merge papers that share an identity key. Papers with no usable
    identifier (no DOI/PMID/arXiv/OpenAlex ID and no authors+date) pass
    through unmerged, since there is no safe basis to match them."""
    groups: dict[IdentityKey, list[Paper]] = {}
    order: list[IdentityKey] = []
    unkeyed: list[Paper] = []

    for paper in papers:
        key = identity_key(paper)
        if key is None:
            unkeyed.append(paper)
            continue
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(paper)

    merged = [_merge(groups[key]) for key in order]
    return merged + unkeyed


def _first_non_none(group: list[Paper], attr: str):
    for paper in group:
        value = getattr(paper, attr)
        if value:
            return value
    return None


def _merge(group: list[Paper]) -> Paper:
    primary = group[0]
    if len(group) == 1:
        return primary

    abstract = max((p.abstract for p in group if p.abstract), key=len, default=None)
    citation_count = max(
        (p.citation_count for p in group if p.citation_count is not None), default=None
    )

    return primary.model_copy(
        update={
            "authors": primary.authors or _first_non_none(group, "authors"),
            "abstract": abstract,
            "journal": primary.journal or _first_non_none(group, "journal"),
            "doi": _first_non_none(group, "doi"),
            "pmid": _first_non_none(group, "pmid"),
            "arxiv_id": _first_non_none(group, "arxiv_id"),
            "openalex_id": _first_non_none(group, "openalex_id"),
            "citation_count": citation_count,
            "url": primary.url or _first_non_none(group, "url"),
        }
    )
