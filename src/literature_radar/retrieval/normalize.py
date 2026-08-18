"""Normalization helpers shared by deduplication and database identity
lookups. Kept separate and pure so they are trivially unit-testable.
"""

from __future__ import annotations

_DOI_PREFIXES = ("https://doi.org/", "http://doi.org/", "doi:")


def normalize_title(title: str) -> str:
    """Lowercase and collapse whitespace, so e.g. "Visual Imagery and the
    Brain" and "visual  imagery and the brain" compare equal."""
    return " ".join(title.lower().split())


def normalize_doi(doi: str | None) -> str | None:
    """Strip common URL/scheme prefixes and lowercase for comparison.
    DOIs are case-insensitive per the DOI Handbook."""
    if not doi:
        return None
    value = doi.strip()
    lowered = value.lower()
    for prefix in _DOI_PREFIXES:
        if lowered.startswith(prefix):
            value = value[len(prefix) :]
            break
    value = value.strip().strip("/")
    return value.lower() or None


def normalize_author(name: str) -> str:
    return " ".join(name.lower().split())
