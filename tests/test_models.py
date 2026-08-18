from datetime import date

import pytest
from pydantic import ValidationError

from literature_radar.models import Paper, RelevanceAssessment, SourceName


def test_paper_requires_source_and_source_id():
    paper = Paper(
        title="Visual Imagery and the Brain",
        authors=["A. Researcher"],
        abstract="An abstract.",
        publication_date=date(2026, 8, 18),
        source=SourceName.OPENALEX,
        source_id="W12345",
    )
    assert paper.source == SourceName.OPENALEX
    assert paper.doi is None


def test_paper_missing_required_fields_raises():
    with pytest.raises(ValidationError):
        Paper(title="Missing source")


def test_relevance_assessment_score_bounds():
    with pytest.raises(ValidationError):
        RelevanceAssessment(relevance_score=101, importance_score=50, reason="x")
