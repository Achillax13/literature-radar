from literature_radar.retrieval.normalize import normalize_author, normalize_doi, normalize_title


def test_normalize_title_case_and_whitespace():
    assert normalize_title("Visual Imagery and the Brain") == normalize_title(
        "  visual   imagery and the brain  "
    )


def test_normalize_doi_strips_url_prefixes():
    assert normalize_doi("https://doi.org/10.1000/XYZ123") == "10.1000/xyz123"
    assert normalize_doi("http://doi.org/10.1000/xyz123") == "10.1000/xyz123"
    assert normalize_doi("doi:10.1000/xyz123") == "10.1000/xyz123"
    assert normalize_doi("10.1000/xyz123") == "10.1000/xyz123"


def test_normalize_doi_handles_none_and_empty():
    assert normalize_doi(None) is None
    assert normalize_doi("") is None
    assert normalize_doi("   ") is None


def test_normalize_author_case_and_whitespace():
    assert normalize_author("Ann  Researcher") == normalize_author("ann researcher")
