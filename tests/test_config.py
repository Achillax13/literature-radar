import pytest

from literature_radar.config import ConfigError, load_config


def test_load_config_reads_repo_default():
    cfg = load_config("config/topics.yaml")
    assert cfg.project.name == "Personal Literature Radar"
    assert len(cfg.topics) >= 1
    assert cfg.sources.openalex.enabled is True
    assert cfg.sources.google_scholar.enabled is False


def test_load_config_missing_file_raises():
    with pytest.raises(ConfigError):
        load_config("config/does-not-exist.yaml")


def test_load_config_minimal_yaml(tmp_path):
    config_file = tmp_path / "minimal.yaml"
    config_file.write_text("project:\n  name: Test Project\n")
    cfg = load_config(config_file)
    assert cfg.project.name == "Test Project"
    assert cfg.search.lookback_days == 2
    assert cfg.topics == []


def test_load_config_invalid_yaml_raises(tmp_path):
    config_file = tmp_path / "bad.yaml"
    config_file.write_text("ranking:\n  minimum_relevance_score: \"not-an-int\"\n")
    with pytest.raises(ConfigError):
        load_config(config_file)
