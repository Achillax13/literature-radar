"""Human-editable YAML configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ProjectConfig(BaseModel):
    name: str = "Personal Literature Radar"
    timezone: str = "UTC"


class SearchConfig(BaseModel):
    lookback_days: int = 2


class TopicConfig(BaseModel):
    name: str
    keywords: list[str] = Field(default_factory=list)


class AuthorConfig(BaseModel):
    name: str
    enabled: bool = True


class SourceToggle(BaseModel):
    enabled: bool = False


class SourcesConfig(BaseModel):
    openalex: SourceToggle = SourceToggle(enabled=True)
    pubmed: SourceToggle = SourceToggle(enabled=True)
    arxiv: SourceToggle = SourceToggle(enabled=True)
    crossref: SourceToggle = SourceToggle(enabled=True)
    google_scholar: SourceToggle = SourceToggle(enabled=False)


class RankingConfig(BaseModel):
    minimum_relevance_score: int = 60
    high_priority_score: int = 85


class OutputConfig(BaseModel):
    directory: str = "./output/daily"


class AppConfig(BaseModel):
    project: ProjectConfig = ProjectConfig()
    search: SearchConfig = SearchConfig()
    topics: list[TopicConfig] = Field(default_factory=list)
    authors: list[AuthorConfig] = Field(default_factory=list)
    sources: SourcesConfig = SourcesConfig()
    ranking: RankingConfig = RankingConfig()
    output: OutputConfig = OutputConfig()


class ConfigError(Exception):
    """Raised when the configuration file is missing or invalid."""


def load_config(path: str | Path) -> AppConfig:
    config_path = Path(path)
    if not config_path.exists():
        raise ConfigError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    try:
        return AppConfig.model_validate(raw)
    except Exception as exc:  # pydantic.ValidationError, yaml issues, etc.
        raise ConfigError(f"Invalid configuration in {config_path}: {exc}") from exc
