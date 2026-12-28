"""Application configuration via pydantic-settings."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="LLMEVAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    db_path: Path = Field(
        default=Path(".llmeval/runs.db"),
        description="SQLite database path for persisting evaluation runs.",
    )
    default_concurrency: int = Field(
        default=8,
        ge=1,
        le=128,
        description="Default asyncio.Semaphore concurrency limit for evaluation runs.",
    )
    default_timeout_seconds: float = Field(
        default=30.0,
        gt=0,
        description="Default per-request timeout in seconds for HTTP targets/judges.",
    )
    max_retries: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Max retry attempts for transient target errors.",
    )
    judge_backend: str = Field(
        default="heuristic",
        description="Judge backend: 'heuristic', 'openai', or 'anthropic'.",
    )
    openai_api_key: Optional[str] = Field(
        default=None,
        validation_alias="OPENAI_API_KEY",
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
    )
    openai_judge_model: str = Field(
        default="gpt-4o-mini",
    )
    anthropic_api_key: Optional[str] = Field(
        default=None,
        validation_alias="ANTHROPIC_API_KEY",
    )
    anthropic_judge_model: str = Field(
        default="claude-3-5-sonnet-latest",
    )
    api_host: str = Field(default="0.0.0.0")
    api_port: int = Field(default=8080)


def get_settings() -> Settings:
    """Return a fresh Settings instance."""
    return Settings()
