"""Environment-backed configuration for local and API runs."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AnyHttpUrl, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from litm_repro.paths import DEFAULT_DATA_ROOT, DEFAULT_OUTPUT_ROOT


class AppSettings(BaseSettings):
    """Runtime settings loaded from `.env` and process environment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    openrouter_api_key: str | None = Field(default=None, alias="OPENROUTER_API_KEY")
    openrouter_base_url: AnyHttpUrl = Field(
        default="https://openrouter.ai/api/v1",
        alias="OPENROUTER_BASE_URL",
    )
    data_root: Path = Field(default=DEFAULT_DATA_ROOT, alias="LITM_DATA_DIR")
    output_root: Path = Field(default=DEFAULT_OUTPUT_ROOT, alias="LITM_OUTPUT_DIR")
    litm_env: str = Field(default="dev", alias="LITM_ENV")
    litm_official_repo_raw_base_url: AnyHttpUrl = Field(
        default="https://raw.githubusercontent.com/nelson-liu/lost-in-the-middle/main",
        alias="LITM_OFFICIAL_REPO_RAW_BASE_URL",
    )

    def require_openrouter_api_key(self) -> str:
        """Return OpenRouter key or raise an actionable error."""
        if not self.openrouter_api_key:
            raise RuntimeError(
                "OPENROUTER_API_KEY is not set. Add it to .env or export it before running API experiments."
            )
        return self.openrouter_api_key


@lru_cache(maxsize=1)
def get_settings() -> AppSettings:
    """Build and cache settings for the current process."""
    return AppSettings()
