"""Process settings from the environment and from Docker secrets files.

Nothing secret has a default and nothing secret is ever logged: secret fields are
``SecretStr`` and are read from ``/run/secrets/<name>`` (tmpfs) in containers, or from
``BT_*`` environment variables / ``.env`` on a developer machine.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, PostgresDsn, RedisDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Docker mounts secrets here (tmpfs). Absent on a developer machine, where .env is used.
_SECRETS_DIR = Path("/run/secrets")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BT_",
        env_file=".env",
        env_file_encoding="utf-8",
        secrets_dir=_SECRETS_DIR if _SECRETS_DIR.is_dir() else None,
        extra="forbid",
        frozen=True,
    )

    env: Literal["dev", "test", "paper", "live"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    config_dir: Path = _REPO_ROOT / "config"
    lake_root: Path = _REPO_ROOT / "lake"
    raw_root: Path = _REPO_ROOT / "raw"
    runs_root: Path = _REPO_ROOT / "runs"

    postgres_dsn: PostgresDsn | None = None
    redis_url: RedisDsn | None = None

    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    # Dry run logs the alert instead of calling Telegram. Default on: sending needs opt-in.
    telegram_dry_run: bool = True

    api_host: str = "0.0.0.0"  # noqa: S104 - container-internal; Caddy and the VPN front it
    api_port: int = Field(default=8000, ge=1, le=65535)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
