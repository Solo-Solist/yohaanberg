"""Process settings from the environment and from Docker secrets files.

Nothing secret has a default and nothing secret is ever logged: secret fields are
``SecretStr`` and are read from ``/run/secrets/<name>`` (tmpfs) in containers, or from
``BT_*`` environment variables / ``.env`` on a developer machine.
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, AnyHttpUrl, Field, PostgresDsn, RedisDsn, SecretStr
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Docker mounts secrets here (tmpfs). Absent on a developer machine, where .env is used.
_SECRETS_DIR = Path("/run/secrets")

# Variables that docker compose (or the image build) reads from the same .env file but
# that are not process settings. They are skipped when Settings loads .env, and so is what
# does not begin with BT_, such as COMPOSE_PROJECT_NAME; any other unknown BT_* key still
# fails, so typos are caught. tests/unit/test_settings.py keeps this list in step with
# docker-compose.yml and .env.example.
COMPOSE_ONLY_VARS: frozenset[str] = frozenset(
    {
        "BT_SECRETS_DIR",
        "BT_BIND_ADDR",
        "BT_HTTP_PORT",
        "BT_POSTGRES_PORT",
        "BT_BACKUP_DIR",
        "BT_MEMORY_LIMIT",
        "BT_USER",
        "BT_RESTORED_PORT",
        "BT_PREFECT_PORT",
        "BT_MLFLOW_PORT",
        "BT_IMAGE_TAG",
        "BT_GIT_SHA",
        "BT_GIT_DIRTY",
    }
)
_COMPOSE_ONLY_LOWER = frozenset(name.lower() for name in COMPOSE_ONLY_VARS)


def _https(address: SecretStr) -> SecretStr:
    if address and not address.get_secret_value().startswith("https://"):
        raise ValueError("it has to start with https://")
    return address


class _DotEnvWithoutComposeVars(DotEnvSettingsSource):
    """Dotenv source that drops what is for docker compose alone before validation.

    Overrides a private pydantic-settings hook; tests/unit/test_settings.py fails if an
    upgrade changes it.
    """

    def _read_env_file(self, file_path: Path) -> Mapping[str, str | None]:
        values = super()._read_env_file(file_path)
        ours = (k for k in values if k.lower().startswith("bt_"))
        return {k: values[k] for k in ours if k.lower() not in _COMPOSE_ONLY_LOWER}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="BT_",
        env_file=".env",
        env_file_encoding="utf-8",
        secrets_dir=_SECRETS_DIR if _SECRETS_DIR.is_dir() else None,
        extra="forbid",
        frozen=True,
        hide_input_in_errors=True,  # a value that is refused may be a secret
    )

    env: Literal["dev", "test", "paper", "live"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    config_dir: Path = _REPO_ROOT / "config"
    # The folder with lake, raw and anchors: docker compose mounts the same three, so programs
    # in and outside of Docker work on the same files.
    data_dir: Path = _REPO_ROOT
    lake_root: Path = Field(default_factory=lambda known: known["data_dir"] / "lake")
    raw_root: Path = Field(default_factory=lambda known: known["data_dir"] / "raw")
    runs_root: Path = _REPO_ROOT / "runs"

    # RAW landing zone (P1-01). "s3" needs the bucket, the `s3` extra (boto3) and AWS
    # credentials from the standard provider chain; nothing here holds a key.
    raw_backend: Literal["local", "s3"] = "local"
    raw_s3_bucket: str | None = None
    raw_s3_prefix: str = "raw"

    # Heads of the append-only logs (P4-02): always in ``anchor_root``, which should be on
    # another disk than the database, and in a bucket with Object Lock when one is set.
    anchor_root: Path = Field(default_factory=lambda known: known["data_dir"] / "anchors")
    anchor_s3_bucket: str | None = None

    postgres_dsn: PostgresDsn | None = None
    # The server into which the copy of the night is read back (P4-15), as docker compose
    # publishes it.
    backup_host: str = Field(default="127.0.0.1:5433", pattern=r"^[\w.-]+:\d+$")
    redis_url: RedisDsn | None = None

    # Trial registry (P2-08): the MLflow tracking server and the id logged as the
    # researcher of every trial. Both are needed before a research process can run
    # a backtest.
    mlflow_tracking_uri: str | None = None
    researcher: str | None = None

    telegram_bot_token: SecretStr | None = None
    telegram_chat_id: str | None = None
    # Dry run logs the alert instead of calling Telegram. Default on: sending needs opt-in.
    telegram_dry_run: bool = True
    # Address of a service outside that hears from the schedule every minute, and at /fail while
    # messages do not go out (healthchecks.io, Better Stack). It tells when this machine is off
    # (P4-14). Hidden, because whoever knows it can say that all is well.
    alive_url: Annotated[SecretStr, AfterValidator(_https)] | None = None
    # Where Prometheus answers, for the page HLTH and the check before the day (P4-14).
    prometheus_url: AnyHttpUrl | None = None

    # Loopback by default; the compose service sets the host.
    api_host: str = "127.0.0.1"
    api_port: int = Field(default=8000, ge=1, le=65535)
    # Key of the codes that open the terminal (P4-11), from `python -m bt.jobs.login new`.
    # Without it only the machine of the terminal gets an answer.
    login_key: SecretStr | None = None
    # Name of the machine in the VPN, when the terminal is opened by a name and not by a
    # number or as localhost (P4-12).
    terminal_host: str | None = None

    # Research UI (P2-16). Loopback by default; the compose service sets the host.
    research_ui_host: str = "127.0.0.1"
    research_ui_port: int = Field(default=8501, ge=1, le=65535)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        if isinstance(dotenv_settings, DotEnvSettingsSource):
            dotenv_settings = _DotEnvWithoutComposeVars(
                settings_cls,
                env_file=dotenv_settings.env_file,
                env_file_encoding=dotenv_settings.env_file_encoding,
            )
        return init_settings, env_settings, dotenv_settings, file_secret_settings


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
