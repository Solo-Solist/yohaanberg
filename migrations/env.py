"""Alembic environment. Migrations are hand-written SQL (DDL-first, spec 02 s5.1)."""

from __future__ import annotations

from alembic import context
from sqlalchemy import create_engine, pool

from bt.common.errors import ConfigError
from bt.common.settings import get_settings


def _url() -> str:
    dsn = get_settings().postgres_dsn
    if dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set; migrations need a database")
    text = str(dsn)
    for prefix in ("postgresql://", "postgres://"):
        if text.startswith(prefix):
            return "postgresql+psycopg://" + text[len(prefix) :]
    return text


def run_migrations_online() -> None:
    engine = create_engine(_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(
            connection=connection, target_metadata=None, transaction_per_migration=True
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    raise ConfigError("offline migrations are not supported; run against a database")
run_migrations_online()
