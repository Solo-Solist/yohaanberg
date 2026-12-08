"""RAW landing zone: raw.source_document and raw.fetch_log (spec 02 s5.1, ticket P1-01).

Revision ID: 0002
Revises: 0001
"""

from __future__ import annotations

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE SCHEMA IF NOT EXISTS raw")
    op.execute("CREATE SCHEMA IF NOT EXISTS ops")
    # Columns as spec 02 s5.1, plus `ext` (the file type is part of the storage key) and
    # CHECKs. Rows are never updated except parser_version, never deleted.
    op.execute(
        """
        CREATE TABLE raw.source_document (
          doc_id         BIGSERIAL PRIMARY KEY,
          source         TEXT NOT NULL,
          url            TEXT NOT NULL,
          business_date  DATE,
          fetched_at     TIMESTAMPTZ NOT NULL,
          http_status    INT NOT NULL,
          http_headers   JSONB,
          sha256         CHAR(64) NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
          bytes          BIGINT NOT NULL CHECK (bytes > 0),
          ext            TEXT NOT NULL,
          storage_path   TEXT NOT NULL,
          published_at   TIMESTAMPTZ,
          parser_version TEXT,
          UNIQUE (source, sha256)
        )
        """
    )
    op.execute(
        "CREATE INDEX source_document_source_date ON raw.source_document (source, business_date)"
    )
    # Every fetch attempt, including duplicates, 404s and errors. Append-only.
    op.execute(
        """
        CREATE TABLE raw.fetch_log (
          fetch_id       BIGSERIAL PRIMARY KEY,
          source         TEXT NOT NULL,
          url            TEXT NOT NULL,
          business_date  DATE,
          fetched_at     TIMESTAMPTZ NOT NULL,
          http_status    INT,
          outcome        TEXT NOT NULL
            CHECK (outcome IN ('STORED','DUPLICATE','NOT_FOUND','REJECTED','ERROR')),
          sha256         CHAR(64),
          bytes          BIGINT,
          detail         TEXT
        )
        """
    )
    op.execute("CREATE INDEX fetch_log_source_date ON raw.fetch_log (source, business_date)")
    op.execute("CREATE INDEX fetch_log_fetched_at ON raw.fetch_log (fetched_at)")


def downgrade() -> None:
    op.execute("DROP TABLE raw.fetch_log")
    op.execute("DROP TABLE raw.source_document")
    op.execute("DROP SCHEMA ops")
    op.execute("DROP SCHEMA raw")
