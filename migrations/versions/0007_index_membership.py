"""Index membership history: ref.index_membership (P1-12).

Revision ID: 0007
Revises: 0006
"""

from __future__ import annotations

from alembic import op

revision: str = "0007"
down_revision: str | None = "0006"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # DDL as spec 02 s5.1. Additions: announced_at is nullable (members already present
    # at the rebuild horizon have no known entry announcement) with entry_observed saying
    # which; exit_announced_at; source ('PROXY' is never mixed silently with the rest).
    op.execute(
        """
        CREATE TABLE ref.index_membership (
          index_code        TEXT NOT NULL CHECK (index_code <> ''),
          security_id       BIGINT NOT NULL REFERENCES ref.security,
          valid_period      DATERANGE NOT NULL
                            CHECK (NOT lower_inf(valid_period) AND NOT isempty(valid_period)),
          entry_observed    BOOLEAN NOT NULL,
          announced_at      TIMESTAMPTZ,
          exit_announced_at TIMESTAMPTZ,
          is_dummy          BOOLEAN NOT NULL DEFAULT false,
          source            TEXT NOT NULL CHECK (source IN
            ('SEED','PRESS_RELEASE','MANUAL','PROXY')),
          sys_period        TSTZRANGE NOT NULL DEFAULT tstzrange(now(), NULL)
                            CHECK (NOT lower_inf(sys_period)),
          source_doc_id     BIGINT REFERENCES raw.source_document,
          CONSTRAINT index_membership_no_overlap EXCLUDE USING gist
            (index_code WITH =, security_id WITH =, valid_period WITH &&, sys_period WITH &&)
        )
        """
    )
    op.execute(
        """
        CREATE INDEX index_membership_current
          ON ref.index_membership (index_code, security_id) WHERE upper_inf(sys_period)
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE ref.index_membership")
