"""Delisting records: ref.delisting, versioned (P1-11).

Revision ID: 0006
Revises: 0005
"""

from __future__ import annotations

from alembic import op

revision: str = "0006"
down_revision: str | None = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # What is known about the end of a security: the facts a terminal value is computed
    # from (spec 02 s6.5). One live version per security; a change closes the old one.
    op.execute(
        """
        CREATE TABLE ref.delisting (
          security_id          BIGINT NOT NULL REFERENCES ref.security,
          version              INT NOT NULL CHECK (version >= 1),
          terminal_event       TEXT NOT NULL CHECK (terminal_event IN
            ('MERGED','VOL_DELIST','COMP_DELIST','IBC_EXTINGUISHED','SUSPENDED_INDEF','MATURED')),
          effective_date       DATE NOT NULL,
          cash_per_share       NUMERIC(20,8) CHECK (cash_per_share IS NULL OR cash_per_share >= 0),
          acquirer_security_id BIGINT REFERENCES ref.security,
          swap_ratio           NUMERIC(24,14) CHECK (swap_ratio IS NULL OR swap_ratio > 0),
          published_at         TIMESTAMPTZ NOT NULL,
          entered_by           TEXT NOT NULL CHECK (entered_by <> ''),
          note                 TEXT,
          withdrawn            BOOLEAN NOT NULL DEFAULT false,
          sys_period           TSTZRANGE NOT NULL DEFAULT tstzrange(now(), NULL)
                               CHECK (NOT lower_inf(sys_period)),
          PRIMARY KEY (security_id, version),
          CONSTRAINT delisting_acquirer_with_ratio
            CHECK ((acquirer_security_id IS NULL) = (swap_ratio IS NULL)),
          CONSTRAINT delisting_not_into_itself
            CHECK (acquirer_security_id IS DISTINCT FROM security_id),
          CONSTRAINT delisting_ratio_only_for_mergers
            CHECK (swap_ratio IS NULL OR terminal_event = 'MERGED'),
          CONSTRAINT delisting_matured_has_value
            CHECK (terminal_event <> 'MATURED' OR cash_per_share IS NOT NULL),
          CONSTRAINT delisting_one_version_in_time
            EXCLUDE USING gist (security_id WITH =, sys_period WITH &&)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE ref.delisting")
