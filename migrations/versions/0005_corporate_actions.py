"""Corporate actions: ref.corporate_action (versioned) and the manual override table (P1-09).

Revision ID: 0005
Revises: 0004
"""

from __future__ import annotations

from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TYPE ref.ca_type AS ENUM ('SPLIT','CONSOLIDATION','BONUS','RIGHTS','DIVIDEND',
          'SPECIAL_DIVIDEND','DEMERGER','MERGER','BUYBACK','CAPITAL_REDUCTION','ISIN_CHANGE',
          'SYMBOL_CHANGE','NAME_CHANGE','SERIES_CHANGE','DELISTING','SUSPENSION','REVOCATION',
          'INTEREST','REDEMPTION','OTHER')
        """
    )
    op.execute("CREATE SEQUENCE ref.corporate_action_ca_id_seq")
    # DDL as spec 02 s5.1. Additions: published_basis (where published_at came from), note,
    # the one-version-in-time exclusion, the Q15 factor range, and the current-key index.
    op.execute(
        """
        CREATE TABLE ref.corporate_action (
          ca_id             BIGINT NOT NULL,
          version           INT NOT NULL CHECK (version >= 1),
          security_id       BIGINT NOT NULL REFERENCES ref.security,
          ca_type           ref.ca_type NOT NULL,
          ex_date           DATE,
          record_date       DATE,
          ratio_new         NUMERIC(20,8),
          ratio_old         NUMERIC(20,8),
          fv_old            NUMERIC(20,8),
          fv_new            NUMERIC(20,8),
          cash_per_share    NUMERIC(20,8),
          rights_price      NUMERIC(20,8),
          child_security_id BIGINT REFERENCES ref.security,
          child_ratio       NUMERIC(20,8),
          price_factor      NUMERIC(24,14),
          share_factor      NUMERIC(24,14),
          factor_method     TEXT,
          factor_status     TEXT NOT NULL CHECK (factor_status IN
            ('auto','verified','manual_override','pending_review','rejected')),
          raw_subject       TEXT,
          exchange          TEXT NOT NULL CHECK (exchange IN ('NSE','BSE','BOTH')),
          published_at      TIMESTAMPTZ NOT NULL,
          published_basis   TEXT NOT NULL CHECK (published_basis IN
            ('BROADCAST','FIRST_SEEN','EX_DATE_OPEN','MANUAL')),
          note              TEXT,
          sys_period        TSTZRANGE NOT NULL DEFAULT tstzrange(now(), NULL)
                            CHECK (NOT lower_inf(sys_period)),
          source_doc_id     BIGINT REFERENCES raw.source_document,
          PRIMARY KEY (ca_id, version),
          CONSTRAINT corporate_action_one_version_in_time
            EXCLUDE USING gist (ca_id WITH =, sys_period WITH &&),
          CONSTRAINT corporate_action_factor_range CHECK
            (price_factor IS NULL OR (price_factor > 0 AND price_factor <= 50))
        )
        """
    )
    op.execute(
        "CREATE INDEX corporate_action_security ON ref.corporate_action (security_id, ex_date)"
    )
    # One live action per (security, type, ex-date). Rejected versions do not block a new one.
    op.execute(
        """
        CREATE UNIQUE INDEX corporate_action_current_key
          ON ref.corporate_action (security_id, ca_type, ex_date)
          WHERE upper_inf(sys_period) AND factor_status <> 'rejected'
        """
    )
    # What an analyst asserts about one action. NULL means "keep the feed's value".
    op.execute(
        """
        CREATE TABLE ref.corporate_action_override (
          override_id       BIGSERIAL PRIMARY KEY,
          security_id       BIGINT NOT NULL REFERENCES ref.security,
          ca_type           ref.ca_type NOT NULL,
          ex_date           DATE NOT NULL,
          new_ex_date       DATE,
          record_date       DATE,
          ratio_new         NUMERIC(20,8),
          ratio_old         NUMERIC(20,8),
          fv_old            NUMERIC(20,8),
          fv_new            NUMERIC(20,8),
          cash_per_share    NUMERIC(20,8),
          rights_price      NUMERIC(20,8),
          child_security_id BIGINT REFERENCES ref.security,
          child_ratio       NUMERIC(20,8),
          price_factor      NUMERIC(24,14) CHECK
            (price_factor IS NULL OR (price_factor > 0 AND price_factor <= 50)),
          share_factor      NUMERIC(24,14),
          factor_method     TEXT,
          published_at      TIMESTAMPTZ,
          reject            BOOLEAN NOT NULL DEFAULT false,
          reason            TEXT NOT NULL CHECK (reason <> ''),
          entered_by        TEXT NOT NULL CHECK (entered_by <> ''),
          entered_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
          active            BOOLEAN NOT NULL DEFAULT true
        )
        """
    )
    op.execute(
        """
        CREATE UNIQUE INDEX corporate_action_override_active
          ON ref.corporate_action_override (security_id, ca_type, ex_date) WHERE active
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE ref.corporate_action_override")
    op.execute("DROP TABLE ref.corporate_action")
    op.execute("DROP SEQUENCE ref.corporate_action_ca_id_seq")
    op.execute("DROP TYPE ref.ca_type")
