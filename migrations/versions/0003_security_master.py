"""Security master: ref.issuer, ref.security, ref.security_attr (spec 02 s4, s5.1; P1-03).

Revision ID: 0003
Revises: 0002
"""

from __future__ import annotations

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # DDL as spec 02 s5.1. Additions: the two ranges may not be unbounded below, and a
    # lookup index on (attr, value).
    op.execute(
        """
        CREATE TABLE ref.issuer (
          issuer_id        BIGSERIAL PRIMARY KEY,
          isin_issuer_code CHAR(4),
          cin              TEXT,
          created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE ref.security (
          security_id      BIGSERIAL PRIMARY KEY,
          issuer_id        BIGINT REFERENCES ref.issuer,
          asset_class      TEXT NOT NULL CHECK (asset_class IN
            ('EQUITY','ETF','REIT','INVIT','INDEX','PREF','DEBT','MF')),
          first_trade_date DATE,
          last_trade_date  DATE,
          terminal_event   TEXT CHECK (terminal_event IN
            ('MERGED','VOL_DELIST','COMP_DELIST','IBC_EXTINGUISHED','SUSPENDED_INDEF','MATURED')
            OR terminal_event IS NULL),
          created_at       TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE ref.security_attr (
          security_id   BIGINT NOT NULL REFERENCES ref.security,
          attr          TEXT NOT NULL CHECK (attr IN
            ('ISIN','NSE_SYMBOL','NSE_SERIES','BSE_SCRIP','BSE_SYMBOL','NAME','FACE_VALUE',
             'LISTING_STATUS','FO_ELIGIBLE','LOT_SIZE','SURV_GSM','SURV_ASM_LT','SURV_ASM_ST',
             'SURV_ESM','FO_BAN')),
          value         TEXT NOT NULL CHECK (value <> ''),
          valid_period  DATERANGE NOT NULL CHECK (NOT lower_inf(valid_period)),
          published_at  TIMESTAMPTZ NOT NULL,
          sys_period    TSTZRANGE NOT NULL DEFAULT tstzrange(now(), NULL)
                        CHECK (NOT lower_inf(sys_period)),
          source_doc_id BIGINT REFERENCES raw.source_document,
          -- one value per attribute at any valid time, in any one system-time belief
          CONSTRAINT security_attr_one_value_in_time
            EXCLUDE USING gist (security_id WITH =, attr WITH =, valid_period WITH &&,
                                sys_period WITH &&)
        )
        """
    )
    # An identifier value cannot point to two securities at once.
    op.execute(
        """
        ALTER TABLE ref.security_attr ADD CONSTRAINT symbol_unique_in_time
          EXCLUDE USING gist (attr WITH =, value WITH =, valid_period WITH &&,
                              sys_period WITH &&)
          WHERE (attr IN ('ISIN','NSE_SYMBOL','BSE_SCRIP'))
        """
    )
    op.execute("CREATE INDEX security_attr_lookup ON ref.security_attr (attr, value)")
    op.execute("CREATE INDEX security_issuer ON ref.security (issuer_id)")
    op.execute("CREATE INDEX issuer_isin_code ON ref.issuer (isin_issuer_code)")


def downgrade() -> None:
    op.execute("DROP TABLE ref.security_attr")
    op.execute("DROP TABLE ref.security")
    op.execute("DROP TABLE ref.issuer")
