"""F&O contract master: ref.fo_contract, ref.fo_contract_lot (spec 02 s3.2, AT-13; P1-07).

Revision ID: 0004
Revises: 0003
"""

from __future__ import annotations

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Identity is the contract's terms. The exchange token is reused after expiry and is
    # deliberately not a column here (it stays on the daily fo_eod rows).
    op.execute(
        """
        CREATE TABLE ref.fo_contract (
          contract_id            BIGSERIAL PRIMARY KEY,
          exchange               TEXT NOT NULL CHECK (exchange IN ('NSE','BSE')),
          underlying_symbol      TEXT NOT NULL CHECK (underlying_symbol <> ''),
          -- filled once the security master is populated from history (P1-09);
          -- NULL for index underlyings
          underlying_security_id BIGINT REFERENCES ref.security,
          instrument_type        TEXT NOT NULL CHECK (instrument_type IN
            ('FUTIDX','FUTSTK','OPTIDX','OPTSTK','FUTIVX')),
          expiry_date            DATE NOT NULL,
          strike                 NUMERIC(18,4),
          option_type            TEXT,
          first_trade_date       DATE NOT NULL,
          last_trade_date        DATE NOT NULL,
          created_at             TIMESTAMPTZ NOT NULL DEFAULT now(),
          CONSTRAINT fo_contract_trade_dates CHECK (first_trade_date <= last_trade_date),
          CONSTRAINT fo_contract_terms CHECK (
            (instrument_type LIKE 'FUT%' AND strike IS NULL AND option_type IS NULL)
            OR (instrument_type LIKE 'OPT%' AND strike IS NOT NULL AND strike > 0
                AND option_type IS NOT NULL AND option_type IN ('CE','PE','CA','PA'))),
          CONSTRAINT fo_contract_identity UNIQUE NULLS NOT DISTINCT
            (exchange, underlying_symbol, instrument_type, expiry_date, strike, option_type)
        )
        """
    )
    op.execute("CREATE INDEX fo_contract_expiry ON ref.fo_contract (exchange, expiry_date)")
    # Lot size from effective_date until the next row of the same contract.
    op.execute(
        """
        CREATE TABLE ref.fo_contract_lot (
          contract_id    BIGINT NOT NULL REFERENCES ref.fo_contract ON DELETE CASCADE,
          effective_date DATE NOT NULL,
          lot_size       INT NOT NULL CHECK (lot_size > 0),
          PRIMARY KEY (contract_id, effective_date)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE ref.fo_contract_lot")
    op.execute("DROP TABLE ref.fo_contract")
