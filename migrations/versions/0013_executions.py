"""What was done with the tickets: live.fills and live.overrides (P4-07).

Revision ID: 0013
Revises: 0012
"""

from __future__ import annotations

from alembic import op

revision: str = "0013"
down_revision: str | None = "0012"
branch_labels = None
depends_on = None

LOGS = ("live.fills", "live.overrides")


def upgrade() -> None:
    # "adopted": a trade without a ticket, a first balance, or what a corporate action changed
    # (its price can be zero). A row with ``cancels`` takes that row back and repeats its values.
    op.execute(
        """
        CREATE TABLE live.fills (
          seq        BIGINT PRIMARY KEY,
          book       TEXT NOT NULL CHECK (book <> ''),
          ticket_id  TEXT,
          symbol     TEXT NOT NULL CHECK (symbol <> ''),
          side       TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
          quantity   BIGINT NOT NULL CHECK (quantity > 0),
          price      NUMERIC NOT NULL CHECK (price >= 0 AND price < 'Infinity'),
          traded_at  TIMESTAMPTZ NOT NULL,
          source     TEXT NOT NULL CHECK (source IN ('typed', 'tradebook', 'adopted')),
          trade_ref  TEXT,
          cancels    BIGINT UNIQUE CHECK (cancels < seq),
          note       TEXT NOT NULL,
          created_at TIMESTAMPTZ NOT NULL,
          prev_hash  BYTEA NOT NULL,
          row_hash   BYTEA NOT NULL UNIQUE,
          UNIQUE (book, trade_ref),
          CHECK (traded_at <= created_at),
          CHECK ((source = 'adopted') = (ticket_id IS NULL)),
          CHECK (price > 0 OR source = 'adopted'),
          CHECK (note <> '' OR (source <> 'adopted' AND cancels IS NULL))
        )
        """
    )
    op.execute("CREATE INDEX ON live.fills (ticket_id)")
    # The trader does not trade the rest of a ticket. The last reason counts.
    op.execute(
        """
        CREATE TABLE live.overrides (
          seq        BIGINT PRIMARY KEY,
          ticket_id  TEXT NOT NULL,
          reason     TEXT NOT NULL CHECK (reason <> ''),
          created_at TIMESTAMPTZ NOT NULL,
          prev_hash  BYTEA NOT NULL,
          row_hash   BYTEA NOT NULL UNIQUE
        )
        """
    )
    op.execute("CREATE INDEX ON live.overrides (ticket_id)")
    for log in LOGS:
        op.execute(f"SELECT live.protect('{log}')")
    op.execute(
        """
        CREATE VIEW live.trades AS
        SELECT seq, book, ticket_id, symbol, side, quantity, price, traded_at, source, trade_ref
          FROM live.fills AS f
         WHERE cancels IS NULL
           AND NOT EXISTS (SELECT FROM live.fills AS later WHERE later.cancels = f.seq)
        """
    )
    op.execute(
        """
        CREATE VIEW live.positions AS
        SELECT book, symbol,
               sum(CASE side WHEN 'BUY' THEN quantity ELSE -quantity END)::bigint AS quantity
          FROM live.trades GROUP BY book, symbol
        HAVING sum(CASE side WHEN 'BUY' THEN quantity ELSE -quantity END) <> 0
        """
    )
    op.execute(
        """
        CREATE VIEW live.ticket_results AS
        SELECT t.ticket_id, t.book, t.session, t.number, t.rank, t.symbol, t.side, t.quantity,
               coalesce(f.filled, 0) AS filled, f.price,
               CASE WHEN f.filled >= t.quantity THEN 'done'
                    WHEN t.current AND o.reason IS NULL THEN 'open'
                    WHEN f.filled > 0 THEN 'partial'
                    ELSE 'skipped' END AS status,
               CASE WHEN f.filled >= t.quantity THEN NULL
                    ELSE coalesce(o.reason, CASE WHEN NOT t.current THEN 'new sheet' END)
                    END AS reason,
               coalesce(f.outside, false) AS outside_limits
          FROM live.tickets AS t
          LEFT JOIN LATERAL (
            SELECT sum(quantity)::bigint AS filled, sum(quantity * price) / sum(quantity) AS price,
                   bool_or(price NOT BETWEEN t.low AND t.high) AS outside
              FROM live.trades WHERE ticket_id = t.ticket_id) AS f ON true
          LEFT JOIN LATERAL (
            SELECT reason FROM live.overrides
             WHERE ticket_id = t.ticket_id ORDER BY seq DESC LIMIT 1) AS o ON true
        """
    )


def downgrade() -> None:
    for log in LOGS:
        op.execute(
            f"""
            DO $$ BEGIN
              IF EXISTS (SELECT FROM {log}) THEN
                RAISE EXCEPTION '{log} holds rows; a downgrade would destroy the record';
              END IF;
            END $$
            """
        )
    op.execute("DROP VIEW live.ticket_results, live.positions, live.trades")
    op.execute("DROP TABLE live.fills, live.overrides")
