"""Extensions, ref schema and ref.trading_calendar (README R1, spec 02 s5.1).

Revision ID: 0001
Revises:
"""

from __future__ import annotations

from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS btree_gist")
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute("CREATE SCHEMA IF NOT EXISTS ref")
    # DDL exactly as spec 02 s5.1.
    op.execute(
        """
        CREATE TABLE ref.trading_calendar (
          exchange      TEXT NOT NULL,
          segment       TEXT NOT NULL,
          session_date  DATE NOT NULL,
          session_type  TEXT NOT NULL
            CHECK (session_type IN ('REGULAR','MUHURAT','SPECIAL','HOLIDAY_NO_TRADE')),
          evidence      TEXT NOT NULL
            CHECK (evidence IN ('BHAVCOPY_PRESENT','HOLIDAY_MASTER','CIRCULAR')),
          PRIMARY KEY (exchange, segment, session_date)
        )
        """
    )


def downgrade() -> None:
    op.execute("DROP TABLE ref.trading_calendar")
    op.execute("DROP SCHEMA ref")
    # Extensions are left in place: other objects may depend on them.
