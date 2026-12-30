"""The record of the tickets (migration 0012, P4-06) in a database of its own."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal as D
from typing import Any
from uuid import UUID, uuid4

import psycopg
import pytest
from psycopg.rows import dict_row
from pydantic import TypeAdapter

from bt.common.rules.models import Side
from bt.common.timeutil import IST, UTC
from bt.live.chain import Connection, verify_chain
from bt.live.executions import override
from bt.live.signal_log import append_signals
from bt.live.tickets import Sheet, TicketError, issue
from tests.integration.test_signal_log import alembic, new_database, signals
from tests.unit.live.test_ticket_export import SALE, SHEET, SHORT

pytestmark = pytest.mark.integration
# A sheet has to be on record before the close of its session, so this one is in the future.
SESSION = dt.date(2031, 6, 2)
RUN = UUID(int=9)
TODAY = replace(SHEET, session=SESSION)


@pytest.fixture(scope="module")
def shared() -> Iterator[str]:
    with new_database() as dsn:
        yield dsn


@pytest.fixture
def conn(shared: str) -> Iterator[Connection]:
    with psycopg.connect(shared) as connection:
        yield connection
        connection.rollback()


def give_out(conn: Connection, sheet: Sheet = TODAY, book: str = "E1", **changes: Any) -> int:
    values = {"run_id": RUN, "code_git_sha": "a" * 40, "data_snapshot_id": "release-7"}
    return issue(conn, book, sheet, **{**values, **changes})


def test_the_record_is_the_sheet(conn: Connection) -> None:
    assert give_out(conn) == 1
    with conn.cursor(row_factory=dict_row) as cursor:
        row = cursor.execute("SELECT * FROM live.ticket_sheets").fetchone()
        assert row is not None
        assert TypeAdapter(Sheet).validate_python(row, extra="ignore") == TODAY
        assert (row["book"], row["number"], row["run_id"]) == ("E1", 1, RUN)
        assert (row["code_git_sha"], row["data_snapshot_id"]) == ("a" * 40, "release-7")
        first, second = cursor.execute("SELECT * FROM live.tickets ORDER BY rank").fetchall()
    assert first.pop("instrument")["price"] == "3000.00"
    assert first.pop("given_at") == row["created_at"]
    assert first == {
        "ticket_id": "E1-20310602-1-01", "book": "E1", "session": SESSION, "number": 1,
        "run_id": RUN, "current": True, "symbol": "M&M", "rank": 1, "side": "SELL",
        "quantity": 30001, "orders": [15001, 15000], "limit": D("2985.00"), "low": D("2910.00"),
        "high": D("3090.00"), "urgency": "risk", "opens": False, "before": 0.042,
        "after": 0.033, "cost_inr": 90003.0, "reason": SALE.reason,
    }  # fmt: skip
    assert (second["ticket_id"], second["symbol"]) == ("E1-20310602-1-02", "INFY26JUNFUT")
    assert (second["limit"], second["reason"]) == (SHORT.limit, SHORT.reason)
    assert verify_chain(conn, "live.ticket_sheets").breaks == ()


def test_the_last_sheet_of_a_session_counts(conn: Connection) -> None:
    afternoon = replace(TODAY, tickets=(replace(SHORT, rank=1, side=Side.BUY),))
    tomorrow = replace(TODAY, session=SESSION + dt.timedelta(days=1))
    given = [give_out(conn), give_out(conn, afternoon), give_out(conn, book="E2")]
    override(conn, "E1-20310602-2-01", "no buyers")
    assert [*given, give_out(conn, tomorrow)] == [1, 2, 1, 1]
    query = "SELECT ticket_id FROM live.tickets WHERE current ORDER BY ticket_id"
    assert [row[0] for row in conn.execute(query)] == [
        "E1-20310602-2-01",
        "E1-20310603-1-01",
        "E1-20310603-1-02",
        "E2-20310602-1-01",
        "E2-20310602-1-02",
    ]
    assert conn.execute("SELECT count(*) FROM live.tickets").fetchone() == (7,)
    # two processes at the same time cannot both be sheet 2
    with pytest.raises(psycopg.errors.UniqueViolation, match="number"), conn.transaction():
        conn.execute("INSERT INTO live.ticket_sheets SELECT * FROM live.ticket_sheets")
    # a sheet without tickets takes the others back
    assert give_out(conn, replace(TODAY, tickets=())) == 3
    left = conn.execute(f"{query.replace('ORDER', 'AND book = %s ORDER')}", ["E1"]).fetchall()
    assert [row[0] for row in left] == ["E1-20310603-1-01", "E1-20310603-1-02"]


def test_no_sheet_after_the_close(conn: Connection) -> None:
    yesterday = replace(TODAY, session=dt.datetime.now(IST).date() - dt.timedelta(days=1))
    with (
        pytest.raises(psycopg.errors.CheckViolation, match="before_the_close"),
        conn.transaction(),
    ):
        give_out(conn, yesterday)
    row = conn.execute(
        "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'before_the_close'"
    ).fetchone()
    assert row is not None
    condition = row[0].removeprefix("CHECK ")
    close = dt.datetime(2031, 6, 2, 10, 0, tzinfo=UTC)  # 15:30 in India
    for zone in ("UTC", "America/New_York"):
        conn.execute(f"SET LOCAL timezone = '{zone}'")
        for seconds, allowed in ((-1, True), (0, False)):
            at = close + dt.timedelta(seconds=seconds)
            found = conn.execute(
                f"SELECT {condition} FROM (SELECT %s::timestamptz AS created_at, "
                "%s::date AS session) AS t",
                [at, SESSION],
            ).fetchone()
            assert found == (allowed,)


def test_no_tickets_while_a_log_is_broken(conn: Connection) -> None:
    append_signals(conn, uuid4(), signals(3))
    assert give_out(conn) == 1
    conn.execute("ALTER TABLE live.signal_log DISABLE TRIGGER append_only")
    conn.execute("UPDATE live.signal_log SET value = 2 WHERE seq = 2")
    with pytest.raises(TicketError, match=r"no tickets: live\.signal_log is not what was"):
        give_out(conn)
    conn.execute("ALTER TABLE live.ticket_sheets DISABLE TRIGGER append_only")
    conn.execute("UPDATE live.ticket_sheets SET done = 0")
    with pytest.raises(TicketError, match=r"live\.signal_log is.*; live\.ticket_sheets is not"):
        give_out(conn)
    assert conn.execute("SELECT count(*) FROM live.ticket_sheets").fetchone() == (1,)


def test_the_record_stays() -> None:
    with new_database() as dsn:
        with psycopg.connect(dsn) as conn:
            give_out(conn)
        refused = alembic(dsn, "downgrade", "0011")
        assert refused.returncode != 0
        assert "live.ticket_sheets holds rows" in refused.stderr
        with psycopg.connect(dsn) as conn:
            conn.execute("ALTER TABLE live.ticket_sheets DISABLE TRIGGER append_only")
            conn.execute("DELETE FROM live.ticket_sheets")
        assert alembic(dsn, "downgrade", "0011").returncode == 0
        assert alembic(dsn, "upgrade", "head").returncode == 0
