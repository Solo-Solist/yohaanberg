"""What was done with the tickets (migration 0013, P4-07) in a database of its own, whose
clock the tests set."""

from __future__ import annotations

import datetime as dt
import json
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal as D
from pathlib import Path
from typing import Any
from urllib.parse import quote
from uuid import UUID

import numpy as np
import psycopg
import pytest

from bt.common.rules.models import Side
from bt.common.settings import Settings
from bt.common.timeutil import IST, FixedClock
from bt.jobs import trades as job
from bt.live.broker import Ask, Question
from bt.live.chain import Connection, verify_chain
from bt.live.executions import (
    ExecutionError,
    Trade,
    adopt,
    import_trades,
    log_fill,
    override,
    take_back,
)
from bt.live.notifier import Alert, Severity
from bt.live.reconcile import by_hand
from bt.live.tickets import Sheet, TicketError, issue
from tests.integration.test_signal_log import alembic, new_database
from tests.unit.live.test_broker import TRADE
from tests.unit.live.test_executions import HEAD
from tests.unit.live.test_ticket_export import SALE, SHEET, SHORT
from tests.unit.live.test_tickets import made
from tests.unit.live.ticket_fixtures import EVENING, SESSION

pytestmark = pytest.mark.integration
LOGS = ("live.fills", "live.overrides")
SELL, BUY = Side.SELL, Side.BUY
FIRST, SECOND = "E1-20260602-1-01", "E1-20260602-1-02"  # 30,001 M&M, 40,400 INFY26JUNFUT


def clock(hour: int, minute: int = 0, second: int = 0, day: dt.date = SESSION) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(hour, minute, second), IST)


def set_clock(conn: Connection, now: dt.datetime) -> None:
    conn.execute("SELECT set_config('bt.now', %s, false)", [now.isoformat()])


def with_clock(dsn: str) -> None:
    """The trigger that dates the rows asks a setting instead of the clock."""
    with psycopg.connect(dsn) as conn:
        row = conn.execute("SELECT pg_get_functiondef('live.chain_row'::regproc)").fetchone()
        assert row is not None
        assert row[0].count("clock_timestamp()") == 1
        setting = "current_setting('bt.now')::timestamptz"
        conn.execute(row[0].replace("clock_timestamp()", setting))


@pytest.fixture(scope="module")
def shared() -> Iterator[str]:
    with new_database() as dsn:
        with_clock(dsn)
        yield dsn


@pytest.fixture
def conn(shared: str) -> Iterator[Connection]:
    with psycopg.connect(shared) as connection:
        yield connection
        connection.rollback()


def give_out(
    conn: Connection, sheet: Sheet = SHEET, book: str = "E1", now: dt.datetime = EVENING
) -> int:
    set_clock(conn, now)
    return issue(
        conn, book, sheet, run_id=UUID(int=1), code_git_sha="a" * 40, data_snapshot_id="release-1"
    )


def trade(
    symbol: str, side: Side, quantity: int, at: dt.datetime, ref: str, price: str = "1500.00"
) -> Trade:
    return Trade(symbol, side, quantity, D(price), at, ref)


def outcome(conn: Connection, ticket_id: str) -> tuple[Any, ...]:
    row = conn.execute(
        "SELECT status, filled, price, reason, outside_limits FROM live.ticket_results "
        "WHERE ticket_id = %s",
        [ticket_id],
    ).fetchone()
    assert row is not None
    return row


def positions(conn: Connection, book: str = "E1") -> dict[str, int]:
    query = "SELECT symbol, quantity FROM live.positions WHERE book = %s"
    return dict(conn.execute(query, [book]).fetchall())


# ---------------------------------------------------------------------------- acceptance


def at(dsn: str, now: dt.datetime) -> str:
    """The same database at another time."""
    return f"{dsn.partition('?')[0]}?options=-c%20bt.now%3D{quote(now.isoformat())}"


@pytest.fixture
def own() -> Iterator[str]:
    """A database for one test, in which it is 16:00."""
    with new_database() as dsn:
        with_clock(dsn)
        yield at(dsn, clock(16))


def run(dsn: str, *words: str, kite: Ask = lambda *_: "[]") -> tuple[int, list[Alert]]:
    sent: list[Alert] = []
    settings = Settings(_env_file=None, env="test", postgres_dsn=dsn)
    now = FixedClock(clock(16, 20))
    return job.main(words, settings, lambda alert, _: sent.append(alert), now, kite), sent


def test_every_ticket_has_a_result_at_the_end_of_the_day(own: str, tmp_path: Path) -> None:
    """Acceptance (build plan P4-07). A trader fills some tickets in several trades, others
    in part and leaves some; then the tradebook is read in and the rest gets a reason."""
    sheet = made("ordinary", 0)[3]
    rng = np.random.default_rng(1)
    wanted, lines, held = {}, [HEAD], defaultdict[str, int](int)
    for ticket in sheet.tickets:
        kind = ("done", "done", "partial", "skipped")[ticket.rank % 4]
        orders = {"done": ticket.orders, "partial": ticket.orders[:1], "skipped": ()}[kind]
        lot, filled, value = ticket.instrument.lot, 0, D(0)
        for order in orders:
            lots = order // lot
            if kind == "partial" and len(ticket.orders) == 1:
                lots //= 2
            first = int(rng.integers(1, lots + 1))  # each order fills in one or two trades
            for part in filter(None, (first, lots - first)):
                price = ticket.limit + int(rng.integers(-3, 4)) * ticket.instrument.tick
                number, side = len(lines), ticket.side.value.lower()
                lines.append(
                    f"{ticket.instrument.symbol},,2026-06-02,NSE,EQ,,{side},false,{part * lot},"
                    f"{price},{number},{number},2026-06-02T14:{number % 60:02}:00"
                )
                filled, value = filled + part * lot, value + part * lot * price
        assert (filled == ticket.quantity) == (kind == "done")
        name = f"E1-20260602-1-{ticket.rank:02}"
        wanted[name] = (kind, filled, value / filled if filled else None)
        held[ticket.instrument.symbol] += filled if ticket.side is BUY else -filled
    assert {kind for kind, *_ in wanted.values()} == {"done", "partial", "skipped"}
    book = tmp_path / "tradebook.csv"
    book.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")

    with psycopg.connect(own) as conn:
        give_out(conn, sheet)
    code, (alert,) = run(own, "day")
    assert (code, alert.severity) == (1, Severity.P2)
    assert alert.title == f"E1: tickets of Tue 02 Jun without a result: {len(wanted)}"
    assert run(own, "import", "E1", "--file", str(book)) == (0, [])
    code, (alert,) = run(own, "day")
    waiting = [name for name, (kind, *_) in wanted.items() if kind != "done"]
    assert (code, [line.split(" ")[0] for line in alert.body.splitlines()]) == (1, waiting)
    for name in waiting:
        assert run(own, "override", name, "too little volume") == (0, [])
    code, (alert,) = run(own, "day")
    assert (code, alert.severity) == (0, Severity.P3)
    assert alert.title == "E1: every ticket of Tue 02 Jun has a result"
    count, *rest = alert.body.splitlines()
    assert sum(int(part.split(" ")[0]) for part in count.split(", ")) == len(wanted)
    assert [line.split(" ")[0] for line in rest] == waiting

    with psycopg.connect(own) as conn:
        for name, (kind, filled, price) in wanted.items():
            reason = None if kind == "done" else "too little volume"
            got = outcome(conn, name)
            assert (got[0], got[1], got[3], got[4]) == (kind, filled, reason, False)
            assert (got[2] is None) if price is None else (abs(got[2] - price) < D("1e-9"))
        assert positions(conn) == {name: count for name, count in held.items() if count}
        for log in LOGS:
            assert verify_chain(conn, log).breaks == ()
            with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
                conn.execute(f"DELETE FROM {log}")
    # the same file again changes nothing
    assert run(own, "import", "E1", "--file", str(book)) == (0, [])
    with psycopg.connect(own) as conn:
        assert verify_chain(conn, "live.fills").rows == len(lines) - 1


def test_the_record_stays(own: str) -> None:
    dsn = own.partition("?")[0]
    with psycopg.connect(own) as conn:
        give_out(conn)
        set_clock(conn, clock(10))
        log_fill(conn, FIRST, 1, D(1), dt.time(9, 30))
        override(conn, SECOND, "x")
    for log in LOGS:
        refused = alembic(dsn, "downgrade", "0012")
        assert refused.returncode != 0
        assert f"{log} holds rows" in refused.stderr
        with psycopg.connect(dsn) as conn:
            conn.execute(f"ALTER TABLE {log} DISABLE TRIGGER append_only")
            conn.execute(f"DELETE FROM {log}")
    assert alembic(dsn, "downgrade", "0012").returncode == 0


# ------------------------------------------------------------------------ typed by hand


def test_what_became_of_a_ticket(conn: Connection) -> None:
    give_out(conn)
    set_clock(conn, clock(15))
    assert outcome(conn, FIRST) == ("open", 0, None, None, False)
    log_fill(conn, FIRST, 15001, D("2984.55"), dt.time(9, 21))
    assert outcome(conn, FIRST) == ("open", 15001, D("2984.55"), None, False)
    override(conn, FIRST, "no more buyers")
    assert outcome(conn, FIRST)[0::3] == ("partial", "no more buyers")
    override(conn, FIRST, "lunch")
    assert outcome(conn, FIRST)[3] == "lunch"  # the last reason counts
    log_fill(conn, FIRST, 15000, D("2909.95"), dt.time(14, 59))
    average = (15001 * D("2984.55") + 15000 * D("2909.95")) / 30001
    status, filled, price, reason, outside = outcome(conn, FIRST)
    assert (status, filled, reason) == ("done", 30001, None)
    assert abs(price - average) < D("1e-9")
    assert outside  # the lowest price was 2910
    log_fill(conn, FIRST, 100, D("2990"), dt.time(15, 0))  # more than asked for
    assert outcome(conn, FIRST)[:2] == ("done", 30101)
    assert positions(conn) == {"M&M": -30101}
    override(conn, SECOND, "too expensive")
    assert outcome(conn, SECOND) == ("skipped", 0, None, "too expensive", False)
    log_fill(conn, SECOND, 400, D("1530"), dt.time(15))  # the highest price
    assert outcome(conn, SECOND) == ("partial", 400, D("1530"), "too expensive", False)
    log_fill(conn, SECOND, 400, D("1530.05"), dt.time(15))
    assert outcome(conn, SECOND)[4]


def test_a_new_sheet_ends_the_tickets_of_the_old_one(conn: Connection) -> None:
    give_out(conn)
    set_clock(conn, clock(10))
    log_fill(conn, FIRST, 10001, D("2985"), dt.time(9, 30))
    give_out(conn, replace(SHEET, tickets=(replace(SHORT, rank=1),)), now=clock(11))
    assert outcome(conn, FIRST)[0::3] == ("partial", "new sheet")
    assert outcome(conn, SECOND)[0::3] == ("skipped", "new sheet")
    assert outcome(conn, "E1-20260602-2-01")[0] == "open"


def test_a_wrong_entry_is_taken_back(conn: Connection) -> None:
    give_out(conn)
    set_clock(conn, clock(15))
    log_fill(conn, FIRST, 30001, D("298.50"), dt.time(9, 21))
    log_fill(conn, SECOND, 40400, D("1500"), dt.time(14, 40))
    take_back(conn, 1, "price")
    assert outcome(conn, FIRST) == ("open", 0, None, None, False)
    assert positions(conn) == {"INFY26JUNFUT": -40400}
    log_fill(conn, FIRST, 30001, D("2985"), dt.time(9, 21))
    assert outcome(conn, FIRST)[:3] == ("done", 30001, D("2985"))
    for seq in (1, 3, 99):  # taken back before, a taking back, no such row
        with pytest.raises(ExecutionError, match=f"row {seq} is not one"):
            take_back(conn, seq, "again")
    # two processes at the same time cannot both do it
    with pytest.raises(psycopg.errors.UniqueViolation, match="cancels"), conn.transaction():
        conn.execute("INSERT INTO live.fills SELECT * FROM live.fills WHERE seq = 3")


def test_what_is_refused(conn: Connection) -> None:
    give_out(conn)
    give_out(conn, replace(SHEET, tickets=(SALE,)), book="E2", now=clock(11))
    set_clock(conn, clock(15))
    with pytest.raises(ExecutionError, match="there is no ticket E1-20260602-1-07"):
        log_fill(conn, "E1-20260602-1-07", 1, D(1), dt.time(14))
    with pytest.raises(ExecutionError, match="there is no ticket E1-20260602-1-07"):
        override(conn, "E1-20260602-1-07", "x")
    log_fill(conn, "E2-20260602-1-01", 1, D(1), dt.time(11, 0))
    with pytest.raises(ExecutionError, match="E2-20260602-1-01 was given out after 10:59"):
        log_fill(conn, "E2-20260602-1-01", 1, D(1), dt.time(10, 59))
    log_fill(conn, FIRST, 1, D(1), dt.time(15, 0))
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        log_fill(conn, FIRST, 1, D(1), dt.time(15, 0, 1))  # not yet
    with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
        override(conn, FIRST, "")
    assert verify_chain(conn, "live.fills").rows == 2


def write(conn: Connection, **changes: Any) -> None:
    row = {
        "book": "E1", "ticket_id": FIRST, "symbol": "M&M", "side": "SELL", "quantity": 1,
        "price": D(1), "traded_at": clock(15), "source": "typed", "trade_ref": None,
        "cancels": None, "note": "",
    } | changes  # fmt: skip
    values = ", ".join(f"%({name})s" for name in row)
    conn.execute(f"INSERT INTO live.fills ({', '.join(row)}) VALUES ({values})", row)


def test_what_can_be_in_the_table(conn: Connection) -> None:
    set_clock(conn, clock(15))
    adopted = {"source": "adopted", "ticket_id": None, "note": "x"}
    for good in ({}, adopted, adopted | {"price": 0}, {"cancels": 1, "note": "x"}):
        write(conn, **good)
    for bad in (
        {"book": ""},
        {"symbol": ""},
        {"side": "sell"},
        {"quantity": 0},
        {"price": 0},
        {"price": -1},
        adopted | {"price": -1},
        {"price": D("NaN")},
        {"price": D("Infinity")},
        {"traded_at": clock(15, 0, 1)},
        {"source": "guess"},
        {"ticket_id": None},
        adopted | {"ticket_id": FIRST},
        adopted | {"note": ""},
        {"cancels": 2},
        {"cancels": 99, "note": "x"},
    ):
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            write(conn, **bad)
    assert verify_chain(conn, "live.fills").rows == 4


# ----------------------------------------------------------------------- from the broker


def test_a_trade_goes_to_the_ticket_that_was_valid_when_it_was_made(conn: Connection) -> None:
    give_out(conn)
    give_out(conn, replace(SHEET, tickets=(SALE,)), book="E2")
    give_out(conn, replace(SHEET, tickets=(SALE,)), now=clock(11))
    tomorrow = SESSION + dt.timedelta(days=1)
    set_clock(conn, clock(20, day=tomorrow))
    ours = [
        trade("M&M", SELL, 5, clock(10, 59, 59), "a"),
        trade("M&M", SELL, 7, clock(11), "b"),
        # not on the new sheet: the trader went on with the old one
        trade("INFY26JUNFUT", SELL, 400, clock(12), "c"),
    ]
    others = [
        trade("M&M", BUY, 11, clock(12), "d"),
        trade("INFY", SELL, 13, clock(12), "e"),
        trade("M&M", SELL, 17, clock(12, day=tomorrow), "f"),
        trade("M&M", SELL, 19, clock(19, 59, 59, SESSION - dt.timedelta(days=1)), "g"),
    ]
    done = import_trades(conn, "E1", [*others, *ours])
    assert (done.recorded, done.known, done.no_ticket) == (3, 0, tuple(others))
    assert outcome(conn, FIRST)[1] == 5
    assert outcome(conn, "E1-20260602-2-01")[1] == 7
    assert outcome(conn, SECOND)[1] == 400
    assert positions(conn) == {"M&M": -12, "INFY26JUNFUT": -400}
    assert positions(conn, "E2") == {}

    adopt(conn, "E1", done.no_ticket[:2], "from the phone")
    assert positions(conn) == {"M&M": -1, "INFY26JUNFUT": -400, "INFY": -13}
    again = import_trades(conn, "E1", [*ours, *others, trade("M&M", SELL, 23, clock(13), "h")])
    assert (again.recorded, again.known, again.no_ticket) == (1, 5, tuple(others[2:]))
    assert outcome(conn, "E1-20260602-2-01")[1] == 30
    # rows 1 and 4 are trade "a" and the first that was adopted
    for seq in (1, 4):
        take_back(conn, seq, "belongs to another account")
    assert positions(conn) == {"M&M": -30, "INFY26JUNFUT": -400, "INFY": -13}
    again = import_trades(conn, "E1", [*ours, others[0]])  # and it stays that way
    assert (again.recorded, again.known, again.taken_back) == (0, 2, (ours[0], others[0]))
    assert import_trades(conn, "E2", ours[:1]).recorded == 1


def test_trades_take_the_place_of_what_was_typed(conn: Connection) -> None:
    give_out(conn)
    set_clock(conn, clock(18))
    log_fill(conn, FIRST, 20000, D("2985"), dt.time(9, 21))
    log_fill(conn, FIRST, 10001, D("2985"), dt.time(9, 40))
    log_fill(conn, SECOND, 40400, D("1500"), dt.time(14, 40))
    part = [
        trade("INFY26JUNFUT", SELL, 40400, clock(14, 40), "c"),
        trade("M&M", SELL, 30000, clock(9, 21), "a", "2984.55"),
    ]
    done = import_trades(conn, "E1", part)
    assert (done.recorded, done.known, done.no_ticket) == (1, 0, ())
    assert done.fewer == {FIRST: (30001, 30000)}  # there it stays as it was typed
    rows = conn.execute("SELECT ticket_id, source, quantity FROM live.trades ORDER BY seq")
    assert rows.fetchall() == [
        (FIRST, "typed", 20000),
        (FIRST, "typed", 10001),
        (SECOND, "tradebook", 40400),
    ]
    whole = [*part, trade("M&M", SELL, 1, clock(9, 22), "b", "2984.00")]
    done = import_trades(conn, "E1", whole)
    assert (done.recorded, done.known, done.no_ticket, done.fewer) == (2, 1, (), {})
    status, filled, price, *_ = outcome(conn, FIRST)
    assert (status, filled) == ("done", 30001)
    assert abs(price - (30000 * D("2984.55") + D("2984")) / 30001) < D("1e-9")
    assert positions(conn) == {"M&M": -30001, "INFY26JUNFUT": -40400}
    sources = conn.execute("SELECT DISTINCT source FROM live.trades").fetchall()
    assert sources == [("tradebook",)]
    # a trade is on record once, also when two processes read the file
    with pytest.raises(psycopg.errors.UniqueViolation, match="trade_ref"), conn.transaction():
        conn.execute("INSERT INTO live.fills SELECT * FROM live.fills WHERE trade_ref = 'a'")


def test_new_shares_and_a_first_balance_are_adopted(conn: Connection) -> None:
    set_clock(conn, clock(8))
    before = clock(15, day=SESSION - dt.timedelta(days=400))
    adopt(conn, "E1", [Trade("INFY", BUY, 100, D("1400"), before)], "balance of the account")
    adopt(conn, "E1", [Trade("INFY", BUY, 100, D(0), clock(8))], "bonus 1:1")
    assert positions(conn) == {"INFY": 200}
    adopt(conn, "E1", [Trade("INFY", SELL, 200, D("1500"), clock(8))], "x")
    assert positions(conn) == {}


# -------------------------------------------------------------------- the next sheet


def test_no_new_sheet_before_the_old_tickets_have_a_result(conn: Connection) -> None:
    give_out(conn)
    tomorrow = replace(SHEET, session=SESSION + dt.timedelta(days=1))
    night = clock(20)
    set_clock(conn, night)
    log_fill(conn, FIRST, 30001, D("2985"), dt.time(9, 21))
    with pytest.raises(TicketError, match="of Tue 02 Jun without a result: 1; not comp"):
        give_out(conn, tomorrow, now=night)
    assert give_out(conn, tomorrow, book="E2", now=night) == 1  # another account
    override(conn, SECOND, "too expensive")
    with pytest.raises(TicketError, match="no tickets: not compared with the broker since the"):
        give_out(conn, tomorrow, now=night)
    by_hand(conn, "E1", "same as in the app")
    assert give_out(conn, tomorrow, now=night) == 1
    assert give_out(conn, tomorrow, now=night) == 2  # its own tickets are open, of course


# ------------------------------------------------------------------------- command line


def test_the_results_of_a_day(own: str, capsys: pytest.CaptureFixture[str]) -> None:
    later = replace(SHEET, tickets=(replace(SHORT, rank=1),))
    with psycopg.connect(own) as conn:
        give_out(conn)
        give_out(conn, later, book="E2")
        set_clock(conn, clock(10))
        log_fill(conn, FIRST, 10001, D("2985"), dt.time(9, 30))
        give_out(conn, later, now=clock(11))
    first = f"{FIRST} SELL M&M: 10,001 of 30,001 at 2,985.00, partial (new sheet)\n"
    second, other = (
        f"{book}-20260602-{number}-01 SELL INFY26JUNFUT: 0 of 40,400, open\n"
        for book, number in (("E1", 2), ("E2", 1))
    )
    code, sent = run(own, "day")
    # not SECOND: a new sheet replaced it before anything was traded
    assert (code, capsys.readouterr().out) == (1, first + second + other)
    assert [(alert.key, alert.body) for alert in sent] == [
        ("tickets:E1", second.rstrip()),
        ("tickets:E2", other.rstrip()),
    ]
    code, sent = run(own, "day", "E2")
    assert (code, capsys.readouterr().out, len(sent)) == (1, other, 1)


def test_the_command_line(own: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with psycopg.connect(own) as conn:
        give_out(conn)

    def shown(code: int, *words: str) -> str:
        assert run(own, *words) == (code, [])
        out, err = capsys.readouterr()
        assert (out == "") == (code == 1)
        assert (err == "") == (code == 0)
        return (out + err).rstrip("\n")

    first = f"{FIRST} SELL M&M: 15,001 of 30,001 at 2,984.50"
    assert shown(0, "fill", FIRST, "15001", "2984.5", "09:21") == f"{first}, open"
    code, sent = run(own, "day")
    both = f"{first}, open\n{SECOND} SELL INFY26JUNFUT: 0 of 40,400, open"
    assert (code, capsys.readouterr().out) == (1, both + "\n")
    title = "E1: tickets of Tue 02 Jun without a result: 2"
    assert sent == [Alert("tickets:E1", Severity.P2, title, both, "trades")]
    assert shown(0, "override", FIRST, "no buyers") == f"{first}, partial (no buyers)"
    refused = shown(1, "fill", SECOND, "40400", "1500", "16:30")
    assert refused.startswith("not recorded: new row for relation")
    refused = shown(1, "take-back", "5", "x")
    assert refused == "not recorded: row 5 is not one that can be taken back"
    assert shown(0, "take-back", "1", "wrong price") == "row 1 is taken back"
    assert shown(0, "adjust", "E1", "INFY", "2000", "1400", "first balance") == "E1: +2,000 INFY"
    assert shown(0, "adjust", "E1", "INFY", "-1000", "0", "2:1") == "E1: -1,000 INFY"
    assert shown(1, "adjust", "E1", "INFY", "0", "0", "x").startswith("not recorded: new row")

    file = tmp_path / "book.csv"
    rows = (
        "M&M,,2026-06-02,NSE,EQ,EQ,sell,false,30101,2984.55,71,1,2026-06-02T09:21:07",
        "INFY26JUNFUT,,2026-06-02,NFO,FO,,sell,false,40400,1469.95,72,2,2026-06-02T14:31:00",
        "INFY,,2026-06-02,NSE,EQ,EQ,buy,false,300,1501,73,3,2026-06-02T14:32:00",
    )
    file.write_text("\n".join((HEAD, *rows)))
    assert shown(0, "import", "E1", "--file", str(file)) == (
        "2 trades recorded, 0 were on record\nno ticket: BUY 300 INFY NSE-2026-06-02-73"
    )
    done = "0 trades recorded, 2 were on record\nadopted: BUY 300 INFY NSE-2026-06-02-73"
    assert shown(0, "adopt", "E1", "from the phone", "--file", str(file)) == done
    code, (alert,) = run(own, "day")
    assert (code, alert.severity) == (0, Severity.P3)
    assert alert.title == "E1: every ticket of Tue 02 Jun has a result"
    assert alert.body.splitlines() == [
        "2 done",
        f"{FIRST} SELL M&M: 30,101 of 30,001 at 2,984.55, done",
        f"{SECOND} SELL INFY26JUNFUT: 40,400 of 40,400 at 1,469.95, done, outside its price limits",
    ]
    capsys.readouterr()

    # without a file Zerodha's program is asked; its first trade is the one of the file
    shown(0, "fill", FIRST, "8", "2984.55", "15:29")
    late = TRADE | {"trade_id": "74", "quantity": 7, "fill_timestamp": "2026-06-02 15:29:59"}
    asked = []

    def kite(what: Question, *names: str) -> str:
        asked.append(what)
        return json.dumps([TRADE, late])

    assert run(own, "import", "E1", kite=kite) == (0, [])
    assert capsys.readouterr().out == (
        f"0 trades recorded, 1 were on record\nnot recorded: {FIRST}, 8 typed but 7 traded\n"
    )
    late["quantity"] = 8
    assert run(own, "import", "E1", kite=kite) == (0, [])
    assert capsys.readouterr().out == "1 trades recorded, 1 were on record\n"
    assert asked == ["trades"] * 2
    assert run(own, "day", "--session", "2026-06-03") == (0, [])
    assert capsys.readouterr().out == ""
    with psycopg.connect(own) as conn:
        assert positions(conn) == {"INFY": 1300, "M&M": -30109, "INFY26JUNFUT": -40400}
    shown(0, "take-back", "5", "belongs to another account")
    assert shown(0, "import", "E1", "--file", str(file)) == (
        "0 trades recorded, 2 were on record\ntaken back: SELL 30,101 M&M NSE-2026-06-02-71"
    )
