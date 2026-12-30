"""The book compared with the broker (migration 0014, P4-08), with an account that is made up
and answers like Zerodha's program."""

from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from collections.abc import Iterator
from dataclasses import replace
from decimal import Decimal as D

import numpy as np
import psycopg
import pytest
from psycopg.rows import dict_row

from bt.common.rules.models import Side
from bt.common.settings import Settings
from bt.common.timeutil import FixedClock
from bt.jobs import reconcile as job
from bt.jobs import trades as trades_job
from bt.live.broker import Ask, BrokerError, Question, trades_of_today
from bt.live.chain import Connection, verify_chain
from bt.live.executions import Trade, adopt, import_trades, log_fill, override, take_back
from bt.live.notifier import Alert, Severity
from bt.live.reconcile import Difference, by_hand, compare
from bt.live.tickets import TicketError, obstacles
from tests.integration.test_executions import (
    BUY,
    FIRST,
    SECOND,
    SELL,
    at,
    clock,
    give_out,
    own,
    positions,
    set_clock,
    with_clock,
)
from tests.integration.test_signal_log import alembic, new_database
from tests.unit.live.test_broker import TRADE, holding
from tests.unit.live.test_ticket_export import SHEET
from tests.unit.live.ticket_fixtures import SESSION

pytestmark = pytest.mark.integration
__all__ = ["own"]
FUTURE = "INFY26JUNFUT"
TOMORROW = SESSION + dt.timedelta(days=1)
WAITING = "tickets of Tue 02 Jun without a result: 1"


class Account:
    def __init__(self, **carried: int) -> None:
        self.carried = Counter(carried)
        self.today: list[Trade] = []
        self.count = 0

    def trade(
        self, symbol: str, side: Side, quantity: int, now: dt.datetime, price: str = "1500.5"
    ) -> None:
        self.count += 1
        self.today.append(Trade(symbol, side, quantity, D(price), now, str(self.count)))

    def night(self) -> None:
        for trade in self.today:
            self.carried[trade.symbol] += trade.signed
        self.today = []

    def __call__(self, what: Question, *names: str) -> str:
        """Shares that were carried are in the holdings, less what is sold today. The net
        positions have today's trades in shares, and all futures."""
        if what == "trades":
            rows = [
                TRADE | {
                    "trade_id": trade.ref, "tradingsymbol": trade.symbol,
                    "transaction_type": trade.side, "quantity": trade.quantity,
                    "average_price": float(trade.price),
                    "exchange": "NFO" if trade.symbol.endswith("FUT") else "NSE",
                    "fill_timestamp": f"{trade.traded_at:%Y-%m-%d %H:%M:%S}",
                }
                for trade in self.today
            ]  # fmt: skip
            return json.dumps(rows)
        if what == "holdings":
            rows = []
            for symbol, quantity in self.carried.items():
                sold = sum(t.quantity for t in self.today if t.symbol == symbol and t.side is SELL)
                sold = min(sold, quantity)
                if not symbol.endswith("FUT"):
                    rows.append(holding(symbol, quantity=quantity - sold, used_quantity=sold))
            return json.dumps(rows)
        net = Counter({s: q for s, q in self.carried.items() if s.endswith("FUT")})
        for trade in self.today:
            net[trade.symbol] += trade.signed
        return json.dumps({"net": [{"tradingsymbol": s, "quantity": q} for s, q in net.items()]})


def reconcile(dsn: str, now: dt.datetime, kite: Ask, *words: str) -> tuple[int, list[Alert]]:
    sent: list[Alert] = []
    settings = Settings(_env_file=None, env="test", postgres_dsn=at(dsn, now))
    code = job.main(
        ["E1", *words], settings, lambda alert, _: sent.append(alert), FixedClock(now), kite
    )
    return code, sent


def trades(dsn: str, now: dt.datetime, kite: Ask, *words: str) -> int:
    settings = Settings(_env_file=None, env="test", postgres_dsn=at(dsn, now))
    return trades_job.main(words, settings, lambda *_: None, FixedClock(now), kite)


def new_sheet(dsn: str, session: dt.date, now: dt.datetime) -> int:
    with psycopg.connect(at(dsn, now)) as conn:
        return give_out(conn, replace(SHEET, session=session), now=now)


# ---------------------------------------------------------------------------- acceptance


def test_a_difference_stops_new_tickets_until_it_is_resolved(own: str) -> None:
    """Acceptance (build plan P4-08; spec 11 AT-11). First a trade from the phone, then new
    shares overnight."""
    kite = Account(**{"M&M": 40000})
    agree = (0, [])
    assert trades(own, clock(8), kite, "adjust", "E1", "M&M", "40000", "2900", "balance") == 0
    assert reconcile(own, clock(8, 20), kite) == agree
    assert new_sheet(own, SESSION, clock(8, 30)) == 1
    kite.trade("M&M", SELL, 15001, clock(9, 30))
    kite.trade("M&M", SELL, 15000, clock(9, 40))
    kite.trade(FUTURE, SELL, 40000, clock(14, 40))
    kite.trade("INFY", BUY, 300, clock(14, 50))

    code, (alert,) = reconcile(own, clock(15, 45), kite)
    assert (code, alert.key, alert.severity) == (1, "recon:E1", Severity.P1)
    assert alert.title == "E1: differences with the broker: 1, no new tickets"
    assert alert.body.splitlines() == [
        "external INFY: 0 here, 300 there (NSE-2026-06-02-4)",
        f"external: {job.ACTIONS['external']}",
    ]
    with pytest.raises(TicketError, match=f"^no tickets: {WAITING}; differences"):
        new_sheet(own, TOMORROW, clock(16))
    assert trades(own, clock(16), kite, "override", SECOND, "no buyers") == 0
    assert trades(own, clock(16), kite, "adopt", "E1", "from the phone") == 0
    with pytest.raises(TicketError, match=r"^no tickets: differences with the broker: 1$"):
        new_sheet(own, TOMORROW, clock(16, 10))
    assert reconcile(own, clock(16, 20), kite) == agree
    assert new_sheet(own, TOMORROW, clock(20)) == 1

    kite.night()
    assert reconcile(own, clock(8, 20, day=TOMORROW), kite) == agree
    kite.carried["INFY"] *= 2
    code, (alert,) = reconcile(own, clock(8, 25, day=TOMORROW), kite)
    assert code == 1
    assert alert.body.startswith("position INFY: 300 here, 600 there\nposition: enter the corp")
    with pytest.raises(TicketError, match="differences"):
        new_sheet(own, TOMORROW, clock(8, 26, day=TOMORROW))
    now = clock(8, 30, day=TOMORROW)
    assert trades(own, now, kite, "adjust", "E1", "INFY", "300", "0", "bonus 1:1") == 0
    with pytest.raises(TicketError, match="differences"):
        new_sheet(own, TOMORROW, now)
    assert reconcile(own, clock(8, 31, day=TOMORROW), kite) == agree
    assert new_sheet(own, TOMORROW, clock(8, 32, day=TOMORROW)) == 2

    with psycopg.connect(own) as conn:
        assert positions(conn) == {"M&M": 9999, FUTURE: -40000, "INFY": 600}
        assert verify_chain(conn, "live.recon_runs").breaks == ()
        with conn.cursor(row_factory=dict_row) as cursor:
            runs = cursor.execute("SELECT * FROM live.recon_runs ORDER BY seq").fetchall()
    assert [len(run["differences"]) for run in runs] == [0, 1, 0, 0, 1, 0]
    assert runs[4]["held"] == {"M&M": 9999, FUTURE: -40000, "INFY": 600}
    assert runs[1]["differences"] == [
        {"kind": "external", "symbol": "INFY", "book": 0, "broker": 300, "ref": "NSE-2026-06-02-4"}
    ]
    refused = alembic(own.partition("?")[0], "downgrade", "0013")
    assert "live.recon_runs holds rows" in refused.stderr


# ------------------------------------------------------------------------------- one by one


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


def balance(conn: Connection, symbol: str, quantity: int) -> None:
    set_clock(conn, clock(8))
    adopt(conn, "E1", [Trade(symbol, BUY, quantity, D(1), clock(8))], "balance")


def take_in(conn: Connection, kite: Account) -> None:
    adopt(conn, "E1", import_trades(conn, "E1", trades_of_today(kite("trades"))).no_ticket, "x")


def test_a_typed_fill_that_the_account_does_not_have(conn: Connection) -> None:
    kite = Account(**{"M&M": 40000})
    balance(conn, "M&M", 40000)
    give_out(conn, now=clock(8, 30))
    set_clock(conn, clock(15, 45))
    kite.trade("M&M", SELL, 30001, clock(9, 21))
    log_fill(conn, FIRST, 30010, D(3000), dt.time(9, 21))  # nine too many
    log_fill(conn, SECOND, 40400, D(1500), dt.time(10))  # never traded
    assert compare(conn, "E1", SESSION, kite) == [
        Difference("typed", "M&M", -30010, -30001, FIRST),
        Difference("typed", FUTURE, -40400, 0, SECOND),
    ]
    for seq in (2, 3):
        take_back(conn, seq, "wrong")
    assert compare(conn, "E1", SESSION, kite) == []
    assert positions(conn) == {"M&M": 9999}
    # the next day nothing of today is in question any more, only what is left
    kite.night()
    kite.carried = Counter({FUTURE: -400})
    assert compare(conn, "E1", TOMORROW, kite) == [
        Difference("position", FUTURE, 0, -400),
        Difference("position", "M&M", 9999, 0),
    ]


def test_typed_and_not_compared_until_the_next_day(conn: Connection) -> None:
    kite = Account(**{"M&M": 30001})
    balance(conn, "M&M", 30001)
    give_out(conn, now=clock(8, 30))
    set_clock(conn, clock(15, 45))
    kite.trade("M&M", SELL, 30001, clock(9, 21))
    log_fill(conn, FIRST, 30001, D(3000), dt.time(9, 21))
    kite.night()
    assert compare(conn, "E1", TOMORROW, kite) == []  # the trade of yesterday stays typed


def test_a_trade_that_was_taken_out_of_the_book(conn: Connection) -> None:
    kite = Account()
    give_out(conn)
    set_clock(conn, clock(15, 45))
    adopt(conn, "E2", [Trade(FUTURE, BUY, 400, D(1), clock(10))], "another account")
    kite.trade(FUTURE, SELL, 40400, clock(9, 21))
    assert compare(conn, "E1", SESSION, kite) == []
    # the trades it has recorded itself are compared
    assert obstacles(conn, "E1", TOMORROW) == [WAITING]
    take_back(conn, 2, "not mine")
    again = Difference("external", FUTURE, 0, -40400, "NFO-2026-06-02-1")
    assert compare(conn, "E1", SESSION, kite) == [again]
    kite.night()
    assert compare(conn, "E1", TOMORROW, kite) == [Difference("position", FUTURE, 0, -40400)]


def test_every_mistake_is_named_once(conn: Connection) -> None:
    """Random days of an account, a third of them with one mistake."""
    rng = np.random.default_rng(3)
    names = ["A", "B", "C", "A26JUNFUT", "B26JUNFUT"]
    kite, found = Account(), Counter[str]()
    for day in (SESSION + dt.timedelta(days=k) for k in range(60)):
        now = clock(15, 45, day=day)
        set_clock(conn, now)
        for minute in range(int(rng.integers(0, 6))):
            symbol = names[rng.integers(5)]
            room = kite.carried[symbol] + sum(t.signed for t in kite.today if t.symbol == symbol)
            sell = rng.random() < 0.5 and (symbol.endswith("FUT") or room > 0)
            most = room if sell and not symbol.endswith("FUT") else 500
            quantity = int(rng.integers(1, most + 1))
            kite.trade(symbol, SELL if sell else BUY, quantity, clock(10, minute, day=day))
        take_in(conn, kite)
        mistake = ("external", "position", "")[rng.integers(3)] if day > SESSION else ""
        name, size = names[rng.integers(5)], int(rng.integers(1, 50))
        want = []
        if mistake == "external":
            kite.trade(name, BUY, size, now)
            ref = trades_of_today(kite("trades"))[-1].ref
            want = [Difference("external", name, 0, size, ref or "")]
        if mistake == "position":
            have = positions(conn).get(name, 0)
            kite.carried[name] += size
            want = [Difference("position", name, have, have + size)]
        assert compare(conn, "E1", day, kite) == want
        found[mistake] += 1
        if mistake == "external":
            take_in(conn, kite)
        if mistake == "position":
            adopt(conn, "E1", [Trade(name, BUY, size, D(0), clock(0, day=day))], "bonus")
        assert compare(conn, "E1", day, kite) == []
        kite.night()
        assert compare(conn, "E1", day + dt.timedelta(days=1), kite) == []
    assert min(found[mistake] for mistake in ("external", "position", "")) > 10


# ------------------------------------------------------------------------- what is missing


def test_tickets_need_a_comparison_after_the_last_trade(conn: Connection) -> None:
    give_out(conn)
    set_clock(conn, clock(15))
    assert obstacles(conn, "E1", SESSION) == []
    adopt(conn, "E1", [Trade("INFY", BUY, 1, D(0), clock(0))], "bonus")
    log_fill(conn, FIRST, 30001, D(3000), dt.time(9, 21))
    override(conn, SECOND, "x")
    assert obstacles(conn, "E1", SESSION) == []  # the day goes on
    missing = ["not compared with the broker since the last trade"]
    assert obstacles(conn, "E1", TOMORROW) == missing
    set_clock(conn, clock(16))
    by_hand(conn, "E2", "another account")
    assert obstacles(conn, "E1", TOMORROW) == missing
    by_hand(conn, "E1", "same as in the app")
    assert obstacles(conn, "E1", TOMORROW) == []
    set_clock(conn, clock(16, 1))
    adopt(conn, "E2", [Trade("INFY", BUY, 1, D(1), clock(10))], "another account")
    assert obstacles(conn, "E1", TOMORROW) == []
    take_back(conn, 2, "x")
    assert obstacles(conn, "E1", TOMORROW) == [WAITING, *missing]


def test_what_goes_on_record(conn: Connection) -> None:
    set_clock(conn, clock(15))
    insert = "INSERT INTO live.recon_runs (book, held, differences, note) VALUES (%s, %s, %s, %s)"
    for row in (["E1", "{}", "[]", ""], ["E1", "{}", '[{"kind": 1}]', ""], ["E1", None, "[]", "x"]):
        conn.execute(insert, row)
    for row in (
        ["", "{}", "[]", ""],
        ["E1", None, "[]", ""],
        ["E1", "{}", "[]", "x"],
        ["E1", None, '[{"kind": 1}]', "x"],
    ):
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(insert, row)
    with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
        conn.execute("DELETE FROM live.recon_runs")


def test_no_answer_and_the_way_out(own: str, capsys: pytest.CaptureFixture[str]) -> None:
    def asleep(what: Question, *names: str) -> str:
        raise BrokerError("kite --json orders trades: log in again")

    trades(own, clock(8), Account(), "adjust", "E1", "INFY", "300", "1500", "balance")
    capsys.readouterr()
    code, sent = reconcile(own, clock(8, 20), asleep)
    text = "kite --json orders trades: log in again"
    title = "E1 was not compared with the broker"
    assert (code, sent) == (1, [Alert("recon:E1", Severity.P1, title, text, "reconcile")])
    with pytest.raises(TicketError, match="not compared"):
        new_sheet(own, TOMORROW, clock(9))
    assert reconcile(own, clock(9), asleep, "--by-hand", "same as in the app") == (0, [])
    assert capsys.readouterr().out == "no difference\n"
    assert new_sheet(own, TOMORROW, clock(9)) == 1
