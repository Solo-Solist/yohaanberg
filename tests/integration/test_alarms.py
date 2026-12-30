"""The alarms of a live book (migration 0015, P4-09), with an account and prices that are made
up and answer like Zerodha's program."""

from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
import pytest
from psycopg.types.json import Jsonb

from bt.common.calendars import TradingCalendar
from bt.common.config import load_config
from bt.common.rules.models import Segment, Side
from bt.common.rules.registry import MarketRules
from bt.common.settings import Settings
from bt.common.timeutil import FixedClock
from bt.jobs import WAIT
from bt.jobs import alarms as job
from bt.live import nav
from bt.live.alarms import STEPS, Alarm, instruments, last_goal, record, resume
from bt.live.broker import Ask, BrokerError, Question, quotes, trades_of_today
from bt.live.chain import Connection, verify_chain
from bt.live.executions import Trade, adopt, import_trades, log_fill, override
from bt.live.nav import NavError, Worth, listing, look
from bt.live.notifier import Alert, NotifierError, Outcome, Severity
from bt.live.tickets import TicketError, obstacles
from bt.risk.scenario_config import load_scenarios
from tests.conftest import REPO
from tests.integration.test_executions import (
    BUY,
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
from tests.integration.test_reconcile import Account, trades
from tests.integration.test_signal_log import alembic, new_database
from tests.unit.live.test_broker import QUOTE
from tests.unit.live.test_ticket_export import SALE, SHEET, SHORT
from tests.unit.live.ticket_fixtures import SESSION, future

pytestmark = pytest.mark.integration
__all__ = ["own"]
MONDAY, FRIDAY = SESSION - dt.timedelta(days=1), SESSION - dt.timedelta(days=4)
TOMORROW = SESSION + dt.timedelta(days=1)
TCS, SBIN = "TCS26JUNFUT", "SBIN26JUNFUT"
START = {"INFY": (4000, 1500), "M&M": (1000, 3000), TCS: (-1050, 3000), SBIN: (-3000, 1000)}
MARKET = {"INDIA VIX": 10, "NIFTY 50": 25000, "SENSEX": 80000, "INFY26JUNFUT": 1500}
RISK, VAR = load_config(REPO / "config").risk, load_scenarios(REPO / "config").var
CALENDAR = TradingCalendar.from_seed(REPO / "config" / "calendars")
TIME = "%Y-%m-%d %H:%M:%S"


def called(symbol: str) -> str:
    return "BSE:SENSEX" if symbol == "SENSEX" else listing(symbol)


class Market(Account):
    """The account, and for each name its price now and at yesterday's close."""

    def __init__(self, **carried: int) -> None:
        super().__init__(**carried)
        self.price: dict[str, tuple[float, float]] = {}
        self.now = clock(10)
        self.old: dict[str, dt.datetime] = {}  # last change, when it is not now

    def move(self, **changes: float) -> None:
        for symbol, change in changes.items():
            close = self.price[symbol][1]
            self.price[symbol] = (round(close * (1 + change), 4), close)

    def __call__(self, what: Question, *names: str) -> str:
        if what != "quotes":
            return super().__call__(what)
        rows = {}
        for symbol, (price, close) in self.price.items():
            when = self.old.get(symbol, self.now)
            traded = when - dt.timedelta(seconds=1)
            rows[called(symbol)] = QUOTE | {
                "timestamp": f"{when:{TIME}}", "last_trade_time": f"{traded:{TIME}}",
                "last_price": price,
                "ohlc": {"close": close}, "lower_circuit_limit": 0, "upper_circuit_limit": 0,
            }  # fmt: skip
        return json.dumps({name: rows[name] for name in names if name in rows})


def alarms(
    dsn: str, now: dt.datetime, kite: Ask, *words: str, outcome: Outcome = Outcome.SENT
) -> tuple[int, list[Alert]]:
    sent: list[Alert] = []
    settings = Settings(_env_file=None, env="test", postgres_dsn=at(dsn, now))
    if isinstance(kite, Market):
        kite.now = now

    def send(alert: Alert, _: Settings) -> Outcome:
        sent.append(alert)
        return outcome

    return job.main(words, settings, send, FixedClock(now), kite), sent


def begin(dsn: str, book: str = "E1", day: dt.date = SESSION) -> Market:
    """A crore in shares and futures at yesterday's close."""
    kite = Market(**{symbol: quantity for symbol, (quantity, _) in START.items()})
    kite.price = {symbol: (price, price) for symbol, (_, price) in START.items()}
    kite.price |= {symbol: (price, price) for symbol, price in MARKET.items()}
    paid = clock(9, day=dt.date(2026, 3, 2))
    assert alarms(dsn, paid, kite, "money", book, "10000000", "start") == (0, [])
    now = clock(8, day=day)
    for symbol, (quantity, price) in START.items():
        words = ("adjust", book, symbol, str(quantity), str(price), "balance")
        assert trades(dsn, now, kite, *words) == 0
    return kite


def past(dsn: str, book: str, days: Mapping[dt.date, tuple[float, float]], var: Any = None) -> None:
    """Closes of the days before: NAV, and what was made since the one before it."""
    for day, (value, made) in days.items():
        with psycopg.connect(at(dsn, clock(16, 20, day=day))) as conn:
            conn.execute(
                "INSERT INTO live.nav_daily (book, session, nav, pnl, marks, var) "
                "VALUES (%s, %s, %s, %s, %s, %s)",
                [book, day, value, made, Jsonb({s: price for s, (_, price) in START.items()}), var],
            )


# ---------------------------------------------------------------------------- acceptance


@pytest.fixture(scope="module")
def shared() -> Iterator[str]:
    with new_database() as dsn:
        with_clock(dsn)
        yield dsn


def plain(text: str) -> str:
    return text.replace("\N{MINUS SIGN}", "-")


@dataclass(frozen=True)
class Level:
    title: str
    text: list[str]  # before the steps
    do: str
    after: list[str]  # after the steps: tickets that end, or trades to make
    move: Mapping[str, float]
    minute: tuple[int, int] = (10, 0)
    past: Mapping[dt.date, tuple[float, float]] | None = None
    var: float | None = None


# on Friday the book was a tenth above its value of Monday
TOP = {FRIDAY: (11e6, 1e6), MONDAY: (10e6, -1e6)}
HIGHER = {FRIDAY: (11.7e6, 1.7e6), MONDAY: (10e6, -1.7e6)}
# a loss over the VaR on every second day
SWINGS = {
    day: (10.1e6, 1e5) if i % 2 == 0 else (10e6, -1e5)
    for i, day in enumerate(CALENDAR.sessions_in_range(dt.date(2026, 4, 1), MONDAY)[-24:])
}
LEVELS = {
    "K0": Level(
        "K0, do not place these tickets",
        [f"{SECOND} SELL INFY26JUNFUT: price moved; the price is 1,531.50 and was 1,500.00"],
        "ticket",
        [],
        {"INFY26JUNFUT": 0.021},
    ),
    "K0 loss": Level(
        "K0, a bad day, nothing stops yet",
        [
            "1.04% of NAV lost today, level 1.00%",
            "Rs 98,96,000, today -1,04,000 (-1.04%), 1.04% below the highest close",
            "lost most today: INFY -1,04,000",
        ],
        "loss",
        [],
        {"INFY": -26 / 1500},
    ),
    "K1 loss": Level(
        "K1, stop, no position may get larger",
        [
            "1.28% of NAV lost today, level 1.26%",
            "Rs 98,72,000, today -1,28,000 (-1.28%), 1.28% below the highest close",
            "lost most today: INFY -1,28,000",
        ],
        "reduce",
        [f"{SECOND} SELL 40,400 INFY26JUNFUT"],
        {"INFY": -32 / 1500},
    ),
    "K1 prices": Level(
        "K1, nothing watches the book",
        ["no new price for 1 of 5 names: INFY26JUNFUT"],
        "prices",
        [],
        {"INFY26JUNFUT": -1.0},  # not traded at all
    ),
    "K1 urgent": Level(
        "K1, urgent tickets are not done",
        ["0% of the urgent tickets are filled, level 30%: SELL 30,001 M&M"],
        "urgent",
        [],
        {},
        (15, 15),
    ),
    "K2 loss": Level(
        "K2, stop, no position may get larger",
        [
            "1.60% of NAV lost today, level 1.50%",
            "Rs 98,40,000, today -1,60,000 (-1.60%), 1.60% below the highest close",
            f"lost most today: {TCS} -1,05,000, M&M -55,000",
        ],
        "reduce",
        [f"{SECOND} SELL 40,400 INFY26JUNFUT"],
        {TCS: 1 / 30, "M&M": -55 / 3000},
    ),
    "K2 VIX": Level(
        "K2, stop, no position may get larger",
        [
            "40.0% move of INDIA VIX since yesterday, level 40.00%",
            "Rs 1,00,00,000, today 0 (0.00%), 0.00% below the highest close",
            "lost most today: nothing",
        ],
        "reduce",
        [f"{SECOND} SELL 40,400 INFY26JUNFUT"],
        {"INDIA VIX": 0.4},
    ),
    "K2 index": Level(
        "K2, stop, no position may get larger",
        [
            "10.0% move of SENSEX since yesterday, level 10.00%",
            "Rs 1,00,00,000, today 0 (0.00%), 0.00% below the highest close",
            "lost most today: nothing",
        ],
        "reduce",
        [f"{SECOND} SELL 40,400 INFY26JUNFUT"],
        {"SENSEX": -0.1},
    ),
    "K3": Level(
        "K3, cut every position to 50%",
        [
            "10.04% below the highest close, level 10.00%",
            "Rs 98,96,000, today -1,04,000 (-1.04%), 10.04% below the highest close",
            "lost most today: INFY -1,04,000",
        ],
        "cut",
        [  # nobody knows the lots of these futures, so each of them counts as one
            f"BUY 1,050 {TCS} at 3,015.00",
            "SELL 2,000 INFY at 1,466.60",
            f"BUY 3,000 {SBIN} at 1,005.00",
            "SELL 500 M&M at 2,985.00",
        ],
        {"INFY": -26 / 1500},
        past=TOP,
    ),
    "K4": Level(
        "K4, close every position",
        [
            "15.04% below the highest close, level 15.00%",
            "Rs 99,40,000, today -60,000 (-0.60%), 15.04% below the highest close",
            "lost most today: INFY -60,000",
        ],
        "close",
        [
            "SELL 4,000 INFY at 1,477.50",
            f"BUY 1,050 {TCS} at 3,015.00",
            f"BUY 3,000 {SBIN} at 1,005.00",
            "SELL 1,000 M&M at 2,985.00",
        ],
        {"INFY": -15 / 1500},
        past=HIGHER,
    ),
    "K4 VaR": Level(
        "K4, close every position",
        [
            "3.04% of NAV lost today while the VaR model is red, level 3.00%",
            "Rs 96,96,000, today -3,04,000 (-3.04%), 4.00% below the highest close",
            "lost most today: INFY -3,04,000",
        ],
        "close",
        [
            "SELL 4,000 INFY at 1,416.80",
            f"BUY 1,050 {TCS} at 3,015.00",
            f"BUY 3,000 {SBIN} at 1,005.00",
            "SELL 1,000 M&M at 2,985.00",
        ],
        {"INFY": -76 / 1500},
        past=SWINGS,
        var=0.005,
    ),
}


@pytest.mark.parametrize("name", LEVELS)
def test_each_level_sends_a_message_with_what_to_do(shared: str, name: str) -> None:
    """Acceptance (build plan P4-09): each threshold is a P1 alert with a list of actions. Only
    the warning of a bad day is a P2 (P4-14)."""
    level, book = LEVELS[name], name.replace(" ", "")
    kite = begin(shared, book)
    past(shared, book, level.past or {}, level.var)
    with psycopg.connect(at(shared, clock(8, 30))) as conn:
        give_out(conn, book=book, now=clock(8, 30))
    if name != "K4":  # which starts the day below K3
        assert alarms(shared, clock(9, 45), kite, "watch", book) == (0, [])
    kite.move(**level.move)
    code, (alert,) = alarms(shared, clock(*level.minute), kite, "watch", book)
    severity = Severity.P2 if name == "K0 loss" else Severity.P1
    assert (code, alert.key, alert.severity) == (1, f"alarm:{book}:{level.do}", severity)
    assert alert.title == f"{book}: {level.title}"
    steps = [step.format(book=book) for step in STEPS[level.do][1]]  # type: ignore[index]
    steps = [f"{i}. {step}" for i, step in enumerate(steps, start=1)]
    text = [line.replace("E1-", f"{book}-") for line in level.text]
    after = [line.replace("E1-", f"{book}-") for line in level.after]
    assert plain(alert.body).splitlines() == text + steps + after
    # it is told once; what it stops stays stopped
    later = clock(level.minute[0], level.minute[1] + 1)
    assert alarms(shared, later, kite, "watch", book) == (1, [])
    kite.move(**dict.fromkeys(level.move, 0.0))
    stops = level.do in ("reduce", "cut", "close")
    with psycopg.connect(at(shared, later)) as conn:
        found = obstacles(conn, book, SESSION)
        assert found == ([f"{name[:2]}: {level.text[0]}"] if stops else [])
        assert obstacles(conn, book, SESSION, smaller=True) == []


def test_the_big_red_button(shared: str) -> None:
    """K5 is the trader's own: nothing goes out any more, not even what makes a book smaller."""
    kite = begin(shared, "K5")
    with psycopg.connect(at(shared, clock(8, 30))) as conn:
        give_out(conn, book="K5", now=clock(8, 30))
        override(conn, "K5-20260602-1-01", "my own reason")
    code, (alert,) = alarms(shared, clock(11), kite, "stop", "K5", "no power")
    assert (code, alert.severity, alert.title) == (0, Severity.P1, "K5: K5, everything stops")
    steps = [step.format(book="K5") for step in STEPS["everything"][1]]
    assert alert.body.splitlines() == [
        "no power",
        *(f"{i}. {step}" for i, step in enumerate(steps, start=1)),
    ]
    with psycopg.connect(at(shared, clock(11, 1))) as conn:
        query = "SELECT reason FROM live.ticket_results WHERE book = 'K5' ORDER BY rank"
        assert conn.execute(query).fetchall() == [("my own reason",), ("K5: no power",)]
        for sheet in (SHEET, replace(SHEET, tickets=(SALE,))):
            with pytest.raises(TicketError, match=r"^no tickets: K5: no power$"):
                give_out(conn, sheet, book="K5", now=clock(11, 1))
    assert alarms(shared, clock(12), kite, "resume", "K5", "power is back") == (0, [])
    with psycopg.connect(at(shared, clock(12, 1))) as conn:
        assert give_out(conn, book="K5", now=clock(12, 1)) == 2


def test_from_a_drawdown_to_the_end(
    own: str, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    """A book is cut by half, goes on, falls further and is closed; every trade is made by
    hand from the lists, and they come to an end."""
    kite = begin(own)
    past(own, "E1", TOP)
    with psycopg.connect(at(own, clock(8, 30))) as conn:  # now the lot of one future is known
        known = replace(SHORT, instrument=replace(future(TCS, "3000.00", 175), token=2953))
        give_out(conn, replace(SHEET, tickets=(replace(known, quantity=350, orders=(350,)),)),
                 now=clock(8, 30))  # fmt: skip
    kite.move(INFY=-26 / 1500)
    code, (alert,) = alarms(own, clock(10), kite, "watch", "E1")
    assert (code, alert.title) == (1, "E1: K3, cut every position to 50%")
    first = [
        f"BUY 3,000 {SBIN} at 1,005.00", "SELL 2,000 INFY at 1,466.60",
        f"BUY 525 {TCS} at 3,015.00", "SELL 500 M&M at 2,985.00",
    ]  # fmt: skip
    assert alert.body.splitlines()[-4:] == first
    capsys.readouterr()

    def left(now: dt.datetime, *words: str) -> list[str]:
        capsys.readouterr()
        assert alarms(own, now, kite, "list", "E1", *words) == (0, [])
        return capsys.readouterr().out.splitlines()

    assert left(clock(10, 1)) == first
    # 1,050 is six lots, and half of them are bought back; the short of SBIN is one lot
    kite.trade("INFY", SELL, 1500, clock(10, 5), "1474")
    kite.trade(SBIN, BUY, 3000, clock(10, 6), "1001")
    kite.trade(TCS, BUY, 525, clock(10, 7), "3002")
    assert left(clock(10, 8)) == ["SELL 500 M&M at 2,985.00", "SELL 500 INFY at 1,466.60"]
    kite.trade("INFY", SELL, 500, clock(10, 10), "1473")
    kite.trade("M&M", SELL, 500, clock(10, 11), "2999")
    assert left(clock(10, 12)) == ["nothing is left to trade"]
    # none of it is on record yet, but the watch knows; a second list is not sent
    assert alarms(own, clock(10, 13), kite, "watch", "E1") == (1, [])
    with psycopg.connect(own) as conn:
        query = "SELECT alarms -> 0 ->> 'do' FROM live.minutes WHERE at = %s"
        assert conn.execute(query, [clock(10, 13)]).fetchone() == ("cut",)  # the screens still do
    out = capsys.readouterr().out.splitlines()
    assert out[0].endswith("3 positions")
    assert out[1].startswith("K3: 10.")

    with (
        pytest.raises(TicketError, match=r"K3: 10\.04% below the highest close"),
        psycopg.connect(at(own, clock(11))) as conn,
    ):
        give_out(conn, now=clock(11))
    assert trades(own, clock(15, 45), kite, "adopt", "E1", "K3") == 0
    code, sent = alarms(own, clock(16, 20), kite, "close", "E1")
    assert (code, sent) == (1, [])
    with psycopg.connect(own) as conn:
        assert positions(conn) == {"INFY": 2000, "M&M": 500, TCS: -525}
        last = conn.execute("SELECT max(at) FROM live.minutes").fetchone()
        assert last == (clock(16, 20),)  # the screens have the prices of the close
    capsys.readouterr()
    assert alarms(own, clock(18), kite, "resume", "E1", "one bad day") == (0, [])
    assert capsys.readouterr().out.startswith("ended:\nK3: 10.04% below the highest close, level")
    assert alarms(own, clock(18, 1), kite, "resume", "E1", "again") == (1, [])
    assert capsys.readouterr().err == "not done: E1 is not stopped\n"
    assert alarms(own, clock(18, 2), kite, "list", "E1") == (1, [])
    assert capsys.readouterr().err == "not done: nothing has to be cut or closed in E1\n"
    assert [line.partition(" at")[0] for line in left(clock(18, 3), "--close-all")] == [
        "SELL 2,000 INFY", f"BUY 525 {TCS}", "SELL 500 M&M",
    ]  # fmt: skip

    kite.night()
    kite.price["INFY"] = (1474, 1474)
    now = clock(10, day=TOMORROW)
    assert alarms(own, now, kite, "watch", "E1") == (1, [])  # still below, but it was told
    kite.move(INFY=-0.12, **{"M&M": -0.13})
    code, (alert,) = alarms(own, clock(10, 1, day=TOMORROW), kite, "watch", "E1")
    assert alert.title == "E1: K4, close every position"
    assert [line.partition("%")[2] for line in alert.body.splitlines()[:2]] == [
        " below the highest close, level 15.00%", " of NAV lost today, level 1.50%",
    ]  # fmt: skip
    trade_list = left(clock(10, 2, day=TOMORROW), "--out", str(tmp_path / "new"))
    assert trade_list[-1] == f"wrote {tmp_path / 'new' / 'E1-1.json'}"
    orders = json.loads((tmp_path / "new" / "E1-1.json").read_text())
    assert [
        f"{o['params']['transactionType']} {o['params']['quantity']:,} "
        f"{o['instrument']['tradingsymbol']} at {o['params']['price']:,.2f}"
        for o in orders
    ] == trade_list[:-1]
    assert [line.partition(" at")[0] for line in trade_list[:-1]] == [
        "SELL 2,000 INFY", f"BUY 525 {TCS}", "SELL 500 M&M",
    ]  # fmt: skip
    kite.trade("INFY", SELL, 2000, clock(11, day=TOMORROW), "1290")
    kite.trade("M&M", SELL, 500, clock(11, 1, day=TOMORROW), "2600")
    kite.trade(TCS, BUY, 525, clock(11, 2, day=TOMORROW), "3001")
    assert left(clock(11, 3, day=TOMORROW)) == ["nothing is left to trade"]
    # with nothing held, today's trades still count
    assert alarms(own, clock(16, 20, day=TOMORROW), kite, "close", "E1") == (1, [])
    assert trades(own, clock(16, 30, day=TOMORROW), kite, "adopt", "E1", "K4") == 0
    kite.night()
    wednesday = TOMORROW + dt.timedelta(days=1)
    assert alarms(own, clock(10, day=wednesday), kite, "watch", "E1") == (0, [])
    assert "E1 has no positions and no open tickets" in capsys.readouterr().out
    assert alarms(own, clock(18, day=wednesday), kite, "resume", "E1", "reviewed") == (1, [])
    assert capsys.readouterr().err == "not done: E1 ends here; go on as a new book\n"

    with psycopg.connect(own) as conn:
        for log in ("live.money", "live.nav_daily", "live.alarms"):
            assert verify_chain(conn, log).breaks == ()
        value = conn.execute("SELECT nav FROM live.nav_daily ORDER BY seq DESC").fetchone()
        told = conn.execute("SELECT level, told FROM live.alarms ORDER BY seq").fetchall()
    traded = 1500 * 1474 - 3000 * 1001 - 525 * 3002 + 500 * 1473 + 500 * 2999
    traded += 2000 * 1290 + 500 * 2600 - 525 * 3001
    paid = sum(quantity * price for quantity, price in START.values())
    assert value is not None
    assert 0 < 1e7 - paid + traded - value[0] < 0.0015 * 14e6  # the charges
    assert told == [("K3", True), ("resume", True), ("K4", True), ("K2", True)]
    refused = alembic(own.partition("?")[0], "downgrade", "0014")
    assert "holds rows; a downgrade would destroy the record" in refused.stderr


# ------------------------------------------------------------------------ what the book is worth


@pytest.fixture
def conn(shared: str) -> Iterator[Connection]:
    with psycopg.connect(shared) as connection:
        yield connection
        connection.rollback()


def charged(_: dt.date, kind: Segment, side: Side, value: float) -> float:
    rates = {Segment.FUT: (1e-4, 6e-4), Segment.EQ_DELIVERY: (12e-4, 11e-4)}[kind]
    return value * rates[side is SELL]


def see(conn: Connection, day: dt.date, kite: Market) -> Worth:
    prices = quotes(kite, map(called, kite.price))
    today = trades_of_today(kite("trades"))
    return look(conn, "E1", day, today, prices, CALENDAR, charged, VAR)


def take_in(conn: Connection, kite: Account) -> None:
    today = trades_of_today(kite("trades"))
    adopt(conn, "E1", import_trades(conn, "E1", today).no_ticket, "x")


@pytest.mark.parametrize("seed", range(3))
def test_the_value_of_a_book_day_by_day(conn: Connection, seed: int) -> None:
    """Three months of an account with trades, deposits, dividends, bonus issues and evenings
    without a row, against plain bookkeeping. The trader writes most of it down late."""
    rng, count = np.random.default_rng(seed), Counter[str]()
    names = ["A", "B", "C", "D26JUNFUT", "E26JUNFUT"]
    kite, cash = Market(), 1e7
    kite.price = {name: (float(100 * (i + 1)),) * 2 for i, name in enumerate(names)}
    set_clock(conn, clock(9, day=dt.date(2025, 12, 31)))
    nav.pay_in(conn, "E1", D(10_000_000), "start", income=False)
    index = top = 1.0  # at the last row
    base, late, missing = cash, dict[str, int](), True

    def enter(day: dt.date, some: Sequence[str]) -> None:
        for name in some:
            bonus = Trade(name, BUY, late.pop(name), D(0), clock(0, day=day))
            adopt(conn, "E1", [bonus], "bonus 1:1")

    days = CALENDAR.sessions_in_range(dt.date(2026, 1, 1), dt.date(2026, 3, 31))
    for day in days:
        paid = 0.0
        for name, (last, _) in kite.price.items():
            # the exchange closes near our last price; new shares are told from it, so not then
            close = last if name in late else round(last * (1 + rng.normal(0, 0.002)), 2)
            whole = kite.carried[name] and name not in late and not name.endswith("FUT")
            if whole and rng.random() < 0.05:
                close, late[name] = last / 2, kite.carried[name]
                kite.carried[name] *= 2
                count["bonus"] += 1
            kite.price[name] = (close, close)
        start = cash + sum(kite.carried[name] * kite.price[name][1] for name in names)
        for hour in (10, 12, 15, 16):
            now = clock(hour, 20, day=day)
            set_clock(conn, now)
            for name, (price, close) in kite.price.items():
                price = round(price * (1 + rng.normal(0, 0.012)), 2)
                kite.price[name] = (price, close)
                room = kite.carried[name] + sum(t.signed for t in kite.today if t.symbol == name)
                future = name.endswith("FUT")
                side = SELL if rng.random() < 0.5 and (future or room > 0) else BUY
                if hour == 16 or rng.random() < 0.7:
                    continue
                size = int(rng.integers(1, (room if side is SELL and not future else 5000) + 1))
                at_price = round(price * (1 + rng.normal(0, 0.003)), 2)
                kite.trade(name, side, size, now, str(at_price))
                value = size * at_price
                cash += value if side is SELL else -value
                cash -= charged(day, nav.segment(name), side, value)
            for income in (True, False):
                if rng.random() < 0.1:
                    amount = float(rng.integers(-500_000, 500_000)) or 1.0
                    nav.pay_in(conn, "E1", D(amount), "x", income=income)
                    paid, cash = paid + amount, cash + amount
                    base += 0.0 if income else amount
                    count["money"] += 1
            if hour == 16 or rng.random() < 0.3:
                take_in(conn, kite)
            traded = {trade.symbol for trade in kite.today}
            row = rng.random() < 0.85
            if missing or (hour == 16 and not row):  # they do not wait longer than that
                enter(day, list(late))
            enter(day, [n for n in late if rng.random() < 0.3 or (hour == 16 and n in traded)])
            count["late"] += len(late)

            worth = see(conn, day, kite)
            real = {n: kite.carried[n] + sum(t.signed for t in kite.today if t.symbol == n)
                    for n in names}  # fmt: skip
            value = cash + sum(real[name] * kite.price[name][0] for name in names)
            assert worth.nav == pytest.approx(value, rel=1e-11)
            assert worth.today == pytest.approx(value - start - paid, abs=1e-2)
            assert sum(worth.change.values()) == pytest.approx(worth.today, abs=1e-6)
            assert list(worth.change.values()) == sorted(worth.change.values())
            assert worth.lost == pytest.approx(-worth.today / (start + paid))
            assert worth.drawdown == pytest.approx(max(1 - index * value / base / top, 0))
            if not late:
                assert worth.held == {name: quantity for name, quantity in real.items() if quantity}
                assert worth.marks == pytest.approx({n: kite.price[n][0] for n in worth.held})
        missing = not row
        if row:
            nav.close(conn, "E1", day, worth)
            index, base = index * value / base, value
            top = max(top, index)
        count["no row"] += missing
        kite.night()
    assert min(count[what] for what in ("bonus", "money", "late", "no row")) > 3
    (rows,) = conn.execute("SELECT count(*) FROM live.nav_daily WHERE book = 'E1'").fetchall()[0]
    assert rows == len(days) - count["no row"]


def test_what_a_book_needs_to_have_a_value(conn: Connection) -> None:
    kite = Market(INFY=100)
    set_clock(conn, clock(8, day=MONDAY))
    adopt(conn, "E1", [Trade("INFY", BUY, 100, D(1500), clock(8, day=MONDAY))], "balance")
    nav.pay_in(conn, "E2", D(200_000), "another account", income=False)
    kite.price = {"INFY": (1500, 1500)}
    with pytest.raises(NavError, match=r"^E1 has no money on record$"):
        see(conn, MONDAY, kite)
    nav.pay_in(conn, "E1", D(200_000), "start", income=False)
    kite.price = {}
    with pytest.raises(NavError, match=r"^no price for INFY$"):
        see(conn, MONDAY, kite)
    kite.price = {"INFY": (1520, 1500)}
    worth = see(conn, MONDAY, kite)
    assert (worth.nav, worth.base, worth.today) == (202_000, 200_000, 2000)
    set_clock(conn, clock(16, day=MONDAY))
    nav.close(conn, "E1", MONDAY, worth)
    # a position without a price keeps its last value; a sale counts all the same
    kite.price = {}
    kite.trade("INFY", SELL, 40, clock(10), "1530")
    worth = see(conn, SESSION, kite)
    assert worth.held == {"INFY": 60}
    assert worth.today == pytest.approx(40 * 10 - 40 * 1530 * 11e-4)
    assert (worth.volatility, worth.var, worth.base) == (None, None, 202_000)
    # what is gone needs none either
    kite.trade("INFY", SELL, 60, clock(11), "1530")
    assert see(conn, SESSION, kite).held == {}
    # hardly anything is left of the book, then nothing
    kite.today = []
    set_clock(conn, clock(9))
    nav.pay_in(conn, "E1", D(-201_990), "out", income=False)
    kite.price = {"INFY": (1, 1520)}
    assert see(conn, SESSION, kite).lost == pytest.approx(15190)
    nav.pay_in(conn, "E1", D(-10), "interest", income=True)
    with pytest.raises(NavError, match=r"^E1 had no value at yesterday's close$"):
        see(conn, SESSION, kite)
    nav.pay_in(conn, "E1", D(-10), "out", income=False)
    with pytest.raises(NavError, match=r"^E1 has no money on record$"):
        see(conn, SESSION, kite)


def test_the_light_of_the_var_model(conn: Connection) -> None:
    """Losses are held against the VaR that the plan of the day had."""
    set_clock(conn, clock(8, day=dt.date(2026, 1, 1)))
    nav.pay_in(conn, "E1", D(100), "start", income=False)
    days = CALENDAR.sessions_in_range(dt.date(2026, 1, 1), MONDAY)[: VAR.red_above + 2]
    book = Worth({}, {}, {}, 100.0, 100.0, 0.0, 0.0, clock(8), None, None, False)

    def red(wide: int | None = None, flat: int | None = None) -> bool:
        """2% lost each day but one, and a VaR of 1% for each day but one."""
        with conn.transaction(force_rollback=True):
            value = 100.0
            for i, day in enumerate(days):
                set_clock(conn, clock(16, day=day))
                after = value * (1.0 if i == flat else 0.98)
                var = 0.03 if i == wide else 0.01
                nav.close(conn, "E1", day, replace(book, nav=after, base=value, var=var))
                value = after
            return see(conn, SESSION, Market()).var_red

    assert red()
    assert red(wide=len(days) - 1)
    assert red(wide=0)  # one of them can be missing
    assert red(wide=3, flat=3)  # the same one
    assert not red(wide=3, flat=4)
    days = days[:-1]
    assert red()
    assert not red(wide=3)
    days = days[:1]
    assert not red()


def test_the_value_after_a_day(conn: Connection) -> None:
    """The next plan starts from it. A day without shares and trades has no row."""

    def missing(day: dt.date) -> None:
        with pytest.raises(NavError, match=f"^the value of E1 on {day} is not on record$"):
            nav.closed(conn, "E1", day)

    was = Worth({}, {}, {}, 100.0, 100.0, 0.0, 0.0, clock(8), None, None, False)
    set_clock(conn, clock(9, day=MONDAY))
    nav.pay_in(conn, "E2", D(5), "another account", income=False)
    with pytest.raises(NavError, match=r"^E1 has no money on record$"):
        nav.closed(conn, "E1", MONDAY)
    nav.pay_in(conn, "E1", D(100), "start", income=False)
    assert nav.closed(conn, "E1", MONDAY) == (100, {})
    adopt(conn, "E1", [Trade("INFY", BUY, 1, D(50), clock(9, day=MONDAY))], "by phone")
    missing(MONDAY)
    set_clock(conn, clock(16, day=MONDAY))
    nav.close(conn, "E1", MONDAY, replace(was, nav=110.0))
    assert nav.closed(conn, "E1", MONDAY) == (110, {MONDAY: 1.1})
    missing(SESSION)  # it holds a share
    set_clock(conn, clock(10))
    adopt(conn, "E1", [Trade("INFY", SELL, 1, D(50), clock(10))], "by phone")
    missing(SESSION)  # and it has sold it
    set_clock(conn, clock(16))
    nav.close(conn, "E1", SESSION, replace(was, nav=99.0, base=110.0))
    set_clock(conn, clock(9, day=TOMORROW))
    nav.pay_in(conn, "E1", D(50), "more", income=False)
    value, growth = nav.closed(conn, "E1", TOMORROW)
    assert value == 149
    assert growth == pytest.approx({MONDAY: 1.1, SESSION: 0.99})


# ------------------------------------------------------------------------------- the messages


def titles(sent: Sequence[Alert]) -> list[str]:
    return [alert.title.partition(": ")[2] for alert in sent]


def test_what_is_told_again(shared: str) -> None:
    kite = begin(shared, "AGAIN")
    past(shared, "AGAIN", TOP)

    def watch(now: dt.datetime, **changes: float) -> list[str]:
        kite.move(**changes)
        return titles(alarms(shared, now, kite, "watch", "AGAIN")[1])

    more = "stop, no position may get larger"
    assert watch(clock(10), INFY=-34 / 1500) == ["K3, cut every position to 50%"]
    assert watch(clock(10, 1), INFY=0.0, SBIN26JUNFUT=0.0) == []
    kite.price["INFY"] = (1500 - 34, 1500)
    assert watch(clock(10, 2)) == []
    assert watch(clock(10, 3), INFY=-40 / 1500) == [f"K2, {more}"]  # a higher level
    assert watch(clock(10, 4), INFY=-34 / 1500) == []
    assert watch(clock(10, 5), **{"NIFTY 50": -0.11, "INFY": -34 / 1500}) == [f"K2, {more}"]
    assert alarms(shared, clock(10, 6), kite, "resume", "AGAIN", "seen")[0] == 0
    assert watch(clock(10, 7)) == []
    # the next day a loss counts again, the drawdown does not
    for symbol, (price, _) in kite.price.items():
        kite.price[symbol] = (price, price)
    past(shared, "AGAIN", {SESSION: (9864000, -136000)})
    assert watch(clock(10, day=TOMORROW)) == []
    assert watch(clock(10, 1, day=TOMORROW), INFY=-34 / 1500) == [f"K1, {more}"]
    # after a new highest close it does
    friday = TOMORROW + dt.timedelta(days=2)
    past(shared, "AGAIN", {friday: (11.4e6, 1536000)})
    monday = friday + dt.timedelta(days=3)
    kite.move(INFY=0.0)
    assert watch(clock(10, day=monday)) == ["K3, cut every position to 50%"]


def logged_out(what: Question, *names: str) -> str:
    raise BrokerError(f"kite --json {what}: log in again")


def test_no_prices(shared: str) -> None:
    """The alarm comes back every half hour, and stops nothing."""
    kite = begin(shared, "BLIND")
    answers: list[str] = []

    def asleep(what: Question, *names: str) -> str:
        answers.append(what)
        raise BrokerError("kite --json orders trades: not logged in")

    code, (alert,) = alarms(shared, clock(10), asleep, "watch", "BLIND")
    assert (code, alert.title) == (1, "BLIND: K1, nothing watches the book")
    assert alert.body.startswith("kite --json orders trades: not logged in\n1. Look at the ")
    assert alarms(shared, clock(10, 29), asleep, "watch", "BLIND") == (1, [])
    kite.old = dict.fromkeys(START, clock(10, 29))
    code, sent = alarms(shared, clock(10, 30), kite, "watch", "BLIND")
    assert (code, titles(sent)) == (1, ["K1, nothing watches the book"])
    assert alarms(shared, clock(10, 59), asleep, "watch", "BLIND") == (1, [])
    assert len(alarms(shared, clock(11), asleep, "watch", "BLIND")[1]) == 1
    kite.old = {}
    assert alarms(shared, clock(11, 1), kite, "watch", "BLIND") == (0, [])
    with psycopg.connect(shared) as conn:
        assert conn.execute("SELECT FROM live.stops WHERE book = 'BLIND'").fetchall() == []
    # a book that nobody has paid into cannot be watched either
    trades(shared, clock(8), kite, "adjust", "POOR", "INFY", "1", "1500", "balance")
    code, (alert,) = alarms(shared, clock(10), kite, "watch", "POOR")
    assert (code, alert.body.splitlines()[0]) == (1, "POOR has no money on record")
    # without the index and VIX the rest is watched, and that is told once a day
    del kite.price["NIFTY 50"], kite.price["INDIA VIX"]
    code, (alert,) = alarms(shared, clock(11, 2), kite, "watch", "BLIND")
    assert (code, alert.title) == (1, "BLIND: K2, a level is not watched")
    assert alert.body.splitlines() == [
        "there is no price of INDIA VIX", "there is no price of NIFTY 50",
        "1. Look at it in Kite yourself.",
    ]  # fmt: skip
    assert alarms(shared, clock(11, 3), kite, "watch", "BLIND") == (1, [])
    # and does not hide the move once there is a price
    kite.price |= {"NIFTY 50": (22000, 25000), "INDIA VIX": (10, 10)}
    code, (alert,) = alarms(shared, clock(11, 4), kite, "watch", "BLIND")
    assert alert.body.startswith("12.0% move of NIFTY 50 since yesterday")


def test_a_stop_holds_when_the_message_does_not_go_out(shared: str) -> None:
    kite = begin(shared, "DEAF")
    with psycopg.connect(at(shared, clock(8, 30))) as conn:
        give_out(conn, book="DEAF", now=clock(8, 30))
    kite.move(INFY=-40 / 1500)
    code, sent = alarms(shared, clock(10), kite, "watch", "DEAF", outcome=Outcome.FAILED)
    assert (code, len(sent)) == (1, 1)
    settings = Settings(_env_file=None, env="test", postgres_dsn=at(shared, clock(10, 1)))

    def unset(*_: object) -> object:
        raise NotifierError("live mode needs BT_TELEGRAM_BOT_TOKEN")

    kite.now = clock(10, 1)
    assert job.main(["watch", "DEAF"], settings, unset, FixedClock(clock(10, 1)), kite) == 1
    with psycopg.connect(at(shared, clock(10, 2))) as conn:
        assert obstacles(conn, "DEAF", SESSION) == ["K2: 1.60% of NAV lost today, level 1.50%"] * 2
        rows = conn.execute(
            "SELECT reason FROM live.ticket_results WHERE book = 'DEAF' ORDER BY rank"
        ).fetchall()
        assert rows == [(None,), ("K2: 1.60% of NAV lost today, level 1.50%",)]
    # it is sent again until it does; a dry run counts as sent
    for outcome in (Outcome.FAILED, Outcome.DRY_RUN):
        assert len(alarms(shared, clock(10, 2), kite, "watch", "DEAF", outcome=outcome)[1]) == 1
    assert alarms(shared, clock(10, 3), kite, "watch", "DEAF") == (1, [])


def test_one_message_for_everything_that_stops_the_book(shared: str) -> None:
    """The gravest says what to do. Other things have messages of their own, after it."""
    kite = begin(shared, "ALL")
    past(shared, "ALL", TOP)
    with psycopg.connect(at(shared, clock(8, 30))) as conn:
        give_out(conn, book="ALL", now=clock(8, 30))
    kite.move(INFY=-40 / 1500, INFY26JUNFUT=-0.03, **{"INDIA VIX": 0.5})
    kite.price["M&M"] = (0, 3000)
    code, sent = alarms(shared, clock(15, 20), kite, "watch", "ALL")
    assert code == 1
    assert titles(sent) == [
        "K3, cut every position to 50%", "K0, do not place these tickets",
        "K1, urgent tickets are not done", "K1, nothing watches the book",
    ]  # fmt: skip
    assert sent[0].body.splitlines()[:3] == [
        "10.55% below the highest close, level 10.00%",
        "1.60% of NAV lost today, level 1.50%",
        "50.0% move of INDIA VIX since yesterday, level 40.00%",
    ]
    assert "SELL 500 M&M: no price" in sent[0].body.splitlines()[-1]
    with psycopg.connect(shared) as conn:
        rows = conn.execute(
            "SELECT level, measure, stops, told, goal FROM live.alarms WHERE book = 'ALL' "
            "ORDER BY seq"
        ).fetchall()
        reasons = conn.execute(
            "SELECT DISTINCT reason FROM live.ticket_results WHERE book = 'ALL'"
        ).fetchall()
    goal = {"INFY": 2000, "M&M": 500, TCS: 0, SBIN: 0}
    assert rows == [
        ("K3", "drawdown", True, True, goal), ("K2", "loss", True, True, goal),
        ("K2", "INDIA VIX", True, True, goal), ("K0", "ALL-20260602-1-02", False, True, None),
        ("K1", "urgent tickets", False, True, None), ("K1", "prices", False, True, None),
    ]  # fmt: skip
    assert reasons == [("K3: 10.55% below the highest close, level 10.00%",)]


def test_trades_of_the_day(shared: str, capsys: pytest.CaptureFixture[str]) -> None:
    """A name that is new today and one that is gone, neither written down yet, and one that
    was taken out by hand."""
    kite = begin(shared, "TODAY", MONDAY)
    past(shared, "TODAY", {FRIDAY: (10.5e6, 5e5)})  # Monday has no row
    words = ("adjust", "TODAY", SBIN, "3000", "1000", "never in the account")
    assert trades(shared, clock(9), kite, *words) == 0
    kite.price["NEW"] = (105, 100)
    kite.trade("NEW", BUY, 1000, clock(9, 30), "101")
    kite.trade("M&M", SELL, 1000, clock(9, 31), "3010")
    capsys.readouterr()
    assert alarms(shared, clock(10), kite, "watch", "TODAY") == (0, [])
    charges = job.Desk.load(REPO / "config").charges()
    paid = charges(SESSION, Segment.EQ_DELIVERY, BUY, 101_000)
    paid += charges(SESSION, Segment.EQ_DELIVERY, SELL, 3_010_000)
    assert 3000 < paid < 3500
    out = capsys.readouterr().out
    made = float(out.partition("today +")[2].partition(" ")[0].replace(",", ""))
    assert made == pytest.approx(4000 + 10_000 - paid, abs=0.5)
    assert out.endswith("3 positions\n")
    # the screens get the same, with the names that are gone
    with psycopg.connect(shared) as conn:
        query = "SELECT * FROM live.minutes WHERE book = 'TODAY'"
        (row,) = conn.execute(query).fetchall()
    _, at_, value, today, drawdown, held, prices, readings, reached = row
    assert (at_, round(today)) == (clock(10), made)
    assert (value, drawdown) == pytest.approx((1e7 + today, 1 - (1e7 + today) / 10.5e6))
    assert {name: row["quantity"] for name, row in held.items()} == {
        "INFY": 4000, "NEW": 1000, TCS: -1050, "M&M": 0, SBIN: 0,
    }  # fmt: skip
    assert (held["NEW"]["mark"], held["M&M"]["mark"]) == (105.0, None)
    assert sum(row["today"] for row in held.values()) == pytest.approx(today)
    assert prices["NSE:NEW"] == {"price": "105", "close": "100", "at": "2026-06-02T10:00:00+05:30"}
    assert {"NSE:INDIA VIX", "BSE:SENSEX", "NSE:NIFTY 50"} < prices.keys()
    assert [(row["level"], row["measure"]) for row in readings] == [
        ("K4", "drawdown"), ("K3", "drawdown"), ("K2", "loss"), ("K2", "INDIA VIX"),
        ("K2", "NIFTY 50"), ("K2", "SENSEX"), ("K1", "loss"), ("K0", "loss"),
    ]  # fmt: skip
    assert (readings[1]["value"], readings[1]["limit"]) == (drawdown, 0.10)
    assert reached == []


def test_what_the_watch_saw_is_kept_for_a_month(shared: str) -> None:
    old = [begin(shared, book, FRIDAY) and book for book in ("MONTH", "OTHER")]
    kite = begin(shared, "NEWER", FRIDAY)
    long_ago = clock(10, day=SESSION - dt.timedelta(days=32))
    with psycopg.connect(shared) as conn:
        for book in old:
            for at_ in (long_ago, long_ago + dt.timedelta(days=2)):
                values = [book, at_, 1.0, 0.0, 0.0, *[Jsonb({})] * 4]
                conn.execute(f"INSERT INTO live.minutes VALUES ({', '.join(['%s'] * 9)})", values)
    for _ in range(2):  # the same minute twice is no error
        assert alarms(shared, clock(10), kite, "watch", "MONTH") == (0, [])
    with psycopg.connect(shared) as conn:
        counts = [
            conn.execute("SELECT count(*) FROM live.minutes WHERE book = %s", [book]).fetchone()
            for book in old
        ]
    assert counts == [(2,), (2,)]


# ------------------------------------------------------------------------------- the tickets


def test_a_ticket_that_must_not_be_placed(shared: str) -> None:
    kite = begin(shared, "MOVED")
    with psycopg.connect(at(shared, clock(8, 30))) as conn:
        give_out(conn, book="MOVED", now=clock(8, 30))

    def watch(now: dt.datetime) -> list[str]:
        return [line for alert in alarms(shared, now, kite, "watch", "MOVED")[1]
                for line in alert.body.splitlines() if line.startswith("MOVED-")]  # fmt: skip

    first, second = "MOVED-20260602-1-01", "MOVED-20260602-1-02"
    # until 09:30 the last trade can still be the one of the evening before
    kite.old = {"INFY26JUNFUT": clock(15, 29, day=MONDAY)}
    assert watch(clock(9, 29)) == []
    kite.old = {"INFY26JUNFUT": clock(9, 15)}
    found = [f"{second} SELL INFY26JUNFUT: old price; the price is 1,500.00 and was 1,500.00"]
    assert watch(clock(9, 31)) == found
    kite.old = {}
    # more than 3% away from the price it was made with
    kite.price["M&M"] = (2909, 3000)
    assert watch(clock(9, 32)) == [
        f"{first} SELL M&M: price moved; the price is 2,909.00 and was 3,000.00"
    ]
    assert watch(clock(9, 33)) == []


@pytest.mark.parametrize(
    ("done", "expected"),
    [
        ("nothing", ["1-01", "1-02"]),
        ("traded", ["1-01"]),  # as the account has it, before anybody wrote it down
        ("traded before", ["1-01", "1-02"]),  # it was given out
        ("bought", ["1-01", "1-02"]),
        ("all but one", ["1-01", "1-02"]),
        ("typed", ["1-01"]),
        ("reason", ["1-02"]),
        ("new sheet", ["2-01"]),
    ],
)
def test_which_tickets_are_waiting(shared: str, done: str, expected: list[str]) -> None:
    book = f"W {done}"
    kite = begin(shared, book)
    with psycopg.connect(at(shared, clock(8, 30))) as conn:
        give_out(conn, book=book, now=clock(8, 30))
    ticket = f"{book}-20260602-1-02"
    before = {"traded before": clock(8, 29)}.get(done, clock(9, 20))
    if done in ("traded", "traded before", "bought", "all but one"):
        side, size = BUY if done == "bought" else SELL, 40400 - (done == "all but one")
        kite.trade("INFY26JUNFUT", side, size, before, "1500")
    with psycopg.connect(at(shared, clock(9, 30))) as conn:
        if done == "typed":
            log_fill(conn, ticket, 40400, D(1500), dt.time(9, 20))
        if done == "reason":
            override(conn, f"{book}-20260602-1-01", "results tomorrow")
        if done == "new sheet":
            give_out(conn, replace(SHEET, tickets=(SALE,)), book=book, now=clock(9, 30))
    kite.price |= {"M&M": (2900, 3000), "INFY26JUNFUT": (1540, 1540)}
    kite.carried["INFY26JUNFUT"] = 0
    kite.price["INFY"] = (1525, 1500)  # makes up for the loss in M&M
    _, sent = alarms(shared, clock(10), kite, "watch", book)
    lines = [line for alert in sent if "K0" in alert.title for line in alert.body.splitlines()]
    moved = [line.partition(" S")[0] for line in lines if ": price moved" in line]
    assert moved == [f"{book}-20260602-{number}" for number in expected]


def test_urgent_tickets_late_in_the_day(shared: str) -> None:
    """Less than 30% of 30,000 M&M at 15:15. What was never urgent does not count, nor what
    was done of the sheet before."""
    kite = begin(shared, "LATE")
    whole = replace(SALE, quantity=30000, orders=(15000, 15000))
    infy = replace(whole, instrument=replace(SALE.instrument, symbol="INFY", price=D(1500)))
    infy = replace(infy, limit=D(1500), low=D(1460), high=D(1540))
    with psycopg.connect(at(shared, clock(8, 30))) as conn:
        give_out(conn, replace(SHEET, tickets=(infy,)), book="LATE", now=clock(8, 30))
        set_clock(conn, clock(9, 25))
        log_fill(conn, "LATE-20260602-1-01", 30000, D(1500), dt.time(9, 20))
        give_out(conn, replace(SHEET, tickets=(whole, SHORT)), book="LATE", now=clock(9, 30))
    kite.carried["INFY"] = 34000
    kite.trade("INFY", SELL, 30000, clock(9, 20), "1500")
    assert alarms(shared, clock(15, 14), kite, "watch", "LATE") == (0, [])
    kite.trade("M&M", SELL, 8999, clock(11), "3000")
    _, (alert,) = alarms(shared, clock(15, 15), kite, "watch", "LATE")
    assert alert.body.splitlines()[0] == (
        "30% of the urgent tickets are filled, level 30%: SELL 21,001 M&M"
    )
    kite.trade("M&M", SELL, 1, clock(11), "3000")
    assert alarms(shared, clock(15, 16), kite, "watch", "LATE") == (0, [])


# --------------------------------------------------------------------------- when it runs


@pytest.mark.parametrize(
    ("now", "open_"),
    [
        (clock(9, 14), False),
        (clock(9, 15), True),
        (clock(15, 29), True),
        (clock(15, 30), False),
        (clock(10, day=dt.date(2026, 6, 6)), False),  # Saturday
        (clock(10, day=dt.date(2026, 2, 1)), True),  # Budget day, a Sunday
        (clock(10, day=dt.date(2026, 11, 8)), False),  # Muhurat trading, for an hour that evening
        (clock(10, day=dt.date(2028, 6, 6)), True),  # not in the calendar: that is an alarm
    ],
)
def test_when_the_book_is_watched(shared: str, now: dt.datetime, open_: bool) -> None:
    asked = []

    def kite(what: Question, *names: str) -> str:
        asked.append(what)
        return "[]"

    book = f"{now:%Y%m%d%H%M}"
    code, sent = alarms(shared, now, kite, "watch", book)
    if now.year == 2028:
        assert "2027-12-31" in sent[0].body
        return
    assert (code, sent, asked) == (0, [], ["trades"] if open_ else [])


def test_the_value_of_the_day(own: str, capsys: pytest.CaptureFixture[str]) -> None:
    kite = begin(own)
    kite.move(INFY=0.01)
    assert alarms(own, clock(9), kite, "money", "E1", "5000", "dividend", "--income") == (0, [])
    assert alarms(own, clock(9), kite, "money", "E1", "-1000000", "out") == (0, [])
    out = plain(capsys.readouterr().out)
    assert out.endswith("E1: Rs +5,000.00\nE1: Rs -10,00,000.00\n")

    def close(now: dt.datetime) -> tuple[int, list[str]]:
        capsys.readouterr()
        code, sent = alarms(own, now, kite, "close", "E1")
        assert all(alert.severity is Severity.P1 for alert in sent)
        return code, titles(sent)

    failed = (1, ["the value of the day is not on record"])
    assert close(clock(15, 29)) == failed
    assert "after_the_close" in capsys.readouterr().err
    kite.old = {"INFY": clock(15, 29, day=MONDAY)}
    assert close(clock(16, 20)) == failed
    text = f"not done: no price of {SESSION} for 1 positions: INFY\n"
    assert capsys.readouterr().err == text
    # without an answer the schedule tries again, and tells it when it is late
    words = "close", "E1"
    assert alarms(own, clock(16, 20), logged_out, *words) == (WAIT, [])
    assert capsys.readouterr().err == "not done: kite --json trades: log in again\n"
    # of ten positions one can be without a price
    kite.old = {}
    assert close(clock(16, 21)) == (0, [])
    out = capsys.readouterr().out
    assert out == (
        "E1: Rs 90,65,000, today +60,000 (+0.67%), 0.00% below the highest close, 4 positions\n"
    )
    assert close(clock(16, 22)) == (0, [])
    assert capsys.readouterr().out == "the value of E1 is on record for today\n"
    with psycopg.connect(own) as conn:
        rows = conn.execute("SELECT session, nav, pnl, marks FROM live.nav_daily").fetchall()
    marks = {"INFY": 1515.0, "M&M": 3000.0, TCS: 3000.0, SBIN: 1000.0}
    assert rows == [(SESSION, 9_065_000.0, 65_000.0, marks)]  # with the dividend
    # after the close the levels are checked once more
    kite.price["INFY"] = (1450, 1515)
    assert close(clock(16, 20, day=TOMORROW)) == (1, ["K2, stop, no position may get larger"])
    assert close(clock(12, day=dt.date(2026, 6, 6))) == (0, [])
    assert capsys.readouterr().out == "the market is closed\n"


# ------------------------------------------------------------------------------- the record


def test_stops_and_new_tickets(conn: Connection) -> None:
    def stop(book: str, level: Any, do: Any, goal: dict[str, int] | None = None) -> None:
        record(conn, book, [Alarm(level, "x", "a reason", do)], [], told=True, goal=goal)

    larger, smaller = SHEET, replace(SHEET, tickets=(SALE,))
    set_clock(conn, clock(8))
    stop("E2", "K5", "everything")  # of another book
    stop("E1", "K1", "prices")  # does not stop it
    assert give_out(conn, larger, now=clock(8)) == 1
    stop("E1", "K1", "reduce")
    assert resume(conn, "E2", "seen") == ["K5: a reason"]
    with pytest.raises(TicketError, match=r"^no tickets: K1: a reason$"):
        give_out(conn, larger, now=clock(8))
    assert give_out(conn, smaller, now=clock(8)) == 2
    assert give_out(conn, replace(SHEET, tickets=()), now=clock(8)) == 3
    assert resume(conn, "E1", "seen") == ["K1: a reason"]
    assert obstacles(conn, "E1", SESSION) == []
    stop("E1", "K3", "cut", {"INFY": 9})
    stop("E1", "K5", "everything")
    assert last_goal(conn, "E1") == {"INFY": 9}
    assert obstacles(conn, "E1", SESSION) == ["K3: a reason", "K5: a reason"]
    assert obstacles(conn, "E1", SESSION, smaller=True) == ["K5: a reason"]
    # the gravest says what to come down to, then the last one
    stop("E1", "K4", "close", {})
    stop("E1", "K3", "cut", {"INFY": 4})
    assert last_goal(conn, "E1") == {}
    resume(conn, "E1", "seen")
    for left in (3, 2):
        stop("E1", "K3", "cut", {"INFY": left})
    assert last_goal(conn, "E1") == {"INFY": 2}


def test_what_goes_on_record(conn: Connection) -> None:
    set_clock(conn, clock(15, 30))
    money = "INSERT INTO live.money (book, kind, amount, note) VALUES (%s, %s, %s, %s)"
    row = "INSERT INTO live.nav_daily (book, session, nav, pnl, marks, volatility, var) "
    row += "VALUES (%s, %s, %s, %s, '{}', %s, %s)"
    alarm = "INSERT INTO live.alarms (book, level, measure, detail, stops, told) "
    alarm += "VALUES (%s, %s, %s, %s, %s, true)"
    good = [
        (money, ["E1", "capital", 1, "x"]),
        (money, ["E1", "income", -1, "x"]),
        (row, ["E1", SESSION, 1.0, -5.0, 0.01, 0.02]),
        (row, ["E1", MONDAY, 1.0, 0.5, None, None]),
        (alarm, ["E1", "K0", "x", "x", False]),
        (alarm, ["E1", "resume", "x", "x", False]),
    ]
    for query, values in good:
        conn.execute(query, values)
    nan = float("nan")
    bad = [
        (money, ["", "capital", 1, "x"]),
        (money, ["E1", "gift", 1, "x"]),
        (money, ["E1", "capital", 0, "x"]),
        (money, ["E1", "capital", D("NaN"), "x"]),
        (money, ["E1", "capital", 1, ""]),
        (row, ["", SESSION, 1.0, 0.0, None, None]),
        (row, ["E2", TOMORROW, 1.0, 0.0, None, None]),  # not before it has closed
        (row, ["E2", SESSION, 1.0, 1.0, None, None]),
        (row, ["E2", SESSION, nan, 0.0, None, None]),
        (row, ["E2", SESSION, 1.0, nan, None, None]),
        (row, ["E2", SESSION, 1.0, 0.0, 0.0, None]),
        (row, ["E2", SESSION, 1.0, 0.0, nan, None]),
        (row, ["E2", SESSION, 1.0, 0.0, None, 0.0]),
        (row, ["E2", SESSION, 1.0, 0.0, None, nan]),
        (alarm, ["", "K0", "x", "x", False]),
        (alarm, ["E1", "K6", "x", "x", False]),
        (alarm, ["E1", "K0", "", "x", False]),
        (alarm, ["E1", "K0", "x", "", False]),
        (alarm, ["E1", "resume", "x", "x", True]),
    ]
    for query, values in bad:
        with pytest.raises(psycopg.errors.CheckViolation), conn.transaction():
            conn.execute(query, values)
    with pytest.raises(psycopg.errors.UniqueViolation), conn.transaction():
        conn.execute(row, ["E1", SESSION, 2.0, 0.0, None, None])
    for log in ("live.money", "live.nav_daily", "live.alarms"):
        with pytest.raises(psycopg.errors.InsufficientPrivilege), conn.transaction():
            conn.execute(f"DELETE FROM {log}")


def test_what_is_held_as_an_instrument(conn: Connection) -> None:
    """Lots and freeze quantities come from the last ticket for the name."""
    old = replace(SHORT, instrument=replace(SHORT.instrument, lot=300, largest_order=9000))
    give_out(conn, replace(SHEET, tickets=(SALE, old)), "E2", clock(8))
    give_out(conn, SHEET, "E3", clock(9))
    held = {"INFY26JUNFUT": -800, TCS: -1050, "M&M": 10, "GONE": 5}
    kite = Market(**held)
    kite.price = {"INFY26JUNFUT": (1500, 1500), TCS: (3000, 3000), "M&M": (900, 900)}
    rules = MarketRules.from_config(REPO / "config")
    prices = quotes(kite, map(listing, held))
    found = instruments(conn, held, prices, rules, SESSION)
    assert found.keys() == held.keys() - {"GONE"}
    infy = found["INFY26JUNFUT"]
    assert (infy.lot, infy.largest_order, infy.segment) == (400, 16000, Segment.FUT)
    traded_at = clock(10) - dt.timedelta(seconds=1)
    assert (infy.price, infy.traded_at, infy.token) == (D(1500), traded_at, 1594)
    assert (found[TCS].lot, found[TCS].largest_order) == (1050, None)
    assert (found["M&M"].lot, found["M&M"].segment) == (1, Segment.EQ_DELIVERY)
    # the tick of a price a quarter higher: at 900 it is still 0.05
    assert [found[name].tick for name in ("M&M", TCS)] == [D("0.10"), D("0.10")]
    held["INFY26JUNFUT"] = -900  # no whole lots: the lot has changed since
    infy = instruments(conn, held, prices, rules, SESSION)["INFY26JUNFUT"]
    assert (infy.lot, infy.largest_order) == (900, None)
