"""P4-09: the levels K0 to K5, the trades that make a book smaller and the messages."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal as D
from itertools import pairwise
from typing import Any

import numpy as np
import pytest

from bt.common.config import RiskConfig, load_config
from bt.common.rules.models import Segment, Side
from bt.common.timeutil import IST
from bt.live.alarms import (
    INDICES,
    STEPS,
    STOPS,
    VIX,
    Alarm,
    judge,
    judge_prices,
    message,
    read,
    smaller,
)
from bt.live.broker import Quote
from bt.live.nav import Worth, listing, segment, stale
from bt.live.notifier import MAX_TEXT, Severity
from bt.live.tickets import LeftOut, Sheet, way_out
from tests.conftest import REPO
from tests.unit.live.ticket_fixtures import EVENING, SESSION, future, share

RISK = load_config(REPO / "config").risk
NOW = dt.datetime(2026, 6, 2, 10, 15, tzinfo=IST)
BREAKER = D("0.10")
CALM = {VIX: (10, 10), INDICES[0]: (25000, 25000), INDICES[1]: (80000, 80000)}


def quote(price: float | str, close: float | str, at: dt.datetime = NOW) -> Quote:
    return Quote(D(str(price)), D(str(close)), at, at, None, 1)


def worth(lost: float = 0.0, **changes: Any) -> Worth:
    """A book of a crore at yesterday's close that has ``lost`` a share of it since."""
    made = -lost * 1e7
    book = Worth({}, {}, {}, 1e7 + made, 1e7, made, 0.0, EVENING, None, None, False)
    return replace(book, **changes)


def found(
    now: Worth, market: Mapping[str, tuple[float, float]] | None = None, risk: RiskConfig = RISK
) -> list[tuple[str, str, str]]:
    prices = {name: quote(*pair) for name, pair in (CALM | dict(market or {})).items()}
    return [(a.level, a.measure, a.do) for a in judge(read(now, prices, BREAKER, risk))]


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (worth(), []),
        (worth(-0.05), []),  # a gain
        (worth(0.0099), []),
        (worth(0.01), [("K0", "loss", "loss")]),  # only a message
        # 2.5 times the daily volatility of 8% a year
        (worth(0.01259), [("K0", "loss", "loss")]),
        (worth(0.0126), [("K1", "loss", "reduce")]),
        (worth(0.0149), [("K1", "loss", "reduce")]),
        (worth(0.015), [("K2", "loss", "reduce")]),
        # or 2.5 times what the risk report expected of the day, when that is less
        (worth(0.0099, volatility=0.004), []),
        (worth(0.01, volatility=0.004), [("K2", "loss", "reduce")]),
        (worth(0.0149, volatility=0.009), [("K1", "loss", "reduce")]),
        (worth(0.015, volatility=0.009), [("K2", "loss", "reduce")]),
        (worth(volatility=0.0), []),  # a book without shares
        (worth(drawdown=0.0999), []),
        (worth(drawdown=0.10), [("K3", "drawdown", "cut")]),
        (worth(drawdown=0.1499), [("K3", "drawdown", "cut")]),
        (worth(drawdown=0.15), [("K4", "drawdown", "close")]),
        (worth(0.0299, var_red=True), [("K2", "loss", "reduce")]),
        (worth(0.03, var_red=True), [("K4", "loss", "close")]),
        (worth(0.03), [("K2", "loss", "reduce")]),
        (
            worth(0.013, drawdown=0.11),
            [("K3", "drawdown", "cut"), ("K1", "loss", "reduce")],
        ),
        (worth(0.012, drawdown=0.11), [("K3", "drawdown", "cut")]),
    ],
)
def test_the_levels_of_the_book(now: Worth, expected: list[tuple[str, str, str]]) -> None:
    assert found(now) == expected


@pytest.mark.parametrize(
    ("name", "pair", "expected"),
    [
        (VIX, (13.99, 10), []),
        (VIX, (14, 10), [("K2", "INDIA VIX", "reduce")]),
        (VIX, (5, 10), []),
        (INDICES[0], (22501, 25000), []),
        (INDICES[0], (22500, 25000), [("K2", "NIFTY 50", "reduce")]),
        (INDICES[0], (27500, 25000), [("K2", "NIFTY 50", "reduce")]),
        (INDICES[1], (72000, 80000), [("K2", "SENSEX", "reduce")]),
        (INDICES[1], (80000, 0), [("K2", "no SENSEX", "level")]),
    ],
)
def test_the_levels_of_the_market(
    name: str, pair: tuple[float, float], expected: list[tuple[str, str, str]]
) -> None:
    assert found(worth(), {name: pair}) == expected


def test_a_level_that_cannot_be_watched() -> None:
    alarms = judge(read(worth(0.015), {}, BREAKER, RISK))
    assert alarms == [
        Alarm("K2", "no INDIA VIX", "there is no price of INDIA VIX", "level"),
        Alarm("K2", "no NIFTY 50", "there is no price of NIFTY 50", "level"),
        Alarm("K2", "no SENSEX", "there is no price of SENSEX", "level"),
        Alarm("K2", "loss", "1.50% of NAV lost today, level 1.50%", "reduce"),
    ]


def test_a_long_only_book_is_held_against_the_market() -> None:
    """2.5 times a day of 6% tracking error a year is 0.94%."""
    risk = RISK.model_copy(update={"book_mode": "long_only"})
    limit = 2.5 * risk.long_only.tracking_error_annual.soft / math.sqrt(252)
    fallen = {INDICES[0]: (24900, 25000)}
    assert found(worth(0.004 + limit - 1e-5), fallen, risk) == [("K0", "loss", "loss")]
    assert found(worth(0.004 + limit + 1e-5), fallen, risk) == [("K1", "loss", "reduce")]
    risen = {INDICES[0]: (25250, 25000)}
    assert found(worth(limit - 0.01 + 1e-5), risen, risk) == [("K1", "loss", "reduce")]
    prices = {name: quote(*pair) for name, pair in (CALM | risen).items()}
    (alarm,) = judge(read(worth(0.0), prices, BREAKER, risk))
    assert alarm.text == (
        f"1.00% of NAV lost today, less what the NIFTY 50 lost, level {limit:.2%}"
    )
    assert found(worth(0.015), {INDICES[0]: (24500, 25000)}, risk) == [("K2", "loss", "reduce")]


def test_prices_that_are_too_old() -> None:
    names = [f"N{i}" for i in range(20)]
    old = NOW - dt.timedelta(seconds=30)
    prices = {f"NSE:{name}": quote(1, 1, old) for name in names}
    assert judge_prices(names, prices, NOW, RISK) == []
    for name in names[:2]:
        prices[f"NSE:{name}"] = quote(1, 1, old - dt.timedelta(seconds=1))
    assert judge_prices(names, prices, NOW, RISK) == []  # a tenth of them
    del prices["NSE:N19"]
    text = "no new price for 3 of 20 names: N0, N1, N19"
    assert judge_prices(names, prices, NOW, RISK) == [Alarm("K1", "prices", text, "prices")]
    (alarm,) = judge_prices(names, {}, NOW, RISK)
    assert alarm.text.startswith("no new price for 20 of 20 names: N0, N1, N10, ")
    assert alarm.text.endswith(" ...")
    assert alarm.text.count("N") == 10
    assert stale(["N0", "M&M"], prices, old) == ["M&M", "N0"]


def test_a_slow_clock_makes_an_old_price_look_new() -> None:
    def judged(seconds: float) -> list[Alarm]:
        """The newest price is from ``seconds`` after the clock of this machine."""
        newest = NOW + dt.timedelta(seconds=seconds)
        return judge_prices(["A", "B"], {"NSE:A": quote(1, 1), VIX: quote(1, 1, newest)}, NOW, RISK)

    text = "the clock of this machine is 1,231 seconds slow, so an old price looks new"
    assert judged(1231) == [Alarm("K1", "prices", text, "prices")]
    assert [alarm.text.partition(" ")[0] for alarm in (*judged(30.5), *judged(30))] == ["the", "no"]


@pytest.mark.parametrize(
    ("symbol", "name"),
    [
        ("INFY26JUNFUT", "NFO:INFY26JUNFUT"),
        ("BAJAJ-AUTO26JUNFUT", "NFO:BAJAJ-AUTO26JUNFUT"),
        ("M&M", "NSE:M&M"),
        ("FUTFUT", "NSE:FUTFUT"),
        ("26JUNFUTX", "NSE:26JUNFUTX"),
    ],
)
def test_what_a_symbol_is(symbol: str, name: str) -> None:
    assert listing(symbol) == name
    assert (segment(symbol) is Segment.FUT) == name.startswith("NFO")


# ------------------------------------------------------------------------ what is left to do


@pytest.mark.parametrize(
    ("held", "lot", "part", "left"),
    [
        (1000, 1, 0.5, 500),
        (1001, 1, 0.5, 500),
        (-1001, 1, 0.5, -500),
        (1, 1, 0.5, 0),
        (3 * 700, 700, 0.5, 700),
        (-3 * 700, 700, 0.5, -700),
        (-5 * 700, 700, 0.5, -2 * 700),
        (700, 700, 0.5, 0),
        (5 * 700, 700, 0.7, 3 * 700),  # 3.5
        (5 * 700, 700, 0.72, 4 * 700),  # 3.6
        (-9, 1, 0.0, 0),
    ],
)
def test_a_part_of_a_position(held: int, lot: int, part: float, left: int) -> None:
    name = future("X", lot=lot)
    assert smaller({"X": held}, part, {"X": name}) == {"X": left}
    if lot == 1:  # without a price it counts in single shares
        assert smaller({"X": held}, part, {}) == {"X": left}


def test_the_way_out() -> None:
    """Random books: each position ends where it should, the largest trade comes first on the
    side with more left, and nothing but a missing price holds a trade back."""
    rng = np.random.default_rng(5)
    for _ in range(50):
        names, held, goal = {}, {}, {}
        for i in range(int(rng.integers(1, 40))):
            symbol, price = f"N{i}", f"{rng.uniform(20, 9000):.1f}0"
            names[symbol] = share(symbol, price)
            lots, lot = int(rng.integers(1, 90_000)), 1
            if rng.random() < 0.5:
                lots, lot = -int(rng.integers(1, 90)), int(rng.integers(50, 900))
                names[symbol] = future(symbol, price, lot)
            held[symbol] = lots * lot
            goal[symbol] = int(lots * rng.choice([0.0, 0.5, 1.0])) * lot
        unknown = {symbol for symbol in names if rng.random() < 0.1}
        listed = {symbol: names[symbol] for symbol in names.keys() - unknown}
        way = way_out(held, goal, listed, SESSION, NOW, RISK)
        moved = {s for s in held if goal[s] != held[s]}
        assert {t.instrument.symbol for t in way.tickets} == moved - unknown
        assert {out.symbol for out in way.left_out} == moved & unknown
        assert {out.why for out in way.left_out} <= {"no price"}
        left = {t.instrument.symbol: float(t.value_inr) for t in way.tickets}
        side = {t.instrument.symbol: t.side for t in way.tickets}
        for rank, ticket in enumerate(way.tickets, start=1):
            symbol, sign = ticket.instrument.symbol, 1 if ticket.side is Side.BUY else -1
            assert held[symbol] + sign * ticket.quantity == goal[symbol]
            assert sum(ticket.orders) == ticket.quantity
            assert all(part % ticket.instrument.lot == 0 for part in ticket.orders)
            assert (ticket.rank, ticket.urgency, ticket.opens) == (rank, "risk", False)
            price = ticket.instrument.price
            assert ticket.low <= ticket.limit <= ticket.high
            assert (ticket.limit - price) * sign > 0  # fills at once
            both = {s: sum(v for n, v in left.items() if side[n] is s) for s in Side}
            assert both[ticket.side] == max(both.values())
            assert left[symbol] == max(v for n, v in left.items() if side[n] is ticket.side)
            del left[symbol]
        for out in way.left_out:
            sign = 1 if out.side is Side.BUY else -1
            assert held[out.symbol] + sign * out.quantity == goal[out.symbol]


def test_a_goal_never_makes_a_position_larger() -> None:
    listed = {name: share(name) for name in ("MORE", "OTHER_SIDE", "NONE", "SAME", "NEW")}
    held = {"MORE": 100, "OTHER_SIDE": 100, "NONE": -100, "SAME": 100}
    goal = {"MORE": 200, "OTHER_SIDE": -50, "SAME": 100, "NEW": 10}
    way = way_out(held, goal, listed, SESSION, NOW, RISK)
    trades = {t.instrument.symbol: (t.side, t.quantity) for t in way.tickets}
    assert trades == {"OTHER_SIDE": (Side.SELL, 100), "NONE": (Side.BUY, 100)}


def test_orders_that_are_too_large_are_split() -> None:
    """Rs 5 crore and the freeze quantity still hold; a lot above both is one order."""
    names = {
        "SHARES": share("SHARES", "1000.00"),
        "FROZEN26JUNFUT": future("FROZEN26JUNFUT", "10.00", 700),
        "HUGE26JUNFUT": future("HUGE26JUNFUT", "100000.00", 700),
    }
    held = {"SHARES": 120_000, "FROZEN26JUNFUT": 60 * 700, "HUGE26JUNFUT": 700}
    way = way_out(held, {}, names, SESSION, NOW, RISK)
    orders = {t.instrument.symbol: t.orders for t in way.tickets}
    assert orders == {
        "SHARES": (40_000,) * 3,
        "FROZEN26JUNFUT": (30 * 700,) * 2,
        "HUGE26JUNFUT": (700,),
    }


# ------------------------------------------------------------------------------ the message


def test_a_message_that_stops_the_book() -> None:
    now = worth(
        0.0155,
        change={"INFY": -120000.4, "M&M": -40000.0, "TCS": 5000.0},
        drawdown=0.032,
    )
    prices = {name: quote(*pair) for name, pair in CALM.items()}
    alarms = judge(read(now, prices, BREAKER, RISK))
    alert = message("E1", "reduce", alarms, ["T-1 BUY 5 X"], now, None, 0.5)
    assert (alert.key, alert.severity, alert.source) == ("alarm:E1:reduce", Severity.P1, "alarms")
    assert alert.title == "E1: K2, stop, no position may get larger"
    assert alert.body.splitlines() == [
        "1.55% of NAV lost today, level 1.50%",
        "Rs 98,45,000, today \N{MINUS SIGN}1,55,000 (\N{MINUS SIGN}1.55%), "
        "3.20% below the highest close",
        "lost most today: INFY \N{MINUS SIGN}1,20,000, M&M \N{MINUS SIGN}40,000",
        "1. Cancel the orders of these tickets that are in the market.",
        "2. To go on: the page RISK, or alarms resume E1 REASON. Until then only trades that "
        "make a position smaller.",
        "T-1 BUY 5 X",
    ]


def test_a_message_with_trades() -> None:
    held = {f"N{i}": 100 + i for i in range(70)}
    listed = {name: share(name) for name in held if name != "N3"}
    now = worth(drawdown=0.12)
    alarms = [Alarm("K3", "drawdown", "12%", "cut"), Alarm("K2", "loss", "2%", "reduce")]
    way = way_out(held, {}, listed, SESSION, NOW, RISK)
    alert = message("E1", "cut", alarms, ["T-1 BUY 5 X"], now, way, 0.5)
    assert alert.title == "E1: K3, cut every position to 50%"
    lines = alert.body.splitlines()
    assert lines[:4] == ["12%", "2%", str(now), "lost most today: nothing"]
    first = lines.index("SELL 169 N69 at 995.00")
    assert "Cancel all open orders" in lines[4]
    assert "T-1" not in alert.body  # they all go, and would look like trades to make
    assert len(lines[first:]) == 61
    assert lines[-1] == "and 10 more"
    few = Sheet(SESSION, NOW, way.tickets[:2], (LeftOut("N3", Side.SELL, 103, "no price"),), 1.0)
    lines = message("E1", "close", alarms[:1], [], now, few, 0.5).body.splitlines()
    assert lines[-3:] == [
        "SELL 169 N69 at 995.00", "SELL 168 N68 at 995.00", "SELL 103 N3: no price",
    ]  # fmt: skip


@pytest.mark.parametrize("do", STEPS)
def test_every_message_says_what_to_do(do: Any) -> None:
    """The longest one: all twenty tickets, and sixty trades in names of twenty letters."""
    held = {f"{'X' * 12}{i:02}26JUNFUT": 999_999 for i in range(90)}
    listed = {name: future(name, "99999.95", 999_999) for name in held}
    way = way_out(held, {}, listed, SESSION, NOW, RISK) if do in ("cut", "close") else None
    alarms = [Alarm("K2", "x", "x" * 100, do)] * 3
    orders = [f"E1-20260602-1-{i:02} BUY 999,999 {name}" for i, name in enumerate(held)][:20]
    alert = message("E1", do, alarms, orders, worth(0.02) if do in STOPS else None, way, 0.5)
    text = alert.render(NOW)
    assert text.endswith("+05:30")  # nothing is cut off
    assert len(text) < MAX_TEXT
    numbers = [line.partition(". ")[0] for line in alert.body.splitlines() if line[:1].isdigit()]
    steps = [int(number) for number in numbers if number.isdigit()]
    assert steps[0] == 1
    assert all(b - a == 1 for a, b in pairwise(steps))
    assert "{" not in text
    assert ("resume E1" in text) == (do in STOPS)
