"""P4-06: from the plan of the day to tickets, and the checks before a trade."""

from __future__ import annotations

import datetime as dt
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal as D
from functools import cache
from itertools import pairwise
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from bt.common.rules.models import Segment, Side
from bt.common.timeutil import ist_datetime
from bt.live.tickets import (
    Instrument,
    Listed,
    Sheet,
    Ticket,
    TicketError,
    check,
    make_sheet,
    start_price,
)
from bt.portfolio.limits import Plan, RiskDay, blocked, plan_day
from bt.portfolio.problem import Holdings
from bt.portfolio.route import Urgency, plan_few
from tests.unit.live.ticket_fixtures import (
    CHEAP,
    EVENING,
    SESSION,
    books_after,
    future,
    listed,
    share,
    situation,
)
from tests.unit.portfolio.optimiser_fixtures import (
    DAY,
    FULL,
    NAV_INR,
    RISK,
    N,
    cost_model,
    ready,
)

BUY, SELL = Side.BUY, Side.SELL
LAKH = 100_000
Position = tuple[str, int]  # leg and row


def by_hand(
    wanted: Mapping[Position, int],
    held: Mapping[Position, int] | None = None,
    changes: Mapping[Position, Mapping[str, Any]] | None = None,
    **options: Any,
) -> Sheet:
    """The sheet that takes the book from ``held`` to ``wanted`` (quantities). Shares and
    futures cost 1,000 rupees unless ``changes`` says otherwise."""
    base = ready(0, episodes={})
    ids = base.inputs.risk.ids
    shares = {name: share(f"N{name}") for name in ids}
    futures = {name: future(f"N{name}FUT") for name in ids}
    index = future("INDEXFUT", "26000.00", 65)
    for (leg, row), values in (changes or {}).items():
        if leg == "index":
            index = replace(index, **values)
        else:
            some = shares if leg == "cash" else futures
            some[ids[row]] = replace(some[ids[row]], **values)
    names = Listed(shares, futures, (index,), options.pop("nav_inr", NAV_INR))
    books = []
    for quantities in (held or {}, wanted):
        legs = {"cash": np.zeros(N), "futures": np.zeros(N), "index": np.zeros(1)}
        for (leg, row), quantity in quantities.items():
            one = {"cash": shares, "futures": futures}.get(leg, {}).get(ids[row], index)
            legs[leg][row] = quantity * float(one.price) / names.nav_inr
        books.append(Holdings(**legs))
    market = replace(base.market, open_interest=None)
    day = replace(base, inputs=replace(base.inputs, current=books[0]), market=market)
    plan = cast(Plan, SimpleNamespace(rounded=SimpleNamespace(book=books[1])))
    return make_sheet(day, plan, names, SESSION, options.pop("at", EVENING), **options)


def one(sheet: Sheet) -> Ticket:
    (ticket,) = sheet.tickets
    return ticket


# ---------------------------------------------------------------------------- acceptance


@cache
def made(state: str, seed: int, **options: bool) -> tuple[RiskDay, Listed, Plan, Sheet]:
    day, names = situation(state, seed)
    plan = plan_few(day, FULL, names.sizes(day.inputs.risk.ids), CHEAP)
    return day, names, plan, make_sheet(day, plan, names, SESSION, EVENING, **options)


@pytest.mark.parametrize(
    ("state", "seed"), [("empty", 2), ("ordinary", 3), ("ordinary", 4), ("breach", 2), ("over", 1)]
)
def test_no_ticket_takes_the_book_over_a_limit(state: str, seed: int) -> None:
    """Acceptance (build plan P4-06): "Ticket never violates a risk limit; quantities are
    lot multiples". The book is worked out from symbols and quantities alone."""
    day, names, plan, sheet = made(state, seed)
    assert 5 < len(sheet.tickets) <= RISK.tickets.max_per_day
    assert [ticket.rank for ticket in sheet.tickets] == list(range(1, len(sheet.tickets) + 1))
    books = books_after(day, names, sheet.tickets)
    before = day.report(day.inputs.current)
    for book in books:
        after = day.report(book)
        assert not blocked(before, after)
        before = after
    for ticket in sheet.tickets:
        instrument = ticket.instrument
        assert ticket.quantity % instrument.lot == 0
        assert sum(ticket.orders) == ticket.quantity > 0
        assert max(ticket.orders) - min(ticket.orders) <= instrument.lot
        for quantity in ticket.orders:
            assert quantity % instrument.lot == 0
            assert quantity * ticket.high <= RISK.tickets.max_order_inr
            assert quantity <= (instrument.largest_order or RISK.tickets.max_order_shares)
        assert ticket.low <= ticket.limit <= ticket.high
        assert {price % instrument.tick for price in (ticket.low, ticket.limit, ticket.high)} == {0}
        larger = abs(ticket.after) > abs(ticket.before) or ticket.after * ticket.before < 0
        assert ticket.opens == larger
        assert (ticket.after > ticket.before) == (ticket.side is BUY)
        assert ticket.reason
    if sheet.left_out:
        assert sheet.done < 1
    else:
        assert sheet.done == pytest.approx(1)
        for leg in ("cash", "futures", "index"):
            goal = getattr(plan.rounded.book, leg)
            np.testing.assert_allclose(getattr(books[-1], leg), goal, atol=1e-12)


def test_the_sizes_a_plan_is_made_with() -> None:
    ids = (4, 5, 6)
    names = Listed(
        {4: share(price="100.00"), 6: share(price="250.00")},
        {6: future(price="250.00", lot=2000)},
        (future(price="26000.00", lot=65),),
        1e9,
    )
    sizes = names.sizes(ids)
    np.testing.assert_allclose(sizes.share, [1e-7, 0, 2.5e-7])
    np.testing.assert_allclose(sizes.lot, [0, 0, 5e-4])
    np.testing.assert_allclose(sizes.index_lot, [1.69e-3])
    assert sizes.nav_inr == 1e9


# ------------------------------------------------------------------------- one ticket


def test_what_a_ticket_says() -> None:
    held = {("cash", 3): 9000, ("futures", 7): -2100, ("index", 0): -650}
    wanted = {("cash", 3): 4000, ("futures", 7): -4900, ("index", 0): -130, ("cash", 9): 5000}
    held[("futures", 11)], wanted[("futures", 11)] = -1400, 700  # changes sides
    sheet = by_hand(wanted, held)
    got = {
        t.instrument.symbol: (t.side, t.quantity, t.orders, t.opens, t.urgency)
        for t in sheet.tickets
    }
    assert got == {
        "N4": (SELL, 5000, (5000,), False, "normal"),
        "N8FUT": (SELL, 2800, (2800,), True, "normal"),
        "INDEXFUT": (BUY, 520, (520,), False, "normal"),
        "N10": (BUY, 5000, (5000,), True, "normal"),
        "N12FUT": (BUY, 2100, (2100,), True, "normal"),
    }
    assert (sheet.session, sheet.made_at, sheet.left_out) == (SESSION, EVENING, ())
    assert sheet.done == pytest.approx(1)
    by_symbol = {ticket.instrument.symbol: ticket for ticket in sheet.tickets}
    sale = by_symbol["N4"]
    assert (sale.before, sale.after) == pytest.approx((9e-4, 4e-4))
    assert sale.value_inr == 5e6
    alpha = ready(0).inputs.alpha
    assert sale.reason == f"signal {1e4 * alpha[3]:+.1f} bp a day"
    assert by_symbol["INDEXFUT"].reason == "hedge"


def test_a_close_between_two_ticks_is_rounded_to_the_patient_side() -> None:
    """The close of a day is an average."""
    between = {("cash", row): {"price": D("1000.03")} for row in (3, 9)}
    sheet = by_hand({("cash", 3): 4000, ("cash", 9): 5000}, {("cash", 3): 9000}, between)
    assert sheet.left_out == ()
    limits = {ticket.side: ticket.limit for ticket in sheet.tickets}
    assert limits == {SELL: D("1000.05"), BUY: D("1000.00")}


def test_what_speaks_for_a_trade_can_be_said_for_each_name() -> None:
    why = [f"reason of {row}" for row in range(N)]
    held = {("cash", 3): 9000, ("index", 0): -650}
    goal = {("cash", 3): 4000, ("index", 0): -130, ("cash", 5): 5000, ("cash", 9): 5000}
    banned = {("cash", 5): {"reduce_only": "ASM 2"}}
    sheet = by_hand(goal, held, banned, why=why)
    assert [(out.symbol, out.why) for out in sheet.left_out] == [("N6", "reduce_only (ASM 2)")]
    reasons = {ticket.instrument.symbol: ticket.reason for ticket in sheet.tickets}
    assert reasons == {"N4": "reason of 3", "N10": "reason of 9", "INDEXFUT": "hedge"}
    day, names, plan, _ = made("breach", 0)
    sheet = make_sheet(day, plan, names, SESSION, EVENING, "risk", why)
    assert sheet.tickets
    assert not any("reason of" in ticket.reason for ticket in sheet.tickets)


def test_the_expected_cost_is_that_of_the_cost_model() -> None:
    inputs, model = ready(0).inputs, cost_model()
    sheet = by_hand({("cash", 5): 20000, ("futures", 8): -14000, ("index", 0): 650})
    volatility = np.sqrt(np.diag(inputs.risk.covariance()))
    parts = {  # value, segment, side, half the spread, row
        "N6": (2e7, Segment.EQ_DELIVERY, BUY, 3e-4, 5),
        "N9FUT": (1.4e7, Segment.FUT, SELL, 2e-4, 8),
        "INDEXFUT": (1.69e7, Segment.FUT, BUY, 0.5e-4, None),
    }
    for ticket in sheet.tickets:
        value, segment, side, spread, row = parts[ticket.instrument.symbol]
        rate = float(model.explicit_rate(DAY, "NSE", segment, side)) + spread
        if row is not None:
            share_of_day = value / NAV_INR / inputs.adv[row]
            rate += model.implicit(
                participation=share_of_day, sigma=volatility[row], half_spread=0.0
            ).impact
        assert ticket.cost_inr == pytest.approx(value * rate)


@pytest.mark.parametrize(
    ("instrument", "low", "high"),
    [
        (share(), "970.00", "1030.00"),  # 3% for shares, 2% for futures
        (future(), "980.00", "1020.00"),
        (share(price="333.35"), "323.35", "343.35"),  # rounded inwards: 323.3495, 343.3505
        (future(price="5010.50"), "4910.30", "5110.70"),  # 4910.29, 5110.71
        (replace(share(), band=(D("950.10"), D("1015.02"))), "970.00", "1015.00"),
        (replace(share(), band=(D("990.01"), D("1100.00"))), "990.05", "1030.00"),
    ],
)
def test_lowest_and_highest_price(instrument: Instrument, low: str, high: str) -> None:
    leg = "futures" if instrument.segment is Segment.FUT else "cash"
    changes = {"price": instrument.price, "band": instrument.band}
    ticket = one(by_hand({(leg, 2): 1400}, changes={(leg, 2): changes}))
    assert (ticket.low, ticket.high) == (D(low), D(high))


@pytest.mark.parametrize(
    ("side", "urgency", "last", "expected"),
    [
        # patient: the last price, never worse
        (BUY, "normal", "1003.00", "1003.00"),
        (BUY, "normal", "1003.02", "1003.00"),
        (SELL, "normal", "1003.02", "1003.05"),
        # fills at once: 0.5% past the last price
        (BUY, "risk", "1003.00", "1008.05"),  # 1008.015
        (SELL, "risk", "1003.00", "997.95"),  # 997.985
        # not outside the ticket
        (BUY, "risk", "1028.00", "1030.00"),
        (SELL, "risk", "971.00", "970.00"),
        (BUY, "normal", "1031.00", "1030.00"),
        (BUY, "normal", "965.00", "970.00"),
    ],
)
def test_the_price_to_start_with(side: Side, urgency: Urgency, last: str, expected: str) -> None:
    ticket = one(by_hand({("cash", 2): 1400}))
    ticket = replace(ticket, side=side, urgency=urgency)
    assert start_price(ticket, share(price=last), RISK) == D(expected)


@pytest.mark.parametrize(
    ("position", "changes", "quantity", "options", "orders"),
    [
        # 5 crore at the highest price: 48,543 shares at 1,030
        (("cash", 1), {}, 48_543, {}, [48_543]),
        (("cash", 1), {}, 48_544, {}, [24_272] * 2),
        (("cash", 1), {}, 100_000, {}, [33_334, 33_333, 33_333]),
        # 2% of a NAV of 50 crore
        (("cash", 1), {}, 9_709, {"nav_inr": 5e8}, [4_855, 4_854]),
        (("cash", 1), {}, 9_708, {"nav_inr": 5e8}, [9_708]),
        # 1 lakh shares of a cheap one
        (("cash", 1), {"price": D("20.00")}, LAKH, {}, [LAKH]),
        (("cash", 1), {"price": D("20.00")}, LAKH + 1, {}, [50_001, 50_000]),
        # freeze quantity, in whole lots
        (("futures", 1), {"largest_order": 28_000}, 28_000, {}, [28_000]),
        (("futures", 1), {"largest_order": 27_999}, 28_000, {}, [14_000] * 2),
        (("futures", 1), {"largest_order": 2_800}, 6_300, {}, [2_100] * 3),
        (("futures", 1), {"largest_order": 2_800}, 7_000, {}, [2_800, 2_100, 2_100]),
        # futures in shares: the limit in shares is one of the cash market
        (("futures", 1), {"price": D("20.00"), "largest_order": None}, 280_000, {}, [280_000]),
    ],
)
def test_the_orders_of_a_ticket(
    position: Position,
    changes: dict[str, Any],
    quantity: int,
    options: dict[str, Any],
    orders: list[int],
) -> None:
    ticket = one(by_hand({position: quantity}, changes={position: changes}, **options))
    assert ticket.quantity == quantity
    assert list(ticket.orders) == orders


# ---------------------------------------------------------------------------- the checks


def at(hour: int, minute: int, second: int = 0) -> dt.datetime:
    return ist_datetime(SESSION, dt.time(hour, minute, second))


@pytest.mark.parametrize(
    ("problem", "leg", "fine", "bad"),
    [
        ("too_late", "cash", {"at": at(15, 29, 59)}, {"at": at(15, 30)}),
        # before the open the last close will do
        ("old_price", "cash", {"at": at(9, 14, 59), "traded_at": EVENING},
         {"at": at(9, 15), "traded_at": EVENING}),
        ("old_price", "cash", {"at": at(11, 0), "traded_at": at(10, 45)},
         {"at": at(11, 0), "traded_at": at(10, 44, 59)}),
        ("price_moved", "cash", {"price": D("1030.00")}, {"price": D("1030.05")}),
        ("price_moved", "cash", {"price": D("970.00")}, {"price": D("969.95")}),
        ("price_moved", "futures", {"price": D("1020.00")}, {"price": D("1020.05")}),
        ("outside_price_band", "cash", {"band": (D("1000.00"), D("1200.00"))},
         {"band": (D("1000.05"), D("1200.00"))}),
        ("outside_price_band", "cash", {"band": (D("800.00"), D("1000.00"))},
         {"band": (D("800.00"), D("999.95"))}),
        ("off_tick", "cash", {"tick": D("0.10")}, {"tick": D("0.30")}),
        ("not_whole_lots", "futures", {"lot": 350}, {"lot": 1000}),
        ("over_freeze_quantity", "futures", {"largest_order": 2100}, {"largest_order": 2099}),
    ],
)  # fmt: skip
def test_the_checks(problem: str, leg: str, fine: dict[str, Any], bad: dict[str, Any]) -> None:
    ticket = one(by_hand({(leg, 1): 2100}))
    for changes, expected in ((fine, ()), (bad, (problem,))):
        moment = changes.get("at", at(11, 0))
        values = {"traded_at": moment} | {k: v for k, v in changes.items() if k != "at"}
        now = replace(ticket.instrument, **values)
        assert check(ticket, SESSION, now, moment, RISK) == expected


def test_what_may_only_get_smaller() -> None:
    ban = {"reduce_only": "F&O ban"}
    changes = {("futures", row): ban for row in (1, 2, 3, 4)}
    held = {("futures", 1): -1400, ("futures", 2): 1400, ("futures", 3): -1400}
    wanted = {("futures", 1): -700, ("futures", 2): 0, ("futures", 3): -2100, ("futures", 4): 700}
    sheet = by_hand(wanted, held, changes)
    assert {ticket.instrument.symbol for ticket in sheet.tickets} == {"N2FUT", "N3FUT"}
    assert {(out.symbol, out.side, out.quantity, out.why) for out in sheet.left_out} == {
        ("N4FUT", SELL, 700, "reduce_only (F&O ban)"),
        ("N5FUT", BUY, 700, "reduce_only (F&O ban)"),
    }
    assert 0 < sheet.done < 1


def test_every_problem_is_named_when_the_sheet_is_made() -> None:
    crore = {"price": D("8000.00"), "lot": 7000, "largest_order": 6000}  # a lot of 5.6 crore
    band = {"band": (D("1040.00"), D("1200.00"))}
    sheet = by_hand(
        {("futures", 1): 7000, ("cash", 2): 1000, ("cash", 3): 1000},
        changes={("futures", 1): crore, ("cash", 2): band, ("cash", 3): {"traded_at": at(9, 10)}},
        at=at(9, 20),
    )
    assert one(sheet).instrument.symbol == "N4"
    assert {out.symbol: out.why for out in sheet.left_out} == {
        "N2FUT": "old_price, no_order_size",
        "N3": "old_price, outside_price_band",
    }


def test_a_plan_made_with_other_prices_gives_no_tickets() -> None:
    day, names = situation("ordinary", 0)
    plan = plan_day(day, FULL, names.sizes(day.inputs.risk.ids), CHEAP)
    other = listed(day, 1)
    with pytest.raises(TicketError, match="lots; plan and prices do not match"):
        make_sheet(day, plan, other, SESSION, EVENING)
    with pytest.raises(TicketError, match="is not listed for its futures trade"):
        make_sheet(day, plan, replace(names, futures={}), SESSION, EVENING)


# ------------------------------------------------------------------------ days in between


def test_tickets_that_bring_a_limit_back() -> None:
    day, names, plan, sheet = made("breach", 2)
    urgent = [ticket for ticket in sheet.tickets if ticket.urgency == "risk"]
    assert urgent
    first = urgent[0]
    assert first.side is SELL
    limit, *_ = first.reason.split("; ")
    level = RISK.limits.single_name_long.soft
    share = next(i for i, one in names.shares.items() if one.symbol == first.instrument.symbol)
    assert limit == f"weight of {share} {first.before:.1%} (at most {level:.1%})"
    assert first.limit < first.instrument.price
    only = make_sheet(day, plan, names, SESSION, EVENING, kind="risk")
    assert only.tickets == tuple(urgent)
    assert {out.why for out in only.left_out} == {"risk_only"}
    assert only.done < sheet.done
    # nothing is over a limit: nothing to do
    quiet = made("ordinary", 0, kind="risk")[3]
    assert (quiet.tickets, quiet.done) == ((), 0)


def test_the_worst_breach_comes_first_in_the_reason() -> None:
    _, _, _, sheet = made("over", 1)
    seen = Counter[str]()
    for ticket in sheet.tickets:
        if ticket.urgency != "risk":
            continue
        parts = [re.fullmatch(r"(.+?)( \d+)? ([\d.]+)%? \(at most ([\d.]+)%?\)", part)
                 for part in ticket.reason.split("; ")]  # fmt: skip
        found = [part.groups() for part in parts if part]
        assert len(found) == len(parts)
        ratios = [float(value) / float(level) for _, _, value, level in found]
        assert all(one > other - 0.05 for one, other in pairwise(ratios))  # they are rounded
        assert all(ratio > 0.97 for ratio in ratios)
        seen.update(what for what, *_ in found)
    assert {"net weight", "net weight of", "weight of", "days to sell"} <= seen.keys()


def test_nothing_to_trade() -> None:
    sheet = by_hand({("cash", 1): 1000}, {("cash", 1): 1000})
    assert (sheet.tickets, sheet.left_out, sheet.done) == ((), (), 1.0)
