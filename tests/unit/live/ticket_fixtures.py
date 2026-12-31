"""A day with its book and what can be traded, for the ticket tests."""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from functools import cache

import numpy as np

from bt.common.rules.models import Segment, Side
from bt.common.timeutil import IST
from bt.live.tickets import Instrument, Listed, Ticket
from bt.portfolio.limits import RiskDay, plan_day
from bt.portfolio.problem import Holdings
from tests.unit.portfolio.optimiser_fixtures import CONFIG, FULL, NAV_INR, N, ready

SESSION = dt.date(2026, 6, 2)
LAST_TRADE = dt.datetime(2026, 6, 1, 15, 29, tzinfo=IST)
EVENING = dt.datetime(2026, 6, 1, 20, 0, tzinfo=IST)
CHEAP = CONFIG.model_copy(update={"gamma_trade": 0.3})  # a plan has 25 to 60 trades


def share(symbol: str = "SHARE", price: str = "1000.00", tick: str = "0.05") -> Instrument:
    return Instrument(symbol, Segment.EQ_DELIVERY, Decimal(price), LAST_TRADE, Decimal(tick))


def future(symbol: str = "FUTURE", price: str = "1000.00", lot: int = 700) -> Instrument:
    return Instrument(
        symbol, Segment.FUT, Decimal(price), LAST_TRADE, Decimal("0.05"), lot, 40 * lot
    )


def listed(day: RiskDay, seed: int) -> Listed:
    """Shares of 100 to 5,000 rupees, lots of 7 lakh."""
    rng = np.random.default_rng(seed)
    shares, futures = {}, {}
    for i, name in enumerate(day.inputs.risk.ids):
        price = f"{rng.uniform(100, 5000):.1f}0"
        shares[name] = share(f"N{name}", price)
        if day.inputs.fno[i]:
            futures[name] = future(f"N{name}FUT", price, round(7e5 / float(price)))
    index = Instrument(
        "INDEXFUT", Segment.FUT, Decimal("26000.00"), LAST_TRADE, Decimal("0.05"), 65, 1755
    )
    return Listed(shares, futures, (index,), NAV_INR)


@cache
def situation(state: str, seed: int) -> tuple[RiskDay, Listed]:
    """ "empty": no book yet. "ordinary": the book of a plan, and new signals. "breach": the
    same with too much of its largest share. "over": a random book, over many limits."""
    day = ready(seed)
    names = listed(day, seed)
    sizes = names.sizes(day.inputs.risk.ids)

    def holding(book: Holdings, today: RiskDay = day) -> RiskDay:
        return replace(today, inputs=replace(today.inputs, current=book))

    if state == "over":
        held = day.inputs.current
        lot = np.where(sizes.lot > 0, sizes.lot, 1.0)
        cash = np.round(held.cash / sizes.share) * sizes.share
        futures = np.where(sizes.lot > 0, np.round(held.futures / lot) * lot, 0.0)
        index = np.round(held.index / sizes.index_lot) * sizes.index_lot
        return holding(Holdings(cash, futures, index)), names
    day = holding(Holdings(np.zeros(N), np.zeros(N), np.zeros(1)))
    if state == "empty":
        return day, names
    for _ in range(3):
        day = holding(plan_day(day, FULL, sizes, CHEAP).rounded.book, day)
    old = day.inputs.alpha
    noise = old.std() * np.random.default_rng(seed + 100).standard_normal(N)
    day = replace(day, inputs=replace(day.inputs, alpha=0.8 * old + 0.6 * noise))
    if state == "breach":
        cash = day.inputs.current.cash.copy()
        most = int(np.argmax(cash))
        cash[most] += np.round(0.012 / sizes.share[most]) * sizes.share[most]
        day = holding(replace(day.inputs.current, cash=cash), day)
    return day, names


def books_after(day: RiskDay, names: Listed, tickets: Sequence[Ticket]) -> list[Holdings]:
    """The book after each ticket, from symbols and quantities alone."""
    ids = day.inputs.risk.ids
    legs = {leg: getattr(day.inputs.current, leg).copy() for leg in ("cash", "futures", "index")}
    where = {names.index[0].symbol: ("index", 0)}
    where |= {found.symbol: ("cash", ids.index(name)) for name, found in names.shares.items()}
    where |= {found.symbol: ("futures", ids.index(name)) for name, found in names.futures.items()}
    books = []
    for ticket in tickets:
        leg, row = where[ticket.instrument.symbol]
        sign = 1 if ticket.side is Side.BUY else -1
        value = float(ticket.instrument.price) * sum(ticket.orders)
        legs[leg][row] += sign * value / names.nav_inr
        books.append(Holdings(**{leg: weights.copy() for leg, weights in legs.items()}))
    return books
