"""P4-06: few trades, in an order that keeps the limits."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pytest

import bt.portfolio.route as module
from bt.common.config import SoftHard
from bt.portfolio.limits import Plan, RiskDay, RiskReport, blocked, plan_day
from bt.portfolio.optimiser import LotSizes, OptimiserError
from bt.portfolio.problem import Holdings, Inputs
from bt.portfolio.route import Move, moves, plan_few, route
from tests.unit.live.ticket_fixtures import CHEAP, situation
from tests.unit.portfolio.optimiser_fixtures import FULL, LONG_ONLY, RISK, N, day, ready

NOTHING = Holdings(np.zeros(N), np.zeros(N), np.zeros(1))
MOST = RISK.tickets.max_per_day


@cache
def planned(state: str, seed: int) -> tuple[RiskDay, Plan, LotSizes]:
    today, names = situation(state, seed)
    sizes = names.sizes(today.inputs.risk.ids)
    return today, plan_day(today, FULL, sizes, CHEAP), sizes


def at_most(today: RiskDay, trades: int) -> RiskDay:
    tickets = today.risk.tickets.model_copy(update={"max_per_day": trades})
    return replace(today, risk=today.risk.model_copy(update={"tickets": tickets}))


def distance(inputs: Inputs, book: Holdings, goal: Holdings) -> float:
    total = [b.cash + b.futures + inputs.index_weights @ b.index for b in (book, goal)]
    return float(inputs.risk.volatility(total[0] - total[1]))


def excess(report: RiskReport) -> float:
    return sum(limit.value / (limit.soft or limit.hard or 1.0) - 1 for limit in report.breaches)


def names_of(trades: Sequence[Move]) -> list[tuple[str, int]]:
    return [trade.key for trade in trades]


# ------------------------------------------------------------------------------ the trades


def test_the_trades_between_two_books() -> None:
    cash, futures = np.zeros(N), np.zeros(N)
    cash[3], cash[4], futures[5] = 0.01, 0.02, -0.03
    inputs = replace(day(N, 0), current=Holdings(cash, futures, np.array([-0.05])))
    after, short = cash.copy(), futures.copy()
    after[[3, 6]], short[4] = [0.004, 0.01], -0.01
    goal = Holdings(after, short, np.array([-0.02]))
    got = moves(inputs, goal)
    assert [(m.key, m.now, m.to) for m in got] == [
        (("cash", 3), 0.01, 0.004),
        (("cash", 6), 0.0, 0.01),
        (("futures", 4), 0.0, -0.01),
        (("index", 0), -0.05, -0.02),
    ]
    total = sum(m.effect for m in got)
    index = inputs.index_weights[:, 0]
    np.testing.assert_allclose(total, (goal.net - 0.02 * index) - (cash + futures - 0.05 * index))
    book = inputs.current
    for move in reversed(got):
        book = move.on(book)
    for leg in ("cash", "futures", "index"):
        np.testing.assert_array_equal(getattr(book, leg), getattr(goal, leg))
    assert inputs.current.cash[3] == 0.01  # not changed in place
    assert moves(inputs, inputs.current) == []


# ------------------------------------------------------------------------------- the order


@pytest.mark.parametrize(
    ("state", "seed"),
    [("empty", 0), ("ordinary", 0), ("ordinary", 1), ("breach", 0), ("breach", 1), ("over", 2)],
)
def test_no_trade_takes_the_book_over_a_hard_limit(state: str, seed: int) -> None:
    today, plan, _ = planned(state, seed)
    goal = plan.rounded.book
    trades = moves(today.inputs, goal)
    way = route(today, goal, trades)
    assert 0 < len(way.steps) <= MOST
    done = [step.move for step in way.steps]
    assert sorted(names_of(done + [move for move, _ in way.left])) == sorted(names_of(trades))

    book, before = today.inputs.current, today.report(today.inputs.current)
    assert way.missing == pytest.approx(distance(today.inputs, book, goal))
    for step in way.steps:
        book = step.move.on(book)
        after = today.report(book)
        assert not blocked(before, after)
        assert step.missing == pytest.approx(distance(today.inputs, book, goal), abs=1e-12)
        if step.urgency == "risk":
            assert excess(after) < excess(before)
            assert step.eases
        for limit in step.eases:
            now = [x for x in after.limits if (x.name, x.where) == (limit.name, limit.where)]
            assert all(x.value < limit.value for x in now)
        before = after
    kinds = [step.urgency for step in way.steps]
    assert kinds == sorted(kinds, reverse=True)  # risk before normal
    assert (kinds[0] == "risk") == (state in ("breach", "over"))
    assert way.steps[-1].missing < way.missing


def by_hand(today: RiskDay, goal: Holdings, trades: Sequence[Move], most: int) -> list[Move]:
    """Every trade that is left is tried at every step."""
    book, left, order, hurry = today.inputs.current, list(trades), list[Move](), True
    while left and len(order) < most:
        now = today.report(book)
        tried = [(move, today.report(move.on(book))) for move in left]
        tried = [(move, after) for move, after in tried if not blocked(now, after)]
        if not tried:
            break
        best, after = min(tried, key=lambda pair: excess(pair[1]))
        hurry = hurry and excess(after) < excess(now) - 1e-9
        if not hurry:
            spot = book
            best = min(tried, key=lambda pair: distance(today.inputs, pair[0].on(spot), goal))[0]
        book = best.on(book)
        left.remove(best)
        order.append(best)
    return order


@pytest.mark.parametrize(("state", "seed"), [("breach", 0), ("breach", 1), ("ordinary", 2)])
def test_what_brings_most_back_goes_first_then_what_is_closest_to_the_plan(
    state: str, seed: int
) -> None:
    today, plan, _ = planned(state, seed)
    today, goal = at_most(today, 8), plan.rounded.book
    trades = moves(today.inputs, goal)
    way = route(today, goal, trades)
    assert len(way.steps) == 8
    expected = by_hand(today, goal, trades, 8)
    assert names_of([step.move for step in way.steps]) == names_of(expected)
    assert {why for _, why in way.left} == {"max_per_day"}


def test_a_purchase_waits_for_the_sale_that_makes_room() -> None:
    """Sector 1 is nearly at its hard limit, and one of its two shares is replaced."""
    level = RISK.limits.sector_net_abs
    limits = RISK.limits.model_copy(
        update={"sector_net_abs": level.model_copy(update={"soft": level.hard})}
    )
    base = ready(0, RISK.model_copy(update={"limits": limits}), episodes={})
    sector, fno = base.inputs.sector, base.inputs.fno
    old, stays, new = np.flatnonzero(sector == 1)[:3]
    now, goal, short = np.zeros(N), np.zeros(N), np.zeros(N)
    now[[old, stays]] = goal[[stays, new]] = 0.49 * level.hard
    for other in range(2, 8):  # no net exposure, and room in every other sector
        short[np.flatnonzero((sector == other) & fno)[0]] = -0.98 * level.hard / 6
    variance = base.inputs.risk.specific_variance.copy()
    variance[new] = 4 * variance[old]  # the purchase is what the plan needs most
    risk = replace(base.inputs.risk, specific_variance=variance)
    book, plan = (Holdings(cash, short, np.zeros(1)) for cash in (now, goal))
    today = replace(base, inputs=replace(base.inputs, risk=risk, current=book, adv=np.full(N, 5.0)))

    sale, purchase = sorted(moves(today.inputs, plan), key=lambda move: move.to)
    assert (sale.key, purchase.key) == (("cash", old), ("cash", new))
    after = {move.key: distance(today.inputs, move.on(book), plan) for move in (sale, purchase)}
    assert after[purchase.key] < after[sale.key]
    way = route(today, plan, [purchase, sale])
    assert names_of([step.move for step in way.steps]) == [sale.key, purchase.key]
    assert [step.urgency for step in way.steps] == ["normal", "normal"]
    assert way.left == ()
    assert way.steps[-1].missing == pytest.approx(0, abs=1e-12)

    alone = route(today, plan, [purchase])
    assert (alone.steps, [why for _, why in alone.left]) == ((), ["net weight of 1"])
    # after the sale nothing but the number of trades is in its way
    first = route(at_most(today, 1), plan, [purchase, sale])
    assert [(move.key, why) for move, why in first.left] == [(purchase.key, "max_per_day")]


def test_half_of_a_pair_is_not_traded_alone_unless_a_limit_asks_for_it() -> None:
    """The short half cannot be traded today. The long half alone takes the book away from
    the plan."""
    base = ready(0, episodes={})
    long, short = np.flatnonzero(base.inputs.sector == 2)[:2]
    risk = replace(base.inputs.risk, specific_variance=np.full(N, 0.004**2))

    def pair(weight: float) -> Holdings:
        cash, futures = np.zeros(N), np.zeros(N)
        cash[long], futures[short] = weight, -weight
        return Holdings(cash, futures, np.zeros(1))

    soft = RISK.limits.single_name_long.soft
    for now, goal in ((pair(0.0), pair(0.01)), (pair(1.1 * soft), pair(0.8 * soft))):
        today = replace(base, inputs=replace(base.inputs, risk=risk, current=now))
        both = moves(today.inputs, goal)
        assert len(route(today, goal, both).steps) == 2
        way = route(today, goal, both[:1])
        assert distance(today.inputs, both[0].on(now), goal) > way.missing
        if now.cash[long] < soft:
            assert way.steps == ()
            assert [(m.key, why) for m, why in way.left] == [(("cash", long), "no_use_alone")]
        else:
            assert [(s.move.key, s.urgency) for s in way.steps] == [(("cash", long), "risk")]


def test_only_what_brings_a_limit_back() -> None:
    today, plan, _ = planned("breach", 0)
    trades = moves(today.inputs, plan.rounded.book)
    way = route(today, plan.rounded.book, trades, kind="risk")
    every = route(today, plan.rounded.book, trades)
    urgent = [step for step in every.steps if step.urgency == "risk"]
    assert 0 < len(urgent) < len(every.steps)
    assert names_of([s.move for s in way.steps]) == names_of([s.move for s in urgent])
    assert {why for _, why in way.left} == {"risk_only"}
    # nothing over a soft level: nothing to do
    today, plan, _ = planned("ordinary", 0)
    trades = moves(today.inputs, plan.rounded.book)
    assert route(today, plan.rounded.book, trades, kind="risk").steps == ()


def long_only(cash: np.ndarray) -> RiskDay:
    base = ready(0, LONG_ONLY, episodes={})
    current = Holdings(cash, np.zeros(N), np.zeros(1))
    return replace(base, inputs=replace(base.inputs, current=current, adv=np.full(N, 5.0)))


def test_a_book_in_cash_is_built_by_what_brings_it_closest_to_the_plan() -> None:
    """It is over most of its levels as long as it is not there, and so is each step."""
    today = long_only(np.zeros(N))
    limits = LONG_ONLY.limits.model_copy(
        update={"style_exposure_abs_std": SoftHard(soft=0.02, hard=0.03)}
    )
    today = replace(today, risk=LONG_ONLY.model_copy(update={"limits": limits}))
    goal = Holdings(0.98 * today.offset, np.zeros(N), np.zeros(1))
    trades = moves(today.inputs, goal)
    way = route(today, goal, trades, "build")
    assert len(way.steps) == MOST
    book, left, before = today.inputs.current, list(trades), today.report(today.inputs.current)
    held_up = 0
    for step in way.steps:
        assert step.urgency == "normal"
        ends = [distance(today.inputs, move.on(book), goal) for move in left]
        assert step.missing == pytest.approx(min(ends), abs=1e-12)
        left.remove(step.move)
        book = step.move.on(book)
        after = today.report(book)
        held_up += bool(blocked(before, after))
        before = after
    assert held_up > 0
    assert {why for _, why in way.left} == {"max_per_day"}


def test_a_book_is_built_with_the_cash_there_is() -> None:
    """Forty small sales pay for five large purchases, and these would come first."""
    small, large = np.arange(40), np.arange(40, 45)
    held, wanted = np.zeros(N), np.zeros(N)
    held[small], wanted[large] = 0.015, 0.19
    base = long_only(held)
    today = replace(base, inputs=replace(base.inputs, benchmark=wanted / wanted.sum()))
    goal = Holdings(wanted, np.zeros(N), np.zeros(1))
    way = route(at_most(today, 45), goal, moves(today.inputs, goal), "build")
    assert [step.move.row in large for step in way.steps[:3]] == [True, True, False]
    book, paid = today.inputs.current, []
    for step in way.steps:
        book = step.move.on(book)
        paid.append(book.cash.sum())
    assert len(way.steps) == 45
    assert max(paid) <= 1.0 + 1e-6


def test_a_plan_over_a_hard_limit_is_no_reason_to_pass_it() -> None:
    today = long_only(np.zeros(N))
    cash = np.zeros(N)
    cash[7] = 0.5
    goal = Holdings(cash, np.zeros(N), np.zeros(1))
    way = route(today, goal, moves(today.inputs, goal), "build")
    assert way.steps == ()
    assert re.search(r"weight of \d+ against the index", way.left[0][1])


def test_a_position_that_cannot_be_sold_does_not_hide_the_rest() -> None:
    """Without volume a name takes for ever to sell. Its trade stays out, others go on."""
    today, plan, _ = planned("breach", 0)
    held = np.flatnonzero(today.inputs.current.cash)
    most = int(np.argmax(today.inputs.current.cash))
    dead = next(int(i) for i in held if i != most)
    adv = today.inputs.adv.copy()
    adv[dead] = 0.0
    today = replace(today, inputs=replace(today.inputs, adv=adv))
    days = [x for x in today.report(today.inputs.current).breaches if "days" in x.name]
    assert days[0].value == np.inf
    trades = [m for m in moves(today.inputs, plan.rounded.book) if m.row != dead]
    way = route(today, plan.rounded.book, trades)
    assert (way.steps[0].urgency, way.steps[0].move.key) == ("risk", ("cash", most))


# ------------------------------------------------------------------------- a plan of a few


@pytest.mark.parametrize(
    ("state", "seed"), [("empty", 1), ("ordinary", 1), ("ordinary", 4), ("breach", 0)]
)
def test_a_plan_with_few_trades(state: str, seed: int) -> None:
    today, full, sizes = planned(state, seed)
    inputs = today.inputs
    assert len(moves(inputs, full.rounded.book)) > MOST
    few = plan_few(today, FULL, sizes, CHEAP)
    trades = moves(inputs, few.rounded.book)
    assert MOST / 2 < len(trades) <= MOST
    assert few.may_trade
    assert few.after.breaches == ()  # all of it traded: within the soft levels too
    # the first trades of the full plan are not
    way = route(today, full.rounded.book, moves(inputs, full.rounded.book))
    book = inputs.current
    for step in way.steps:
        book = step.move.on(book)
    first = {step.move.row for step in way.steps if step.move.leg != "index"}
    assert {move.row for move in trades if move.leg != "index"} <= first
    assert distance(inputs, few.rounded.book, full.rounded.book) < way.missing
    if state == "ordinary":
        assert today.report(book).breaches


def test_two_plans_are_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    """Names with two trades and the index future are counted before the second one."""
    today, _, sizes = planned("ordinary", 2)
    free = []

    def counted(asked: RiskDay, *rest: Any) -> Plan:
        free.append(int((~asked.inputs.frozen).sum()))
        return plan_day(asked, *rest)

    monkeypatch.setattr(module, "plan_day", counted)
    plan_few(today, FULL, sizes, CHEAP)
    assert len(free) == 2
    assert free[0] == N
    assert free[1] < MOST


def test_a_name_that_cannot_be_traded_today_stays_out() -> None:
    today, full, sizes = planned("ordinary", 2)
    first = [
        step.move.row
        for step in route(today, full.rounded.book, moves(today.inputs, full.rounded.book)).steps
    ]
    frozen = np.zeros(N, dtype=bool)
    frozen[first[:4]] = True
    today = replace(today, inputs=replace(today.inputs, frozen=frozen))
    assert len(moves(today.inputs, plan_day(today, FULL, sizes, CHEAP).rounded.book)) > MOST
    few = plan_few(today, FULL, sizes, CHEAP)
    trades = [move for move in moves(today.inputs, few.rounded.book) if move.leg != "index"]
    assert len(trades) > 5
    assert not frozen[[move.row for move in trades]].any()


def test_the_number_of_trades_comes_from_the_config() -> None:
    today, _, sizes = planned("ordinary", 0)
    few = plan_few(at_most(today, 9), FULL, sizes, CHEAP)
    trades = moves(today.inputs, few.rounded.book)
    assert 4 < len(trades) <= 9
    assert len(route(at_most(today, 5), few.rounded.book, trades).steps) == 5


def test_a_short_plan_stays_as_it_is(monkeypatch: pytest.MonkeyPatch) -> None:
    today, full, sizes = planned("ordinary", 0)
    calls = []

    def once(*args: object) -> Plan:
        calls.append(args)
        return full

    monkeypatch.setattr(module, "plan_day", once)
    trades = len(moves(today.inputs, full.rounded.book))
    assert plan_few(at_most(today, trades), FULL, sizes, CHEAP) is full
    assert len(calls) == 1


def test_the_last_plan_is_kept_when_few_names_have_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """The names that are free cannot bring the book within its limits alone. What the
    route takes from the longer plan is still allowed."""
    today, full, sizes = planned("ordinary", 0)
    frozen = []

    def fails_later(asked: RiskDay, *_: object) -> Plan:
        frozen.append(int(asked.inputs.frozen.sum()))
        if len(frozen) > 1:
            raise OptimiserError("infeasible")
        return full

    monkeypatch.setattr(module, "plan_day", fails_later)
    assert plan_few(today, FULL, sizes, CHEAP) is full
    assert frozen[0] == 0
    assert len(frozen) == 2
    assert N - MOST <= frozen[1] < N
