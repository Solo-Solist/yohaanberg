"""The way from today's book to the plan when a person makes the trades (README R21; ticket
P4-06): few of them, and in an order that keeps the limits.

A plan keeps its limits once all of it is traded. By hand that takes a while and may stop
half way, so no single trade may take the book over a hard limit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bt.common.logging import get_logger
from bt.portfolio.config import OptimiserConfig
from bt.portfolio.limits import (
    TOLERANCE,
    Limit,
    Plan,
    RiskDay,
    RiskReport,
    blocked,
    called,
    plan_day,
)
from bt.portfolio.optimiser import LotSizes, OptimiserError
from bt.portfolio.problem import Holdings, Inputs
from bt.portfolio.sizing import Exposure

FloatArray = NDArray[np.float64]
Leg = Literal["cash", "futures", "index"]
LEGS: tuple[Leg, ...] = ("cash", "futures", "index")
Urgency = Literal["risk", "normal"]
# What a day is for: a book that starts in cash, the new plan of a week, or only what brings
# a measure back that is over its soft level.
Kind = Literal["build", "rebalance", "risk"]

log = get_logger(__name__)


@dataclass(frozen=True)
class Move:
    """The change of one position from today's book to that of the plan."""

    leg: Leg
    row: int  # name of the risk model, or index column
    now: float
    to: float
    effect: FloatArray  # on the net weight of every name

    @property
    def key(self) -> tuple[Leg, int]:
        return self.leg, self.row

    def on(self, book: Holdings) -> Holdings:
        leg = getattr(book, self.leg).copy()
        leg[self.row] = self.to
        return replace(book, **{self.leg: leg})


@dataclass(frozen=True)
class Step:
    move: Move
    urgency: Urgency
    eases: tuple[Limit, ...]  # what is over its limit before this trade and less so after it
    missing: float  # volatility of what is then still between the book and the plan


@dataclass(frozen=True)
class Route:
    steps: tuple[Step, ...]
    left: tuple[tuple[Move, str], ...]  # with the reason
    missing: float  # as in ``Step``, before the first of them


def _net(inputs: Inputs, book: Holdings) -> FloatArray:
    return np.asarray(book.net + inputs.index_weights @ book.index, dtype=np.float64)


def moves(inputs: Inputs, goal: Holdings) -> list[Move]:
    out = []
    names = np.eye(len(inputs.alpha))
    for leg in LEGS:
        now, to = getattr(inputs.current, leg), getattr(goal, leg)
        weights = inputs.index_weights.T if leg == "index" else names
        for row in np.flatnonzero(np.abs(to - now) > 1e-12):
            effect = weights[row] * (to[row] - now[row])
            out.append(Move(leg, int(row), float(now[row]), float(to[row]), effect))
    return out


def _excess(report: RiskReport) -> float:
    """By how much measures are over their first level, as parts of it. An infinite one (a
    position without volume) must not hide the others."""
    levels = ((limit.value, limit.soft or limit.hard or 1.0) for limit in report.breaches)
    return sum(min(max(value / level - 1.0, 0.0), 100.0) for value, level in levels)


def _eased(before: RiskReport, after: RiskReport) -> tuple[Limit, ...]:
    now = {(limit.name, limit.where): limit.value for limit in after.limits}
    return tuple(
        limit
        for limit in before.breaches
        if now.get((limit.name, limit.where), 0.0) < limit.value - TOLERANCE
    )


def route(day: RiskDay, goal: Holdings, trades: Sequence[Move], kind: Kind = "rebalance") -> Route:
    """``trades`` (some or all of ``moves``) one after another, at most as many as a day
    allows. First those that bring back what is over its soft level, the one that helps
    most in front; then always the one after which the book is closest to the plan. A
    trade that would take a measure over its hard level, or further over it, has to wait.

    A book that is being built is over most of its levels, because they compare it with an
    index. So the second rule holds alone, and it is the plan that has to keep the hard
    levels, not each step on the way; only what is not paid for yet has to wait."""
    inputs, most = day.inputs, day.risk.tickets.max_per_day
    aim = _net(inputs, goal)

    def missing(book: Holdings) -> float:
        return float(inputs.risk.volatility(_net(inputs, book) - aim))

    book, report = inputs.current, day.report(inputs.current)
    left, steps = list(trades), list[Step]()
    urgency: Urgency = "normal" if kind == "build" else "risk"
    free = kind == "build" and not blocked(report, day.report(goal))
    waits: dict[int, str] = {}
    while left and len(steps) < most:
        found: tuple[int, RiskReport] | None = None
        if urgency == "risk":
            tries = [(j, day.report(m.on(book))) for j, m in enumerate(left) if report.breaches]
            tries = [(j, after) for j, after in tries if not blocked(report, after)]
            found = min(tries, key=lambda t: _excess(t[1]), default=None)
            if found is None or _excess(found[1]) >= _excess(report) - TOLERANCE:
                found, urgency = None, "normal"
        if urgency == "normal" and kind != "risk":
            gaps = _net(inputs, book) - aim + np.array([move.effect for move in left])
            for j in map(int, np.argsort(inputs.risk.variance(gaps), kind="stable")):
                after = day.report(left[j].on(book))
                over = [
                    limit
                    for limit in blocked(report, after)
                    if not free or limit.name == "gross_hard"
                ]
                if not over:
                    found = j, after
                    break
                waits[j] = ", ".join(sorted({called(one.name, one.where) for one in over}))
        if found is None:
            break
        waits.clear()
        move, before = left.pop(found[0]), report
        book, report = move.on(book), found[1]
        steps.append(Step(move, urgency, _eased(before, report), missing(book)))

    # The last trades can be halves of pairs whose other half has to wait.
    start = missing(inputs.current)
    first = sum(step.urgency == "risk" for step in steps)
    ends = [start, *(step.missing for step in steps)]
    end = min(range(first, len(ends)), key=lambda k: ends[k])
    rest = "risk_only" if kind == "risk" else "max_per_day"
    return Route(
        tuple(steps[:end]),
        (
            *((step.move, "no_use_alone") for step in steps[end:]),
            *((move, waits.get(j, rest)) for j, move in enumerate(left)),
        ),
        start,
    )


def plan_few(day: RiskDay, exposure: Exposure, sizes: LotSizes, config: OptimiserConfig) -> Plan:
    """``plan_day`` with no more trades than a day allows. The plan is made again for the
    names whose trades come first on the route to the full plan; the others stay as they
    are. So the book is within its soft levels when all is traded, which the first trades
    of a longer list would not give."""
    most = day.risk.tickets.max_per_day
    plan, free = plan_day(day, exposure, sizes, config), len(day.inputs.alpha)
    while free and len(trades := moves(day.inputs, plan.rounded.book)) > most:
        legs = Counter(move.row for move in trades if move.leg != "index")
        room = most - (len(trades) - legs.total())
        steps = route(day, plan.rounded.book, trades).steps
        keep: list[int] = []
        for row in dict.fromkeys(step.move.row for step in steps if step.move.leg != "index"):
            if legs[row] <= room and len(keep) < free - 1:
                keep.append(row)
                room -= legs[row]
        frozen = np.ones(len(day.inputs.alpha), dtype=bool)
        frozen[keep] = False
        free = len(keep)
        inputs = replace(day.inputs, frozen=day.inputs.frozen | frozen)
        try:
            plan = plan_day(replace(day, inputs=inputs), exposure, sizes, config)
        except OptimiserError as error:  # these names alone cannot meet the limits
            log.warning("few_trades_have_no_plan", names=free, error=str(error))
            break
    return plan
