"""Baseline portfolios (ticket P2-15): what every strategy report is shown against.

- ``BenchmarkSeries``: the total return of an index, each day's return known from a
  time, served only up to a decision (pitfall P22).
- ``equal_weight_baseline`` and ``momentum_baseline``: target weights built from the
  index members and the prices known at each decision, to be run through the
  vectorised engine with costs like any strategy (each run is a registered trial of a
  baseline hypothesis, ``config/hypotheses/baselines/``).
- ``compare_with_baselines``: the table a report prints.

``BASELINES`` says which of the baselines of the build plan exist and what the others
wait for.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import Field

from bt.common.calendars import TradingCalendar
from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model
from bt.common.errors import DataNotAvailable, LookaheadError
from bt.common.timeutil import ensure_aware, ist_date, ist_datetime, to_utc
from bt.data.portal import DataPortal
from bt.eval import metrics
from bt.eval.vector import Weights

FloatArray = NDArray[np.float64]
Source = Literal["OFFICIAL_TRI", "REPLICATED_PIT"]


# ------------------------------------------------------------------------------ config


class MomentumConfig(ConfigModel):
    lookback_sessions: PositiveInt
    skip_sessions: Annotated[int, Field(ge=0)]
    top_share: Fraction


class BaselinesConfig(ConfigModel):
    rebalance_every_sessions: PositiveInt
    invested: Fraction
    decision_time_ist: dt.time
    momentum: MomentumConfig
    status: Literal["ASSUMPTION", "CONFIRMED"]


def load_baselines(config_dir: Path) -> BaselinesConfig:
    return load_yaml_model(config_dir / "baselines.yaml", BaselinesConfig)


# --------------------------------------------------------------------------- catalogue


@dataclass(frozen=True, slots=True)
class Baseline:
    name: str
    what: str
    built: bool
    waiting_for: str = ""


BASELINES: dict[str, Baseline] = {
    b.name: b
    for b in (
        Baseline(
            "NIFTY50_TR",
            "official Nifty 50 total-return index",
            False,
            "the index's total-return history, which no connector fetches yet",
        ),
        Baseline(
            "NIFTY500_TR",
            "official Nifty 500 total-return index",
            False,
            "the index's total-return history, which no connector fetches yet",
        ),
        Baseline("EQUAL_WEIGHT", "equal weight in the index members known at each rebalance", True),
        Baseline(
            "MOMENTUM_12_1",
            "equal weight in the top share of the members by 12-1 month total return",
            True,
        ),
        Baseline(
            "QUALITY",
            "a simple profitability sort",
            False,
            "fundamentals (P1-13)",
        ),
    )
}


# --------------------------------------------------------------------- benchmark series


@dataclass(frozen=True)
class BenchmarkSeries:
    """Daily total returns of a benchmark. ``known_at[i]`` is when the return of
    ``sessions[i]`` became known; a decision sees the rows known by its own time."""

    name: str
    sessions: tuple[dt.date, ...]
    returns: FloatArray
    known_at: tuple[dt.datetime, ...]
    source: Source

    def __post_init__(self) -> None:
        n = len(self.sessions)
        if n == 0:
            raise ValueError("a benchmark series needs at least one return")
        if self.returns.shape != (n,) or len(self.known_at) != n:
            raise ValueError("sessions, returns and known_at must be equally long")
        if any(a >= b for a, b in zip(self.sessions, self.sessions[1:], strict=False)):
            raise ValueError("sessions must be strictly ascending")
        if not np.isfinite(self.returns).all():
            raise ValueError("benchmark returns must be finite")
        for session, known in zip(self.sessions, self.known_at, strict=True):
            if ist_date(ensure_aware(known)) < session:
                raise LookaheadError(
                    f"{self.name}: the return of {session} is marked as known on "
                    f"{ist_date(known)}, before the session"
                )

    def at(self, decision_ts: dt.datetime) -> BenchmarkSeries:
        """The rows known at ``decision_ts``."""
        clock = to_utc(ensure_aware(decision_ts))
        keep = [i for i, known in enumerate(self.known_at) if to_utc(known) <= clock]
        if not keep:
            raise DataNotAvailable(f"{self.name}: nothing is known at {decision_ts}")
        return BenchmarkSeries(
            self.name,
            tuple(self.sessions[i] for i in keep),
            self.returns[keep],
            tuple(self.known_at[i] for i in keep),
            self.source,
        )

    def aligned(self, sessions: Sequence[dt.date]) -> FloatArray:
        """Returns on exactly ``sessions``; a session the series does not hold is an
        error, never a zero."""
        index = {session: i for i, session in enumerate(self.sessions)}
        absent = [session for session in sessions if session not in index]
        if absent:
            raise DataNotAvailable(
                f"{self.name} has no return for {len(absent)} sessions, first {absent[0]}"
            )
        out: FloatArray = self.returns[[index[session] for session in sessions]]
        return out


def benchmark_from_levels(
    name: str,
    levels: Mapping[dt.date, float],
    known_at: Mapping[dt.date, dt.datetime],
    calendar: TradingCalendar,
    *,
    source: Source = "OFFICIAL_TRI",
) -> BenchmarkSeries:
    """A return series from index levels, one per session. Every session of the
    exchange between the first and the last level must have one: a return across a gap
    would hide the days in between. The first session has no return."""
    if len(levels) < 2:
        raise ValueError("need at least two index levels")
    days = sorted(levels)
    expected = calendar.sessions_in_range(days[0], days[-1])
    if tuple(days) != tuple(expected):
        gaps = sorted(set(expected) ^ set(days))
        raise DataNotAvailable(
            f"{name}: levels do not match the sessions of {calendar.exchange}; "
            f"first difference on {gaps[0]}"
        )
    if any(not levels[day] > 0 for day in days):
        raise ValueError(f"{name}: index levels must be positive")
    absent = [day for day in days[1:] if day not in known_at]
    if absent:
        raise ValueError(f"{name}: no knowledge time for the level of {absent[0]}")
    values = np.array([levels[day] for day in days], dtype=np.float64)
    return BenchmarkSeries(
        name,
        tuple(days[1:]),
        values[1:] / values[:-1] - 1.0,
        tuple(known_at[day] for day in days[1:]),
        source,
    )


# -------------------------------------------------------------------- weights by decision


def universe_schedule(
    portal: DataPortal, index: str, decide_on: Sequence[dt.date], *, decision_time: dt.time
) -> dict[dt.date, list[int]]:
    """The members of ``index`` as known at each decision (announced by then, effective
    on the date). This, and nothing built from a single constituent list, is what a
    baseline or a benchmark may use (pitfall P22)."""
    return {day: portal.at(ist_datetime(day, decision_time)).universe(index) for day in decide_on}


def _to_weights(chosen: Mapping[dt.date, Sequence[int]], invested: float) -> Weights:
    days = tuple(sorted(chosen))
    ids = tuple(sorted({security_id for members in chosen.values() for security_id in members}))
    if not ids:
        raise DataNotAvailable("no decision has a single name to hold")
    column = {security_id: j for j, security_id in enumerate(ids)}
    values = np.zeros((len(days), len(ids)))
    for i, day in enumerate(days):
        members = chosen[day]
        if members:
            values[i, [column[m] for m in members]] = invested / len(members)
    return Weights(days, ids, values)


def equal_weight_baseline(
    portal: DataPortal,
    index: str,
    decide_on: Sequence[dt.date],
    config: BaselinesConfig,
) -> tuple[Weights, dict[dt.date, list[int]]]:
    """Equal weights in the members of ``index`` that traded on the decision session.
    Returns the weights and the universes they were built from."""
    universes = universe_schedule(portal, index, decide_on, decision_time=config.decision_time_ist)
    chosen: dict[dt.date, list[int]] = {}
    for day, members in universes.items():
        view = portal.at(ist_datetime(day, config.decision_time_ist))
        bars = view.bars(members, ["close"], 1)
        traded = {
            security_id
            for security_id, trade_date in zip(
                bars.column("security_id").to_pylist(),
                bars.column("trade_date").to_pylist(),
                strict=True,
            )
            if trade_date == day
        }
        chosen[day] = [m for m in members if m in traded]
    return _to_weights(chosen, config.invested), universes


def momentum_baseline(
    portal: DataPortal,
    index: str,
    decide_on: Sequence[dt.date],
    config: BaselinesConfig,
    calendar: TradingCalendar,
) -> tuple[Weights, dict[dt.date, list[int]]]:
    """Equal weights in the top ``top_share`` of the members by total return from
    ``lookback_sessions`` to ``skip_sessions`` before the decision, on prices adjusted
    with what was known at the decision. A member without a price on both ends is not
    ranked. Ties go to the lower security id."""
    rule = config.momentum
    if rule.skip_sessions >= rule.lookback_sessions:
        raise ValueError("skip_sessions must be shorter than lookback_sessions")
    universes = universe_schedule(portal, index, decide_on, decision_time=config.decision_time_ist)
    chosen: dict[dt.date, list[int]] = {}
    for day, members in universes.items():
        view = portal.at(ist_datetime(day, config.decision_time_ist))
        first = calendar.shift(day, -rule.lookback_sessions)
        last = calendar.shift(day, -rule.skip_sessions)
        bars = view.bars(members, ["close"], rule.lookback_sessions + 1)
        closes: dict[int, dict[dt.date, float]] = {}
        for security_id, trade_date, close in zip(
            bars.column("security_id").to_pylist(),
            bars.column("trade_date").to_pylist(),
            bars.column("close").to_pylist(),
            strict=True,
        ):
            if trade_date in (first, last, day) and close is not None:
                closes.setdefault(security_id, {})[trade_date] = float(close)
        ranked = sorted(
            (
                (-(series[last] / series[first] - 1.0), security_id)
                for security_id, series in closes.items()
                if first in series and last in series and day in series
            ),
        )
        take = math.ceil(rule.top_share * len(ranked)) if ranked else 0
        chosen[day] = sorted(security_id for _, security_id in ranked[:take])
    return _to_weights(chosen, config.invested), universes


# ----------------------------------------------------------------------------- the table


@dataclass(frozen=True, slots=True)
class BaselineRow:
    name: str
    cagr: float
    volatility: float  # annualised
    sharpe: float  # annualised, of the returns as given (excess returns if given so)
    max_drawdown: float
    strategy_active_return: float  # annualised mean of strategy minus baseline
    strategy_ir: float  # information ratio of the strategy against this baseline
    strategy_beta: float
    correlation: float


def compare_with_baselines(
    strategy_net: ArrayLike, baselines: Mapping[str, ArrayLike], *, periods: int = 252
) -> list[BaselineRow]:
    """One row per baseline: the baseline's own numbers and the strategy against it.
    Every series covers the same sessions as the strategy's net returns."""
    strategy = np.asarray(strategy_net, dtype=np.float64)
    rows = []
    for name, values in baselines.items():
        series = np.asarray(values, dtype=np.float64)
        if series.shape != strategy.shape:
            raise ValueError(
                f"baseline {name} has {series.shape} returns, the strategy {strategy.shape}"
            )
        nav = metrics.nav_from_returns(series)
        slope, correlation = metrics.beta(strategy, series)
        rows.append(
            BaselineRow(
                name=name,
                cagr=metrics.cagr(nav, periods),
                volatility=float(series.std(ddof=1)) * math.sqrt(periods),
                sharpe=metrics.sharpe_annualised(series, periods),
                max_drawdown=metrics.drawdown(nav).max_drawdown,
                strategy_active_return=float((strategy - series).mean()) * periods,
                strategy_ir=metrics.information_ratio(strategy, series, periods),
                strategy_beta=slope,
                correlation=correlation,
            )
        )
    return rows
