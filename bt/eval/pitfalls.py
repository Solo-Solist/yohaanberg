"""Backtest pitfalls (spec 08 s7; ticket P2-09).

Two things live here.

``PITFALLS`` lists the 27 pitfalls of the spec with what guards against each one and
what is still missing. ``tests/pitfalls/test_catalogue.py`` holds the list to the tests:
a pitfall is ``enforced`` only if tests marked with its id exist and one of them shows
the guard catching a deliberately broken fixture; a ``waiting`` pitfall may not claim a
test.

The audits take a finished run and look for a pitfall in its output, whatever the engine
did to prevent it. They are step 1 of the validation protocol (spec 08 s8): a run with a
violation is not evidence. An audit restates the rule from the spec and does not call
the code it checks.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from bt.common.calendars import SessionType, TradingCalendar
from bt.common.errors import BTError
from bt.common.rules import MarketRules, Side
from bt.common.timeutil import ist_datetime
from bt.data.adjust.delisting import TerminalEvent
from bt.data.portal import DataPortal
from bt.eval.event.engine import EventResult, MarketData
from bt.eval.prices import PriceSet
from bt.eval.registry import TrialRegistry
from bt.eval.vector import VectorCosts, VectorResult, Weights, vector_backtest

FloatArray = NDArray[np.float64]
Status = Literal["enforced", "partial", "waiting"]
PAISA = Decimal("0.01")
_TOLERANCE = 1e-9


class PitfallError(BTError):
    """A run shows a backtest pitfall; it may not be used as evidence."""


# ---------------------------------------------------------------------- the catalogue


@dataclass(frozen=True, slots=True)
class Pitfall:
    id: str
    title: str
    status: Status
    guard: str  # what prevents or detects it today
    waiting_for: str = ""  # what is missing; required unless enforced

    def __post_init__(self) -> None:
        if (self.status == "enforced") == bool(self.waiting_for):
            raise ValueError(
                f"{self.id}: an enforced pitfall waits for nothing, any other says for what"
            )


_FNO = "the futures and options half of the event engine (P2-05), which needs F&O data"

PITFALLS: dict[str, Pitfall] = {
    p.id: p
    for p in (
        Pitfall(
            "P1",
            "Lookahead in features",
            "enforced",
            "DataPortal serves only rows known at the decision time; future-poisoning test "
            "on 50 decision dates; audit_causal_features on the factor library",
        ),
        Pitfall(
            "P2",
            "Lookahead via timestamps",
            "enforced",
            "every row gets a knowledge time; a row from the future raises LookaheadError",
        ),
        Pitfall(
            "P3",
            "Same-bar execution",
            "enforced",
            "orders cannot fill on their decision session; delay 0 only as a labelled "
            "diagnostic of the vectorised engine; audit of fill dates",
        ),
        Pitfall(
            "P4",
            "Survivorship bias",
            "enforced",
            "survivorship_audit over the universes of a run; point-in-time universe from "
            "membership intervals",
        ),
        Pitfall(
            "P5",
            "Delisting returns dropped",
            "enforced",
            "both engines pay a held delisting out at its terminal value; audit of holdings "
            "that outlive their security",
        ),
        Pitfall(
            "P6",
            "Universe and index lookahead",
            "partial",
            "index membership by announcement time and effective date",
            "the F&O eligibility list, which no dataset holds yet",
        ),
        Pitfall(
            "P7",
            "Restatements and fundamentals that are not point-in-time",
            "waiting",
            "the portal refuses fundamentals outright",
            "fundamentals with filing times (P1-13)",
        ),
        Pitfall(
            "P8",
            "Reporting lag",
            "waiting",
            "the portal refuses fundamentals outright",
            "fundamentals (P1-13); the default lags are UNVERIFIED for Indian filings",
        ),
        Pitfall(
            "P9",
            "Corporate-action errors",
            "partial",
            "buy-and-hold through a split, bonus and dividend agrees between the returns "
            "engine and both backtest engines; data-quality check Q06 sends large moves "
            "without a corporate action to review",
            "a vendor total-return series to compare with",
        ),
        Pitfall(
            "P10",
            "Stale prices",
            "partial",
            "no fill without trades; stale holdings are listed per day; audit counts fills "
            "on sessions without volume",
            "settlement-price marks of illiquid options (" + _FNO + ")",
        ),
        Pitfall(
            "P11",
            "Circuit-limit fills",
            "enforced",
            "a one-price session fills nothing on the locked side; audit of fills against the bars",
        ),
        Pitfall(
            "P12",
            "Settlement",
            "enforced",
            "three cash buckets, dated settlement cycles; audit of the buckets against the fills",
        ),
        Pitfall(
            "P13",
            "Margin ignored",
            "partial",
            "dated margin rates in the rules registry, the expiry-day margin from 2024-11-20",
            _FNO + ", and a source of SPAN margins",
        ),
        Pitfall(
            "P14",
            "Lot size and contract specification",
            "partial",
            "lot sizes by contract and date in the rules registry",
            _FNO,
        ),
        Pitfall(
            "P15",
            "Expiry handling",
            "partial",
            "dated rules for physical settlement and for tax on exercise",
            _FNO,
        ),
        Pitfall(
            "P16",
            "Zero or missing costs",
            "enforced",
            "no trade is free in the cost model; a run without costs is not promotable; "
            "audit of every fill",
        ),
        Pitfall(
            "P17",
            "Charges regime",
            "enforced",
            "charges come from the dated rules registry; fixture trades on both sides of "
            "each change",
        ),
        Pitfall(
            "P18",
            "Short-sale feasibility",
            "enforced",
            "the event engine and the ledger refuse a short share position; the vectorised "
            "engine refuses negative weights without a short segment",
        ),
        Pitfall(
            "P19",
            "Rebalancing timing luck",
            "enforced",
            "audit_rebalance_offsets over every offset of the rebalance cycle",
        ),
        Pitfall(
            "P20",
            "Normalisation leakage",
            "enforced",
            "factor preprocessing sees one date at a time; audit_cross_sectional poisons "
            "the other dates; anything fitted through time carries a FitRecord that "
            "check_fit holds to the end of the training data",
        ),
        Pitfall(
            "P21",
            "Cross-validation leakage",
            "enforced",
            "purged and embargoed splits; check_no_leak on every split; labels carry the "
            "session they are known at (bt.signals.targets), skip day included",
        ),
        Pitfall(
            "P22",
            "Benchmark lookahead",
            "partial",
            "baselines take their constituents from the point-in-time membership "
            "(audit_benchmark_universes); a benchmark series serves a decision only the "
            "returns known by then",
            "official index total-return history, which no connector fetches yet",
        ),
        Pitfall(
            "P23",
            "Calendar errors",
            "enforced",
            "the event engine refuses data on a closed day; decision times carry the IST "
            "zone; audit of sessions and fill dates",
        ),
        Pitfall(
            "P24",
            "Outliers",
            "enforced",
            "winsorisation per date inside factor preprocessing (audit_cross_sectional); "
            "outlier_sensitivity reports a run with and without its extreme days",
        ),
        Pitfall(
            "P25",
            "Data snooping and unreported trials",
            "enforced",
            "both engines refuse to run without the trial registry and log every run",
        ),
        Pitfall(
            "P26",
            "Price adjustment mismatch",
            "partial",
            "parity of the event engine (unadjusted prices and events) with the vectorised "
            "engine (total-return prices)",
            "the 1 bp limit after a dividend: the event engine keeps the cash, adjusted "
            "prices reinvest it, so the engines differ by up to 2 bp a day from then on",
        ),
        Pitfall(
            "P27",
            "Unrealistic volume and capacity",
            "enforced",
            "fills are capped at a share of the session volume; audit with the distribution",
        ),
    )
}


# ------------------------------------------------------------------- what an audit says


@dataclass(frozen=True, slots=True)
class Violation:
    pitfall: str
    subject: str  # the fill, day or security it was found on
    detail: str


@dataclass(frozen=True)
class RunAudit:
    violations: tuple[Violation, ...]
    notes: dict[str, Any] = field(default_factory=dict)  # reported, not judged

    @property
    def passed(self) -> bool:
        return not self.violations

    def of(self, pitfall: str) -> tuple[Violation, ...]:
        return tuple(v for v in self.violations if v.pitfall == pitfall)

    @property
    def pitfalls(self) -> tuple[str, ...]:
        return tuple(sorted({v.pitfall for v in self.violations}, key=lambda p: int(p[1:])))

    def raise_if_failed(self) -> None:
        if self.violations:
            first = self.violations[0]
            raise PitfallError(
                f"{len(self.violations)} pitfall violations ({', '.join(self.pitfalls)}); "
                f"first: {first.pitfall} on {first.subject}: {first.detail}"
            )


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    array = np.asarray(values, dtype=np.float64)
    return {
        "p50": float(np.quantile(array, 0.5)),
        "p90": float(np.quantile(array, 0.9)),
        "p99": float(np.quantile(array, 0.99)),
        "max": float(array.max()),
    }


def _annualised_sharpe(series: FloatArray, periods: int) -> float:
    """NaN for a series that does not vary: the ratio is not defined."""
    if np.ptp(series) == 0:
        return math.nan
    return float(series.mean() / series.std(ddof=1)) * math.sqrt(periods)


# ---------------------------------------------------------------- the event engine's run


def stale_days(market: MarketData, *, unchanged_sessions: int = 3) -> dict[dt.date, frozenset[int]]:
    """P10: per session, the securities whose bar shows no trade, or whose close has now
    stood unchanged for ``unchanged_sessions`` sessions in a row."""
    if unchanged_sessions < 2:
        raise ValueError("unchanged_sessions must be at least 2")
    run_length: dict[int, tuple[Decimal, int]] = {}
    flagged: dict[dt.date, frozenset[int]] = {}
    for session in market.sessions:
        today = set()
        for security_id, bar in market.bars(session).items():
            last = run_length.get(security_id)
            length = last[1] + 1 if last is not None and last[0] == bar.close else 1
            run_length[security_id] = (bar.close, length)
            if bar.volume <= 0 or length >= unchanged_sessions:
                today.add(security_id)
        if today:
            flagged[session] = frozenset(today)
    return flagged


def _last_bar_session(market: MarketData, security_id: int) -> dt.date | None:
    for session in reversed(market.sessions):
        if security_id in market.bars(session):
            return session
    return None


def _settlement_violations(
    result: EventResult,
    calendar: TradingCalendar,
    rules: MarketRules,
    t1_from: Mapping[int, dt.date],
) -> list[Violation]:
    """P12: money of a purchase stays blocked, and proceeds of a sale stay unsettled,
    from the trade date until the settlement date of the cycle in force that day."""
    multiplier = Decimal(str(result.diagnostics.get("cost_multiplier", "1")))
    blocked: dict[dt.date, Decimal] = defaultdict(Decimal)
    owed: dict[dt.date, Decimal] = defaultdict(Decimal)
    sessions = result.sessions
    number = {session: i for i, session in enumerate(sessions)}
    for fill in result.fills:
        start = number.get(fill.session)
        if start is None:
            continue  # not a day of the run; P23 reports it
        cycle = rules.settlement_cycle("CASH", fill.session, t1_from=t1_from.get(fill.security_id))
        settles = calendar.shift(fill.session, cycle.value)
        value = (fill.price * fill.quantity).quantize(PAISA)
        costs = (fill.costs.total * multiplier).quantize(PAISA)
        for session in sessions[start:]:
            if session >= settles:
                break
            if fill.side is Side.BUY:
                blocked[session] += value
            else:
                owed[session] += value - costs
    found = []
    for day in result.days:
        if day.blocked != blocked[day.session]:
            found.append(
                Violation(
                    "P12",
                    f"day {day.session}",
                    f"blocked cash is {day.blocked}; purchases not yet settled come to "
                    f"{blocked[day.session]}",
                )
            )
        if day.unsettled < owed[day.session]:
            found.append(
                Violation(
                    "P12",
                    f"day {day.session}",
                    f"unsettled cash is {day.unsettled}; sales not yet settled come to "
                    f"{owed[day.session]}",
                )
            )
    return found


def audit_event_run(
    result: EventResult,
    market: MarketData,
    calendar: TradingCalendar,
    *,
    max_participation: float = 0.05,
    rules: MarketRules | None = None,
    t1_from: Mapping[int, dt.date] | None = None,
    terminal: Mapping[int, TerminalEvent] | None = None,
    presumed_after_days: int = 180,
    unchanged_sessions: int = 3,
) -> RunAudit:
    """Look for pitfalls P3, P5, P10, P11, P12, P16, P23 and P27 in a finished run.

    ``market`` is the data the audit believes, normally the data the run used.
    ``max_participation`` is the cap the run may not exceed, as a share of a session's
    volume per security. With ``rules`` the cash buckets are checked against the
    settlement cycles (P12). With ``terminal`` each delisting payout must equal the value
    in that table. A security held with no bar for more than ``presumed_after_days``
    calendar days up to the end of the data, and never paid out, is a dropped delisting.
    """
    found: list[Violation] = []
    stale = stale_days(market, unchanged_sessions=unchanged_sessions)
    traded: dict[tuple[dt.date, int], int] = defaultdict(int)
    participation: list[float] = []
    on_unchanged = on_special = 0

    for fill in result.fills:
        subject = f"fill {fill.order_id} on {fill.session}"
        # P3
        if fill.session <= fill.decided_on:
            found.append(
                Violation("P3", subject, f"filled on or before its decision of {fill.decided_on}")
            )
        # P23
        if not calendar.is_session(fill.session):
            found.append(Violation("P23", subject, "the exchange was closed that day"))
        elif calendar.session_type(fill.session) is not SessionType.REGULAR:
            on_special += 1
        # P16, explicit
        if fill.costs.total <= 0:
            found.append(Violation("P16", subject, "no explicit costs"))
        bar = market.bars(fill.session).get(fill.security_id)
        # P10
        if bar is None or bar.volume <= 0:
            found.append(Violation("P10", subject, "the security did not trade that session"))
            continue
        if fill.security_id in stale.get(fill.session, ()):
            on_unchanged += 1
        # P11
        if bar.high == bar.low:
            buying = fill.side is Side.BUY
            if (buying and bar.close > bar.prev_close) or (
                not buying and bar.close < bar.prev_close
            ):
                found.append(
                    Violation("P11", subject, "filled against a session locked at one price")
                )
        # P16, implicit
        estimate = market.liquidity(fill.session).get(fill.security_id)
        if estimate is None:
            found.append(Violation("P16", subject, "filled without a liquidity estimate"))
        elif fill.style != "LIMIT":
            against = float(fill.price / fill.reference_price) - 1.0
            paid = against if fill.side is Side.BUY else -against
            if paid + _TOLERANCE < estimate.half_spread:
                found.append(
                    Violation(
                        "P16",
                        subject,
                        f"price is {paid * 1e4:.2f} bp from the reference, below the "
                        f"half-spread of {estimate.half_spread * 1e4:.2f} bp",
                    )
                )
        traded[(fill.session, fill.security_id)] += fill.quantity

    # P27
    for (session, security_id), quantity in sorted(traded.items()):
        share = quantity / market.bars(session)[security_id].volume
        participation.append(share)
        if share > max_participation + _TOLERANCE:
            found.append(
                Violation(
                    "P27",
                    f"security {security_id} on {session}",
                    f"fills are {share:.1%} of the session volume; the cap is "
                    f"{max_participation:.1%}",
                )
            )

    # P16 and P23, by day
    fill_days = {fill.session for fill in result.fills}
    for day in result.days:
        if not calendar.is_session(day.session):
            found.append(Violation("P23", f"day {day.session}", "the exchange was closed"))
        if day.session in fill_days and day.costs <= 0:
            found.append(Violation("P16", f"day {day.session}", "fills and no costs charged"))

    # P5
    paid_out = {payout.security_id for payout in result.payouts}
    for payout in result.payouts:
        subject = f"security {payout.security_id} on {payout.session}"
        if terminal is None:
            continue
        ending = terminal.get(payout.security_id)
        if ending is None:
            found.append(Violation("P5", subject, "paid out with no terminal value on record"))
        elif payout.value_per_share != ending.value_per_share:
            found.append(
                Violation(
                    "P5",
                    subject,
                    f"paid {payout.value_per_share} a share; the delisting value is "
                    f"{ending.value_per_share}",
                )
            )
    stale_at_end = []
    if result.days:
        data_end = market.sessions[-1]
        for security_id in result.days[-1].stale:
            last = _last_bar_session(market, security_id)
            if last is None or security_id in paid_out:
                continue
            if (data_end - last).days > presumed_after_days:
                found.append(
                    Violation(
                        "P5",
                        f"security {security_id}",
                        f"held to the end of the run at its close of {last}, its last "
                        "trade, with no terminal value",
                    )
                )
            else:
                stale_at_end.append(security_id)

    # P12
    if rules is not None:
        found.extend(_settlement_violations(result, calendar, rules, t1_from or {}))

    notes: dict[str, Any] = {
        "fills": len(result.fills),
        "participation": _quantiles(participation),
        "fills_on_stale_price_days": on_unchanged,
        "fills_on_special_sessions": on_special,
        "stale_security_days": sum(len(ids) for ids in stale.values()),
        "stale_position_days": sum(len(day.stale) for day in result.days),
        "stale_at_end": stale_at_end,
        "delistings": len(result.payouts),
        "delisting_pnl": str(sum((p.pnl for p in result.payouts), Decimal(0))),
    }
    return RunAudit(tuple(found), notes)


# ------------------------------------------------------------ the vectorised engine's run


def audit_sessions(sessions: Sequence[dt.date], calendar: TradingCalendar) -> list[Violation]:
    """P23: every date of a panel or a run is a session of the exchange."""
    return [
        Violation("P23", f"day {day}", "the exchange was closed")
        for day in sessions
        if not calendar.is_session(day)
    ]


def audit_vector_run(result: VectorResult, calendar: TradingCalendar) -> RunAudit:
    """Look for pitfalls P3, P16, P23 and P27 in a run of the vectorised engine."""
    found = audit_sessions(result.sessions, calendar)
    diagnostics = result.diagnostics
    if diagnostics["delay_days"] < 1:
        found.append(Violation("P3", "run", "trades at the close the decision was made on"))
    if diagnostics["costs"] is None:
        found.append(Violation("P16", "run", "no cost model"))
    else:
        paid = result.cost_explicit + result.cost_implicit
        for i in np.flatnonzero((result.turnover > 0) & ~(paid > 0)):
            found.append(
                Violation("P16", f"day {result.sessions[i]}", "turnover and no costs charged")
            )
    over = int(diagnostics["trades_over_participation_flag"])
    if over:
        found.append(
            Violation(
                "P27",
                "run",
                f"{over} trades above the participation flag; the largest is "
                f"{diagnostics['max_participation']:.1%} of a day's traded value",
            )
        )
    notes = {
        "max_participation": diagnostics["max_participation"],
        "decisions_dropped": diagnostics["decisions_dropped"],
    }
    return RunAudit(tuple(found), notes)


def execution_lag_sensitivity(
    weights: Weights,
    prices: PriceSet,
    *,
    hypothesis_id: str,
    costs: VectorCosts | None = None,
    registry: TrialRegistry | None = None,
) -> dict[str, float]:
    """P3: the total net return of one set of decisions traded at the decision close
    (same bar, not achievable) and at the next session's open, VWAP and close.

    A result that lives on the first line and dies on the others was made by same-bar
    execution. Every run is logged as a diagnostic trial and counts as a trial.
    """
    variants: list[tuple[str, Literal["open", "vwap", "close"], int]] = [("close_t", "close", 0)]
    if prices.open is not None:
        variants.append(("open_t+1", "open", 1))
    if prices.vwap is not None:
        variants.append(("vwap_t+1", "vwap", 1))
    variants.append(("close_t+1", "close", 1))
    out = {}
    for label, exec_px, delay in variants:
        run = vector_backtest(
            weights,
            prices,
            hypothesis_id=hypothesis_id,
            exec_px=exec_px,
            delay_days=delay,
            costs=costs,
            diagnostic=True,
            registry=registry,
        )
        out[label] = float(np.prod(1.0 + run.returns_net) - 1.0)
    return out


# -------------------------------------------------------------------------- survivorship


@dataclass(frozen=True)
class SurvivorshipAudit:
    later_delisted: dict[int, int]  # year -> names of that year's universes delisted later
    exchange_delistings: int  # delistings after the first universe date
    violations: tuple[Violation, ...]

    @property
    def passed(self) -> bool:
        return not self.violations


def survivorship_audit(
    universes: Mapping[dt.date, Collection[int]], delisted: Mapping[int, dt.date]
) -> SurvivorshipAudit:
    """P4: count, per year, the universe members that were delisted afterwards.

    ``universes`` are the universes a run used, by decision date. ``delisted`` maps each
    security the exchange delisted to its delisting date. Where the exchange shows
    delistings after the first universe date and no universe ever held one of those
    names, the universes were built from the survivors.
    """
    if not universes:
        raise ValueError("no universe to audit")
    by_year: dict[int, set[int]] = defaultdict(set)
    for day, members in universes.items():
        by_year[day.year].update(
            security_id for security_id in members if delisted.get(security_id, day) > day
        )
    counts = {year: len(names) for year, names in sorted(by_year.items())}
    first = min(universes)
    gone = sum(1 for day in delisted.values() if day > first)
    violations: tuple[Violation, ...] = ()
    if gone and not any(counts.values()):
        violations = (
            Violation(
                "P4",
                f"universes {first}..{max(universes)}",
                f"the exchange delisted {gone} securities after {first} and no universe "
                "ever held one of them",
            ),
        )
    return SurvivorshipAudit(counts, gone, violations)


# ------------------------------------------------------------------- benchmark lookahead


def audit_benchmark_universes(
    universes: Mapping[dt.date, Collection[int]],
    portal: DataPortal,
    index: str,
    *,
    decision_time: dt.time = dt.time(20, 0),
) -> list[Violation]:
    """P22: the constituents a benchmark or a baseline used on each date must be the
    members of ``index`` as known at that date's decision. A benchmark built by
    carrying today's constituents back through history fails on every date on which
    the index looked different."""
    found = []
    for day in sorted(universes):
        known = set(portal.at(ist_datetime(day, decision_time)).universe(index))
        used = set(universes[day])
        if used != known:
            early, absent = sorted(used - known), sorted(known - used)
            found.append(
                Violation(
                    "P22",
                    f"{index} on {day}",
                    f"{len(early)} names used that were not members as known then "
                    f"{early[:5]}, {len(absent)} members left out {absent[:5]}",
                )
            )
    return found


# -------------------------------------------------------------------- rebalance offsets


def offset_schedules(sessions: Sequence[dt.date], every: int) -> dict[int, tuple[dt.date, ...]]:
    """P19: the decision dates of each of the ``every`` offsets of a rebalance cycle."""
    if every < 1:
        raise ValueError("every must be at least 1")
    return {offset: tuple(sessions[offset::every]) for offset in range(every)}


@dataclass(frozen=True)
class OffsetAudit:
    sharpe: dict[int, float]  # annualised net Sharpe ratio by offset; NaN if undefined
    excepted: dict[int, str]
    violations: tuple[Violation, ...]

    @property
    def passed(self) -> bool:
        return not self.violations


def audit_rebalance_offsets(
    net_returns: Mapping[int, ArrayLike],
    *,
    periods: int = 252,
    exceptions: Mapping[int, str] | None = None,
) -> OffsetAudit:
    """P19, gate G7(d): every rebalance offset must earn a positive net Sharpe ratio.

    ``exceptions`` holds the written reason for an offset that is accepted anyway; an
    empty reason is not one.
    """
    if not net_returns:
        raise ValueError("no offsets to audit")
    reasons = dict(exceptions or {})
    sharpe: dict[int, float] = {}
    excepted: dict[int, str] = {}
    found = []
    for offset in sorted(net_returns):
        values = np.asarray(net_returns[offset], dtype=np.float64)
        if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
            raise ValueError(f"offset {offset}: returns must be a finite series")
        ratio = _annualised_sharpe(values, periods)
        sharpe[offset] = ratio
        if ratio > 0:
            continue
        if reasons.get(offset, "").strip():
            excepted[offset] = reasons[offset]
            continue
        found.append(
            Violation(
                "P19",
                f"offset {offset}",
                f"net Sharpe ratio {ratio:.2f} is not positive and no exception is written",
            )
        )
    return OffsetAudit(sharpe, excepted, tuple(found))


# ------------------------------------------------------------------ normalisation leakage


def audit_cross_sectional(
    transform: Callable[[FloatArray], FloatArray],
    panel: FloatArray,
    *,
    samples: int = 20,
    seed: int = 0,
) -> list[Violation]:
    """P20 (and the winsorisation half of P24): a transform of a ``(dates, names)``
    panel may use, for each date, that date's row only.

    For ``samples`` dates, every other row is replaced by noise and the panel is
    transformed again; the sampled row of the output must come out identical. A scaler
    or winsoriser with thresholds pooled over dates fails.
    """
    if panel.ndim != 2 or len(panel) < 2:
        raise ValueError("the panel needs at least two dates")
    base = transform(panel)
    if base.shape != panel.shape:
        raise ValueError("the transform must keep the shape of the panel")
    rng = np.random.default_rng(seed)
    finite = panel[np.isfinite(panel)]
    spread = float(finite.std()) if finite.size else 1.0
    rows = sorted(rng.choice(len(panel), size=min(samples, len(panel)), replace=False).tolist())
    found = []
    for row in rows:
        poisoned = rng.normal(0.0, 10.0 * (spread or 1.0), size=panel.shape)
        poisoned[row] = panel[row]
        again = transform(poisoned)
        if not np.array_equal(again[row], base[row], equal_nan=True):
            found.append(
                Violation("P20", f"row {row}", "the output changes when other dates change")
            )
    return found


def audit_causal_features(
    compute: Callable[[int], Mapping[str, FloatArray]],
    rows: int,
    *,
    samples: int = 8,
    seed: int = 0,
    shortest: int = 2,
    tolerance: float = 0.0,
) -> list[Violation]:
    """P1: a feature of row ``t`` may use rows up to ``t`` only.

    ``compute(n)`` builds the features from the first ``n`` rows of the inputs and
    returns arrays with one row per input row. For ``samples`` cut points, what the full
    inputs give for the first ``n`` rows must equal what the inputs give when the later
    rows do not exist. A feature that reads a later row, or a statistic of the whole
    sample, fails. ``tolerance`` (relative and absolute) allows for arithmetic that
    depends on the length of the input.
    """
    if rows <= shortest:
        raise ValueError("the inputs need more rows than the shortest cut")
    full = compute(rows)
    for name, values in full.items():
        if len(values) != rows:
            raise ValueError(f"{name}: the feature must have one row per input row")
    rng = np.random.default_rng(seed)
    pool = np.arange(shortest, rows)
    cuts = sorted(rng.choice(pool, size=min(samples, len(pool)), replace=False).tolist())
    found = []
    for cut in cuts:
        early = compute(cut)
        if set(early) != set(full):
            raise ValueError("the features computed must not depend on the number of rows")
        for name in sorted(full):
            then, now = np.asarray(early[name]), np.asarray(full[name])[:cut]
            if then.shape != now.shape:
                raise ValueError(f"{name}: the feature must have one row per input row")
            same = (
                np.array_equal(then, now, equal_nan=True)
                if tolerance == 0.0
                else np.allclose(then, now, rtol=tolerance, atol=tolerance, equal_nan=True)
            )
            if not same:
                changed = ~((then == now) | (np.isnan(then) & np.isnan(now)))
                row = int(np.argwhere(changed.reshape(cut, -1).any(axis=1))[0, 0])
                found.append(
                    Violation(
                        "P1",
                        name,
                        f"row {row} changes when the rows from {cut} on are added",
                    )
                )
    return found


# ------------------------------------------------------------------------------ outliers


@dataclass(frozen=True, slots=True)
class OutlierReport:
    observations: int
    removed_each_side: int
    mean_all: float
    mean_trimmed: float
    sharpe_all: float  # annualised; NaN if undefined
    sharpe_trimmed: float
    top_share_of_gain: float  # the best days' part of the summed return; NaN if that is <= 0

    @property
    def depends_on_extremes(self) -> bool:
        """The run earns money only with its extreme days in."""
        return self.mean_all > 0 >= self.mean_trimmed


def outlier_sensitivity(
    returns: ArrayLike, *, share: float = 0.01, periods: int = 252
) -> OutlierReport:
    """P24: a run's result with and without the top and bottom ``share`` of its days."""
    values = np.asarray(returns, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("returns must be a finite series")
    if not 0 < share < 0.5:
        raise ValueError("share must be between 0 and 0.5")
    cut = max(1, math.ceil(share * len(values)))
    if len(values) < 2 * cut + 2:
        raise ValueError("too few returns to remove the extremes from")
    ordered = np.sort(values)
    trimmed = ordered[cut:-cut]

    total = float(values.sum())
    return OutlierReport(
        observations=len(values),
        removed_each_side=cut,
        mean_all=float(values.mean()),
        mean_trimmed=float(trimmed.mean()),
        sharpe_all=_annualised_sharpe(values, periods),
        sharpe_trimmed=_annualised_sharpe(trimmed, periods),
        top_share_of_gain=float(ordered[-cut:].sum()) / total if total > 0 else math.nan,
    )
