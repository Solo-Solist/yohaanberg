"""The limits table of spec 07 s6.1 (ticket P3-12): each measure of a book against its two
levels, and the day's plan that has to respect them.

Over the soft level: an alert, and the next book must come down. Over the hard level: no
ticket that makes it worse. The measures are worked out from the book itself, not from
the optimiser's own account of it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from bt.common.config import RiskConfig, SoftHard
from bt.portfolio.config import OptimiserConfig
from bt.portfolio.optimiser import LotSizes, Rounded, Solution, optimise, to_lots
from bt.portfolio.problem import NO_GROUP, Holdings, Inputs, is_style, outside_futures
from bt.portfolio.sizing import Exposure
from bt.portfolio.stress import Exit, Market, Shock, hypothetical, leave, margin_utilisation
from bt.risk.replay import Episode, Replay
from bt.risk.scenario_config import ScenarioConfig
from bt.risk.var import Scenarios, VarReport, value_at_risk

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

TOLERANCE = 1e-6  # a book at its limit is not over it

# Limits the optimiser does not have. ``plan_day`` makes the whole book smaller for them.
OUTSIDE = frozenset(
    {
        "var_1d_99",
        "cvar_1d_975",
        "worst_historical_stress",
        "worst_hypothetical_stress",
        "margin_utilisation",
        "margin_after_shock",
        "book_liquidation",
    }
)

# What a limit is called for the trader, and how its values are written.
WORDS: Mapping[str, tuple[str, str]] = {
    "tracking_error_annual": ("tracking error in a year", ".1%"),
    "active_beta_abs_hard": ("beta against the index", ".2f"),
    "gross_hard": ("invested", ".1%"),
    "overlay_gross_hard": ("index futures", ".1%"),
    "single_name_active_abs": ("weight of {} against the index", ".1%"),
    "ex_ante_vol_annual": ("volatility in a year", ".1%"),
    "net_exposure_abs": ("net weight", ".1%"),
    "predicted_beta_abs": ("beta", ".2f"),
    "gross": ("gross weight", ".0%"),
    "single_name_long": ("weight of {}", ".1%"),
    "single_name_short": ("short weight of {}", ".1%"),
    "top10_gross": ("weight of the ten largest", ".0%"),
    "non_fno_gross": ("weight of shares without futures", ".0%"),
    "sector_net_abs": ("net weight of {}", ".1%"),
    "sector_gross": ("gross weight of {}", ".1%"),
    "business_group_net_abs": ("net weight of group {}", ".1%"),
    "business_group_gross": ("gross weight of group {}", ".1%"),
    "style_exposure_abs_std": ("exposure to {}", ".2f"),
    "days_to_liquidate_name": ("days to sell {}", ".1f"),
    "book_liquidation": ("left after the days to sell the book", ".0%"),
    "var_1d_99": ("VaR of a day", ".2%"),
    "cvar_1d_975": ("expected shortfall of a day", ".2%"),
    "worst_historical_stress": ("loss in {}", ".1%"),
    "worst_hypothetical_stress": ("loss in {}", ".1%"),
    "margin_utilisation": ("margin in use", ".0%"),
    "margin_after_shock": ("margin in use after a shock", ".0%"),
    "ssf_mwpl_no_increase_above": ("new futures of {}", ".1%"),
}


def called(name: str, where: str) -> str:
    return WORDS[name][0].format(where)


def written(name: str, value: float) -> str:
    return "without end" if math.isinf(value) else f"{value:{WORDS[name][1]}}"


def in_words(name: str, where: str, value: float, level: float) -> str:
    return f"{called(name, where)} {written(name, value)} (at most {written(name, level)})"


@dataclass(frozen=True)
class Limit:
    name: str  # as in config/risk.yaml
    where: str  # the name, sector, style, business group or scenario; "" for the book
    value: float
    soft: float | None
    hard: float | None

    @property
    def action(self) -> Literal["none", "alert", "block"]:
        if self.hard is not None and self.value > self.hard + TOLERANCE:
            return "block"
        if self.soft is not None and self.value > self.soft + TOLERANCE:
            return "alert"
        return "none"


@dataclass(frozen=True)
class RiskReport:
    var: VarReport
    liquidity_var: float  # one day, 99%, plus the cost of leaving in a dry market
    exit: Exit  # in a normal market
    historical: Mapping[str, Replay]
    hypothetical: Mapping[str, Shock]
    missing: tuple[str, ...]  # scenarios that could not be run: no history or no input
    limits: tuple[Limit, ...]  # every value over its soft level, and the largest of each kind

    @property
    def breaches(self) -> tuple[Limit, ...]:
        return tuple(limit for limit in self.limits if limit.action != "none")


@dataclass(frozen=True)
class RiskDay:
    """What the measures of one day need; ``report`` applies them to a book."""

    inputs: Inputs
    market: Market
    sample: Scenarios
    episodes: Mapping[str, Episode]
    config: ScenarioConfig
    risk: RiskConfig
    symbols: Sequence[object] = ()  # what the limits call the shares; otherwise by their id
    sectors: Sequence[object] = ()  # the same by the number of a sector

    @property
    def names(self) -> Sequence[object]:
        return self.symbols or self.inputs.risk.ids

    @property
    def offset(self) -> FloatArray:
        """What the book is measured against: the benchmark of a long-only book."""
        if self.risk.book_mode != "long_only":
            return np.zeros(len(self.inputs.alpha))
        if self.inputs.benchmark is None:
            raise ValueError("the long-only book needs benchmark weights")
        return self.inputs.benchmark

    def report(self, book: Holdings) -> RiskReport:
        inputs, config, rule = self.inputs, self.config, self.risk.limits.liquidation
        total = book.net - self.offset + inputs.index_weights @ book.index
        var = value_at_risk(self.sample, inputs.risk, total, config.var)
        normal = leave(inputs, book, self.market, rule)
        dry = leave(
            inputs,
            book,
            self.market,
            rule,
            adv_multiple=config.exit.adv_multiple,
            spread_multiple=config.exit.spread_multiple,
        )
        past = {name: episode.run(total) for name, episode in self.episodes.items()}
        shocks = hypothetical(inputs, book, self.offset, dry, self.market, config.hypothetical)
        missing = [e.id for e in config.historical.episodes if e.id not in past]
        missing += [name for name, shock in shocks.items() if shock.missing]
        return RiskReport(
            var,
            var.var + dry.cost + dry.locked,
            normal,
            past,
            shocks,
            tuple(missing),
            tuple(_table(self, book, var, normal, past, shocks)),
        )


def _by_code(codes: IntArray, values: FloatArray) -> tuple[IntArray, FloatArray]:
    groups = np.unique(codes[codes != NO_GROUP])
    return groups, np.array([values[codes == g].sum() for g in groups])


def _table(
    day: RiskDay,
    book: Holdings,
    var: VarReport,
    leaving: Exit,
    past: Mapping[str, Replay],
    shocks: Mapping[str, Shock],
) -> list[Limit]:
    inputs, limits, long_only = day.inputs, day.risk.limits, day.risk.book_mode == "long_only"
    rules = day.risk.long_only
    x = book.net - day.offset
    total = x + inputs.index_weights @ book.index
    rows: list[Limit] = []

    def add(
        name: str,
        values: FloatArray | Sequence[float],
        soft: float | None,
        hard: float | None,
        labels: Sequence[object] = ("",),
    ) -> None:
        array = np.asarray(values, dtype=np.float64)
        for i in np.argsort(-array):
            limit = Limit(name, str(labels[i]), float(array[i]), soft, hard)
            if len(rows) and rows[-1].name == name and limit.action == "none":
                break
            rows.append(limit)

    def both(
        name: str,
        values: FloatArray | Sequence[float],
        level: SoftHard,
        labels: Sequence[object] = ("",),
    ) -> None:
        add(name, values, level.soft, level.hard, labels)

    volatility = float(inputs.risk.volatility(total, annual=True))
    beta = abs(float(inputs.beta @ total))
    names, gross = day.names, np.abs(x)
    overlay = float(np.abs(book.index).sum())
    if long_only:
        both("tracking_error_annual", [volatility], rules.tracking_error_annual)
        add("active_beta_abs_hard", [beta], None, rules.active_beta_abs_hard)
        add("gross_hard", [float(book.net.sum())], None, rules.gross_hard)
        add("overlay_gross_hard", [overlay], None, rules.overlay_gross_hard)
        both("single_name_active_abs", gross, rules.single_name_active_abs, names)
    else:
        both("ex_ante_vol_annual", [volatility], limits.ex_ante_vol_annual)
        both("net_exposure_abs", [abs(float(total.sum()))], limits.net_exposure_abs)
        both("predicted_beta_abs", [beta], limits.predicted_beta_abs)
        both("gross", [float(gross.sum()) + overlay], limits.gross)
        both("single_name_long", np.maximum(x, 0.0), limits.single_name_long, names)
        both("single_name_short", np.maximum(-x, 0.0), limits.single_name_short, names)
        both("top10_gross", [float(np.sort(gross)[-10:].sum())], limits.top10_gross)
        both("non_fno_gross", [float(outside_futures(inputs) @ gross)], limits.non_fno_gross)

    codes = {"sector": inputs.sector, "business_group": inputs.business_group}
    for kind, code in codes.items():
        if code is None:
            continue
        groups, net = _by_code(code, total)
        called = day.sectors if kind == "sector" else ()
        labels = [called[g] if called else g for g in groups]
        both(f"{kind}_net_abs", np.abs(net), getattr(limits, f"{kind}_net_abs"), labels)
        if not long_only:
            sums = _by_code(code, gross)[1]
            both(f"{kind}_gross", sums, getattr(limits, f"{kind}_gross"), labels)
    styles = [k for k, factor in enumerate(inputs.risk.factors) if is_style(factor)]
    both(
        "style_exposure_abs_std",
        np.abs(total @ inputs.risk.exposures[:, styles]),
        limits.style_exposure_abs_std,
        [inputs.risk.factors[k] for k in styles],
    )

    both("days_to_liquidate_name", leaving.days, limits.days_to_liquidate_name, names)
    add("book_liquidation", [leaving.left], 1.0 - limits.liquidation.book_fraction, None)
    both("var_1d_99", [var.var], limits.var_1d_99)
    both("cvar_1d_975", [var.cvar], limits.cvar_1d_975)
    if past:
        lost = [-replayed.pnl for replayed in past.values()]
        both("worst_historical_stress", lost, limits.worst_historical_stress, list(past))
    known = {name: s.loss for name, s in shocks.items() if s.loss is not None}
    both(
        "worst_hypothetical_stress",
        list(known.values()),
        limits.worst_hypothetical_stress,
        list(known),
    )
    both("margin_utilisation", [margin_utilisation(inputs, book)], limits.margin_utilisation)
    add(
        "margin_after_shock",
        [shocks["H4"].detail["margin_utilisation"]],
        None,
        day.config.hypothetical.margin_shock.max_utilisation,
    )
    if day.market.open_interest is not None:
        crowded = day.market.open_interest > limits.ssf_mwpl_no_increase_above
        more = np.abs(book.futures) - np.abs(inputs.current.futures)
        add("ssf_mwpl_no_increase_above", np.where(crowded, more, 0.0), None, 0.0, names)
    return rows


def blocked(before: RiskReport, after: RiskReport) -> tuple[Limit, ...]:
    """Limits over their hard level after the change and not better than before it. Unless
    this is empty, the change must not be traded."""
    held = {(limit.name, limit.where): limit.value for limit in before.limits}
    return tuple(
        limit
        for limit in after.limits
        if limit.action == "block"
        and limit.value > held.get((limit.name, limit.where), 0.0) + TOLERANCE
    )


# ------------------------------------------------------------------------------ the day


@dataclass(frozen=True)
class Plan:
    solution: Solution
    rounded: Rounded
    exposure: Exposure  # the one the book was built with: ``previous`` of the next day
    before: RiskReport
    after: RiskReport
    blocked: tuple[Limit, ...]

    @property
    def may_trade(self) -> bool:
        return not self.blocked and not self.rounded.violations


def plan_day(day: RiskDay, exposure: Exposure, sizes: LotSizes, config: OptimiserConfig) -> Plan:
    """The next book. When it is over the soft level of a limit the optimiser does not
    have, it is built again at a smaller exposure. Futures in names with too much open
    interest can only be reduced, like those of a banned name."""
    fit = day.config.fit
    restricted = day.inputs.restricted
    if day.market.open_interest is not None:
        most = day.risk.limits.ssf_mwpl_no_increase_above
        restricted = restricted | (day.market.open_interest > most)
    for attempt in range(fit.solves):
        inputs = replace(day.inputs, exposure=exposure.total, restricted=restricted)
        solution = optimise(inputs, config, day.risk)
        rounded = to_lots(solution, inputs, sizes, config)
        after = day.report(rounded.book)
        excess = max(
            (
                limit.value / (limit.soft or limit.hard or 1.0)
                for limit in after.breaches
                if limit.name in OUTSIDE
            ),
            default=1.0,
        )
        if excess <= 1.0 or attempt == fit.solves - 1:
            break
        share = max(fit.safety / excess, fit.smallest_step)
        exposure = replace(exposure, limits=exposure.limits * share)
    before = day.report(day.inputs.current)
    return Plan(solution, rounded, exposure, before, after, blocked(before, after))
