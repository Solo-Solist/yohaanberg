"""E2: shares only, measured against the Nifty 500 (spec 07 s3.4 and s6.1; README R21;
ticket P4-03).

``prepare`` works out once what all books of an evening have in common: the signal, the risk
model, and what is known of each share for the next session. ``decide`` makes the tickets of
one book from it. Neither reads anything but its arguments, so a backtest and the evening run
decide the same on the same data.

The first session of a week gets the tickets of a full plan, the other days only those that
bring a measure back that is over its soft level. A book that is too far from the index in
beta, as one in cash is, gets those of a full plan every day.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Collection, Mapping
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from pydantic import Field, PositiveInt, model_validator

from bt.common.config import ConfigModel, RiskConfig, load_config, load_yaml_model
from bt.common.errors import BTError
from bt.common.rules.models import Segment, Side, TickKind
from bt.common.rules.registry import MarketRules
from bt.common.timeutil import ist_datetime
from bt.costs.config import OTHER_BUCKET
from bt.costs.model import CostModel
from bt.data.master.identifiers import Attr
from bt.data.portal import PortalView
from bt.eval.prices import (
    BAR_FIELDS,
    PriceSet,
    forward_fill,
    previous_month_last,
    price_set_from_bars,
)
from bt.factors.price_volume import PRICE_VOLUME, FloatArray
from bt.live.tickets import MARKET_CLOSE, Instrument, LeftOut, Listed, Sheet, make_sheet
from bt.portfolio.config import OptimiserConfig, load_optimiser
from bt.portfolio.limits import Plan, RiskDay, RiskReport, plan_day
from bt.portfolio.problem import Costs, Holdings, Inputs, aim_alpha, trade_costs
from bt.portfolio.route import Kind, plan_few
from bt.portfolio.sizing import Exposure, size_book
from bt.portfolio.stress import Market, locked_share
from bt.risk.exposures import build_exposures
from bt.risk.factor_returns import factor_returns
from bt.risk.model import SESSIONS_PER_YEAR, Snapshot, snapshots
from bt.risk.model_config import RiskModelConfig, load_risk_model
from bt.risk.replay import Episode, episodes
from bt.risk.scenario_config import ScenarioConfig, load_scenarios
from bt.risk.var import Scenarios, filter_history, scenarios, value_at_risk
from bt.signals.core import Signals, SignalsConfig, work_out
from bt.signals.panels import BROAD, STAGES, Panels, PanelsConfig, read_panels

ID = "E2"
HORIZON = 21  # of the expected return that the plan is made with
RECENT = 63  # sessions of prices for the liquidity of a share and the tick size
USUAL_BAND = 0.2  # of a share without a future, where the file of the bands is missing
WHOLE = 5.0  # turnover that no plan reaches: for a book that is being built

Reason = Annotated[str, Field(min_length=1)]


class NoSignal(BTError):
    """There is nothing to decide on yet."""


class E2Config(ConfigModel):
    version: Annotated[str, Field(min_length=1)]
    admitted: dict[str, Reason]
    demoted: dict[str, Reason]
    gamma_trade: Annotated[float, Field(gt=0)]
    market_premium: Annotated[float, Field(ge=0, lt=0.2)]
    information_ratio: Annotated[float, Field(gt=0)]
    history_sessions: PositiveInt
    paper_capital_inr: PositiveInt
    broker_book: Annotated[str, Field(min_length=1)] | None

    @model_validator(mode="after")
    def _known(self) -> Self:
        for names, tier in ((self.admitted, "CAND"), (self.demoted, "CORE")):
            tiers = {name: PRICE_VOLUME[name].tier for name in names if name in PRICE_VOLUME}
            if wrong := sorted(name for name in names if tiers.get(name) != tier):
                raise ValueError(f"no {tier} factor: {wrong}")
        if self.broker_book == self.paper_book:
            raise ValueError(f"{self.broker_book} is the name of the paper book")
        return self

    @property
    def factors(self) -> tuple[str, ...]:
        """Those that may get a weight."""
        core = {name for name, factor in PRICE_VOLUME.items() if factor.tier == "CORE"}
        chosen = core - self.demoted.keys() | self.admitted.keys()
        return tuple(name for name in PRICE_VOLUME if name in chosen)

    @property
    def paper_book(self) -> str:
        """A new version starts a record of its own."""
        return f"{ID}-paper-{self.version}"


@dataclass(frozen=True)
class Settings:
    strategy: E2Config
    panels: PanelsConfig
    signals: SignalsConfig
    model: RiskModelConfig
    scenarios: ScenarioConfig
    optimiser: OptimiserConfig
    risk: RiskConfig
    rules: MarketRules
    costs: CostModel

    @classmethod
    def load(cls, config_dir: Path) -> Settings:
        strategy = load_yaml_model(config_dir / "strategies" / f"{ID}.yaml", E2Config)
        return cls(
            strategy,
            PanelsConfig.load(config_dir),
            SignalsConfig.load(config_dir),
            load_risk_model(config_dir),
            load_scenarios(config_dir),
            load_optimiser(config_dir).model_copy(update={"gamma_trade": strategy.gamma_trade}),
            load_config(config_dir).risk.model_copy(update={"book_mode": "long_only"}),
            MarketRules.from_config(config_dir),
            CostModel.from_config(config_dir),
        )


# ---------------------------------------------------------------------- the next session


@dataclass(frozen=True)
class Outlook:
    """What is known on the evening of ``session``. Arrays have one entry for each share of
    ``inputs.risk``."""

    session: dt.date
    following: dt.date
    at: dt.datetime
    signals: Signals
    benchmark: Mapping[dt.date, float]  # its value at each close, on any scale
    inputs: Inputs  # for a book of one rupee that holds nothing
    market: Market
    sample: Scenarios
    episodes: Mapping[str, Episode]
    returns: FloatArray  # daily ones of the last sessions, oldest first
    price: FloatArray  # the last close
    volatility: FloatArray  # daily, of the last month
    expected: FloatArray  # return over ``HORIZON`` beyond that of the market
    shares: Mapping[int, Instrument]
    waits: Mapping[int, str]  # why a share does not trade in the next session
    unexplained: frozenset[int]  # shares with a change of the price that nobody has explained
    symbols: Mapping[int, str]  # of every share there ever was


def liquidity(view: PortalView, ids: Collection[int], sessions: int, config: Settings) -> PriceSet:
    """The last ``sessions`` and the next one, with what each trade would have cost."""
    bars = view.bars(sorted(ids), BAR_FIELDS, sessions)
    days = (*view.sessions()[-sessions:], view.following)
    return price_set_from_bars(bars, days, cost_model=config.costs, rules=config.rules)


def _holding(view: PortalView, attr: Attr) -> dict[int, str]:
    """What holds in the next session."""
    after = view.following
    return {row.security_id: row.value for row in view.facts(attr) if row.period.contains(after)}


def _instruments(
    view: PortalView,
    panels: Panels,
    model: Snapshot,
    price: FloatArray,
    bands: Mapping[int, str],
    symbols: Mapping[int, str],
    rules: MarketRules,
) -> dict[int, Instrument]:
    """The shares of the risk model as they can be traded in the next session."""
    after, raw = view.following, panels.risk.raw_close
    earlier = previous_month_last(np.vstack([raw, raw[-1]]), (*panels.panel.sessions, after))[-1]
    stages = {attr: _holding(view, attr) for group in STAGES.values() for attr in group}
    numbers = view.bars(model.ids, ("exch_token",), 1, adjusted="none").to_pydict()
    token = dict(zip(numbers["security_id"], numbers["exch_token"], strict=True))
    found = {}
    for i, security_id in enumerate(model.ids):
        close = Decimal(f"{price[i]:.2f}")
        tick = rules.tick_size(TickKind.CASH, after, Decimal(f"{earlier[model.names[i]]:.2f}"))
        limits = None
        if security_id in bands:
            band = Decimal(bands[security_id])
            limits = rules.price_band(
                close, after, has_derivatives=False, band=band, tick=tick.value
            )
        found[security_id] = Instrument(
            symbols[security_id],
            Segment.EQ_DELIVERY,
            close,
            ist_datetime(view.session, MARKET_CLOSE),
            tick.value,
            band=limits.value if limits else None,
            reduce_only=", ".join(
                f"{attr} {holds[security_id]}"
                for attr, holds in stages.items()
                if security_id in holds
            ),
            token=token.get(security_id),
        )
    return found


def prepare(view: PortalView, config: Settings, held: Collection[int] = ()) -> Outlook:
    """``held``: what any of the books holds."""
    panels = read_panels(view, config.panels, held, config.strategy.history_sessions)
    signals = work_out(panels, config.signals, config.strategy.factors)
    if signals.missing:
        raise NoSignal(signals.missing)
    days = panels.panel.sessions
    exposures = build_exposures(panels.risk, config.model)
    explained = factor_returns(exposures, config.model.exposures.return_winsor_robust_sd)
    model = next(snapshots(exposures, explained, config.model, first=len(days) - 1), None)
    if model is None:
        raise NoSignal("no risk model yet: too few sessions")
    names, ids = model.names, np.array(model.ids)

    size = np.where(np.isin(ids, view.universe(BROAD)), panels.panel.mcap[-1, names], 0.0)
    if not size.any():
        raise NoSignal(f"no list of the members of {BROAD} yet")
    prices = liquidity(view, model.ids, RECENT, config)
    place = np.searchsorted(prices.ids, ids)
    assert prices.adv_inr is not None
    assert prices.sigma is not None
    assert prices.half_spread is not None
    assert prices.y is not None
    known = np.stack(
        [each[-1, place] for each in (prices.adv_inr, prices.sigma, prices.half_spread)]
    )
    thin = ~np.isfinite(known).all(axis=0)
    adv, volatility, half_spread = np.where(thin, 0.0, known)

    traded = np.isfinite(panels.panel.close[-1, names])
    actions = {
        e.security_id: e.ca_type
        for e in view.events()
        if e.ex_date == view.following and e.status != "rejected"
    }
    waits = {}
    for i, security_id in enumerate(model.ids):
        if not traded[i]:
            waits[security_id] = "no trade today"
        elif panels.doubtful[-1, names[i]]:
            waits[security_id] = "nobody has explained a change of its price"
        elif security_id in actions:
            waits[security_id] = f"{actions[security_id].lower()} on {view.following}"
        elif thin[i]:
            waits[security_id] = "too few trades"

    fno, bands = panels.fno[-1, names], _holding(view, Attr.PRICE_BAND)
    bands = {security_id: text for security_id, text in bands.items() if text != "NONE"}
    band = np.array([float(bands.get(i, "nan")) for i in model.ids])
    band[np.isnan(band) & ~fno] = USUAL_BAND
    recent = panels.returns[-config.scenarios.exit.locked_sessions :, names]
    market = Market(
        half_spread,
        prices.y[place],
        config.costs.config.impact.cost_exponent,
        np.zeros(0),
        locked=locked_share(recent, np.broadcast_to(band, recent.shape), config.scenarios.exit),
    )
    beta, none = panels.beta[-1, names], np.zeros(len(ids))
    beta = np.where(np.isfinite(beta), beta, 1.0)
    expected = np.nan_to_num(signals.calibrated.expected[HORIZON][-1, names])
    with_market = expected + beta * config.strategy.market_premium * HORIZON / SESSIONS_PER_YEAR
    # Adjusted for what happened since: of a share that did not trade today.
    price = np.round(forward_fill(panels.panel.close)[-1, names], 2)
    inputs = Inputs(
        risk=model,
        # How fast the signal decays is not known yet; half of it in its horizon takes 1% off.
        alpha=aim_alpha(with_market, HORIZON, HORIZON, config.optimiser.aim.trading_rate),
        beta=beta,
        adv=adv,
        sector=panels.panel.sector[-1, names],
        fno=fno,
        restricted=np.zeros(len(ids), dtype=bool),
        frozen=np.isin(ids, [*waits]),
        index_weights=np.zeros((len(ids), 0)),
        margin=none,
        index_margin=np.zeros(0),
        costs=_costs(config, view.following, adv, volatility, market),
        current=Holdings(none, none, np.zeros(0)),
        benchmark=size / size.sum(),
        band=band,
        sell_only=~panels.panel.universe[-1, names],
    )
    level = np.cumprod(1.0 + np.nan_to_num(panels.panel.market))
    known_as = sorted(view.facts(Attr.NSE_SYMBOL), key=lambda row: row.period.start)
    symbols = {row.security_id: row.value for row in known_as}  # the last one
    return Outlook(
        view.session,
        view.following,
        view.decision_ts,
        signals,
        dict(zip(days, level.tolist(), strict=True)),
        inputs,
        market,
        scenarios(
            filter_history(explained, days, config.scenarios.var),
            exposures,
            model,
            config.scenarios.var,
        ),
        episodes(days, exposures, explained, model, config.scenarios.historical),
        panels.returns[-config.risk.sizing.volatility_scale.realised_sessions :, names],
        price,
        volatility,
        expected,
        _instruments(view, panels, model, price, bands, symbols, config.rules),
        waits,
        frozenset(np.array(panels.panel.ids)[panels.doubtful[-1]].tolist()),
        symbols,
    )


def _costs(
    config: Settings, day: dt.date, adv: FloatArray, volatility: FloatArray, market: Market
) -> Costs:
    none = np.zeros(len(adv))
    return trade_costs(
        config.costs,
        day,
        adv=adv,
        volatility=volatility,
        half_spread=market.half_spread,
        futures_half_spread=none,
        index_half_spread=np.zeros(0),
        buckets=[OTHER_BUCKET] * len(adv),
        holding=config.optimiser.holding,
    )


# --------------------------------------------------------------------------- one book


@dataclass(frozen=True)
class Account:
    """A book after the close."""

    held: Mapping[int, int]  # shares by security id
    nav: float
    growth: Mapping[dt.date, float]  # its value at each close, free of deposits, on any scale
    exposure: Exposure | None  # that of its last plan
    planned: dt.date | None  # the last session whose tickets were those of a full plan
    stopped: bool = False  # by an alarm: no position may get larger


@dataclass(frozen=True)
class Decision:
    kind: Kind
    plan: Plan
    sheet: Sheet
    # Shares by security id once the tickets are filled, without those that the risk model
    # does not know: these are to be sold.
    target: Mapping[int, int]
    after: RiskReport  # of that book
    # Of the value in the next session, with that of the market: the larger one of the book
    # as it is and as it will be.
    volatility: float
    var: float  # one day, 99%


def decide(outlook: Outlook, account: Account, config: Settings) -> Decision:
    model, price, nav = outlook.inputs.risk, outlook.price, account.nav
    adv, none, no_index = outlook.inputs.adv / nav, np.zeros(len(price)), np.zeros(0)

    def book(shares: Mapping[int, int]) -> Holdings:
        cash = np.array([shares.get(i, 0) for i in model.ids]) * price / nav
        return Holdings(cash, none, no_index)

    current = book(account.held)
    costs = _costs(config, outlook.following, adv, outlook.volatility, outlook.market)
    inputs = replace(outlook.inputs, adv=adv, costs=costs, current=current)
    if account.stopped:
        inputs = replace(inputs, sell_only=np.ones(len(price), dtype=bool))
    day = RiskDay(
        inputs,
        outlook.market,
        outlook.sample,
        outlook.episodes,
        config.scenarios,
        config.risk,
        [outlook.shares[i].symbol for i in model.ids],
        config.panels.sectors.names,
    )
    listed = Listed(outlook.shares, {}, (), nav)

    invested = float(current.cash.sum())
    away = abs(float(inputs.beta @ (current.cash - day.offset)))
    build = away > config.risk.long_only.active_beta_abs_hard
    active = none if build else current.cash / invested - day.offset
    relative = [
        value / outlook.benchmark[one]
        for one, value in sorted(account.growth.items())
        if one in outlook.benchmark
    ]
    exposure = size_book(
        active,
        model,
        outlook.returns,
        np.array(relative or [1.0]),
        config.strategy.information_ratio,
        None if build else account.exposure,
        config.risk,
    )
    if build:
        whole = config.optimiser.model_copy(update={"turnover_max": WHOLE})
        plan = plan_day(day, exposure, listed.sizes(model.ids), whole)
    else:
        plan = plan_few(day, exposure, listed.sizes(model.ids), config.optimiser)
    week = outlook.following.isocalendar()[:2]
    done = account.planned is not None and account.planned.isocalendar()[:2] == week
    kind: Kind = "build" if build else "risk" if done else "rebalance"
    why = [
        f"{100 * expected:+.2f}% against the market expected in {HORIZON} sessions, "
        f"{100 * weight:.2f}% of the index"
        for expected, weight in zip(outlook.expected, day.offset, strict=True)
    ]
    sheet = make_sheet(day, plan, listed, outlook.following, outlook.at, kind, why)
    strangers = tuple(
        LeftOut(outlook.symbols.get(i, str(i)), Side.SELL, quantity, "not in the risk model")
        for i, quantity in account.held.items()
        if i not in outlook.shares
    )
    sheet = replace(sheet, left_out=(*strangers, *sheet.left_out))

    number = {share.symbol: security_id for security_id, share in outlook.shares.items()}
    target = {i: quantity for i, quantity in account.held.items() if i in outlook.shares}
    for ticket in sheet.tickets:
        security_id = number[ticket.instrument.symbol]
        change = ticket.quantity if ticket.side is Side.BUY else -ticket.quantity
        target[security_id] = target.get(security_id, 0) + change
    goal = book(target)
    books, rules = (current.cash, goal.cash), config.scenarios.var
    return Decision(
        kind,
        plan,
        sheet,
        {i: quantity for i, quantity in target.items() if quantity},
        day.report(goal),
        max(float(model.volatility(weights)) for weights in books),
        max(value_at_risk(outlook.sample, model, weights, rules).var for weights in books),
    )
