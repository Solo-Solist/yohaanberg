"""E2 on an evening: from the data to the tickets of a book (P4-03)."""

from __future__ import annotations

import copy
import datetime as dt
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.rules.models import Side
from bt.data.corpactions.subject import CaType
from bt.data.master.identifiers import Attr
from bt.portfolio.config import load_optimiser
from bt.portfolio.sizing import Exposure
from bt.signals.panels import Panels, read_panels
from bt.strategies import e2
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.signals.market_fixtures import SHORT, Market, evening, made_up

FULL = e2.Settings.load(CONFIG_DIR)
# Shorter histories, or the market of these tests would need five years.
CONFIG = replace(
    FULL,
    signals=SHORT,
    model=FULL.model.model_copy(
        update={
            "eigenfactor": FULL.model.eigenfactor.model_copy(update={"simulations": 20}),
            "history": FULL.model.history.model_copy(update={"min_sessions": 126}),
        }
    ),
)
ROWS, NAMES, NAV = 760, 50, 1e7
# Columns of the shares with something special about them.
CASH_ONLY, SPLIT, REJECTED, QUIET, OLD_PRICE, WATCHED, RENAMED, STRANGE, YOUNG = 1, *range(3, 11)
SOON = 11  # under a measure of the exchange from tomorrow on
LATER = 12  # splits on Thursday
OUTSIDE = (NAMES - 2, NAMES - 1)  # not in the index
TUESDAY, WEDNESDAY, THURSDAY = (dt.date(2026, 12, day) for day in (29, 30, 31))


@pytest.fixture(scope="module")
def market(nse: TradingCalendar) -> Market:
    market = made_up(nse, rows=ROWS, names=NAMES, seed=4, drift=0.0015)
    ids = market.ids
    market.events.append(event(ids[SPLIT], CaType.SPLIT, WEDNESDAY, r="0.2", m="5"))
    market.events.append(
        event(ids[REJECTED], CaType.SPLIT, WEDNESDAY, r="0.2", m="5", status="rejected")
    )
    market.quiet(QUIET, slice(ROWS - 1, ROWS))
    market.split(OLD_PRICE, ROWS - 2, 4)
    market.quiet(OLD_PRICE, slice(ROWS - 3, ROWS))
    market.fact(WATCHED, Attr.SURV_ASM_LT, "2", ROWS - 2)
    market.fact(SOON, Attr.SURV_GSM, "1", ROWS, told=ROWS - 1)
    market.fact(RENAMED, Attr.NSE_SYMBOL, "NEWNAME", ROWS, told=ROWS - 1)
    market.prev_close[-4, STRANGE] *= 0.8
    market.quiet(YOUNG, slice(0, ROWS - 50))
    market.events.append(event(ids[LATER], CaType.SPLIT, THURSDAY, r="0.5", m="2"))
    # Sizes like those of a real index: the largest has about 8%.
    size = np.exp(np.random.default_rng(3).normal(0.0, 0.8, NAMES))
    size[: YOUNG + 1] = 0.3
    market.shares *= np.exp(np.log(size) + 25 - np.log(market.close[ROWS - 4] * market.shares[-3]))
    market.value[-1] *= 5  # a day of much trading
    return market


@pytest.fixture(scope="module")
def panels(market: Market) -> Panels:
    return read_panels(market.view(), CONFIG.panels)


@pytest.fixture(scope="module")
def outlook(market: Market) -> e2.Outlook:
    return e2.prepare(market.view(), CONFIG)


def row(outlook: e2.Outlook, market: Market, j: int) -> int:
    """Where the share of column ``j`` is in the arrays of the outlook."""
    return outlook.inputs.risk.ids.index(market.ids[j])


# ------------------------------------------------------------------------------- settings


def test_the_shipped_settings() -> None:
    assert FULL.strategy.factors == (
        "MOM_12_1", "MOM_6_1", "NMS", "RESMOM", "HIGH52", "VOL_252", "BETA_BAB", "IVOL_63",
        "JALPHA_252",
    )  # fmt: skip
    assert (FULL.strategy.broker_book, FULL.strategy.paper_book) == (None, "E2-paper-1")
    assert FULL.risk.book_mode == "long_only"
    assert FULL.optimiser == load_optimiser(CONFIG_DIR).model_copy(
        update={"gamma_trade": FULL.strategy.gamma_trade}
    )


def changed(**fields: Any) -> e2.E2Config:
    return e2.E2Config.model_validate({**FULL.strategy.model_dump(), **fields})


def test_a_factor_comes_in_or_goes_out_with_a_reason() -> None:
    config = changed(admitted={"STR_1M": "report 7"}, demoted={"MOM_6_1": "loses since 2019"})
    core = set(FULL.strategy.factors)
    assert set(config.factors) == core - {"MOM_6_1"} | {"STR_1M"}
    for wrong in (
        {"admitted": {"MOM_12_1": "is one already"}},
        {"demoted": {"STR_1M": "is none"}},
        {"admitted": {"NO_SUCH": "?"}},
    ):
        with pytest.raises(ValueError, match=r"no (CAND|CORE) factor"):
            changed(**wrong)
    with pytest.raises(ValueError, match="at least 1 character"):
        changed(demoted={"MOM_6_1": ""})
    assert changed(broker_book="E2", version="2").paper_book == "E2-paper-2"
    with pytest.raises(ValueError, match="E2-paper-1 is the name of the paper book"):
        changed(broker_book="E2-paper-1")


# ---------------------------------------------------------------------- the next session


def test_the_outlook_is_for_the_next_session(outlook: e2.Outlook, market: Market) -> None:
    assert (outlook.session, outlook.following) == (TUESDAY, WEDNESDAY)
    assert outlook.at == evening(TUESDAY)
    ids = outlook.inputs.risk.ids
    assert set(ids) == set(market.ids) - {market.ids[YOUNG]}  # too short a history
    assert set(outlook.shares) == set(ids)
    assert outlook.symbols[market.ids[YOUNG]] == "S111"
    assert outlook.inputs.current.cash.sum() == 0


def test_the_benchmark_is_the_broad_index_by_market_cap(
    outlook: e2.Outlook, market: Market
) -> None:
    price = market.close[-1].copy()
    price[QUIET], price[OLD_PRICE] = market.close[-2, QUIET], market.close[-4, OLD_PRICE] / 4
    cap = price * market.shares[-1]
    cap[[*OUTSIDE, YOUNG]] = 0
    keep = [market.ids.index(i) for i in outlook.inputs.risk.ids]
    benchmark = outlook.inputs.benchmark
    assert benchmark is not None
    np.testing.assert_allclose(benchmark, cap[keep] / cap.sum(), rtol=1e-4)
    np.testing.assert_allclose(outlook.price, price[keep], atol=0.006)
    np.testing.assert_array_equal(outlook.price, np.round(outlook.price, 2))
    levels = market.levels["NIFTY500"]
    got = [outlook.benchmark[day] for day in (market.days[100], market.days[-1])]
    assert got[1] / got[0] == pytest.approx(levels[-1] / levels[100], rel=1e-4)


def test_the_expected_return_has_the_signal_and_the_market(outlook: e2.Outlook) -> None:
    names, inputs = outlook.inputs.risk.names, outlook.inputs
    np.testing.assert_array_equal(
        outlook.expected, np.nan_to_num(outlook.signals.calibrated.expected[21][-1, names])
    )
    assert np.ptp(outlook.expected) > 0.0005
    month = outlook.expected + inputs.beta * 0.05 * 21 / 252
    np.testing.assert_allclose(
        inputs.alpha, month / np.sqrt(21) / (1 + np.log(2) / 21 * 0.2), rtol=1e-12
    )
    assert 0.5 < inputs.beta.min() < 0.8 < 1.2 < inputs.beta.max() < 1.5


def test_liquidity_includes_the_last_day(outlook: e2.Outlook, market: Market) -> None:
    j = 20
    i = row(outlook, market, j)
    assert outlook.inputs.adv[i] == pytest.approx(np.median(market.value[-20:, j]), rel=1e-3)
    recent = np.diff(np.log(market.close[-21:, j]))
    assert outlook.volatility[i] == pytest.approx(recent.std(ddof=1), rel=0.1)
    assert (outlook.market.half_spread > 0).all()
    days = CONFIG.risk.sizing.volatility_scale.realised_sessions
    assert outlook.returns.shape == (days, len(outlook.price))
    costs = outlook.inputs.costs.cash
    assert (costs.buy > 0.001).all()
    assert (costs.sell > costs.buy).sum() == 0 or (costs.sell > 0.001).all()


def test_why_a_share_does_not_trade(outlook: e2.Outlook, market: Market) -> None:
    ids = market.ids
    assert outlook.waits == {
        ids[SPLIT]: "split on 2026-12-30",
        ids[QUIET]: "no trade today",
        ids[OLD_PRICE]: "no trade today",
        ids[STRANGE]: "nobody has explained a change of its price",
    }
    frozen = np.array(outlook.inputs.risk.ids)[outlook.inputs.frozen]
    assert set(frozen.tolist()) == set(outlook.waits)
    assert outlook.unexplained == {ids[STRANGE]}


def test_what_is_known_of_a_share_that_hardly_trades(market: Market) -> None:
    """Every second day, so nobody knows what a trade in it costs; and one that is listed since
    half a year, without a future and without a line in the file of the bands."""
    market, rare, new = copy.deepcopy(market), 20, CASH_ONLY
    for day in range(ROWS - 2, ROWS - 40, -2):
        market.quiet(rare, slice(day, day + 1))
        market.prev_close[day + 1, rare] = market.close[day - 1, rare]
    market.quiet(new, slice(0, ROWS - 122))
    market.facts = [
        one
        for one in market.facts
        if (one.security_id, one.attr) != (market.ids[new], Attr.PRICE_BAND)
    ]
    outlook = e2.prepare(market.view(), CONFIG)
    assert outlook.waits[market.ids[rare]] == "too few trades"
    assert outlook.inputs.adv[row(outlook, market, rare)] == 0
    assert outlook.inputs.beta[row(outlook, market, new)] == 1
    assert outlook.inputs.band is not None
    assert outlook.inputs.band[row(outlook, market, new)] == e2.USUAL_BAND
    assert outlook.shares[market.ids[new]].band is None


def test_what_is_not_in_the_universe_may_only_be_sold(outlook: e2.Outlook, market: Market) -> None:
    sell_only = outlook.inputs.sell_only
    assert sell_only is not None
    found = set(np.array(outlook.inputs.risk.ids)[sell_only].tolist())
    assert found == {market.ids[j] for j in (WATCHED, SOON, STRANGE)}


def test_the_share_as_it_will_trade(outlook: e2.Outlook, market: Market) -> None:
    ids = market.ids
    close = Decimal(f"{market.close[-1, CASH_ONLY]:.2f}")
    share = outlook.shares[ids[CASH_ONLY]]
    assert (share.symbol, share.price, share.token) == ("S102", close, 5102)
    assert share.traded_at == dt.datetime.combine(
        TUESDAY, dt.time(15, 30), tzinfo=evening(TUESDAY).tzinfo
    )
    assert share.band is not None
    low, high = share.band
    assert low % share.tick == high % share.tick == 0
    assert 0 <= low - close * Decimal("0.8") < share.tick
    assert 0 <= close * Decimal("1.2") - high < share.tick
    band = outlook.inputs.band
    assert band is not None
    assert band[row(outlook, market, CASH_ONLY)] == 0.2
    assert np.isnan(band).sum() == len(band) - 1  # shares with futures have none
    assert sum(share.band is not None for share in outlook.shares.values()) == 1

    # The tick of December goes by the last close of November.
    november = [t for t, day in enumerate(market.days) if day.month == 11][-1]
    ticks = {i: outlook.shares[ids[i]].tick for i in range(20, 40)}
    for j, tick in ticks.items():
        earlier = market.close[november, j]
        assert tick == Decimal("0.05" if earlier <= 1000 and earlier > 250 else tick)
    assert outlook.shares[ids[RENAMED]].symbol == "NEWNAME"
    assert outlook.shares[ids[WATCHED]].reduce_only == "SURV_ASM_LT 2"
    assert outlook.shares[ids[SOON]].reduce_only == "SURV_GSM 1"
    assert outlook.shares[ids[20]].reduce_only == ""
    assert outlook.shares[ids[QUIET]].token is None


@pytest.mark.pitfall("P1")
def test_p1_later_days_change_nothing(market: Market, outlook: e2.Outlook) -> None:
    """The evening of an earlier day, once with the days after it and once with others."""
    other = copy.deepcopy(market)
    rng = np.random.default_rng(9)
    for prices in (other.close, other.high, other.low, other.value, other.shares):
        prices[-3:] *= rng.uniform(0.5, 1.5, NAMES)
    for level in other.levels.values():
        level[-3:] *= 1.3
    other.events.append(event(market.ids[20], CaType.SPLIT, market.days[-2], r="0.5", m="2"))
    other.events[-1] = replace(other.events[-1], published_at=evening(market.days[-3]))
    one, two = (e2.prepare(each.view(-4), CONFIG) for each in (market, other))
    assert one.session == market.days[-4]
    assert (one.shares, one.waits, one.symbols) == (two.shares, two.waits, two.symbols)
    for name in ("alpha", "beta", "adv", "benchmark", "frozen", "sell_only", "band"):
        np.testing.assert_array_equal(getattr(one.inputs, name), getattr(two.inputs, name))
    np.testing.assert_array_equal(one.inputs.risk.covariance(), two.inputs.risk.covariance())
    np.testing.assert_array_equal(one.sample.factor, two.sample.factor)
    assert one.benchmark == two.benchmark
    assert not np.array_equal(one.price, outlook.price)


def test_it_looks_back_only_so_far(market: Market, monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[dt.date] = []

    def read(*args: Any) -> Panels:
        asked.extend(read_panels(*args).panel.sessions)
        raise e2.NoSignal("enough was seen")

    monkeypatch.setattr(e2, "read_panels", read)
    strategy = CONFIG.strategy.model_copy(update={"history_sessions": 90})
    with pytest.raises(e2.NoSignal, match="enough was seen"):
        e2.prepare(market.view(), replace(CONFIG, strategy=strategy))
    assert asked == [*market.days[-90:]]


def test_no_signal(
    market: Market, panels: Panels, outlook: e2.Outlook, monkeypatch: pytest.MonkeyPatch
) -> None:
    for row in (1, 10, 100, 500):  # the first evenings of a new database
        with pytest.raises(e2.NoSignal, match="no share can be scored"):
            e2.prepare(market.view(row), CONFIG)
    monkeypatch.setattr(e2, "read_panels", lambda *_: panels)
    monkeypatch.setattr(e2, "work_out", lambda *_: outlook.signals)
    history = CONFIG.model.history.model_copy(update={"min_sessions": 2 * ROWS})
    young = replace(CONFIG, model=CONFIG.model.model_copy(update={"history": history}))
    with pytest.raises(e2.NoSignal, match="no risk model yet"):
        e2.prepare(market.view(), young)
    unknown = replace(market, members=[])
    with pytest.raises(e2.NoSignal, match="no list of the members of NIFTY500"):
        e2.prepare(unknown.view(), CONFIG)


# --------------------------------------------------------------------------- one book


def account(
    held: Mapping[int, int] | None = None,
    nav: float = NAV,
    growth: Mapping[dt.date, float] | None = None,
    exposure: Exposure | None = None,
    planned: dt.date | None = None,
    stopped: bool = False,
) -> e2.Account:
    return e2.Account(held or {}, nav, growth or {}, exposure, planned, stopped)


@pytest.fixture(scope="module")
def first(outlook: e2.Outlook) -> e2.Decision:
    return e2.decide(outlook, account(), CONFIG)


@pytest.fixture(scope="module")
def built(outlook: e2.Outlook, first: e2.Decision) -> e2.Decision:
    return e2.decide(outlook, account(first.target), CONFIG)


def weights(outlook: e2.Outlook, shares: Mapping[int, int], nav: float = NAV) -> np.ndarray:
    held = np.array([shares.get(i, 0) for i in outlook.inputs.risk.ids])
    return np.asarray(held * outlook.price / nav)


def test_a_book_in_cash_is_built_as_fast_as_the_tickets_allow(
    outlook: e2.Outlook, first: e2.Decision, built: e2.Decision, market: Market
) -> None:
    tickets = first.sheet.tickets
    assert first.kind == "build"
    assert (len(tickets), first.sheet.session) == (20, WEDNESDAY)
    assert {(t.side, t.urgency) for t in tickets} == {(Side.BUY, "normal")}
    numbers = {share.symbol: i for i, share in outlook.shares.items()}
    assert first.target == {numbers[t.instrument.symbol]: t.quantity for t in tickets}
    assert {out.why for out in first.sheet.left_out} == {"max_per_day"}
    # The largest steps first: the rest of the plan is small.
    assert weights(outlook, first.target).sum() > 0.7
    assert built.kind == "build"
    again = e2.decide(outlook, account(first.target, planned=WEDNESDAY), CONFIG)
    assert again.kind == "build"  # also when the week has had its plan
    x = weights(outlook, built.target)
    benchmark = outlook.inputs.benchmark
    assert benchmark is not None
    assert 0.93 < x.sum() <= 0.98 + 1e-6
    assert abs(outlook.inputs.beta @ (x - benchmark)) < 0.1
    assert not [limit for limit in built.after.limits if limit.action == "block"]
    # Nothing that waits or is not in the universe.
    allowed = set(outlook.inputs.risk.ids) - set(outlook.waits)
    allowed -= {market.ids[WATCHED]}
    assert set(built.target) <= allowed


def test_a_book_of_quiet_shares_is_far_from_the_index(outlook: e2.Outlook) -> None:
    """It has the money of a finished book, but not its beta."""
    beta, waits = outlook.inputs.beta, outlook.inputs.frozen
    quiet = np.argsort(np.where(waits, np.inf, beta))[:12]
    held = {outlook.inputs.risk.ids[i]: int(0.98 * NAV / 12 / outlook.price[i]) for i in quiet}
    assert 0.97 < weights(outlook, held).sum() < 0.98
    assert e2.decide(outlook, account(held), CONFIG).kind == "build"


def test_the_reason_of_a_ticket(outlook: e2.Outlook, first: e2.Decision) -> None:
    ticket = first.sheet.tickets[0]
    i = [share.symbol for share in outlook.shares.values()].index(ticket.instrument.symbol)
    assert outlook.inputs.benchmark is not None
    assert ticket.reason == (
        f"{100 * outlook.expected[i]:+.2f}% against the market expected in 21 sessions, "
        f"{100 * outlook.inputs.benchmark[i]:.2f}% of the index"
    )


def test_a_full_plan_once_a_week(outlook: e2.Outlook, built: e2.Decision) -> None:
    """Whatever the day: also when the first evening of the week had no plan."""
    tilted = dict(built.target)
    largest = max(tilted, key=lambda i: tilted[i] * outlook.price[outlook.inputs.risk.ids.index(i)])
    tilted[largest] = int(tilted[largest] * 0.8)
    kinds = {}
    six_years_ago = dt.date(2020, 12, 30)  # week 53, as this one
    before, this_week = (
        (None, six_years_ago, dt.date(2026, 12, 24)),
        (dt.date(2026, 12, 28), WEDNESDAY),
    )
    for planned in (*before, *this_week):
        made = e2.decide(outlook, account(tilted, planned=planned), CONFIG)
        kinds[planned] = made.kind
        if made.kind == "risk":
            assert all(t.urgency == "risk" for t in made.sheet.tickets)
    assert kinds == {**dict.fromkeys(before, "rebalance"), **dict.fromkeys(this_week, "risk")}


def test_a_full_plan_is_made_for_as_many_names_as_a_day_allows(outlook: e2.Outlook) -> None:
    inputs, rng = outlook.inputs, np.random.default_rng(1)
    assert inputs.sell_only is not None
    want = np.where(inputs.frozen | inputs.sell_only, 0.0, rng.exponential(1.0, len(inputs.beta)))
    shares = (0.97 * NAV * want / want.sum() / outlook.price).astype(int)
    held = {
        i: int(quantity) for i, quantity in zip(inputs.risk.ids, shares, strict=True) if quantity
    }
    made = e2.decide(outlook, account(held), CONFIG)
    assert (made.kind, len(held)) == ("rebalance", 43)
    assert "max_per_day" not in {out.why for out in made.sheet.left_out}
    gone = held.keys() - made.target.keys()
    assert gone
    assert all(made.target.values())


def test_what_the_size_of_a_book_goes_by(
    outlook: e2.Outlook, built: e2.Decision, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its distance from the index as if all its money was in shares, its gains against the
    index in the order of the days, and the size of its last plan. One in cash starts anew."""
    asked, usual = list[tuple[Any, ...]](), e2.size_book

    def size_book(*given: Any) -> Exposure:
        asked.append(given)
        return usual(*given)

    monkeypatch.setattr(e2, "size_book", size_book)
    days, last = sorted(outlook.benchmark)[-3:], built.plan.exposure
    growth = {day: x * outlook.benchmark[day] for day, x in zip(days, (1.0, 1.2, 1.1), strict=True)}
    for held in ({}, built.target):
        given = account(held, growth=dict(reversed(growth.items())), exposure=last)
        e2.decide(outlook, given, CONFIG)
    (cash, *_, no_size, _), (active, _, _, relative, _, size, _) = asked
    assert not cash.any()
    assert np.abs(active).sum() > 0.05
    assert active.sum() == pytest.approx(0, abs=1e-9)
    assert relative == pytest.approx([1.0, 1.2, 1.1])
    assert (no_size, size) == (None, last)


def test_what_the_risk_model_does_not_know_is_to_be_sold(
    outlook: e2.Outlook, built: e2.Decision, market: Market
) -> None:
    held = {**built.target, market.ids[YOUNG]: 7, 999: 11}
    made = e2.decide(outlook, account(held, planned=WEDNESDAY), CONFIG)
    strangers = [o for o in made.sheet.left_out if o.why == "not in the risk model"]
    assert [(o.symbol, o.side, o.quantity) for o in strangers] == [
        ("S111", Side.SELL, 7),
        ("999", Side.SELL, 11),
    ]
    assert not {market.ids[YOUNG], 999} & made.target.keys()


def test_losses_count_against_the_index(outlook: e2.Outlook, built: e2.Decision) -> None:
    days = sorted(outlook.benchmark)[-40:]
    index = np.array([outlook.benchmark[day] for day in days])
    like_it = dict(zip(days, (3 * index).tolist(), strict=True))
    behind = dict(zip(days, (index * np.linspace(1.0, 0.9, 40)).tolist(), strict=True))
    old = {dt.date(1999, 1, 4): 1.0}  # before there are any prices
    calm, lost = (
        e2.decide(outlook, account(built.target, growth=g, planned=WEDNESDAY), CONFIG)
        for g in ({**old, **like_it}, behind)
    )
    assert calm.plan.exposure.drawdown == pytest.approx(1.0)
    assert lost.plan.exposure.drawdown == pytest.approx(0.625, abs=0.15)
    assert lost.plan.after.limits[0].value < calm.plan.after.limits[0].value  # tracking error


def test_the_forecast_is_for_the_whole_book(outlook: e2.Outlook, built: e2.Decision) -> None:
    """The alarms measure losses in rupees, not against the index."""
    x = weights(outlook, built.target)
    risk, sample = outlook.inputs.risk, outlook.sample
    assert built.volatility == pytest.approx(float(np.sqrt(x @ risk.covariance() @ x)))
    draws = sample.factor @ (x @ risk.exposures)
    plain = np.quantile(draws, 0.01)
    assert built.var == pytest.approx(-plain, rel=0.25)
    error = built.after.limits[0]
    assert error.name == "tracking_error_annual"
    assert built.volatility * np.sqrt(252) > 2 * error.value

    much = {i: int(1.4 * quantity) for i, quantity in built.target.items()}
    less = e2.decide(outlook, account(much, planned=WEDNESDAY), CONFIG)
    before, after = (weights(outlook, shares) for shares in (much, less.target))
    assert after.sum() < before.sum()
    assert less.volatility == pytest.approx(float(np.sqrt(before @ risk.covariance() @ before)))
    assert less.var == pytest.approx(1.4 * built.var, rel=0.02)


def test_a_book_that_was_stopped_gets_no_larger_position(
    outlook: e2.Outlook, first: e2.Decision, built: e2.Decision
) -> None:
    assert e2.decide(outlook, account(first.target, stopped=True), CONFIG).sheet.tickets == ()
    much = {i: int(1.4 * quantity) for i, quantity in built.target.items()}
    for held in (much, built.target):
        made = e2.decide(outlook, account(held, stopped=True), CONFIG)
        assert not any(ticket.opens for ticket in made.sheet.tickets)
        assert all(made.target.get(i, 0) <= quantity for i, quantity in held.items())
        assert len(made.sheet.tickets) > 3 or held is not much


def test_a_large_book_takes_no_more_than_its_share_of_the_volume(outlook: e2.Outlook) -> None:
    nav = 5e10
    made = e2.decide(outlook, account(nav=nav), CONFIG)
    adv = dict(zip(outlook.inputs.risk.ids, outlook.inputs.adv, strict=True))
    numbers = {share.symbol: i for i, share in outlook.shares.items()}
    shares = [t.value_inr / adv[numbers[t.instrument.symbol]] for t in made.sheet.tickets]
    assert 0.09 < max(shares) <= 0.1 + 1e-6
