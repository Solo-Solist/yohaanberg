"""P3-12: leaving the book, the hypothetical shocks, the limits table and the day's plan."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import bt.portfolio.limits as module
from bt.common.config import Limits, LongOnlyLimits, RiskConfig, SoftHard
from bt.portfolio.limits import RiskDay, RiskReport, blocked, plan_day
from bt.portfolio.optimiser import optimise
from bt.portfolio.problem import NO_GROUP, Holdings, Inputs, build_constraints
from bt.portfolio.sizing import Exposure
from bt.portfolio.stress import Market, Shock, leave, locked_share
from bt.risk.replay import Episode
from bt.risk.scenario_config import load_scenarios
from bt.risk.var import Scenarios
from tests.conftest import CONFIG_DIR
from tests.unit.portfolio.optimiser_fixtures import (
    CONFIG,
    LONG_ONLY,
    RISK,
    cost_model,
    day,
    lot_sizes,
    with_book,
)

SCENARIOS = load_scenarios(CONFIG_DIR)
RULE = RISK.limits.liquidation
FULL = Exposure(1.0, 1.0, 1.0)
N = 60
NOTHING = Holdings(np.zeros(N), np.zeros(N), np.zeros(1))


def sample_of(inputs: Inputs, wider: float = 1.0) -> Scenarios:
    """400 days drawn from the risk model, ``wider`` times as volatile."""
    rng, risk = np.random.default_rng(3), inputs.risk
    root = np.linalg.cholesky(risk.factor_covariance)
    factor = wider * rng.standard_normal((400, len(root))) @ root.T
    own = wider * rng.standard_normal((400, len(risk.ids))) * np.sqrt(risk.specific_variance)
    return Scenarios(factor, own, factor, own, np.zeros(400, dtype=int))


def ready(seed: int = 0, risk: RiskConfig = RISK, **changes: object) -> RiskDay:
    """A day on which every measure can be taken, with a book in place."""
    rng = np.random.default_rng(seed)
    inputs = with_book(day(N, seed), seed, size=0.05)
    held = inputs.current
    inputs = replace(inputs, current=replace(held, index=0.6 * held.index))
    names = (*inputs.risk.factors[:-3], "MOMENTUM", "STREV", "RESVOL")
    inputs = replace(
        inputs, risk=replace(inputs.risk, factors=names),
        band=np.where(inputs.fno, np.nan, rng.choice([0.05, 0.1, 0.2], N)),
        business_group=np.where(np.arange(N) % 3 == 0, np.arange(N) // 3 % 4, NO_GROUP),
    )  # fmt: skip
    if risk.book_mode == "long_only":
        weights = inputs.index_weights[:, 0]
        inputs = replace(
            inputs, benchmark=weights, current=Holdings(weights * 0.97, np.zeros(N), np.zeros(1))
        )
    market = Market(
        np.full(N, 3e-4), np.ones(N), 1.5, np.full(1, 5e-5), locked=rng.uniform(0, 0.05, N),
        open_interest=np.where(inputs.fno, rng.uniform(0, 1, N), 0.0),
        macro_beta={k: rng.normal(0, 0.2, N) for k in SCENARIOS.hypothetical.macro.moves},
    )  # fmt: skip
    against = -0.003 * np.sign(held.net)
    growth = np.cumprod(1 + rng.normal(against, 0.02, (12, N)), axis=0) - 1
    episodes = {"S6": Episode(growth, np.zeros(N), np.zeros(N))}
    values = {
        "inputs": inputs, "market": market, "sample": sample_of(inputs), "episodes": episodes,
        "config": SCENARIOS, "risk": risk, **changes,
    }  # fmt: skip
    return RiskDay(**values)  # type: ignore[arg-type]


def value_of(report: RiskReport, name: str) -> float:
    return next(limit.value for limit in report.limits if limit.name == name)


# ------------------------------------------------------------------------- leaving the book


def test_leaving_the_book() -> None:
    fno = np.arange(N) < 30
    band, locked = np.where(fno, np.nan, 0.1), np.full(N, 0.02)
    inputs = replace(day(N, 0), adv=np.full(N, 0.1), fno=fno, band=band)
    cash, futures = np.zeros(N), np.zeros(N)
    cash[40], cash[41], futures[2] = 0.02, 0.005, -0.04
    book = Holdings(cash, futures, np.array([-0.03]))
    market = Market(np.full(N, 4e-4), np.full(N, 0.8), 1.5, np.array([1e-4]), locked=locked)
    got = leave(inputs, book, market, RULE)
    # 10% of the volume is 1% of NAV a day
    assert (got.days[40], got.days[41], got.days[2]) == pytest.approx((2, 0.5, 4))
    assert got.days.sum() == pytest.approx(6.5)
    assert got.left == pytest.approx(0.02 / 0.065)  # half of the short after two days
    assert got.locked == pytest.approx((0.02 + 0.005) * 0.1 * 0.02)

    def by_model(share: float, spread: float) -> float:
        volatility = np.sqrt(np.diag(inputs.risk.covariance()))
        parts = ((40, 0.02, 0.1), (41, 0.005, share), (2, 0.04, 0.1))
        return sum(
            size * cost_model().implicit(
                participation=p, sigma=volatility[i], half_spread=spread, bucket="NIFTY100"
            ).total
            for i, size, p in parts
        )  # fmt: skip

    assert got.cost == pytest.approx(by_model(0.05, 4e-4) + 0.03 * 1e-4)
    dry = leave(inputs, book, market, RULE, adv_multiple=0.5, spread_multiple=3.0)
    assert dry.days == pytest.approx(2 * got.days)
    assert dry.cost == pytest.approx(by_model(0.1, 12e-4) + 0.03 * 3e-4)
    # no volume: never, but the cost stays a number
    stuck = leave(replace(inputs, adv=np.zeros(N)), book, market, RULE)
    assert np.isinf(stuck.days).sum() == 3
    assert stuck.left == 1.0
    assert np.isfinite(stuck.cost)
    assert leave(inputs, NOTHING, market, RULE).left == 0.0


def test_share_of_days_closed_at_the_lower_band() -> None:
    returns = np.zeros((600, 3))
    returns[[100, 200, 300, 590], 0] = [-0.05, -0.0490, -0.047, 0.05]  # two at the band
    returns[50, 0] = -0.05  # more than two years ago
    returns[-404:, 1] = np.nan  # 100 days of trading in the window
    returns[150, 1] = -0.2
    returns[:, 2] = -0.5  # no band
    band = np.tile([0.05, 0.2, np.nan], (600, 1))
    got = locked_share(returns, band, SCENARIOS.exit)
    np.testing.assert_allclose(got, [2 / 504, 1 / 100, 0])


# --------------------------------------------------------------------------- the scenarios


def test_the_nine_shocks() -> None:
    base = ready(5)
    affiliates = np.where(np.arange(N) % 3 == 1, np.arange(N) // 3 % 4, NO_GROUP)
    names = (*base.inputs.risk.factors[:-1], "FII")
    crash = {"MOMENTUM": -5.0, "STREV": 5.0, "FII": 4.0}
    config = SCENARIOS.model_copy(
        update={"hypothetical": SCENARIOS.hypothetical.model_copy(update={"factor_crash": crash})}
    )
    inputs = replace(
        base.inputs, risk=replace(base.inputs.risk, factors=names), collateral=np.full(N, 0.4)
    )
    market = replace(base.market, affiliate_of=affiliates)
    day_ = replace(base, inputs=inputs, market=market, config=config)
    book, risk, fno = inputs.current, inputs.risk, inputs.fno
    got = day_.report(book).hypothetical
    x, h = book.cash + book.futures, float(book.index[0])
    total = x + inputs.index_weights[:, 0] * h
    band = np.nan_to_num(inputs.band)
    d, sd = np.sqrt(risk.specific_variance), np.sqrt(np.diag(risk.factor_covariance))

    loss = h * 0.1 * float(inputs.beta @ inputs.index_weights[:, 0])
    for i in range(N):
        loss += 0.1 * inputs.beta[i] * x[i] + 2 * d[i] * abs(x[i]) if fno[i] else band[i] * x[i]
    assert got["H1"].loss == pytest.approx(loss)
    assert got["H1"].detail["cannot_be_sold"] == pytest.approx(book.cash[~fno].sum())
    assert got["H2"].loss == pytest.approx(-0.2 * np.sort(x)[:5].sum())
    loads = total @ risk.exposures
    assert got["H3"].loss == pytest.approx(
        5 * loads[-3] * sd[-3] - 5 * loads[-2] * sd[-2] - 4 * loads[-1] * sd[-1]
    )
    assert got["H4"].loss is None
    size = np.abs(book.futures)
    margin = 1.5 * (0.25 * size.sum() + 0.15 * abs(h)) + 0.15 * np.sort(size)[-20:].sum()
    free = 1 - book.cash.sum() + 0.4 * book.cash.sum()
    assert got["H4"].detail["margin_utilisation"] == pytest.approx(margin / free)
    dry = leave(inputs, book, market, RULE, adv_multiple=0.5, spread_multiple=3)
    assert got["H5"].loss == pytest.approx(dry.cost)
    assert got["H5"].detail["days_to_liquidate"] == pytest.approx(dry.days.max())
    moves = {"USDINR": 0.05, "BRENT": 0.30, "GSEC10Y": 0.005}
    macro = sum(moves[k] * float(market.macro_beta[k] @ total) for k in moves)
    assert got["H6"].loss == pytest.approx(3 * loads[-1] * sd[-1] - macro)
    assert got["H7"].loss == pytest.approx(0.4 * x.max() - 0.25 * x.min())
    assert got["H8"].loss == pytest.approx(0.03 * book.cash[fno].sum())
    by_group = [
        0.25 * total[inputs.business_group == g].sum() + 0.10 * total[affiliates == g].sum()
        for g in range(4)
    ]
    assert got["H9"].loss == pytest.approx(max(by_group))
    assert got["H9"].detail["group"] == int(np.argmax(by_group))


def test_what_cannot_be_measured_is_named() -> None:
    base = ready(0)
    inputs = replace(
        base.inputs, band=None, business_group=None,
        risk=replace(base.inputs.risk, factors=day(N, 0).risk.factors),
    )  # fmt: skip
    market = replace(base.market, macro_beta={}, locked=None, open_interest=None)
    report = replace(base, inputs=inputs, market=market, episodes={}).report(inputs.current)
    assert report.missing == (*(f"S{k}" for k in range(1, 14)), "H1", "H3", "H6", "H9")
    assert set(report.hypothetical["H3"].missing) == {"STREV", "RESVOL"}
    assert set(report.hypothetical["H6"].missing) == {"USDINR", "BRENT", "GSEC10Y", "FII"}
    assert report.hypothetical["H9"] == Shock(missing=("business groups",))
    names = {limit.name for limit in report.limits}
    assert "worst_historical_stress" not in names
    assert "worst_hypothetical_stress" in names  # from those that could be run
    assert ready(0).report(inputs.current).missing == (
        "S1", "S2", "S3", "S4", "S5", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "H6",
    )  # fmt: skip


def test_liquidity_var_adds_the_way_out() -> None:
    base = ready(1)
    report = base.report(base.inputs.current)
    dry = leave(
        base.inputs, base.inputs.current, base.market, RULE, adv_multiple=0.5, spread_multiple=3
    )
    assert dry.locked > 0
    assert report.liquidity_var == pytest.approx(report.var.var + dry.cost + dry.locked)


# ------------------------------------------------------------------------- the limits table


BOTH_LEVELS = [name for name, field in Limits.model_fields.items() if field.annotation is SoftHard]


@pytest.mark.parametrize("name", BOTH_LEVELS)
def test_t16_each_limit_alerts_and_blocks(name: str) -> None:
    base = ready(5)
    book = base.inputs.current
    value = value_of(base.report(book), name)
    assert value > 0
    for soft, hard, action in ((2, 3, "none"), (0.9, 1.1, "alert"), (0.8, 0.9, "block")):
        level = SoftHard(soft=soft * value, hard=hard * value)
        limits = RISK.limits.model_copy(update={name: level})
        now = replace(base, risk=RISK.model_copy(update={"limits": limits}))
        full, empty = now.report(book), now.report(NOTHING)
        first = next(limit for limit in full.limits if limit.name == name)
        assert first.action == action
        # tickets towards this book are stopped, tickets away from it never are
        assert (name in {limit.name for limit in blocked(empty, full)}) == (action == "block")
        assert name not in {limit.name for limit in blocked(full, empty)}
        assert name not in {limit.name for limit in blocked(full, full)}


def test_t16_the_limits_with_one_level() -> None:
    base = ready(5)
    book = base.inputs.current
    report = base.report(book)
    # 90% of the book within two days: an alert only
    left = value_of(report, "book_liquidation")
    for fraction, action in ((1 - 1.1 * left, "none"), (1 - 0.9 * left, "alert")):
        rule = RULE.model_copy(update={"book_fraction": fraction})
        limits = RISK.limits.model_copy(update={"liquidation": rule})
        got = replace(base, risk=RISK.model_copy(update={"limits": limits})).report(book)
        row = next(limit for limit in got.limits if limit.name == "book_liquidation")
        assert row.action == action
    # margin after the shock of H4: more than all of the collateral
    poor = replace(base, inputs=replace(base.inputs, margin=np.full(N, 3.0)))
    rows = {limit.name: limit.action for limit in poor.report(book).limits}
    assert rows["margin_after_shock"] == "block"
    # open interest above 85% of the market-wide limit: no larger position, smaller ones may
    crowded = np.flatnonzero((base.market.open_interest > 0.85) & (book.futures != 0))[0]
    for change, stopped in ((1.2, True), (1.0, False), (0.8, False)):
        futures = book.futures.copy()
        futures[crowded] *= change
        after = base.report(replace(book, futures=futures))
        names = {limit.name for limit in blocked(report, after)}
        assert ("ssf_mwpl_no_increase_above" in names) == stopped


def test_t16_the_long_only_limits() -> None:
    base = ready(2, LONG_ONLY)
    held = base.inputs.current
    book = replace(
        held, cash=held.cash + np.where(np.arange(N) == 9, 0.015, 0.0), index=np.array([-0.05])
    )
    report = base.report(book)
    names = {limit.name for limit in report.limits}
    assert set(LongOnlyLimits.model_fields) <= names
    assert not {"ex_ante_vol_annual", "net_exposure_abs", "gross", "single_name_long"} & names
    active = book.cash - base.inputs.index_weights[:, 0]
    assert value_of(report, "single_name_active_abs") == pytest.approx(np.abs(active).max())
    assert value_of(report, "gross_hard") == pytest.approx(book.cash.sum())
    assert value_of(report, "overlay_gross_hard") == pytest.approx(0.05)
    total = active - 0.05 * base.inputs.index_weights[:, 0]
    assert value_of(report, "active_beta_abs_hard") == pytest.approx(abs(base.inputs.beta @ total))
    for name in LongOnlyLimits.model_fields:
        value = value_of(report, name)
        level = getattr(LONG_ONLY.long_only, name)
        new = (
            SoftHard(soft=0.8 * value, hard=0.9 * value)
            if isinstance(level, SoftHard)
            else 0.9 * value
        )
        rules = LONG_ONLY.long_only.model_copy(update={name: new})
        got = replace(base, risk=LONG_ONLY.model_copy(update={"long_only": rules})).report(book)
        assert name in {limit.name for limit in got.limits if limit.action == "block"}


def test_a_long_only_book_is_measured_against_its_benchmark() -> None:
    base = ready(2, LONG_ONLY)
    weights = base.inputs.index_weights[:, 0]
    index = base.report(Holdings(weights, np.zeros(N), np.zeros(1)))
    assert index.var.var == pytest.approx(0, abs=1e-12)
    assert index.historical["S6"].pnl == 0
    losses = {name: shock.loss for name, shock in index.hypothetical.items() if shock.loss}
    assert set(losses) == {"H5"}  # selling it still costs
    with pytest.raises(ValueError, match="benchmark"):
        replace(base, inputs=replace(base.inputs, benchmark=None)).report(base.inputs.current)


@pytest.mark.parametrize("seed", range(4))
def test_the_table_agrees_with_the_optimiser(seed: int) -> None:
    """The same book against the same soft limits, worked out twice."""
    base = ready(seed)
    inputs = base.inputs
    optimiser = build_constraints(inputs, CONFIG, RISK).violations(inputs, inputs.current)
    report = base.report(inputs.current)
    x = inputs.current.net
    assert value_of(report, "single_name_long") == pytest.approx(x.max())
    assert value_of(report, "single_name_short") == pytest.approx(-x.min())
    rows = {(limit.name, limit.where): limit for limit in report.limits}
    assert ("single_name_long", str(inputs.risk.ids[int(x.argmax())])) in rows
    names = {
        "net": "net_exposure_abs", "beta": "predicted_beta_abs", "gross": "gross",
        "non_fno_gross": "non_fno_gross", "top_ten": "top10_gross",
        "sector_net": "sector_net_abs", "sector_gross": "sector_gross",
        "group_net": "business_group_net_abs", "group_gross": "business_group_gross",
        "style": "style_exposure_abs_std",
    }  # fmt: skip
    mine = {
        key: limit.value - limit.soft
        for key, limit in rows.items()
        if key[0] in names.values() and limit.action != "none"
    }
    theirs = {}
    for name, excess in optimiser.items():
        kind, _, where = name.partition(":")
        if kind in names:
            theirs[names[kind], where] = excess
    assert len(theirs) > 3
    assert mine == pytest.approx(theirs)


def test_names_with_a_tight_band_count_double() -> None:
    fno = np.arange(N) >= 3
    inputs = replace(day(N, 0), fno=fno, band=np.where(fno, np.nan, [0.05, 0.1, 0.02] * 20))
    cash = np.where(np.arange(N) < 3, 0.02, 0.0)
    base = ready(0, inputs=inputs)
    report = base.report(Holdings(cash, np.zeros(N), np.zeros(1)))
    assert value_of(report, "non_fno_gross") == pytest.approx(0.02 * (2 + 1 + 2))
    row = build_constraints(inputs, CONFIG, RISK)
    np.testing.assert_array_equal(
        row.gross_rows[row.gross_names.index("non_fno_gross")][:4], [2, 1, 2, 0]
    )


def test_only_what_gets_worse_is_stopped() -> None:
    """One sector over its hard limit: less of it may go, not at the price of another."""
    base = ready(0)
    sector = base.inputs.sector

    def book(**net: float) -> RiskReport:
        cash = np.zeros(N)
        for code, weight in net.items():
            members = np.flatnonzero(sector == int(code[1:]))
            cash[members] = weight / len(members)
        return base.report(Holdings(cash, np.zeros(N), np.zeros(1)))

    def stopped(before: RiskReport, after: RiskReport) -> set[str]:
        return {x.where for x in blocked(before, after) if x.name == "sector_net_abs"}

    held = book(s1=0.08, s2=0.03)
    assert stopped(held, book(s1=0.07, s2=0.03)) == set()
    assert stopped(held, book(s1=0.09, s2=0.03)) == {"1"}
    assert stopped(held, book(s1=0.02, s2=0.07)) == {"2"}


# ------------------------------------------------------------------------------ the day


def test_a_limit_the_optimiser_does_not_know_makes_the_book_smaller() -> None:
    """The last days were wilder than the slow risk model says, so VaR is too high."""
    config = CONFIG.model_copy(update={"gamma_trade": 0.0, "turnover_max": 5.0})
    base = ready(1)
    inputs = replace(base.inputs, current=NOTHING, adv=np.maximum(base.inputs.adv, 2.0))
    calm = replace(base, inputs=inputs, episodes={})
    wild = replace(calm, sample=sample_of(inputs, 3.0))
    sizes = lot_sizes(inputs)
    first, second = (plan_day(d, FULL, sizes, config) for d in (calm, wild))
    assert first.exposure == FULL
    soft = RISK.limits.var_1d_99.soft
    assert wild.report(first.rounded.book).var.var > 1.3 * soft
    assert 0.9 * soft < second.after.var.var <= soft + 1e-6
    assert second.may_trade
    assert second.exposure.limits == second.exposure.total < 0.8
    # an exposure below 1 is where the search begins
    third = plan_day(wild, replace(second.exposure, drawdown=0.5), sizes, config)
    assert third.exposure.limits == second.exposure.limits
    assert third.after.var.var < 0.6 * soft


def test_limits_block_in_a_simulation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Acceptance (build plan P3-12). On day 6 the market turns three times as volatile
    before the risk model notices. On day 10 the optimiser runs with limits three times too
    wide."""
    base = ready(1)
    config = CONFIG.model_copy(update={"gamma_trade": 0.05})
    levels = {name: getattr(RISK.limits, name) for name in BOTH_LEVELS}
    loose = {k: SoftHard(soft=3 * v.soft, hard=3 * v.hard) for k, v in levels.items()}
    wrong = RISK.model_copy(update={"limits": RISK.limits.model_copy(update=loose)})
    inputs = replace(base.inputs, current=NOTHING)
    sizes, level = lot_sizes(inputs), RISK.limits.var_1d_99
    calm, wild = sample_of(inputs), sample_of(inputs, 3.0)
    plans, books, unchecked = [], [], NOTHING
    for session in range(12):
        sample = calm if session < 6 else wild
        today = replace(base, inputs=inputs, episodes={}, sample=sample)
        if session == 10:
            monkeypatch.setattr(module, "optimise", lambda i, c, _: optimise(i, c, wrong))
        plan = plan_day(today, FULL, sizes, config)
        unchecked = optimise(replace(inputs, current=unchecked), config, RISK).book
        if plan.may_trade:
            inputs = replace(inputs, current=plan.rounded.book)
        plans.append(plan)
        books.append(inputs.current)
    assert all(plan.may_trade for plan in plans[:10])
    # the shock takes the book over the hard level, the tickets of the day bring it back
    assert plans[5].after.var.var < 0.5 * level.hard
    assert plans[6].before.var.var > level.hard
    assert all(plan.after.var.var <= level.soft + 1e-6 for plan in plans[6:10])
    assert today.report(unchecked).var.var > level.hard  # without the check it stays there
    for plan in plans[10:]:  # the wrong limits: no ticket goes out
        assert plan.blocked
        assert not plan.rounded.violations  # the optimiser sees nothing wrong
        assert not plan.may_trade
    assert books[11] is books[10] is books[9]
