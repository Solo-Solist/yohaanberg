"""From the panels to scores and expected returns (P4-03)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.data.master.identifiers import Attr
from bt.factors.price_volume import PRICE_VOLUME, compute_price_volume, daily_returns
from bt.factors.stage_a import rank_ic_series
from bt.signals.core import Signals, work_out
from bt.signals.panels import Panels, read_panels
from bt.signals.targets import build_targets
from tests.unit.signals.market_fixtures import CONFIG, SHORT, Market, made_up

CORE = tuple(name for name, d in PRICE_VOLUME.items() if d.tier == "CORE")
ROWS, NAMES, EARLIER = 760, 40, 735


@pytest.fixture(scope="module")
def market(nse: TradingCalendar) -> Market:
    market = made_up(nse, rows=ROWS, names=NAMES, seed=4, drift=0.0015)
    market.split(3, 700, 5)
    market.dividend(5, 740, "0.03")
    market.quiet(6, slice(720, 723))
    market.fact(7, Attr.SURV_ASM_LT, "1", 730)
    return market


@pytest.fixture(scope="module")
def panels(market: Market) -> Panels:
    return read_panels(market.view(), CONFIG)


@pytest.fixture(scope="module")
def signals(panels: Panels) -> Signals:
    return work_out(panels, SHORT, CORE)


def test_the_steps_follow_one_another(signals: Signals, panels: Panels) -> None:
    assert (signals.sessions, signals.ids) == (panels.panel.sessions, panels.panel.ids)

    def first(panel: np.ndarray) -> int:
        return int(np.flatnonzero(np.isfinite(panel).any(axis=1))[0])

    scored = int(np.flatnonzero(signals.scored.any(axis=1))[0])
    assert scored == 252  # a year of prices for the momentum factors
    assert first(signals.score) == max(
        signals.sessions.index(fits[0].as_of) for fits in signals.fits.values()
    )
    expected = {h: first(panel) for h, panel in signals.calibrated.expected.items()}
    assert set(expected) == {5, 21, 63}
    assert all(row > first(signals.score) for row in expected.values())
    assert signals.missing == ""


def test_the_first_weights_come_with_the_twelfth_finished_label(
    signals: Signals, panels: Panels
) -> None:
    sessions = signals.sessions
    ends = [t for t in range(252, ROWS - 1) if sessions[t].month != sessions[t + 1].month]
    for horizon, fits in signals.fits.items():
        known = ends[11] + 1 + horizon
        assert fits[0].as_of == next(sessions[t] for t in ends if t >= known)
        assert (fits[0].shrunk.months <= 12).all()
        assert fits[0].shrunk.months.max() == 12
        assert fits[-1].as_of == sessions[ends[-1]]
        assert len(fits) == sum(t >= known for t in ends)
    # A label of 63 sessions needs a wider gap around a test fold than one of 5.
    embargo = {h: fits[0].ridge.embargo for h, fits in signals.fits.items()}
    assert embargo[5] < embargo[21] < embargo[63]


def test_the_monthly_ics_are_those_that_are_known(signals: Signals) -> None:
    assert signals.history.keys() == {5, 21, 63}
    for horizon, (factors, score) in signals.history.items():
        assert factors.factors == tuple(sorted(CORE))
        assert score.factors == ("the score",)
        assert factors.known_on == score.known_on
        assert factors.known_on[-1] <= signals.sessions[-1]
        assert np.isfinite(factors.ic[-1]).sum() == 8  # a beta needs three years of prices
        # what the weights make of them can only be judged from the first weights on
        first = signals.fits[horizon][0].as_of
        judged = np.isfinite(score.ic[:, 0])
        assert judged.tolist() == [day >= first for day in score.decided_on]


def test_only_the_factors_that_were_asked_for_get_a_weight(signals: Signals) -> None:
    assert set(signals.factors) == set(CORE)
    for fits in signals.fits.values():
        assert set(fits[-1].weights) | set(fits[-1].excluded) == set(CORE)
        # The beta of Frazzini and Pedersen needs 750 sessions before its first value.
        assert "BETA_BAB" in fits[-1].excluded
        assert len(fits[-1].weights) >= 7


def test_the_score_finds_what_is_in_the_market(signals: Signals, panels: Panels) -> None:
    """Out of sample: what is planted is a drift that lasts, so the winners go on."""
    beta = np.ones(signals.score.shape)
    label = build_targets(
        panels.panel, beta, SHORT.factors.targets, max_stale_sessions=5
    )[21].residual  # fmt: skip
    ic = rank_ic_series(signals.score, label, signals.scored, 30)
    assert np.isfinite(ic).sum() > 150
    assert np.nanmean(ic) > 0.05
    last, score = signals.calibrated.expected[21][-1], signals.score[-1]
    assert last[np.nanargmax(score)] > 0 > last[np.nanargmin(score)]
    assert np.nanmax(np.abs(last)) < 0.10


def test_a_share_outside_the_universe_has_no_score(signals: Signals, panels: Panels) -> None:
    assert np.isfinite(signals.score[728, 7])
    assert np.isnan(signals.score[729:, 7]).all()  # on the list of ASM from the next day
    assert (np.isfinite(signals.score[-1]) == panels.panel.universe[-1]).all()
    for panel in (signals.calibrated.top, *signals.calibrated.expected.values()):
        assert np.isnan(panel[-1, 7])


def test_the_volatility_is_that_of_the_residual_return(signals: Signals, panels: Panels) -> None:
    panel, j = panels.panel, 10
    beta = np.nan_to_num(compute_price_volume(panel, CONFIG.factors)["BETA_BAB"], nan=1.0)
    _, prices = daily_returns(panel.close, 5)
    own = []
    for t in range(ROWS - 63, ROWS):
        known = t - 2  # members, weights and betas of the evening two sessions before
        r = prices[t] / prices[t - 1] - 1
        market = panel.market[t]
        group = panel.universe[known] & (panel.sector[known] == panel.sector[known, j])
        group &= np.isfinite(r)
        weight = panel.mcap[known, group]
        sector = np.average(r[group], weights=weight)
        sector_beta = np.average(beta[known, group], weights=weight)
        own.append(r[j] - beta[known, j] * market - (sector - sector_beta * market))
    assert signals.volatility[-1, j] == pytest.approx(np.std(own, ddof=1))


def test_a_share_that_misses_too_much_is_not_scored(panels: Panels) -> None:
    rules = SHORT.factors.preprocess
    strict = replace(
        SHORT,
        factors=SHORT.factors.model_copy(
            update={"preprocess": rules.model_copy(update={"max_missing_share": 0.10})}
        ),
    )
    # One of the nine is the beta, which takes 750 returns over three days.
    got = work_out(panels, strict, CORE)
    assert np.flatnonzero(got.scored.any(axis=1))[0] == 752
    assert got.missing.startswith("no weights yet")
    assert np.isnan(got.score).all()
    assert all(fits == [] for fits in got.fits.values())
    assert np.isnan(got.calibrated.expected[21]).all()


def test_what_is_missing_is_named(signals: Signals) -> None:
    score = signals.score.copy()
    score[-1] = np.nan
    assert replace(signals, score=score).missing.startswith("no weights yet")
    none = {h: np.full(p.shape, np.nan) for h, p in signals.calibrated.expected.items()}
    calibrated = replace(signals.calibrated, expected={**signals.calibrated.expected, 63: none[63]})
    assert replace(signals, calibrated=calibrated).missing.startswith("no expected returns yet")
    scored = signals.scored.copy()
    scored[-1] = False
    assert replace(signals, scored=scored).missing.startswith("no share can be scored")


@pytest.mark.pitfall("P1")
@pytest.mark.pitfall("P20")
def test_an_evening_gives_what_it_would_have_given_then(signals: Signals, market: Market) -> None:
    """The same numbers, whether a session is the last one or lies weeks back."""
    then = work_out(read_panels(market.view(EARLIER), CONFIG), SHORT, CORE)
    rows = EARLIER + 1
    assert then.sessions == signals.sessions[:rows]
    assert (then.scored == signals.scored[:rows]).all()
    assert then.score == pytest.approx(signals.score[:rows], nan_ok=True, abs=1e-9)
    assert then.volatility == pytest.approx(signals.volatility[:rows], nan_ok=True)
    for name in CORE:
        assert then.factors[name] == pytest.approx(
            signals.factors[name][:rows], nan_ok=True, abs=1e-9
        ), name
    for horizon in (5, 21, 63):
        assert then.calibrated.expected[horizon] == pytest.approx(
            signals.calibrated.expected[horizon][:rows], nan_ok=True, abs=1e-12
        )
        ours, later = then.fits[horizon], signals.fits[horizon]
        assert len(ours) < len(later)
        for one, other in zip(ours, later, strict=False):
            assert one.weights == pytest.approx(other.weights)
    assert then.calibrated.top == pytest.approx(
        signals.calibrated.top[:rows], nan_ok=True, abs=1e-9
    )
