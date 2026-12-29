"""Regime model (P3-07): the hidden Markov model against brute force, no use of later
weeks anywhere (with a smoothed model shown being caught), the rules overlay, the
fallback, and what a regime is allowed to change."""

from __future__ import annotations

import datetime as dt
import itertools
import math

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.stats import multivariate_normal

from bt.eval.pitfalls import audit_causal_features
from bt.signals import regime as rg
from bt.signals.regime_config import RegimeConfig, load_regime
from tests.conftest import CONFIG_DIR
from tests.unit.signals.member_fixtures import weekdays

SPEC = load_regime(CONFIG_DIR)
FAST = SPEC.model_copy(
    update={
        "hmm": SPEC.hmm.model_copy(
            update={"restarts": 5, "min_weeks": 156, "first_date": dt.date(2008, 1, 1)}
        )
    }
)
TRUE_MEANS = np.array([[0.02, -2.2, 13.0], [0.005, -1.7, 19.0], [-0.06, -1.0, 34.0]])
TRUE_MOVE = np.array([[0.96, 0.04, 0.0], [0.03, 0.94, 0.03], [0.0, 0.08, 0.92]])


def simulate(weeks: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    state = np.zeros(weeks, dtype=int)
    for w in range(1, weeks):
        state[w] = rng.choice(3, p=TRUE_MOVE[state[w - 1]])
    spread = np.array([[0.02, 0.2, 1.5], [0.03, 0.2, 2.5], [0.06, 0.3, 6.0]])
    return TRUE_MEANS[state] + spread[state] * rng.standard_normal((weeks, 3)), state


class Market:
    """12 years of daily data whose volatility and drift switch between three states."""

    def __init__(self) -> None:
        rng = np.random.default_rng(12)
        days = weekdays(3001, dt.date(2008, 1, 1))
        n = len(days) - 1
        state = np.zeros(n, dtype=int)
        move = np.array([[0.994, 0.006, 0.0], [0.005, 0.990, 0.005], [0.0, 0.015, 0.985]])
        for t in range(1, n):
            state[t] = rng.choice(3, p=move[state[t - 1]])
        self.state = state
        sd = np.array([0.006, 0.011, 0.024])[state]
        drift = np.array([0.0008, 0.0004, -0.0015])[state]
        self.momentum = rng.standard_normal(n) * sd * 0.7
        breadth = np.clip(np.array([0.75, 0.5, 0.2])[state] + rng.normal(0, 0.05, n), 0, 1)
        self.series = rg.MarketSeries(
            tuple(days[:n]),
            days[n],
            1000 * np.exp(np.cumsum(drift + sd * rng.standard_normal(n))),
            sd * math.sqrt(252) * 100 * np.exp(rng.normal(0, 0.25, n)),
            breadth,
            7 + np.cumsum(rng.normal(0, 0.03, n)),
            70 * np.exp(np.cumsum(rng.normal(0, 0.003, n))),
            5000 * np.exp(np.cumsum(rng.normal(0, 0.015, n))),
            rng.normal(0, 1e-4, n),
        )


@pytest.fixture(scope="module")
def market() -> Market:
    return Market()


@pytest.fixture(scope="module")
def path(market: Market) -> rg.RegimePath:
    return rg.regime_path(market.series, FAST)


# -------------------------------------------------------------------------------- config


def test_config_is_the_spec() -> None:
    h, r, u = SPEC.hmm, SPEC.rules, SPEC.use
    assert (h.states, h.restarts, h.first_date) == (3, 20, dt.date(2006, 1, 1))
    assert (r.lookback_weeks, r.stress_vix_percentile) == (156, 80.0)
    assert (r.rebound_weeks, r.rebound_return, r.risk_on_breadth) == (8, 0.05, 0.60)
    assert (u.stress_probability, u.min_state_weeks, u.min_t) == (0.6, 104, 2.0)
    g = SPEC.momentum_guard
    assert (g.volatility_sessions, g.rebound_multiplier) == (126, 0.5)
    base = SPEC.model_dump()
    for part, change in (
        ("hmm", {"states": 4}),  # at most three states
        ("use", {"min_t": 1.5}),
        ("use", {"min_state_weeks": 52}),
    ):
        with pytest.raises(ValidationError):
            RegimeConfig.model_validate({**base, part: {**base[part], **change}})


# ------------------------------------------------------------------------------ features


def test_week_ends() -> None:
    days = [dt.date(2024, 1, d) for d in (1, 2, 3, 4, 5, 8, 9, 10, 11, 15, 16)]  # 12th closed
    ends = rg.week_end_rows(days, dt.date(2024, 1, 17))
    assert [days[t] for t in ends] == [dt.date(2024, 1, 5), dt.date(2024, 1, 11)]
    # the last week counts once the next session is in another week
    assert rg.week_end_rows(days, dt.date(2024, 1, 22))[-1] == len(days) - 1


def test_features_against_their_definition(market: Market) -> None:
    s = market.series
    f = rg.weekly_features(s, SPEC.features)
    for w in (13, 60, len(f.rows) - 1):
        t = int(f.rows[w])
        assert f.index_return[w] == pytest.approx(math.log(s.index[t] / s.index[f.rows[w - 4]]))
        back = int(f.rows[w - 13])
        daily = np.diff(np.log(s.index[back : t + 1]))
        assert f.log_volatility[w] == pytest.approx(math.log(daily.std(ddof=1) * math.sqrt(252)))
        assert f.vix[w] == s.vix[t]
        assert s.gsec_10y is not None
        assert s.usdinr is not None
        assert s.fpi_flow_share is not None
        assert f.gsec_change[w] == pytest.approx(s.gsec_10y[t] - s.gsec_10y[back])
        assert f.usdinr_change[w] == pytest.approx(math.log(s.usdinr[t] / s.usdinr[back]))
        assert f.fpi_flow[w] == pytest.approx(s.fpi_flow_share[f.rows[w - 4] + 1 : t + 1].sum())
        if t >= 199:
            assert f.below_average[w] == (s.index[t] < s.index[t - 199 : t + 1].mean())
    assert np.isnan(f.index_return[:4]).all()
    assert not f.average_known[f.rows < 199].any()
    assert f.average_known[f.rows >= 199].all()


# --------------------------------------------------------------------------------- model


def small_params(rng: np.random.Generator) -> rg._Params:
    cov = np.stack([a @ a.T + np.eye(2) for a in rng.standard_normal((3, 2, 2))])
    return rg._Params(
        rng.dirichlet(np.ones(3))[None],
        rng.dirichlet(np.ones(3), size=3)[None],
        rng.standard_normal((1, 3, 2)),
        cov[None],
    )


def test_filter_against_every_path() -> None:
    """P(state t | weeks to t) and the likelihood, by summing over all state paths."""
    rng = np.random.default_rng(0)
    p = small_params(rng)
    x = rng.standard_normal((6, 2))
    density = np.array(
        [[multivariate_normal.pdf(row, p.mean[0, k], p.cov[0, k]) for k in range(3)] for row in x]
    )
    got, likelihood, _ = rg._forward(rg._log_density(x, p), p)
    for t in range(6):
        weight = np.zeros(3)
        for states in itertools.product(range(3), repeat=t + 1):
            value = p.start[0, states[0]] * density[0, states[0]]
            for s in range(1, t + 1):
                value *= p.move[0, states[s - 1], states[s]] * density[s, states[s]]
            weight[states[-1]] += value
        np.testing.assert_allclose(got[0, t], weight / weight.sum(), rtol=1e-10)
    assert likelihood[0] == pytest.approx(math.log(weight.sum()))


def test_em_never_lowers_the_likelihood() -> None:
    x, _ = simulate(300, 1)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    rng = np.random.default_rng(2)
    p = rg._Params(
        np.full((4, 3), 1 / 3),
        np.stack([rng.dirichlet(np.ones(3), size=3) for _ in range(4)]),
        z[rng.integers(0, 300, (4, 3))],
        np.broadcast_to(np.eye(3), (4, 3, 3, 3)).copy(),
    )
    seen = []
    for _ in range(40):
        p, likelihood = rg._em_step(z, p, 1e-9)
        seen.append(likelihood)
    assert (np.diff(np.array(seen), axis=0) > -1e-3).all()
    assert (seen[-1] > seen[0] + 50).all()


def test_fit_recovers_the_states() -> None:
    x, state = simulate(1500, 3)
    days = [dt.date(2000, 1, 7) + dt.timedelta(weeks=w) for w in range(1500)]
    fit = rg.fit_hmm(x, days, FAST.hmm)
    assert fit.converged
    assert (np.diff(fit.means[:, 1]) > 0).all()  # calm, normal, stress
    np.testing.assert_allclose(fit.means[:, 1:], TRUE_MEANS[:, 1:], rtol=0.06)
    np.testing.assert_allclose(fit.means[:, 0], TRUE_MEANS[:, 0], atol=0.01)
    np.testing.assert_allclose(fit.transitions, TRUE_MOVE, atol=0.04)
    p = fit.filtered(x)
    np.testing.assert_allclose(p.sum(axis=1), 1)
    assert (p.argmax(axis=1) == state).mean() > 0.95
    again = rg.fit_hmm(x, days, FAST.hmm)
    np.testing.assert_array_equal(again.params.mean, fit.params.mean)
    assert fit.record.rows == 1500


def test_fit_refuses_bad_input() -> None:
    x, _ = simulate(300, 4)
    days = [dt.date(2000, 1, 7) + dt.timedelta(weeks=w) for w in range(300)]
    with pytest.raises(ValueError, match="260 are needed"):
        rg.fit_hmm(x[:200], days[:200], SPEC.hmm)
    with pytest.raises(ValueError, match="every feature"):
        rg.fit_hmm(np.where(np.arange(300)[:, None] == 5, np.nan, x), days, SPEC.hmm)
    with pytest.raises(ValueError, match="does not vary"):
        rg.fit_hmm(np.column_stack([x[:, :2], np.ones(300)]), days, SPEC.hmm)


# ------------------------------------------------------------- acceptance: no later weeks


@pytest.mark.pitfall("P1")
def test_p1_filtered_probabilities_do_not_need_later_weeks() -> None:
    x, _ = simulate(400, 5)
    days = [dt.date(2000, 1, 7) + dt.timedelta(weeks=w) for w in range(400)]
    fit = rg.fit_hmm(x, days, SPEC.hmm)
    assert audit_causal_features(lambda n: {"p": fit.filtered(x[:n])}, 400) == []
    poisoned = x.copy()
    poisoned[200:] += 100.0
    np.testing.assert_array_equal(fit.filtered(poisoned)[:200], fit.filtered(x)[:200])


@pytest.mark.pitfall("P1", catches=True)
def test_p1_a_smoothed_model_is_caught() -> None:
    """The same parameters with the backward pass, P(state t | all weeks): the audit that
    the filter passes refuses it."""
    x, _ = simulate(400, 5)
    days = [dt.date(2000, 1, 7) + dt.timedelta(weeks=w) for w in range(400)]
    fit = rg.fit_hmm(x, days, SPEC.hmm)

    def smoothed(n: int) -> dict[str, np.ndarray]:
        z = (x[:n] - fit.centre) / fit.spread
        p, _, ratio = rg._forward(rg._log_density(z, fit.params), fit.params)
        ahead, out = np.ones(3), p[0].copy()
        for t in range(n - 2, -1, -1):
            ahead = fit.transitions @ (ratio[0, t + 1] * ahead)
            out[t] = p[0, t] * ahead
        return {"p": out}

    np.testing.assert_allclose(smoothed(400)["p"].sum(axis=1), 1)
    found = audit_causal_features(smoothed, 400, tolerance=1e-9)
    assert found


@pytest.mark.pitfall("P1")
def test_p1_the_whole_path_does_not_need_later_days(market: Market) -> None:
    """Refits, stability verdicts, rules, labels and the momentum guard, rebuilt from the
    data as it stood after n sessions."""

    def compute(n: int) -> dict[str, np.ndarray]:
        got = rg.regime_path(market.series.first(n), FAST)
        rebound = got.daily(got.flags.rebound, n, 0.0) > 0
        guard = rg.momentum_multiplier(market.momentum[:n], rebound, SPEC.momentum_guard)
        names = {"calm": 0.0, "normal": 1.0, "stress": 2.0, "unknown": 3.0}
        return {
            "stress": got.daily(got.stress, n, 0.0),
            "label": np.array([names[label] for label in got.daily_labels(n)]),
            "pressure": got.daily(got.pressure, n, np.nan),
            "guard": guard.multiplier,
        }

    rows = len(market.series.sessions)
    assert audit_causal_features(compute, rows, samples=3, shortest=900) == []


@pytest.mark.pitfall("P1", catches=True)
def test_p1_a_model_fitted_on_all_weeks_is_caught(market: Market) -> None:
    def compute(n: int) -> dict[str, np.ndarray]:
        f = rg.weekly_features(market.series.first(n), SPEC.features)
        x = f.model_matrix()[13:]
        fit = rg.fit_hmm(x, f.days[13:], FAST.hmm)
        out = np.zeros(n)
        out[f.rows[13:]] = fit.filtered(x)[:, 2]
        return {"stress": out}

    rows = len(market.series.sessions)
    assert audit_causal_features(compute, rows, samples=2, shortest=1500, tolerance=1e-4)


# ------------------------------------------------------------------------------ the path


def test_path_finds_the_stress_weeks(market: Market, path: rg.RegimePath) -> None:
    truth = market.state[path.features.rows]
    served = np.array([s == "hmm" for s in path.source])
    assert served.mean() > 0.4
    assert np.isfinite(path.probabilities[served]).all()
    assert np.isnan(path.probabilities[~served]).all()
    # stress is seen late, never early: compare within the served weeks
    stressed = path.stressed(SPEC.use)
    assert stressed[served & (truth == 2)].mean() > 0.7
    assert stressed[served & (truth == 0)].mean() < 0.1
    first = path.refits[0].fit.record
    assert first.rows >= 156
    week = path.features.days.index(first.fit_end)
    assert not served[: week + 1].any()  # a refit serves the weeks after it
    for before, after in itertools.pairwise(path.refits):
        assert after.fit.record.fit_end > before.fit.record.fit_end
        assert after.fit.record.fit_start == first.fit_start
    assert len(path.daily_labels(50)) == 50
    assert path.daily_labels(3)[0] == "unknown"


def test_unstable_refits_leave_it_to_the_rules(market: Market) -> None:
    strict = FAST.model_copy(update={"hmm": FAST.hmm.model_copy(update={"min_state_share": 0.33})})
    got = rg.regime_path(market.series.first(1500), strict)
    assert got.refits
    assert not any(r.stable for r in got.refits)
    assert set(got.source) == {"rules"}
    np.testing.assert_array_equal(got.stress, got.flags.stress.astype(float))
    ready = np.flatnonzero(got.flags.ready)
    assert {got.labels[w] for w in ready} <= {"stress", "calm", "normal"}


def test_gap_in_the_vix_is_an_error(market: Market) -> None:
    s = market.series.first(1200)
    vix = s.vix.copy()
    vix[:100] = np.nan  # the series starts later: fine
    late = rg.MarketSeries(s.sessions, s.next_session, s.index, vix)
    got = rg.regime_path(late, FAST)
    assert got.refits[0].fit.record.fit_start > s.sessions[99]
    vix[600:610] = np.nan
    with pytest.raises(ValueError, match="gap"):
        rg.regime_path(rg.MarketSeries(s.sessions, s.next_session, s.index, vix), FAST)


# --------------------------------------------------------------------------------- rules


def features(**columns: np.ndarray) -> rg.WeeklyFeatures:
    n = len(columns["vix"])
    nan = np.full(n, np.nan)
    base = {
        "index_return": np.zeros(n),
        "log_volatility": nan,
        "gsec_change": nan,
        "usdinr_change": nan,
        "brent_change": nan,
        "fpi_flow": nan,
        "breadth": nan,
        "below_average": np.zeros(n, dtype=bool),
        "average_known": np.ones(n, dtype=bool),
    }
    days = tuple(dt.date(2010, 1, 1) + dt.timedelta(weeks=w) for w in range(n))
    return rg.WeeklyFeatures(np.arange(n) * 5 + 4, days, **{**base, **columns})  # type: ignore[arg-type]


def test_rules_by_hand() -> None:
    n = 120
    vix = 15.0 + np.tile([0.0, 1.0, 2.0, 3.0], 30)
    vix[[95, 99, 100, 103]] = 40.0
    below = np.zeros(n, dtype=bool)
    below[95:104] = True
    ret = np.zeros(n)
    ret[[98, 104, 107, 108]] = 0.06
    breadth = np.full(n, 0.7)
    breadth[112] = 0.5
    got = rg.rule_flags(
        features(vix=vix, below_average=below, index_return=ret, breadth=breadth), SPEC.rules
    )
    assert not got.ready[:51].any()
    assert got.ready[51:].all()
    # above the 80th percentile (18) and below the average
    assert np.flatnonzero(got.stress).tolist() == [95, 99, 100, 103]
    # +6% while stress lies within the last 8 weeks: 98, 104, 107 and 108 (103 + 5)
    assert np.flatnonzero(got.rebound).tolist() == [98, 104, 107, 108]
    assert got.risk_on[108]  # VIX 15 against a median near 16.5, breadth 70%
    assert not got.risk_on[112]  # breadth 50%
    assert not got.risk_on[111]  # VIX 18
    late = ret.copy()
    late[111] = 0.06  # 8 weeks after the last stress week: outside
    again = rg.rule_flags(features(vix=vix, below_average=below, index_return=late), SPEC.rules)
    assert not again.rebound[111]
    assert not again.risk_on.any()  # never without breadth


def test_macro_pressure() -> None:
    rng = np.random.default_rng(6)
    parts = {k: rng.standard_normal(300) for k in ("gsec_change", "usdinr_change", "brent_change")}
    flow = rng.standard_normal(300)
    f = features(vix=np.full(300, 15.0), fpi_flow=flow, **parts)
    got = rg.macro_pressure(f, SPEC.macro_pressure)
    assert np.isnan(got[:103]).all()
    window = slice(299 - 259, 300)
    z = [(v[299] - v[window].mean()) / v[window].std() for v in (*parts.values(), -flow)]
    assert got[299] == pytest.approx(np.mean(z))
    without = features(vix=np.full(300, 15.0), **parts)
    assert np.isnan(rg.macro_pressure(without, SPEC.macro_pressure)).all()


# ----------------------------------------------------------------------------------- use


def test_momentum_multiplier() -> None:
    rng = np.random.default_rng(7)
    calm, wild = 0.005, 0.02
    returns = np.concatenate([rng.normal(0, calm, 800), rng.normal(0, wild, 300)])
    rebound = np.zeros(1100, dtype=bool)
    rebound[1090:] = True
    got = rg.momentum_multiplier(returns, rebound, SPEC.momentum_guard)
    assert (got.multiplier[: 125 + 251] == 1).all()  # no target yet
    assert got.multiplier[790] > 0.85
    t = 1000
    vol = returns[t - 125 : t + 1].std(ddof=1) * math.sqrt(252)
    assert got.volatility[t] == pytest.approx(vol)
    assert got.target[t] == pytest.approx(np.median(got.volatility[125 : t + 1]))
    assert got.multiplier[t] == pytest.approx(got.target[t] / vol)
    assert got.multiplier[t] < 0.35
    assert got.multiplier[1095] == pytest.approx(0.5 * got.target[1095] / got.volatility[1095])
    assert ((got.multiplier >= 0) & (got.multiplier <= 1)).all()
    with pytest.raises(ValueError, match="every session"):
        rg.momentum_multiplier(np.full(5, np.nan), rebound[:5], SPEC.momentum_guard)


def test_only_momentum_is_scaled() -> None:
    weights = {"MOM": 0.3, "VOL": 0.4, "STR": -0.1}
    families = {"MOM": "momentum", "VOL": "low_risk", "STR": "others"}
    assert rg.guard_weights(weights, families, 0.5) == {"MOM": 0.15, "VOL": 0.4, "STR": -0.1}
    with pytest.raises(ValueError, match="between 0 and 1"):
        rg.guard_weights(weights, families, 1.2)


def test_states_need_their_history(path: rg.RegimePath, market: Market) -> None:
    fit = path.refits[-1].fit
    allowed = rg.states_with_history(path, SPEC.use)
    for name, share in zip(rg.STATES, fit.state_share, strict=True):
        assert (name in allowed) == (share * fit.record.rows >= 104)
    assert rg.states_with_history(rg.regime_path(market.series.first(300), FAST), SPEC.use) == ()


def test_conditional_use_is_t18() -> None:
    rng = np.random.default_rng(8)
    days = weekdays(2500, dt.date(2015, 1, 1))
    base = rng.normal(0.04, 0.1, 2500)
    better = base + rng.normal(0.01, 0.05, 2500)
    got = rg.conditional_use(better, base, days, SPEC.use, horizon=5)
    assert got.enabled
    assert got.t > 2
    assert got.dates == sum(d >= dt.date(2018, 1, 1) for d in days)
    assert got.conditional > got.unconditional
    early = np.where(np.array([d.year < 2018 for d in days]), base + 1.0, base)
    assert not rg.conditional_use(early, base, days, SPEC.use, horizon=5).enabled
    noise = base + rng.normal(0, 0.05, 2500)
    assert not rg.conditional_use(noise, base, days, SPEC.use, horizon=5).enabled
    with pytest.raises(ValueError, match="too few"):
        rg.conditional_use(base[:100], base[:100], days[:100], SPEC.use, horizon=5)
