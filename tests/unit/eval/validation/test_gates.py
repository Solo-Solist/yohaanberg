"""Promotion gates G1 to G6 (P2-07): thresholds can only be tightened; synthetic noise
fails the gates and a planted signal passes them (spec 08 A6, A7)."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import fields

import numpy as np
import pytest
from scipy.signal import lfilter

from bt.costs.model import CostModel
from bt.eval import metrics as m
from bt.eval.prices import PriceSet
from bt.eval.validation import cv, gates, overfit, spa
from bt.eval.vector import VectorCosts, Weights, vector_backtest
from tests.conftest import CONFIG_DIR

# ------------------------------------------------------------------ thresholds


def test_thresholds_are_the_spec_values() -> None:
    """Spec 08 s5.3. A change here is a change of the gates and needs the spec changed."""
    assert {
        f.name: getattr(gates.SPEC_THRESHOLDS, f.name) for f in fields(gates.GateThresholds)
    } == {
        "g1_t_new": 3.0,
        "g1_t_replication": 2.0,
        "g2_median_sharpe": 0.5,
        "g2_share_positive": 0.8,
        "g2_drawdown_multiple": 1.5,
        "g3_dsr": 0.95,
        "g4_pbo": 0.10,
        "g4_prob_oos_loss": 0.20,
        "g5_expected_max_sharpe": 1.0,
        "g5_alpha": 0.05,
        "g6_p_value": 0.05,
    }


@pytest.mark.parametrize(
    "looser",
    [
        {"g1_t_new": 2.5},
        {"g1_t_replication": 1.9},
        {"g2_median_sharpe": 0.4},
        {"g2_share_positive": 0.7},
        {"g2_drawdown_multiple": 2.0},
        {"g3_dsr": 0.90},
        {"g4_pbo": 0.2},
        {"g4_prob_oos_loss": 0.3},
        {"g5_expected_max_sharpe": 1.5},
        {"g5_alpha": 0.10},
        {"g6_p_value": 0.10},
        {"g3_dsr": math.nan},
    ],
)
def test_a_gate_cannot_be_relaxed(looser: dict[str, float]) -> None:
    with pytest.raises(gates.GateRelaxedError, match="can only be tightened"):
        gates.GateThresholds(**looser)


def test_a_gate_can_be_tightened() -> None:
    strict = gates.GateThresholds(
        g1_t_new=3.5, g4_pbo=0.05, g3_dsr=0.99, g5_expected_max_sharpe=0.8
    )
    pbo = pbo_result(0.08, 0.0)
    assert gates.g4_overfitting(pbo).passed
    assert not gates.g4_overfitting(pbo, thresholds=strict).passed


def pbo_result(value: float, loss: float) -> overfit.PBOResult:
    empty = np.zeros(1)
    return overfit.PBOResult(
        value, empty, empty, empty, 0.0, 0.0, loss, True, 12, 16, 12_870, False, 800, 0
    )


# ------------------------------------------------------------------ each gate by hand


def test_g1_by_hand() -> None:
    """IC 0.02, 0.06, 0.04, 0.00, 0.08: mean 0.04; the automatic lag for 5 dates is
    floor(4 x 0.05^(2/9)) = 2."""
    ic = [0.02, 0.06, 0.04, 0.00, 0.08]
    outcome = gates.g1_signal_significance(ic, horizon=1)
    assert outcome.gate == "G1"
    assert outcome.values["lags"] == 2.0
    assert outcome.values["t_stat"] == pytest.approx(m.mean_t_stat(ic, lags=2))
    assert outcome.values["mean_ic"] == pytest.approx(0.04)
    assert outcome.passed == (outcome.values["t_stat"] >= 3.0)
    steady = np.tile([0.03, 0.05], 200)  # t far above 3
    assert gates.g1_signal_significance(steady, horizon=1).passed
    # A t-statistic between 2 and 3 passes only as a pre-registered replication. The
    # mean is set so that t is exactly 2.5 (the variance does not depend on the mean).
    noise = np.random.default_rng(1).normal(0.0, 0.1, size=400)
    noise -= noise.mean()
    lag = m.newey_west_lag(400, 1)
    weak = noise + 2.5 * math.sqrt(m.newey_west_variance(noise, lag) / 400)
    assert gates.g1_signal_significance(weak, horizon=1).values["t_stat"] == pytest.approx(2.5)
    assert not gates.g1_signal_significance(weak, horizon=1).passed
    assert gates.g1_signal_significance(weak, horizon=1, replication=True).passed
    # A 21-day horizon uses at least 20 lags.
    assert gates.g1_signal_significance(weak, horizon=21).values["lags"] == 20.0


def test_g2_by_hand() -> None:
    rng = np.random.default_rng(2)
    good = rng.normal(0.001, 0.01, size=(9, 1000))  # annual Sharpe about 1.6 on every path
    outcome = gates.g2_oos_paths(good, risk_budget_drawdown=0.20)
    ratios = [m.sharpe_annualised(row) for row in good]
    assert outcome.values["median_sharpe"] == pytest.approx(float(np.median(ratios)))
    assert outcome.values["share_positive"] == 1.0
    assert outcome.values["drawdown_limit"] == pytest.approx(0.30)
    assert outcome.passed
    # The same paths with a drawdown budget they exceed.
    worst = outcome.values["worst_drawdown"]
    assert not gates.g2_oos_paths(good, risk_budget_drawdown=worst / 1.5 * 0.99).passed
    assert gates.g2_oos_paths(good, risk_budget_drawdown=worst / 1.5 * 1.01).passed
    # Three of nine paths lose: 67% positive is under 80%.
    mixed = good.copy()
    mixed[:3] -= 0.002
    outcome = gates.g2_oos_paths(mixed, risk_budget_drawdown=5.0)
    assert outcome.values["share_positive"] == pytest.approx(6 / 9)
    assert outcome.values["median_sharpe"] > 0.5
    assert not outcome.passed
    # All positive but small: the median is under 0.5.
    small = rng.normal(0.0002, 0.01, size=(9, 20_000))
    outcome = gates.g2_oos_paths(small, risk_budget_drawdown=5.0)
    assert outcome.values["share_positive"] == 1.0
    assert not outcome.passed
    with pytest.raises(ValueError, match="paths x periods"):
        gates.g2_oos_paths(good[0], risk_budget_drawdown=0.2)
    with pytest.raises(ValueError, match="drawdown budget"):
        gates.g2_oos_paths(good, risk_budget_drawdown=0.0)


def test_g3_g5_by_hand() -> None:
    rng = np.random.default_rng(3)
    r = rng.normal(0.001, 0.01, size=1512)
    trials = overfit.EffectiveTrials(4, 40, np.zeros(40, dtype=np.int64), 0.8, 0.0004, 0.0009, True)
    outcome = gates.g3_deflated_sharpe(r, trials)
    stats = (m.sharpe_ratio(r), 1512, m.skewness(r), m.kurtosis(r))
    assert outcome.values["dsr_k_eff"] == pytest.approx(
        m.deflated_sharpe_ratio(*stats, trials=4, variance=0.0004)
    )
    assert outcome.values["dsr_n_raw"] == pytest.approx(
        m.deflated_sharpe_ratio(*stats, trials=40, variance=0.0009)
    )
    assert outcome.values["dsr_n_raw"] < outcome.values["dsr_k_eff"]
    assert outcome.passed == (outcome.values["dsr_k_eff"] >= 0.95)

    # Six years against the minimum for 20 trials (about 3.5 years) and the minimum
    # track record of its own Sharpe ratio.
    length = gates.g5_length(r, k_eff=20)
    assert length.values["years"] == pytest.approx(6.0)
    assert length.values["min_backtest_years"] == pytest.approx(
        m.min_backtest_length_years(20, 1.0)
    )
    assert length.values["min_track_record"] == pytest.approx(
        m.min_track_record_length(m.sharpe_ratio(r), m.skewness(r), m.kurtosis(r))
    )
    assert length.passed
    # 1,000 trials need 10.6 years: six are not enough.
    assert m.min_backtest_length_years(1000, 1.0) > 10
    assert not gates.g5_length(r, k_eff=1000).passed
    # One trial has no minimum backtest length; a losing strategy has no track record.
    assert gates.g5_length(r, k_eff=1).values["min_backtest_years"] == 0.0
    assert not gates.g5_length(-r, k_eff=1).passed


def test_g4_g6_by_hand() -> None:
    assert gates.g4_overfitting(pbo_result(0.10, 0.20)).passed
    assert not gates.g4_overfitting(pbo_result(0.11, 0.0)).passed
    assert not gates.g4_overfitting(pbo_result(0.0, 0.21)).passed

    def result(p: float) -> spa.SPAResult:
        return spa.SPAResult(p, p, p, 20, 750, 5, 10_000)

    assert gates.g6_data_snooping(result(0.05), selected=3, superior=(3, 7)).passed
    assert not gates.g6_data_snooping(result(0.051), selected=3, superior=(3, 7)).passed
    assert not gates.g6_data_snooping(result(0.01), selected=4, superior=(3, 7)).passed


# ------------------------------------------------------------------ A6: planted signal


def ic_panel(
    rank_ic: float, seed: int, names: int = 500, sessions: int = 3780, h: int = 21
) -> np.ndarray:
    """Daily rank IC of a signal whose true rank correlation with the next ``h``-day
    return is ``rank_ic``. For normal pairs Spearman = (6 / pi) asin(Pearson / 2). The
    rest of the signal is slow (an AR(1) with coefficient 0.95), as a real signal is, so
    the daily ICs of overlapping returns are autocorrelated."""
    rng = np.random.default_rng(seed)
    daily = rng.normal(0.0, 0.02, size=(sessions, names))
    total = np.cumsum(daily, axis=0)
    forward = total[h:] - total[:-h]  # return over sessions t+1 .. t+h, for decision t
    pearson = 2.0 * math.sin(math.pi * rank_ic / 6.0)
    phi = 0.95
    shocks = rng.normal(size=forward.shape)
    shocks[0] /= math.sqrt(1 - phi**2)  # start in the stationary distribution
    slow = lfilter([math.sqrt(1 - phi**2)], [1.0, -phi], shocks, axis=0)
    signal = pearson * forward / (0.02 * math.sqrt(h)) + math.sqrt(1 - pearson**2) * slow
    ranks_s = signal.argsort(axis=1).argsort(axis=1).astype(np.float64)
    ranks_f = forward.argsort(axis=1).argsort(axis=1).astype(np.float64)
    ranks_s -= ranks_s.mean(axis=1, keepdims=True)
    ranks_f -= ranks_f.mean(axis=1, keepdims=True)
    ic = (ranks_s * ranks_f).sum(axis=1) / np.sqrt(
        (ranks_s**2).sum(axis=1) * (ranks_f**2).sum(axis=1)
    )
    assert ic[100] == pytest.approx(m.rank_ic(signal[100], forward[100]))  # the library's number
    return np.asarray(ic, dtype=np.float64)


def test_a6_planted_signal_is_recovered_and_noise_is_not() -> None:
    """Spec 08 A6: 500 names, 15 years, horizon 21. A true rank IC of 0.03 is estimated
    inside its 95% interval; G1 passes at 0.05 (and at 0.03) and fails at 0."""
    planted = gates.g1_signal_significance(ic_panel(0.03, seed=2), horizon=21)
    se = planted.values["mean_ic"] / planted.values["t_stat"]
    assert abs(planted.values["mean_ic"] - 0.03) < 1.96 * se
    assert planted.values["lags"] == 20.0
    assert planted.passed
    strong = gates.g1_signal_significance(ic_panel(0.05, seed=2), horizon=21)
    assert strong.passed
    assert strong.values["mean_ic"] == pytest.approx(0.05, abs=0.01)
    nothing = gates.g1_signal_significance(ic_panel(0.0, seed=2), horizon=21)
    assert not nothing.passed
    # The overlap of 21-day returns matters: without lags the t-statistic of the same
    # series is three times larger.
    assert m.mean_t_stat(ic_panel(0.03, seed=2), lags=0) > 2.5 * planted.values["t_stat"]


def test_a6_how_well_the_interval_covers() -> None:
    """Forty smaller panels (100 names, 5 years) with a planted IC of 0.03 and forty
    with none. Recorded, not hidden: with a slow signal and 21-day returns the
    Newey-West interval at 20 lags is too narrow (it covers the truth less often than
    95%, and the t-statistic of a skill-less signal has a spread above 1). The bar of
    3.0 still keeps every skill-less signal out."""
    covered, null_t = 0, []
    for seed in range(40):
        outcome = gates.g1_signal_significance(
            ic_panel(0.03, 1000 + seed, names=100, sessions=1260), horizon=21
        )
        se = outcome.values["mean_ic"] / outcome.values["t_stat"]
        covered += abs(outcome.values["mean_ic"] - 0.03) < 1.96 * se
        null = gates.g1_signal_significance(
            ic_panel(0.0, 2000 + seed, names=100, sessions=1260), horizon=21
        )
        null_t.append(null.values["t_stat"])
        assert not null.passed
    assert 0.75 <= covered / 40 <= 1.0
    assert 1.0 < float(np.std(null_t)) < 1.7


# ------------------------------------------------------------------ families of variants

PERIODS = 1512  # six years


def planted_family(seed: int, skill: float = 0.12, variants: int = 20) -> np.ndarray:
    """Daily returns of ``variants`` versions of one timing strategy: a parameter sweep.
    The asset's next return is ``skill * x + noise`` (in units of 1% a day) for a signal
    ``x`` seen today. Version k puts the share sqrt(k / 19) of its position on a useless
    signal ``u`` instead of ``x``, plus a little noise of its own: version 0 is the
    best (a daily Sharpe ratio of about ``skill``), the next two are close, the rest
    fall away quickly and the last one has no skill."""
    rng = np.random.default_rng(seed)
    x, u = rng.normal(size=PERIODS), rng.normal(size=PERIODS)
    asset = 0.01 * (skill * x + rng.normal(size=PERIODS))
    share = np.sqrt(np.arange(variants) / (variants - 1.0))
    position = (1.0 - share) * x[:, None] + share * u[:, None]
    position += 0.1 * rng.normal(size=(PERIODS, variants))
    position /= np.sqrt((1.0 - share) ** 2 + share**2 + 0.01)
    return np.asarray(position * asset[:, None], dtype=np.float64)


def fitted_paths(seed: int, skill: float) -> np.ndarray:
    """Out-of-sample paths of a model fitted inside combinatorial purged CV: in each
    split the slope of next return on signal is estimated on the training rows and its
    sign is traded on the test rows."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=PERIODS)
    asset = 0.01 * (skill * x + rng.normal(size=PERIODS))
    t0 = np.arange(PERIODS)
    folds = cv.combinatorial_purged_cv(t0, t0 + 1, embargo=cv.default_embargo(1, PERIODS))
    outputs = []
    for split in folds.splits:
        cv.check_no_leak(split, t0, t0 + 1, embargo=cv.default_embargo(1, PERIODS))
        slope = float(np.polyfit(x[split.train], asset[split.train], 1)[0])
        outputs.append(np.sign(slope) * x[split.test] * asset[split.test])
    return folds.assemble(outputs)


def all_gates(family: np.ndarray, paths: np.ndarray, seed: int) -> dict[str, gates.GateOutcome]:
    """G2 to G6 for the variant with the best full-sample Sharpe ratio."""
    ratios = family.mean(axis=0) / family.std(axis=0, ddof=1)
    selected = int(ratios.argmax())
    best = family[:, selected]
    trials = overfit.effective_trials(family)
    block = spa.default_block(1)
    outcomes = [
        gates.g2_oos_paths(paths, risk_budget_drawdown=0.25),
        gates.g3_deflated_sharpe(best, trials),
        gates.g4_overfitting(overfit.pbo_cscv(family)),
        gates.g5_length(best, trials.k_eff),
        gates.g6_data_snooping(
            spa.spa_test(family, block=block, reps=500, seed=seed),
            selected,
            spa.superior_variants(family, block=block, reps=500, seed=seed),
        ),
    ]
    return {outcome.gate: outcome for outcome in outcomes}


def test_planted_signals_pass_the_gates() -> None:
    """Ten families whose best variant has a real daily Sharpe ratio of 0.12 (about 1.9
    a year) over six years. G2, G3, G5 and G6 pass every time. G4 passes eight times:
    in two families the probability of backtest overfitting is 0.13 and 0.14, just over
    the limit of 0.10, although the skill is real. The limit is not bent for them."""
    passed = dict.fromkeys(("G2", "G3", "G4", "G5", "G6"), 0)
    through = 0
    for seed in range(10):
        outcomes = all_gates(planted_family(seed), fitted_paths(seed, skill=0.12), seed)
        for gate, outcome in outcomes.items():
            passed[gate] += outcome.passed
        through += all(outcome.passed for outcome in outcomes.values())
        assert outcomes["G2"].values["paths"] == 9.0
        assert outcomes["G3"].values["dsr_n_raw"] <= outcomes["G3"].values["dsr_k_eff"] + 1e-12
        assert outcomes["G4"].values["pbo"] < 0.15
    assert passed == {"G2": 10, "G3": 10, "G4": 8, "G5": 10, "G6": 10}
    assert through == 8


def test_noise_fails_the_gates() -> None:
    """Ten families of twenty skill-less variants, the best one put forward each time.
    None gets through, and no family passes G2, G4 or G6. G5 only checks length and G3
    is a 95% test, so luck can pass either now and then."""
    passed = dict.fromkeys(("G2", "G3", "G4", "G5", "G6"), 0)
    through = 0
    for seed in range(10):
        outcomes = all_gates(planted_family(seed, skill=0.0), fitted_paths(seed, skill=0.0), seed)
        for gate, outcome in outcomes.items():
            passed[gate] += outcome.passed
        through += all(outcome.passed for outcome in outcomes.values())
        assert outcomes["G4"].values["pbo"] > 0.15
    assert through == 0
    assert (passed["G2"], passed["G4"], passed["G6"]) == (0, 0, 0)
    assert passed["G3"] <= 1


# ------------------------------------------------------------------ A7: random strategies


def weekdays(start: dt.date, count: int) -> tuple[dt.date, ...]:
    days: list[dt.date] = []
    day = start
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += dt.timedelta(days=1)
    return tuple(days)


def test_a7_random_strategies_through_the_engine() -> None:
    """Spec 08 A7: 200 random-weight strategies on 30 skill-less stocks, three years,
    weekly rebalance, run through the vectorised engine with the cost model.

    Their net Sharpe ratio is the gross one less the cost drag; the gross one is the
    luck of the one market path (inside two standard errors of zero); the deflated
    Sharpe ratio of the best is far below 0.95; G3 and G4 fail."""
    sessions, names, strategies = 756, 30, 200
    rng = np.random.default_rng(11)
    days = weekdays(dt.date(2021, 1, 4), sessions)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=(sessions, names)), axis=0)
    opens = np.vstack([close[:1], close[:-1]]) * (1.0 + rng.normal(0.0, 0.003, size=close.shape))
    tradable = np.ones(close.shape, dtype=bool)
    prices = PriceSet(
        sessions=days,
        ids=tuple(range(1, names + 1)),
        close=close,
        can_buy=tradable,
        can_sell=tradable,
        open=opens,
        adv_inr=np.full(close.shape, 5e8),
        sigma=np.full(close.shape, 0.02),
        half_spread=np.full(close.shape, 0.0005),
        y=np.full(names, 0.5),
    )
    costs = VectorCosts(CostModel.from_config(CONFIG_DIR), capital_inr=1e7)
    decided = days[0 : sessions - 1 : 5]
    net, gross = [], []
    for _ in range(strategies):
        score = rng.random(size=(len(decided), names))
        held = np.where(score > 0.5, score, 0.0)
        result = vector_backtest(
            Weights(decided, prices.ids, held / held.sum(axis=1, keepdims=True)),
            prices,
            hypothesis_id="H-NULL-0001",
            exec_px="open",
            costs=costs,
        )
        assert result.promotable
        net.append(result.returns_net)
        gross.append(result.returns_gross)
    net_matrix, gross_matrix = np.column_stack(net), np.column_stack(gross)
    net_sharpe = np.array([m.sharpe_annualised(column) for column in net_matrix.T])
    gross_sharpe = np.array([m.sharpe_annualised(column) for column in gross_matrix.T])
    drag = np.array(
        [m.cost_drag(g, n)[0] for g, n in zip(gross_matrix.T, net_matrix.T, strict=True)]
    )

    assert drag.min() > 0.5  # weekly turnover of half the book is expensive
    assert net_sharpe.mean() == pytest.approx(gross_sharpe.mean() - drag.mean())
    assert abs(gross_sharpe.mean()) < 2.0 / math.sqrt(sessions / 252)  # luck of one path
    assert net_sharpe.mean() < 0

    trials = overfit.effective_trials(net_matrix)
    assert trials.k_eff == strategies  # unrelated books: every one counts
    best = net_matrix[:, int(net_sharpe.argmax())]
    assert not gates.g3_deflated_sharpe(best, trials).passed
    assert gates.g3_deflated_sharpe(best, trials).values["dsr_k_eff"] < 0.5
    pbo = overfit.pbo_cscv(net_matrix)
    assert pbo.pbo > 0.10
    assert pbo.prob_oos_loss > 0.9  # costs: the winner loses out of sample
    assert not gates.g4_overfitting(pbo).passed
