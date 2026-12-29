"""Known-answer tests of the metrics library (P2-06). Every expected value is worked out
by hand in the test or its docstring; spec 08 A8 gives three of them."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bt.eval import metrics as m

R = [0.01, -0.02, 0.03, 0.00, 0.02]
# mean 0.008; deviations 0.002, -0.028, 0.022, -0.008, 0.012
# squares sum 0.00148; cubes sum -1.008e-5; fourth powers sum 8.7376e-7
SR = 0.008 / math.sqrt(0.00148 / 4)  # 0.415900
NAV = [100.0, 110.0, 99.0, 104.5, 121.0, 108.9, 115.0]
X = [1.0, 2.0, 3.0, 4.0, 5.0]  # deviations -2..2: g0 = 2, g1 = 0.8, g2 = -0.2


def phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def test_moments() -> None:
    assert m.skewness(R) == pytest.approx(-2.016e-6 / (0.000296**1.5))
    assert m.skewness(R) == pytest.approx(-0.39587, abs=1e-5)
    assert m.kurtosis(R) == pytest.approx(1.74752e-7 / 0.000296**2)
    assert m.kurtosis(R) == pytest.approx(1.99452, abs=1e-5)
    normal = np.random.default_rng(0).normal(size=200_000)
    assert m.skewness(normal) == pytest.approx(0.0, abs=0.02)
    assert m.kurtosis(normal) == pytest.approx(3.0, abs=0.05)  # raw, not excess


def test_nav_cagr_and_drawdown() -> None:
    """NAV 100, 110, 99, 104.5, 121, 108.9, 115: the deepest fall is 10% from 110 to 99
    (the later 10% from 121 is no deeper), one period from peak to trough; the first
    fall is recovered three periods after its peak, the second not by the end (two)."""
    assert m.nav_from_returns([0.10, -0.10, 0.5]).tolist() == pytest.approx([1, 1.1, 0.99, 1.485])
    assert m.cagr(NAV, periods=3) == pytest.approx(math.sqrt(1.15) - 1)
    dd = m.drawdown(NAV)
    assert dd.max_drawdown == pytest.approx(0.10)
    assert (dd.peak, dd.trough, dd.time_to_trough, dd.longest_duration) == (1, 2, 1, 3)
    falling = m.drawdown([100.0, 90.0, 95.0, 80.0])
    assert falling.max_drawdown == pytest.approx(0.20)
    assert (falling.peak, falling.trough, falling.longest_duration) == (0, 3, 3)
    rising = m.drawdown([1.0, 2.0, 3.0])
    assert (rising.max_drawdown, rising.longest_duration) == (0.0, 0)
    assert m.calmar(NAV, periods=3) == pytest.approx((math.sqrt(1.15) - 1) / 0.10)
    assert m.calmar([1.0, 2.0, 3.0]) == math.inf


def test_var_cvar_and_hit_rate() -> None:
    """Ten returns, alpha 20%: the quantile sits 0.8 of the way from -0.03 to -0.01,
    at -0.014; the mean of the returns at or below it is -0.04."""
    r = [-0.05, -0.03, -0.01, 0.0, 0.01, 0.02, 0.02, 0.03, 0.04, 0.05]
    var, cvar = m.var_cvar(r, alpha=0.2)
    assert (var, cvar) == (pytest.approx(0.014), pytest.approx(0.04))
    assert m.hit_rate(r) == pytest.approx(0.6)
    with pytest.raises(ValueError, match="alpha"):
        m.var_cvar(r, alpha=1.0)


def test_sharpe_and_sortino() -> None:
    assert m.sharpe_ratio(R) == pytest.approx(SR)
    assert m.sharpe_ratio(R) == pytest.approx(0.41590, abs=1e-5)
    assert m.sharpe_annualised(R, periods=252) == pytest.approx(SR * math.sqrt(252))
    # Downside: only -0.02 is below zero: sqrt(0.0004 / 5) = 0.0089443.
    assert m.sortino_annualised(R, periods=1) == pytest.approx(0.008 / math.sqrt(0.0004 / 5))
    assert m.sortino_annualised([0.01, 0.02], periods=1) == math.inf
    with pytest.raises(ValueError, match="no variation"):
        m.sharpe_ratio([0.01, 0.01, 0.01])


def test_lo_autocorrelation_adjustment() -> None:
    """For 1..5 the first autocorrelation is 4 / 10: eta(2) = 2 / sqrt(2 + 2 x 0.4)."""
    assert m.autocorrelation(X, 1) == pytest.approx(0.4)
    assert m.autocorrelation(X, 2) == pytest.approx(-0.1)
    assert m.lo_eta(X, 1) == 1.0
    assert m.lo_eta(X, 2) == pytest.approx(2 / math.sqrt(2.8))
    assert m.lo_eta(X, 3) == pytest.approx(3 / math.sqrt(3 + 2 * (2 * 0.4 + 1 * -0.1)))
    noise = np.random.default_rng(1).normal(size=50_000)
    assert m.lo_eta(noise, 12) == pytest.approx(math.sqrt(12), rel=0.02)  # IID: sqrt(q)
    with pytest.raises(ValueError, match="lag must be"):
        m.autocorrelation(X, 5)
    with pytest.raises(ValueError, match="q must be"):
        m.lo_eta(X, 0)


def test_sharpe_standard_errors() -> None:
    assert m.sharpe_se_iid(0.1, 100) == pytest.approx(math.sqrt(1.005 / 100))
    # Skew -1, raw kurtosis 6: 1 + 0.1 + (5 / 4) x 0.01 = 1.1125.
    assert m.sharpe_se_nonnormal(0.1, 100, -1.0, 6.0) == pytest.approx(math.sqrt(1.1125 / 99))
    assert m.sharpe_se_nonnormal(0.1, 100, 0.0, 3.0) == pytest.approx(math.sqrt(1.005 / 99))
    # With no lags the HAC error is the non-normal formula on population moments.
    r = np.random.default_rng(2).standard_t(5, size=400) * 0.01 + 0.001
    sharpe = r.mean() / r.std()
    factor = 1 - m.skewness(r) * sharpe + (m.kurtosis(r) - 1) / 4 * sharpe**2
    assert m.sharpe_se_hac(r, 0) == pytest.approx(math.sqrt(factor / 400))
    # Positive autocorrelation widens it.
    smooth = np.convolve(r, np.ones(5) / 5, mode="valid")
    assert m.sharpe_se_hac(smooth, 8) > 1.5 * m.sharpe_se_hac(smooth, 0)
    with pytest.raises(ValueError, match="lags must be"):
        m.sharpe_se_hac(R, 5)
    with pytest.raises(ValueError, match="non-positive Sharpe variance"):
        m.sharpe_se_nonnormal(2.0, 100, 3.0, 1.0)


def test_benchmark_relative() -> None:
    bench = [0.00, -0.01, 0.02, 0.01, 0.01]
    active = [0.01, -0.01, 0.01, -0.01, 0.01]  # mean 0.002, sample sd sqrt(0.00048 / 4)
    sd = math.sqrt(0.00048 / 4)
    assert m.tracking_error(R, bench, periods=4) == pytest.approx(sd * 2)
    assert m.information_ratio(R, bench, periods=4) == pytest.approx(0.002 / sd * 2)
    assert np.allclose(np.subtract(R, bench), active)
    slope, correlation = m.beta([0.02, 0.04, 0.06, 0.08], [0.01, 0.02, 0.03, 0.04])
    assert (slope, correlation) == (pytest.approx(2.0), pytest.approx(1.0))
    with pytest.raises(ValueError, match="equally long"):
        m.tracking_error(R, bench[:4])
    with pytest.raises(ValueError, match="equally long"):
        m.beta(R, bench[:4])


# ------------------------------------------------------------------ PSR, DSR, MinTRL, MinBTL


def test_probabilistic_sharpe_ratio_by_hand() -> None:
    """SR 0.1 per period, 101 observations, normal: z = 0.1 x 10 / sqrt(1.005) = 0.99751.
    With skew -1 and kurtosis 6 the denominator is sqrt(1.1125): z = 0.94809."""
    assert m.probabilistic_sharpe_ratio(0.1, 101, 0.0, 3.0) == pytest.approx(phi(0.9975093))
    assert m.probabilistic_sharpe_ratio(0.1, 101, 0.0, 3.0) == pytest.approx(0.84074, abs=1e-5)
    assert m.probabilistic_sharpe_ratio(0.1, 101, -1.0, 6.0) == pytest.approx(0.82846, abs=1e-5)
    assert m.probabilistic_sharpe_ratio(0.1, 101, 0.0, 3.0, benchmark_sharpe=0.1) == 0.5
    with pytest.raises(ValueError, match="at least 2"):
        m.probabilistic_sharpe_ratio(0.1, 1, 0.0, 3.0)


def test_expected_maximum_sharpe_reference_values() -> None:
    """Spec 08 A8: 1.57 for 10 trials with unit variance. Bailey and Lopez de Prado
    (False Strategy Theorem): 3.26 for 1,000 trials."""
    assert m.expected_max_sharpe(10, 1.0) == pytest.approx(1.57, abs=0.01)
    assert m.expected_max_sharpe(1000, 1.0) == pytest.approx(3.26, abs=0.01)
    assert m.expected_max_sharpe(10, 0.0004) == pytest.approx(0.02 * 1.5745983)
    assert m.expected_max_sharpe(100, 1.0) > m.expected_max_sharpe(10, 1.0)
    with pytest.raises(ValueError, match="at least 2 trials"):
        m.expected_max_sharpe(1, 1.0)
    with pytest.raises(ValueError, match="variance"):
        m.expected_max_sharpe(10, -1.0)


def test_deflated_sharpe_ratio_by_hand() -> None:
    """Ten trials whose Sharpe ratios have a standard deviation of 0.02: SR0 = 0.031492.
    z = (0.1 - 0.031492) x 10 / sqrt(1.005) = 0.683378."""
    dsr = m.deflated_sharpe_ratio(0.1, 101, 0.0, 3.0, trials=10, variance=0.0004)
    assert dsr == pytest.approx(phi((0.1 - 0.02 * 1.5745983) * 10 / math.sqrt(1.005)))
    assert dsr == pytest.approx(0.7528, abs=1e-4)
    assert dsr < m.probabilistic_sharpe_ratio(0.1, 101, 0.0, 3.0)
    one = m.deflated_sharpe_ratio(0.1, 101, 0.0, 3.0, trials=1, variance=0.0)
    assert one == m.probabilistic_sharpe_ratio(0.1, 101, 0.0, 3.0)
    more = m.deflated_sharpe_ratio(0.1, 101, 0.0, 3.0, trials=1000, variance=0.0004)
    assert more < dsr


def test_minimum_track_record_length_by_hand() -> None:
    """SR 0.1, normal, 95%: 1 + 1.005 x (1.6448536 / 0.1)^2 = 272.907 periods; with skew
    -1 and kurtosis 6: 1 + 1.1125 x 270.554 = 301.992. PSR at that length is 95%."""
    assert m.min_track_record_length(0.1, 0.0, 3.0) == pytest.approx(272.907, abs=1e-3)
    assert m.min_track_record_length(0.1, -1.0, 6.0) == pytest.approx(301.992, abs=1e-3)
    assert m.probabilistic_sharpe_ratio(0.1, 273, 0.0, 3.0) == pytest.approx(0.95, abs=2e-4)
    assert m.min_track_record_length(0.05, 0.0, 3.0, benchmark_sharpe=0.05) == math.inf
    with pytest.raises(ValueError, match="alpha"):
        m.min_track_record_length(0.1, 0.0, 3.0, alpha=0.0)


def test_minimum_backtest_length_reference_values() -> None:
    """Spec 08 A8 and s5.1: 45 trials and an expected maximum of 1 need about 5 years;
    7 trials about 2 years."""
    assert m.min_backtest_length_years(45, 1.0) == pytest.approx(5.0, abs=0.3)
    assert m.min_backtest_length_years(7, 1.0) == pytest.approx(2.0, abs=0.1)
    assert m.min_backtest_length_years(45, 2.0) == pytest.approx(4.998087 / 4)
    with pytest.raises(ValueError, match="positive"):
        m.min_backtest_length_years(45, 0.0)


# ------------------------------------------------------------------ signal statistics


def test_ranks_and_rank_ic() -> None:
    """Returns ranked 1, 3, 2, 5, 4 against signals 1..5: squared rank differences sum
    to 4, so Spearman = 1 - 6 x 4 / (5 x 24) = 0.8."""
    assert m.ranks([10, 20, 20, 5]).tolist() == [2.0, 3.5, 3.5, 1.0]
    signal = [1.0, 2.0, 3.0, 4.0, 5.0]
    forward = [0.1, 0.3, 0.2, 0.5, 0.4]
    assert m.rank_ic(signal, forward) == pytest.approx(0.8)
    nan = float("nan")
    assert m.rank_ic([*signal, 9.0, nan], [*forward, nan, 0.9]) == pytest.approx(0.8)
    assert math.isnan(m.rank_ic([1.0, 2.0], [0.1, 0.2]))  # too few pairs
    assert math.isnan(m.rank_ic([1.0, 1.0, 1.0], [0.1, 0.2, 0.3]))  # a constant signal
    with pytest.raises(ValueError, match="equally long"):
        m.rank_ic(signal, forward[:4])


def test_information_coefficient_winsorises_within_the_date() -> None:
    rng = np.random.default_rng(3)
    signal = rng.normal(size=500)
    forward = 0.5 * signal + rng.normal(size=500)  # true correlation 0.447
    forward[int(np.argmin(signal))] = 500.0  # one absurd return on the lowest signal
    low_s, high_s = np.percentile(signal, [1, 99])
    low_r, high_r = np.percentile(forward, [1, 99])
    by_hand = np.corrcoef(np.clip(signal, low_s, high_s), np.clip(forward, low_r, high_r))[0, 1]
    assert m.information_coefficient(signal, forward) == pytest.approx(by_hand)
    assert abs(m.information_coefficient(signal, forward) - 0.447) < 0.1
    assert np.corrcoef(signal, forward)[0, 1] < 0  # the raw one has the wrong sign
    assert math.isnan(m.information_coefficient([1.0, 2.0], [1.0, 2.0]))


def test_newey_west_by_hand() -> None:
    """For 1..5: S(1) = 2 + 2 x (1/2) x 0.8 = 2.8; S(2) = 2 + 2 x (2/3 x 0.8 - 1/3 x 0.2)."""
    assert m.newey_west_variance(X, 0) == pytest.approx(2.0)
    assert m.newey_west_variance(X, 1) == pytest.approx(2.8)
    assert m.newey_west_variance(X, 2) == pytest.approx(2 + 2 * (2 / 3 * 0.8 - 1 / 3 * 0.2))
    assert m.mean_t_stat(X, lags=1) == pytest.approx(3 / math.sqrt(2.8 / 5))
    assert (m.newey_west_lag(100), m.newey_west_lag(500), m.newey_west_lag(500, 21)) == (4, 5, 20)
    ic = np.random.default_rng(4).normal(0.03, 0.1, size=300)
    assert m.mean_t_stat(ic) == pytest.approx(
        ic.mean() / math.sqrt(m.newey_west_variance(ic, 5) / 300)
    )
    with pytest.raises(ValueError, match="lags must be"):
        m.newey_west_variance(X, 5)


def test_icir_half_life_quantiles_coverage_turnover() -> None:
    ic = [0.02, 0.06, 0.04, 0.00, 0.08]  # mean 0.04, sample sd sqrt(0.004 / 4)
    assert m.icir(ic) == pytest.approx(0.04 / math.sqrt(0.001))
    assert m.icir(ic, periods=252, horizon=21) == pytest.approx(
        0.04 / math.sqrt(0.001) * math.sqrt(12)
    )
    assert m.half_life({0: 0.06, 1: 0.05, 5: 0.03, 10: 0.02}) == 5
    assert m.half_life({0: 0.06, 1: 0.05}) is None
    with pytest.raises(ValueError, match="lag 0"):
        m.half_life({1: 0.05})
    signal = np.arange(1.0, 11.0)
    means = m.quantile_returns(signal, signal * 0.01)
    assert means.tolist() == pytest.approx([0.015, 0.035, 0.055, 0.075, 0.095])
    assert m.quantile_spread(signal, signal * 0.01) == pytest.approx(0.08)
    assert m.monotonicity(means) == pytest.approx(1.0)
    assert m.monotonicity([0.03, 0.01, 0.02]) == pytest.approx(-0.5)
    with pytest.raises(ValueError, match="fewer securities than buckets"):
        m.quantile_returns([1.0, 2.0], [0.1, 0.2])
    nan = float("nan")
    assert m.coverage([1.0, nan, 3.0, 4.0], [True, True, True, False]) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="universe is empty"):
        m.coverage([1.0], [False])
    assert m.turnover([0.5, 0.5, 0.0], [0.6, 0.3, 0.1]) == pytest.approx(0.2)


# ------------------------------------------------------------------ calibration


def test_brier_score_by_hand() -> None:
    """(0.01 + 0.64 + 0.49 + 0.01) / 4 = 0.2875; climatology 0.5 x 0.5 = 0.25."""
    p, y = [0.9, 0.8, 0.3, 0.1], [1, 0, 1, 0]
    assert m.brier_score(p, y) == pytest.approx(0.2875)
    assert m.brier_skill_score(p, y) == pytest.approx(1 - 0.2875 / 0.25)
    assert m.brier_score([1.0, 0.0], [1, 0]) == 0.0
    with pytest.raises(ValueError, match="between 0 and 1"):
        m.brier_score([1.2], [1])
    with pytest.raises(ValueError, match="0 or 1"):
        m.brier_score([0.2], [0.5])
    with pytest.raises(ValueError, match="equally long"):
        m.brier_score([0.2, 0.3], [1])
    with pytest.raises(ValueError, match="all outcomes are equal"):
        m.brier_skill_score([0.2, 0.3], [1, 1])


def test_expected_calibration_error_by_hand() -> None:
    """Four non-empty tenth-wide bins: gaps 0.05 (1 case), 0.35 (2), 0.15 (1), 0.45 (2):
    ECE = (0.05 + 0.70 + 0.15 + 0.90) / 6 = 0.30, MCE = 0.45."""
    p = [0.05, 0.15, 0.15, 0.85, 0.95, 0.95]
    y = [0, 0, 1, 1, 1, 0]
    result = m.calibration(p, y)
    assert result.ece == pytest.approx(0.30)
    assert result.mce == pytest.approx(0.45)
    assert result.counts == (1, 2, 1, 2)
    assert result.confidence == pytest.approx((0.05, 0.15, 0.85, 0.95))
    assert result.accuracy == pytest.approx((0.0, 0.5, 1.0, 0.5))
    # Two equal-count bins: gaps |1/3 - 0.116667| and |2/3 - 0.916667|.
    mass = m.calibration(p, y, bins=2, binning="mass")
    assert mass.ece == pytest.approx((0.216667 + 0.25) / 2, abs=1e-6)
    assert mass.counts == (3, 3)
    assert m.calibration([1.0, 0.0], [1, 0]).ece == 0.0  # a probability of 1 has a bin
    with pytest.raises(ValueError, match="bins"):
        m.calibration(p, y, bins=0)


# ------------------------------------------------------------------ regression, costs, capacity


def test_regression_with_newey_west_errors() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=300)
    y = 0.5 + 2.0 * x + rng.normal(size=300) * (1 + np.abs(x))
    fit = m.ols_newey_west(y, x, lags=0)
    slope = float(np.cov(x, y, ddof=0)[0, 1] / x.var())
    assert fit.coefficients[1] == pytest.approx(slope)
    assert fit.coefficients[0] == pytest.approx(y.mean() - slope * x.mean())
    residual = y - fit.coefficients[0] - slope * x
    d = x - x.mean()
    white = math.sqrt(float((d**2 * residual**2).sum()) / float((d**2).sum()) ** 2)
    assert fit.t_stats[1] == pytest.approx(slope / white)  # with no lags: White's errors
    assert fit.r_squared == pytest.approx(1 - residual.var() / y.var())
    two = m.ols_newey_west(y, np.column_stack([x, rng.normal(size=300)]), lags=4)
    assert len(two.coefficients) == 3
    assert abs(two.t_stats[2]) < 3
    with pytest.raises(ValueError, match="as long as y"):
        m.ols_newey_west(y, x[:10], lags=0)
    with pytest.raises(ValueError, match="more coefficients than observations"):
        m.ols_newey_west([1.0, 2.0, 3.0], np.ones((3, 3)), lags=0)


def test_cost_drag_and_capacity() -> None:
    net = np.random.default_rng(6).normal(0.0005, 0.01, size=500)
    drag, bps = m.cost_drag(net + 0.0001, net, periods=252)
    assert bps == pytest.approx(252.0)  # one basis point a day
    assert drag == pytest.approx(0.0001 / net.std(ddof=1) * math.sqrt(252))
    with pytest.raises(ValueError, match="equally long"):
        m.cost_drag(net, net[:10])
    assert m.capacity([1, 2, 5, 10], [1.0, 0.9, 0.72, 0.5]) == 5
    assert m.capacity([10, 1, 5, 2], [0.5, 1.0, 0.72, 0.9]) == 5  # any order
    assert m.capacity([1, 2], [1.0, 1.0]) == 2
    assert m.capacity([1, 2], [-0.1, 0.5]) is None
    with pytest.raises(ValueError, match="equally long"):
        m.capacity([1, 2], [1.0])


def test_missing_values_are_an_error_not_a_guess() -> None:
    with pytest.raises(ValueError, match="missing or infinite"):
        m.sharpe_ratio([0.01, float("nan"), 0.02])
    with pytest.raises(ValueError, match="at least 2"):
        m.sharpe_ratio([0.01])
    with pytest.raises(ValueError, match="one-dimensional"):
        m.sharpe_ratio([[0.01, 0.02]])
