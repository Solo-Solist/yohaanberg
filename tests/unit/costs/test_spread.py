from __future__ import annotations

import numpy as np
import pytest

from bt.costs.spread import abdi_ranaldo_spread, two_day_terms


def simulate(
    spread: float, days: int, *, sigma: float = 0.02, steps: int = 390, seed: int = 7
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # type: ignore[type-arg]
    """Daily high, low, close of trades at a random-walk mid price plus or minus half
    the spread, with an overnight move between days."""
    rng = np.random.default_rng(seed)
    moves = rng.normal(0.0, sigma / np.sqrt(steps), size=(days, steps))
    moves[:, 0] += rng.normal(0.0, sigma / 2, size=days)  # overnight
    mid = np.log(100.0) + np.cumsum(moves.ravel()).reshape(days, steps)
    side = rng.choice([-1.0, 1.0], size=(days, steps))
    trades = np.exp(mid + side * spread / 2)
    return trades.max(axis=1), trades.min(axis=1), trades[:, -1]


def test_recovers_a_known_spread() -> None:
    """One per cent spread, 1% daily volatility, 20,000 days: the estimate over the whole
    sample is within 5% of the truth (its standard error there is about 1%)."""
    high, low, close = simulate(0.01, 20_000, sigma=0.01, steps=100)
    pairs = len(close) - 1
    whole = abdi_ranaldo_spread(high, low, close, window=pairs, min_pairs=pairs, estimator="WINDOW")
    assert np.isnan(whole[:-1]).all()
    assert whole[-1] == pytest.approx(0.01, rel=0.05)


def test_no_spread_gives_an_estimate_near_zero() -> None:
    high, low, close = simulate(0.0, 20_000, sigma=0.01, steps=100)
    pairs = len(close) - 1
    whole = abdi_ranaldo_spread(high, low, close, window=pairs, min_pairs=pairs, estimator="WINDOW")
    assert whole[-1] < 0.002


def test_two_day_version_is_biased_upwards() -> None:
    """Flooring each two-day term at zero before averaging overstates a small spread;
    the cost model therefore errs on the expensive side by default."""
    high, low, close = simulate(0.001, 2_000)
    window = abdi_ranaldo_spread(high, low, close, window=21, min_pairs=10, estimator="WINDOW")
    two_day = abdi_ranaldo_spread(high, low, close, window=21, min_pairs=10, estimator="TWO_DAY")
    assert np.nanmean(two_day) > np.nanmean(window)
    assert np.nanmean(two_day) > 0.001
    assert (two_day[np.isfinite(two_day)] >= 0).all()


def test_estimate_uses_nothing_after_its_own_session() -> None:
    high, low, close = simulate(0.005, 120)
    full = abdi_ranaldo_spread(high, low, close, window=21, min_pairs=10)
    changed_high, changed_low, changed_close = high.copy(), low.copy(), close.copy()
    changed_high[81:] *= 1.5
    changed_low[81:] *= 0.5
    changed_close[81:] *= 1.2
    changed = abdi_ranaldo_spread(changed_high, changed_low, changed_close, window=21, min_pairs=10)
    np.testing.assert_array_equal(full[:81], changed[:81])
    assert not np.array_equal(full[81:], changed[81:])
    # And each value equals the estimate computed from the data up to that session alone.
    cut = abdi_ranaldo_spread(high[:60], low[:60], close[:60], window=21, min_pairs=10)
    np.testing.assert_array_equal(full[:60], cut)


def test_two_day_terms_by_hand() -> None:
    """Day 1: high 102, low 98, close 101. Day 2: high 104, low 100, close 103.

    Mid-ranges: (ln 102 + ln 98) / 2 and (ln 104 + ln 100) / 2.
    Term on day 2 = 4 x (ln 101 - mid1) x (ln 101 - mid2).
    """
    terms = two_day_terms([102.0, 104.0], [98.0, 100.0], [101.0, 103.0])
    mid1 = (np.log(102.0) + np.log(98.0)) / 2
    mid2 = (np.log(104.0) + np.log(100.0)) / 2
    assert np.isnan(terms[0])
    assert terms[1] == pytest.approx(4 * (np.log(101.0) - mid1) * (np.log(101.0) - mid2))
    assert terms[1] < 0  # close above the first mid-range, below the second: noise


def test_warm_up_and_window() -> None:
    high, low, close = simulate(0.005, 60)
    out = abdi_ranaldo_spread(high, low, close, window=21, min_pairs=10)
    assert np.isnan(out[:10]).all()  # ten pairs need eleven sessions
    assert np.isfinite(out[10:]).all()
    terms = np.sqrt(np.maximum(two_day_terms(high, low, close), 0.0))
    assert out[40] == pytest.approx(terms[20:41].mean())  # the last 21 pairs
    assert out[12] == pytest.approx(terms[1:13].mean())  # fewer while warming up


def test_days_without_trade_or_range_take_the_previous_prices() -> None:
    high, low, close = simulate(0.005, 40)
    gap_high, gap_low, gap_close = high.copy(), low.copy(), close.copy()
    gap_high[20] = gap_low[20] = gap_close[20] = np.nan  # no trade
    gap_high[25] = gap_low[25] = gap_close[25]  # locked at one price all day
    filled_high, filled_low, filled_close = high.copy(), low.copy(), close.copy()
    for day in (20, 25):
        filled_high[day], filled_low[day], filled_close[day] = (
            filled_high[day - 1],
            filled_low[day - 1],
            filled_close[day - 1],
        )
    np.testing.assert_allclose(
        two_day_terms(gap_high, gap_low, gap_close),
        two_day_terms(filled_high, filled_low, filled_close),
    )
    # Leading days with no usable prices give no estimate rather than a wrong one.
    late = high.copy()
    late[:5] = np.nan
    out = abdi_ranaldo_spread(late, low, close, window=21, min_pairs=3)
    assert np.isnan(out[:8]).all()
    assert np.isfinite(out[8])


def test_bad_arguments_are_refused() -> None:
    with pytest.raises(ValueError, match="min_pairs"):
        abdi_ranaldo_spread([1.0], [1.0], [1.0], window=5, min_pairs=6)
    with pytest.raises(ValueError, match="equally long"):
        two_day_terms([2.0, 3.0], [1.0], [1.5, 2.5])
    assert np.isnan(abdi_ranaldo_spread([2.0], [1.0], [1.5], window=5, min_pairs=1)).all()
