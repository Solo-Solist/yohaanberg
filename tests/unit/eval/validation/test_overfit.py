"""Overfitting statistics (P2-07): spec 08 A10 (CSCV), effective trials, FDR control."""

from __future__ import annotations

import math

import numpy as np
import pytest

from bt.eval.validation import overfit


def noise(seed: int, periods: int, trials: int) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 0.01, size=(periods, trials))


def test_a10_sixteen_blocks_and_a_dominant_trial() -> None:
    """Spec 08 A10: 16 blocks give C(16, 8) = 12,870 combinations; a column that is the
    best in every block is never overfitted."""
    matrix = noise(1, 800, 12)
    blocks = matrix.reshape(16, 50, 12)
    matrix[:, 4] = (blocks.mean(axis=1).max(axis=1)[:, None] + 0.002).repeat(50, axis=0).ravel()
    matrix[:, 4] += np.tile(np.linspace(-0.001, 0.001, 50), 16)  # not constant inside a block
    result = overfit.pbo_cscv(matrix)
    assert result.combinations == math.comb(16, 8) == 12_870
    assert not result.sampled
    assert result.pbo == 0.0
    assert result.logits == pytest.approx(np.full(12_870, math.log(12.0)))  # omega = 12 / 13
    assert result.prob_oos_loss == 0.0
    assert result.dominates_first_order
    assert (result.rows_used, result.rows_dropped, result.trials, result.blocks) == (800, 0, 12, 16)


def test_a10_noise_columns_average_one_half() -> None:
    """Spec 08 A10: iid noise gives PBO of about 0.5 +/- 0.05. One family alone can be
    far from that (the same rows are reused by every combination), so the criterion is
    checked on the average over 150 families."""
    values = [overfit.pbo_cscv(noise(seed, 320, 12)).pbo for seed in range(150)]
    assert np.mean(values) == pytest.approx(0.5, abs=0.05)
    assert np.std(values) > 0.1  # the spread that makes one family uninformative
    losses = [overfit.pbo_cscv(noise(seed, 320, 12)).prob_oos_loss for seed in range(20)]
    assert np.mean(losses) == pytest.approx(0.5, abs=0.1)


def test_pbo_by_hand_on_two_blocks() -> None:
    """Two blocks, two combinations. Trial 0 is the best in block A and the worst in
    block B; trial 1 the reverse: each in-sample winner ranks last out of sample:
    omega = 1 / 11, PBO = 1."""
    rng = np.random.default_rng(2)
    matrix = rng.normal(0.0, 0.001, size=(200, 10))
    matrix[:100, 0] += 0.01
    matrix[100:, 0] -= 0.01
    matrix[:100, 1] -= 0.01
    matrix[100:, 1] += 0.01
    result = overfit.pbo_cscv(matrix, blocks=2)
    assert result.combinations == 2
    assert result.pbo == 1.0
    assert result.logits == pytest.approx([math.log(1 / 10), math.log(1 / 10)])
    assert result.prob_oos_loss == 1.0
    assert (result.in_sample > 0).all()
    assert (result.out_of_sample < 0).all()
    assert not result.dominates_first_order


def test_pbo_sampling_trimming_and_refusals() -> None:
    matrix = noise(3, 1203, 15)
    sampled = overfit.pbo_cscv(matrix, blocks=24, max_combinations=2_000, seed=9)
    assert sampled.sampled
    assert sampled.combinations == 2_000
    assert (sampled.rows_used, sampled.rows_dropped) == (1200, 3)
    again = overfit.pbo_cscv(matrix, blocks=24, max_combinations=2_000, seed=9)
    assert again.pbo == sampled.pbo  # the same seed, the same draw
    assert abs(sampled.pbo - overfit.pbo_cscv(matrix, blocks=16).pbo) < 0.25
    # The earliest rows are the ones dropped.
    assert overfit.pbo_cscv(matrix).pbo == overfit.pbo_cscv(matrix[3:]).pbo
    with pytest.raises(overfit.TooFewTrials, match="at least 10"):
        overfit.pbo_cscv(matrix[:, :9])
    with pytest.raises(ValueError, match="even number"):
        overfit.pbo_cscv(matrix, blocks=5)
    with pytest.raises(ValueError, match="too few"):
        overfit.pbo_cscv(matrix[:20], blocks=16)
    with pytest.raises(ValueError, match="matrix"):
        overfit.pbo_cscv(matrix[:, 0])
    broken = matrix.copy()
    broken[5, 5] = np.nan
    with pytest.raises(ValueError, match="missing or infinite"):
        overfit.pbo_cscv(broken)
    # A trial that never moves has a Sharpe ratio of zero, not an error.
    flat = matrix.copy()
    flat[:, 0] = 0.0
    assert 0.0 <= overfit.pbo_cscv(flat).pbo <= 1.0
    # Ten copies of one trial: the winner ties with all, omega = 5.5 / 11, the logit is
    # zero and that counts as overfitted.
    copies = overfit.pbo_cscv(np.tile(matrix[:, :1], (1, 10)))
    assert copies.pbo == 1.0
    assert copies.logits == pytest.approx(np.zeros(12_870))
    # also when the copies differ in the last digit, as after rounding
    nearly = matrix[:, :1] * (1 + np.arange(10) * 2.0**-52)
    assert overfit.pbo_cscv(nearly).logits == pytest.approx(np.zeros(12_870))
    # Two identical halves: the winner's in-sample Sharpe is the same in both
    # combinations, so no degradation line can be fitted.
    twice = overfit.pbo_cscv(np.vstack([matrix[:600], matrix[:600]]), blocks=2)
    assert math.isnan(twice.degradation_slope)


def test_effective_trials_finds_the_planted_families() -> None:
    """Forty trials that are four bets in ten small variations each: four clusters,
    and each cluster holds the variations of one bet."""
    rng = np.random.default_rng(4)
    bets = rng.normal(0.0005, 0.01, size=(1500, 4))
    family = np.column_stack([bets[:, k % 4] + rng.normal(0, 0.002, 1500) for k in range(40)])
    result = overfit.effective_trials(family)
    assert (result.k_eff, result.n_raw, result.clustered) == (4, 40, True)
    assert result.silhouette > 0.7
    for bet in range(4):
        assert len(set(result.labels[bet::4].tolist())) == 1
    assert len(set(result.labels[:4].tolist())) == 4
    # V is the variance of the Sharpe ratio across the four cluster averages.
    averages = np.column_stack([family[:, k::4].mean(axis=1) for k in range(4)])
    ratios = averages.mean(axis=0) / averages.std(axis=0, ddof=1)
    assert result.variance == pytest.approx(ratios.var(ddof=1))
    every = family.mean(axis=0) / family.std(axis=0, ddof=1)
    assert result.variance_raw == pytest.approx(every.var(ddof=1))


def test_effective_trials_never_shrinks_unrelated_trials() -> None:
    """Fifty unrelated trials have no cluster structure: every one counts. A weak
    clustering must not lower the bar of the deflated Sharpe ratio."""
    result = overfit.effective_trials(noise(5, 1000, 50))
    assert (result.k_eff, result.n_raw, result.clustered) == (50, 50, False)
    assert math.isnan(result.silhouette)
    assert result.variance == result.variance_raw
    # With the guard switched off the same trials would be counted as far fewer.
    unguarded = overfit.effective_trials(noise(5, 1000, 50), min_silhouette=-1.0)
    assert unguarded.clustered
    assert unguarded.k_eff < 50
    assert unguarded.silhouette < 0.25


def test_effective_trials_small_families_and_refusals() -> None:
    two = overfit.effective_trials(noise(6, 100, 2))
    assert (two.k_eff, two.clustered) == (2, False)
    one = overfit.effective_trials(noise(6, 100, 1))
    assert (one.k_eff, one.variance) == (1, 0.0)
    flat = noise(6, 100, 5)
    flat[:, 2] = 0.001
    with pytest.raises(ValueError, match="constant returns"):
        overfit.effective_trials(flat)
    with pytest.raises(ValueError, match="at least 3 periods"):
        overfit.effective_trials(noise(6, 2, 5))


def test_benjamini_yekutieli_by_hand() -> None:
    """Four p-values at q = 5%: the limits are i x 0.05 / (4 x 25/12) = 0.006, 0.012,
    0.018, 0.024. The third smallest (0.015) is under its limit, so the three smallest
    are rejected although the second (0.013) is over its own."""
    rejected = overfit.benjamini_yekutieli([0.013, 0.2, 0.001, 0.015], q=0.05)
    assert rejected.tolist() == [True, False, True, True]
    assert overfit.benjamini_yekutieli([0.02, 0.5], q=0.05).tolist() == [False, False]
    assert overfit.benjamini_yekutieli([0.03], q=0.05).tolist() == [True]
    with pytest.raises(ValueError, match="p-values"):
        overfit.benjamini_yekutieli([0.1, 1.2])
    with pytest.raises(ValueError, match="q must be"):
        overfit.benjamini_yekutieli([0.1], q=1.0)
