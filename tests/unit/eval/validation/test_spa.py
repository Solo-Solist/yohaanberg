"""Data-snooping tests (P2-07): spec 08 A11 and the sign convention of the wrapper."""

from __future__ import annotations

import numpy as np
import pytest
from arch.bootstrap import SPA

from bt.eval.validation import spa


def family(seed: int, edge: float = 0.0, periods: int = 750, variants: int = 20) -> np.ndarray:
    """Daily returns of ``variants`` strategies; variant 3 earns ``edge`` a day more."""
    returns = np.random.default_rng(seed).normal(0.0, 0.01, size=(periods, variants))
    returns[:, 3] += edge
    return returns


def test_a11_same_p_values_as_arch_on_losses() -> None:
    """Spec 08 A11. The wrapper hands arch the negative returns; with the same seed,
    block and replications the p-values are the same numbers."""
    returns = family(1, edge=0.001)
    benchmark = np.random.default_rng(2).normal(0.0002, 0.008, size=750)
    ours = spa.spa_test(returns, benchmark, block=5, reps=1_000, seed=7)
    direct = SPA(-benchmark, -returns, block_size=5, reps=1_000, bootstrap="stationary", seed=7)
    direct.compute()
    assert ours.p_lower == pytest.approx(float(direct.pvalues["lower"]), abs=1e-12)
    assert ours.p_consistent == pytest.approx(float(direct.pvalues["consistent"]), abs=1e-12)
    assert ours.p_upper == pytest.approx(float(direct.pvalues["upper"]), abs=1e-12)
    assert ours.p_lower <= ours.p_consistent <= ours.p_upper
    assert (ours.variants, ours.observations, ours.block, ours.reps) == (20, 750, 5, 1_000)


def test_higher_returns_are_better() -> None:
    """The sign convention: a variant that earns 20 bp a day more than the benchmark is
    found; the same family with every sign flipped (the best is now the worst) is not."""
    returns = family(3, edge=0.002)
    assert spa.spa_test(returns, block=5, reps=2_000, seed=1).p_consistent < 0.01
    assert spa.spa_test(-returns, block=5, reps=2_000, seed=1).p_consistent > 0.2
    assert spa.superior_variants(returns, block=5, reps=2_000, seed=1) == (3,)
    assert spa.superior_variants(-returns, block=5, reps=2_000, seed=1) == ()
    # Against a benchmark that earns the same 20 bp, the edge is gone.
    benchmark = np.random.default_rng(4).normal(0.002, 0.01, size=750)
    assert spa.spa_test(returns, benchmark, block=5, reps=2_000, seed=1).p_consistent > 0.05


def test_noise_families_are_rarely_significant() -> None:
    """The best of 20 skill-less variants looks good by luck; the test must not call it
    superior more often than its size allows: at most 5 of 60 families at 5%."""
    p = [
        spa.spa_test(family(seed), block=5, reps=400, seed=seed).p_consistent for seed in range(60)
    ]
    assert sum(value <= 0.05 for value in p) <= 5
    assert 0.3 < float(np.mean(p)) < 0.7
    # The naive test of the best variant alone would pass far more often.
    naive = 0
    for seed in range(60):
        returns = family(seed)
        t = returns.mean(axis=0) / (returns.std(axis=0, ddof=1) / np.sqrt(len(returns)))
        naive += bool(t.max() > 1.645)
    assert naive > 30


def test_inputs() -> None:
    assert spa.default_block(1) == 5
    assert spa.default_block(21) == 21
    single = spa.spa_test(family(5, edge=0.002)[:, 3], block=5, reps=500, seed=1)
    assert single.variants == 1
    assert single.p_consistent < 0.01
    with pytest.raises(ValueError, match="at least 3 periods"):
        spa.spa_test(np.zeros((2, 4)), block=1)
    with pytest.raises(ValueError, match="one return per period"):
        spa.spa_test(family(5), np.zeros(10), block=5)
    broken = family(5)
    broken[0, 0] = np.inf
    with pytest.raises(ValueError, match="missing or infinite"):
        spa.superior_variants(broken, block=5)
    with pytest.raises(ValueError, match="periods x variants"):
        spa.spa_test(np.zeros((5, 2, 2)), block=2)
