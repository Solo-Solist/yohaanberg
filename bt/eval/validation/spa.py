"""Data-snooping tests over the variants of a family (spec 08 s5.1, gate G6): Hansen's
test of superior predictive ability and the Romano-Wolf stepwise set of superior
variants, both from ``arch.bootstrap`` with the stationary bootstrap.

``arch`` works on losses. Here everything is a return, "higher is better": the loss
passed down is the negative return, so the differential it tests is
``d_k = r_k - r_benchmark``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from arch.bootstrap import SPA, StepM
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]

DEFAULT_REPS = 10_000


@dataclass(frozen=True, slots=True)
class SPAResult:
    """p-values of "no variant beats the benchmark". ``consistent`` is Hansen's
    (variants far below the benchmark are left out of the recentering); ``upper`` is
    White's reality check; ``lower`` assumes every poor variant is exactly as good."""

    p_lower: float
    p_consistent: float
    p_upper: float
    variants: int
    observations: int
    block: int
    reps: int


def default_block(label_horizon: int) -> int:
    """Mean block length of the stationary bootstrap: ``max(5, label_horizon)`` days."""
    return max(5, label_horizon)


def _losses(benchmark: ArrayLike | None, variants: ArrayLike) -> tuple[FloatArray, FloatArray]:
    models = np.asarray(variants, dtype=np.float64)
    if models.ndim == 1:
        models = models[:, None]
    if models.ndim != 2 or models.shape[0] < 3:
        raise ValueError("variant returns must be periods x variants with at least 3 periods")
    base = (
        np.zeros(models.shape[0]) if benchmark is None else np.asarray(benchmark, dtype=np.float64)
    )
    if base.shape != (models.shape[0],):
        raise ValueError("the benchmark must have one return per period")
    if not (np.isfinite(models).all() and np.isfinite(base).all()):
        raise ValueError("returns contain missing or infinite values")
    return -base, -models


def spa_test(
    variants: ArrayLike,
    benchmark: ArrayLike | None = None,
    *,
    block: int,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
) -> SPAResult:
    """Test whether the best of the variants beats the benchmark (zero when None, for
    a long-short book) once the search over variants is accounted for."""
    base, models = _losses(benchmark, variants)
    test = SPA(base, models, block_size=block, reps=reps, bootstrap="stationary", seed=seed)
    test.compute()
    p = test.pvalues
    return SPAResult(
        float(p["lower"]),
        float(p["consistent"]),
        float(p["upper"]),
        models.shape[1],
        models.shape[0],
        block,
        reps,
    )


def superior_variants(
    variants: ArrayLike,
    benchmark: ArrayLike | None = None,
    *,
    block: int,
    size: float = 0.05,
    reps: int = DEFAULT_REPS,
    seed: int = 0,
) -> tuple[int, ...]:
    """Column numbers of the variants that beat the benchmark with the family-wise
    error rate held at ``size`` (StepM)."""
    base, models = _losses(benchmark, variants)
    test = StepM(
        base, models, size=size, block_size=block, reps=reps, bootstrap="stationary", seed=seed
    )
    test.compute()
    # With plain arrays arch names the variants by column number.
    return tuple(sorted(cast("list[int]", test.superior_models)))
