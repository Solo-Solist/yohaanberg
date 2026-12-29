"""What every ML member of the ensemble shares (spec 04 s4.5; tickets P3-03, P3-04): the
training window with its purge, and the rule that lets a member into the blend (T14).

A member is off until ``promotion`` says otherwise: it has to beat the linear baseline
net of costs out of sample by an IR of 0.1 with a paired-bootstrap p-value under 0.1,
and the hyperparameter grid has to have a PBO under 0.2. Those net-of-cost returns come
from the optimiser, which does not exist yet (P3-10).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from bt.eval.validation import cv
from bt.signals.config import SESSIONS_PER_YEAR, PromotionConfig, WindowConfig
from bt.signals.linear import Samples

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


# -------------------------------------------------------------------------------- window


@dataclass(frozen=True)
class Window:
    train: IntArray  # sample positions
    validation: IntArray
    first_validation: int  # session row the validation window starts at


def training_window(samples: Samples, config: WindowConfig) -> Window:
    """Validation: the samples of the last ``validation_sessions`` sessions. Training:
    the samples whose label was complete before the first validation session."""
    if (np.diff(samples.t0) < 0).any():
        raise ValueError("samples must be in date order")
    first = int(samples.t0.max()) - config.validation_sessions + 1
    validation = np.flatnonzero(samples.t0 >= first).astype(np.int64)
    train = np.flatnonzero(samples.t1 < first).astype(np.int64)
    span = int(samples.t0[train].max() - samples.t0[train].min()) + 1 if len(train) else 0
    if span < config.min_train_sessions:
        raise ValueError(
            f"the training window spans {span} sessions; {config.min_train_sessions} are needed"
        )
    spans = ((int(samples.t0[validation].min()), int(samples.t1[validation].max())),)
    cv.check_no_leak(cv.Split(train, validation, (0,), spans), samples.t0, samples.t1)
    return Window(train, validation, first)


def group_sizes(dates: IntArray) -> IntArray:
    """Number of samples of each date, for samples in date order."""
    _, counts = np.unique(dates, return_counts=True)
    return counts.astype(np.int64)


# ------------------------------------------------------------------- promotion (T14)


@dataclass(frozen=True)
class Promotion:
    enabled: bool
    sessions: int
    member_ir: float
    baseline_ir: float
    gain: float
    p_value: float
    pbo: float
    reasons: tuple[str, ...]  # why not, when not enabled


def information_ratio(active: FloatArray) -> float:
    """Annualised mean over standard deviation of daily active returns."""
    spread = float(active.std(ddof=1))
    if spread == 0:
        raise ValueError("active returns have no variation")
    return float(active.mean() / spread * np.sqrt(SESSIONS_PER_YEAR))


def _bootstrap_p(member: FloatArray, baseline: FloatArray, config: PromotionConfig) -> float:
    """Paired circular block bootstrap: the share of resampled histories in which the
    member's IR is not above the baseline's. Both series are resampled with the same
    days, so what they have in common cancels."""
    n = len(member)
    block = min(config.bootstrap_block_sessions, n)
    blocks = -(-n // block)
    rng = np.random.default_rng(config.bootstrap_seed)
    offsets = np.arange(block)
    not_better = 0
    for _ in range(config.bootstrap_draws):
        starts = rng.integers(0, n, blocks)
        days = ((starts[:, None] + offsets) % n).ravel()[:n]
        a, b = member[days], baseline[days]
        sa, sb = a.std(ddof=1), b.std(ddof=1)
        if sa == 0 or sb == 0 or a.mean() / sa <= b.mean() / sb:
            not_better += 1
    return (not_better + 1) / (config.bootstrap_draws + 1)


def promotion(
    member_active: FloatArray,
    baseline_active: FloatArray,
    sessions: Sequence[dt.date],
    pbo: float,
    config: PromotionConfig,
) -> Promotion:
    """Spec 04 T14. The two series are daily active returns net of costs of the member's
    book and of the linear baseline's, out of sample, on the same sessions; ``pbo`` is
    the CSCV probability of backtest overfitting over the member's hyperparameter grid.
    Only sessions from ``config.since`` count."""
    member = np.asarray(member_active, dtype=np.float64)
    baseline = np.asarray(baseline_active, dtype=np.float64)
    if not len(member) == len(baseline) == len(sessions):
        raise ValueError("the two return series and the sessions must be equally long")
    if not (np.isfinite(member).all() and np.isfinite(baseline).all()):
        raise ValueError("returns must be finite")
    if not 0 <= pbo <= 1:
        raise ValueError("PBO is a probability")
    keep = np.array([day >= config.since for day in sessions])
    member, baseline = member[keep], baseline[keep]
    if len(member) < SESSIONS_PER_YEAR:
        raise ValueError(f"fewer than {SESSIONS_PER_YEAR} sessions since {config.since}")
    member_ir, baseline_ir = information_ratio(member), information_ratio(baseline)
    gain = member_ir - baseline_ir
    p_value = _bootstrap_p(member, baseline, config)
    reasons = []
    if gain < config.min_ir_gain:
        reasons.append(f"IR gain {gain:.2f} is below {config.min_ir_gain:.2f}")
    if p_value >= config.max_p_value:
        reasons.append(f"paired-bootstrap p {p_value:.3f} is not below {config.max_p_value:.2f}")
    if pbo >= config.max_pbo:
        reasons.append(f"PBO {pbo:.2f} is not below {config.max_pbo:.2f}")
    return Promotion(
        not reasons, len(member), member_ir, baseline_ir, gain, p_value, pbo, tuple(reasons)
    )
