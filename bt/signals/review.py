"""Which factors have lost their power (spec 04 T20, spec 11 s8.2; P4-14). Somebody should look at
them. The weights follow the ICs of the last months without that."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable

import numpy as np

from bt.factors.price_volume import FloatArray
from bt.signals.linear import ICHistory

YEAR, EARLIER = 12, 24  # monthly ICs in a mean, and how many there have to be before them
NEGATIVE, WEAK = 6, 12  # month ends in a row


def weak(ic: FloatArray) -> str:
    """Why a series of monthly ICs needs a review, empty when it does not: the mean of a year is
    below zero at six month ends in a row, or for a year below half of the mean before it."""
    ic = ic[np.isfinite(ic)]
    ends = range(len(ic), max(len(ic) - WEAK, YEAR - 1), -1)
    year = [float(ic[end - YEAR : end].mean()) for end in ends]
    before = [float(ic[: end - YEAR].mean()) for end in ends if end - YEAR >= EARLIER]
    if len(year) >= NEGATIVE and max(year[:NEGATIVE]) < 0:
        return f"its mean IC of a year is below zero for {NEGATIVE} months, now {year[0]:.3f}"
    if len(before) == WEAK and all(y < b / 2 for y, b in zip(year, before, strict=True)):
        return (
            f"its mean IC of a year is below half of the one before for {WEAK} months, now "
            f"{year[0]:.3f} after {before[0]:.3f}"
        )
    return ""


def review(histories: Iterable[ICHistory], since: dt.date) -> list[str]:
    """What needs a review and did not with what was known on ``since``."""
    lines = []
    for history in histories:
        earlier = history.as_of(since)
        for i, name in enumerate(history.factors):
            why = weak(history.ic[:, i])
            if why and not weak(earlier.ic[:, i]):
                lines.append(f"{name} needs a review: {why}")
    return lines
