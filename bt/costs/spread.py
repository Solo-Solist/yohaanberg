"""Bid-ask spread from daily high, low and close (Abdi and Ranaldo, 2017).

With ``c`` the log close and ``eta`` the mid-range (mean of log high and log low), the
squared effective spread is ``4 * E[(c_t - eta_t) * (c_t - eta_{t+1})]``. One two-day
term needs the next day's range, so the estimate for a session uses pairs of days up
to and including that session and nothing later.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

Estimator = Literal["TWO_DAY", "WINDOW"]


def _carry_forward(
    high: NDArray[np.float64], low: NDArray[np.float64], close: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """A day with no trade or no range takes the previous day's prices (the paper's rule)."""
    high, low, close = high.copy(), low.copy(), close.copy()
    usable = np.isfinite(high) & np.isfinite(low) & np.isfinite(close) & (high > low) & (low > 0)
    last = -1
    for i in range(len(close)):
        if usable[i]:
            last = i
        elif last >= 0:
            high[i], low[i], close[i] = high[last], low[last], close[last]
        else:
            high[i] = low[i] = close[i] = np.nan
    return high, low, close


def two_day_terms(high: ArrayLike, low: ArrayLike, close: ArrayLike) -> NDArray[np.float64]:
    """Squared-spread term of each pair of consecutive days, placed on the second day.

    Element 0 is NaN (no earlier day). A term can be negative; that is noise, and the
    estimators below handle it.
    """
    h, l, c = _carry_forward(  # noqa: E741 - high, low, close
        np.asarray(high, dtype=np.float64),
        np.asarray(low, dtype=np.float64),
        np.asarray(close, dtype=np.float64),
    )
    if not (h.shape == l.shape == c.shape and h.ndim == 1):
        raise ValueError("high, low and close must be one-dimensional and equally long")
    log_close = np.log(c)
    mid_range = (np.log(h) + np.log(l)) / 2
    terms = np.full(len(c), np.nan)
    if len(c) > 1:
        terms[1:] = 4 * (log_close[:-1] - mid_range[:-1]) * (log_close[:-1] - mid_range[1:])
    return terms


def abdi_ranaldo_spread(
    high: ArrayLike,
    low: ArrayLike,
    close: ArrayLike,
    *,
    window: int,
    min_pairs: int,
    estimator: Estimator = "TWO_DAY",
) -> NDArray[np.float64]:
    """Rolling effective spread as a fraction of price, one value per session.

    The value at a session uses the last ``window`` pairs of days ending at that
    session. NaN where fewer than ``min_pairs`` pairs exist. Halve it for a half-spread.
    """
    if window < 1 or not 1 <= min_pairs <= window:
        raise ValueError("need window >= 1 and 1 <= min_pairs <= window")
    terms = two_day_terms(high, low, close)
    valid = np.isfinite(terms)
    values = np.where(valid, terms, 0.0)
    if estimator == "TWO_DAY":
        values = np.sqrt(np.maximum(values, 0.0))
    total = _rolling_sum(values, window)
    count = _rolling_sum(valid.astype(np.float64), window)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = total / count
    if estimator == "WINDOW":
        mean = np.sqrt(np.maximum(mean, 0.0))
    return np.where(count >= min_pairs, mean, np.nan)


def _rolling_sum(values: NDArray[np.float64], window: int) -> NDArray[np.float64]:
    cumulative = np.concatenate(([0.0], np.cumsum(values)))
    start = np.maximum(np.arange(len(values)) + 1 - window, 0)
    return cumulative[1:] - cumulative[start]
