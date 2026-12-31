"""Factors that have lost their power (P4-14)."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from bt.signals.linear import ICHistory
from bt.signals.review import review, weak

GOOD = [0.03] * 40


@pytest.mark.parametrize(
    ("ic", "why"),
    [
        ([], ""),
        (GOOD, ""),
        # The mean of a year falls below zero with the fifth month and has to stay there.
        ([*GOOD, *[-0.06] * 9], ""),
        ([*GOOD, *[-0.06] * 10], "below zero for 6 months, now -0.045"),
        ([*GOOD, *[-0.06] * 10, 0.6], ""),
        ([-0.01] * 16, ""),
        ([-0.01] * 17, "below zero for 6 months, now -0.010"),
        ([0.0] * 17, ""),
        # Half of 0.03, and it takes a year of month ends below that.
        ([*GOOD, *[0.0] * 17], ""),
        ([*GOOD, *[0.0] * 18], "below half of the one before for 12 months, now 0.000 after 0.026"),
        ([*GOOD, *[0.013] * 21], ""),
        ([*GOOD, *[0.013] * 22], "half of the one before for 12 months, now 0.013 after 0.027"),
        ([*GOOD, *[0.016] * 40], ""),
        # There have to be two years before the first of these.
        ([0.03] * 28 + [0.0] * 18, ""),
        ([0.03] * 29 + [0.0] * 18, "below half of the one before for 12 months, now 0.000"),
        # Half of nothing is no level.
        ([*[-0.01] * 24, *[0.001] * 40], ""),
        # A month without an IC does not count.
        ([*GOOD, *[-0.06, float("nan")] * 9], ""),
        ([*GOOD, *[-0.06, float("nan")] * 10], "below zero"),
    ],
)
def test_a_series_that_needs_a_review(ic: list[float], why: str) -> None:
    found = weak(np.array(ic))
    assert why in found
    assert bool(found) == bool(why)


def test_it_is_told_once() -> None:
    ends = [dt.date(2020 + i // 12, i % 12 + 1, 28) for i in range(60)]
    known = [day + dt.timedelta(days=30) for day in ends]
    fading = np.array([0.03] * 40 + [-0.06] * 20)
    table = np.column_stack([np.full(60, 0.03), fading])
    history = ICHistory(("A", "B"), tuple(ends), tuple(known), table)
    score = ICHistory(("the score",), tuple(ends), tuple(known), fading[:, None])

    def told(day: int, since: int | None) -> list[str]:
        """With what is known after ``day`` month ends."""
        some = [each.as_of(known[day - 1]) for each in (history, score)]
        return review(some, known[since - 1] if since else dt.date.min)

    assert told(49, 48) == []
    assert [line.partition(":")[0] for line in told(50, 49)] == [
        "B needs a review",
        "the score needs a review",
    ]
    assert told(50, 49)[0].endswith("is below zero for 6 months, now -0.045")
    assert told(51, 50) == []
    assert told(53, 49) == told(53, None) != []  # nobody has heard of it
    assert told(50, 50) == []
