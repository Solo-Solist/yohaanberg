"""P4-12: what the pages work out themselves."""

from __future__ import annotations

import datetime as dt

import pytest

from bt.terminal.data import Now, periods
from bt.terminal.views import _axis


def sessions(first: dt.date, last: dt.date) -> list[dt.date]:
    days = [first + dt.timedelta(days=i) for i in range((last - first).days + 1)]
    return [day for day in days if day.weekday() < 5]


def test_the_days_named_under_a_chart() -> None:
    """The first of each month, or of each week when there are few months."""
    june = sessions(dt.date(2026, 6, 1), dt.date(2026, 6, 19))
    assert _axis(june) == [(5, "8 Jun"), (10, "15 Jun")]
    spring = sessions(dt.date(2026, 4, 27), dt.date(2026, 7, 3))
    assert _axis(spring) == [(4, "1 May"), (25, "1 Jun"), (47, "1 Jul")]
    year = _axis(sessions(dt.date(2025, 6, 30), dt.date(2026, 6, 2)))
    assert [name for _, name in (year[0], year[-1])] == ["Jul 2025", "Jun 2026"]
    assert _axis([]) == _axis(june[:1]) == []


@pytest.mark.parametrize("closed", [False, True])
def test_periods(closed: bool) -> None:
    today = dt.date(2026, 6, 2)
    closes = [
        {"session": dt.date(2025, 12, 31), "pnl": 50.0, "share": 0.5},
        {"session": dt.date(2026, 5, 29), "pnl": 15.0, "share": 0.1},
        {"session": dt.date(2026, 6, 1), "pnl": 33.0, "share": 0.2},
    ]
    if closed:  # what is on record goes before what the watch saw
        closes.append({"session": today, "pnl": -20.0, "share": -0.1})
    found = {name: (inr, share) for name, inr, share in periods(closes, Now(None, 180, -18), today)}
    inr, growth = (-20.0, 0.9) if closed else (-18.0, 180 / 198)
    assert found == {
        "today": (inr, pytest.approx(growth - 1)),
        "this month": (33 + inr, pytest.approx(1.2 * growth - 1)),
        "this year": (48 + inr, pytest.approx(1.1 * 1.2 * growth - 1)),
        "since the start": (98 + inr, pytest.approx(1.5 * 1.1 * 1.2 * growth - 1)),
    }
    assert periods([], Now(), today) == [(name, 0.0, 0.0) for name in found]
