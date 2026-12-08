from __future__ import annotations

import datetime as dt

import pytest

from bt.common import timeutil as tu
from bt.common.errors import NaiveDatetimeError


def test_ist_is_plus_0530_without_dst() -> None:
    for month in (1, 7):
        offset = dt.datetime(2026, month, 1, 12, tzinfo=tu.IST).utcoffset()
        assert offset == dt.timedelta(hours=5, minutes=30)


def test_naive_datetime_is_rejected_everywhere() -> None:
    naive = dt.datetime(2026, 1, 1, 9, 15)  # noqa: DTZ001 - the point of the test
    for fn in (tu.ensure_aware, tu.to_utc, tu.to_ist, tu.ist_date, tu.format_ist):
        with pytest.raises(NaiveDatetimeError):
            fn(naive)
    with pytest.raises(NaiveDatetimeError):
        tu.parse_iso("2026-01-01T09:15:00")


def test_round_trip_and_ist_date_boundary() -> None:
    # 19:00 UTC on 31-Dec is already 00:30 IST on 1-Jan.
    instant = dt.datetime(2025, 12, 31, 19, 0, tzinfo=tu.UTC)
    assert tu.ist_date(instant) == dt.date(2026, 1, 1)
    assert tu.to_utc(tu.to_ist(instant)) == instant
    assert tu.format_ist(instant) == "2026-01-01T00:30:00+05:30"
    assert tu.parse_iso("2026-01-01T00:30:00+05:30") == instant


def test_ist_datetime_builds_market_open() -> None:
    opened = tu.ist_datetime(dt.date(2026, 12, 8), dt.time(9, 15))
    assert tu.to_utc(opened) == dt.datetime(2026, 12, 8, 3, 45, tzinfo=tu.UTC)
    with pytest.raises(ValueError, match="naive wall-clock"):
        tu.ist_datetime(dt.date(2026, 12, 8), dt.time(9, 15, tzinfo=tu.UTC))


def test_clocks() -> None:
    fixed = tu.FixedClock(tu.ist_datetime(dt.date(2026, 12, 8), dt.time(19, 45)))
    assert fixed.now() == dt.datetime(2026, 12, 8, 14, 15, tzinfo=tu.UTC)
    assert fixed.now() is fixed.now()
    now = tu.SystemClock().now()
    assert now.tzinfo is tu.UTC
