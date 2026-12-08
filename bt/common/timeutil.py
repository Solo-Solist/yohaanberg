"""Time helpers. Storage is UTC, calendar logic is IST, naive datetimes are rejected.

Asia/Kolkata is UTC+05:30 with no DST for the whole period the system covers.
"""

from __future__ import annotations

import datetime as dt
from typing import Final, Protocol
from zoneinfo import ZoneInfo

from bt.common.errors import NaiveDatetimeError

IST: Final = ZoneInfo("Asia/Kolkata")
UTC: Final = dt.UTC


def ensure_aware(value: dt.datetime) -> dt.datetime:
    """Return ``value`` unchanged, or raise if it carries no usable UTC offset."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise NaiveDatetimeError(f"naive datetime not allowed: {value!r}")
    return value


def to_utc(value: dt.datetime) -> dt.datetime:
    return ensure_aware(value).astimezone(UTC)


def to_ist(value: dt.datetime) -> dt.datetime:
    return ensure_aware(value).astimezone(IST)


def ist_datetime(day: dt.date, time: dt.time) -> dt.datetime:
    """Combine an IST calendar date and an IST wall-clock time into an aware datetime."""
    if time.tzinfo is not None:
        raise ValueError("pass a naive wall-clock time; the zone is always IST")
    return dt.datetime.combine(day, time, tzinfo=IST)


def ist_date(value: dt.datetime) -> dt.date:
    """The IST calendar date on which the instant ``value`` falls."""
    return to_ist(value).date()


def parse_iso(text: str) -> dt.datetime:
    """Parse an ISO 8601 timestamp. The offset is mandatory."""
    return ensure_aware(dt.datetime.fromisoformat(text))


def format_ist(value: dt.datetime) -> str:
    """ISO 8601 in IST with an explicit +05:30 offset (API convention, spec 11 s6)."""
    return to_ist(value).isoformat()


class Clock(Protocol):
    """Source of the current instant. Injected so that runs are reproducible."""

    def now(self) -> dt.datetime: ...


class SystemClock:
    def now(self) -> dt.datetime:
        return dt.datetime.now(tz=UTC)


class FixedClock:
    """A clock frozen at one instant, for tests and for replaying a decision time."""

    def __init__(self, instant: dt.datetime) -> None:
        self._instant = to_utc(instant)

    def now(self) -> dt.datetime:
        return self._instant
