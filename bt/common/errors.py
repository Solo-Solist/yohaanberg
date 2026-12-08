"""Exception hierarchy. Every failure is explicit; nothing falls back silently."""

from __future__ import annotations


class BTError(Exception):
    """Base class for all BharatTerminal errors."""


class ConfigError(BTError):
    """A config file is missing, malformed or fails schema validation.

    The message always carries the file name and the dotted field path.
    """


class NaiveDatetimeError(BTError, ValueError):
    """A datetime without tzinfo reached code that requires tz-aware values."""


class CalendarError(BTError):
    """Base class for calendar errors."""


class CalendarRangeError(CalendarError, LookupError):
    """A date outside the calendar's verified coverage was requested."""


class NotASessionError(CalendarError, ValueError):
    """An operation that needs a trading session received a non-session date."""


class NoExpiryRuleError(CalendarError, LookupError):
    """No observed expiry and no dated rule covers the requested contract/date."""


class RuleNotCovered(BTError, LookupError):
    """No dated market rule covers the question asked (date, venue or instrument).

    The registry never extrapolates a rule to a date it does not cover and never
    answers zero for a charge it has no row for.
    """
