"""How the screens write times, and read what is typed."""

from __future__ import annotations

import datetime as dt
import re
from decimal import Decimal

from bt.common.errors import BTError
from bt.common.timeutil import to_ist


class InputError(BTError):
    """What was typed cannot be read, or cannot be right."""


# ------------------------------------------------------------------------------- written


def day(date: dt.date) -> str:
    """Tue 2 Jun"""
    return f"{date:%a} {date.day} {date:%b}"


def time(at: dt.datetime, seconds: bool = False) -> str:
    return f"{to_ist(at):{'%H:%M:%S' if seconds else '%H:%M'}}"


# ---------------------------------------------------------------------------------- read


def number(text: str, what: str) -> Decimal:
    """``5,000.20``, more than zero."""
    digits = re.sub(r"[,\s]", "", text)
    value = Decimal(digits) if re.fullmatch(r"\d+\.?\d*|\.\d+", digits, re.ASCII) else Decimal(0)
    if not value:
        raise InputError(f"{what} has to be a number above zero, not {text!r}")
    return value


def whole(text: str, what: str) -> int:
    value = number(text, what)
    if value != int(value):
        raise InputError(f"{what} has to be a whole number, not {text!r}")
    return int(value)


def clock(text: str) -> dt.time:
    """``14:52`` or ``1452``"""
    found = re.fullmatch(r"\s*(\d{1,2})[:.]?(\d\d)\s*", text, re.ASCII)
    try:
        if found is None:
            raise ValueError
        return dt.time(int(found[1]), int(found[2]))
    except ValueError as error:
        raise InputError(f"the time has to be like 14:52, not {text!r}") from error


def words(text: str, what: str) -> str:
    if not (text := " ".join(text.split())):
        raise InputError(f"{what} is missing")
    return text
