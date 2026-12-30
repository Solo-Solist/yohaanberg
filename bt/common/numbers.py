"""How numbers are written for the trader: as in Kite, 12,34,567."""

from __future__ import annotations

import re
from decimal import Decimal

Number = int | float | Decimal


def _signed(text: str, value: Number, plus: bool) -> str:
    if not re.search(r"[1-9]", text):
        return text
    return ("\N{MINUS SIGN}" if value < 0 else "+" if plus else "") + text


def grouped(value: Number, places: int = 0, plus: bool = False) -> str:
    """The last three digits, then groups of two."""
    whole, dot, rest = f"{abs(value):.{places}f}".partition(".")
    return _signed(re.sub(r"\B(?=(\d\d)*\d{3}$)", ",", whole) + dot + rest, value, plus)


def crore(inr: Number, plus: bool = False) -> str:
    return grouped(float(inr) / 1e7, 2, plus)


def percent(share: Number, places: int = 2, plus: bool = False) -> str:
    return _signed(f"{abs(100 * share):.{places}f}%", share, plus)
