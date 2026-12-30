"""How numbers are written for the trader."""

from __future__ import annotations

from decimal import Decimal as D

import pytest

from bt.common.numbers import crore, grouped, percent

MINUS = "\N{MINUS SIGN}"


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0, "0"),
        (999, "999"),
        (1000, "1,000"),
        (99999, "99,999"),
        (100000, "1,00,000"),
        (1234567, "12,34,567"),
        (10_000_000_000, "10,00,00,00,000"),
        (-173460, f"{MINUS}1,73,460"),
        (D("999.5"), "1,000"),  # rounded first
        (-0.4, "0"),
    ],
)
def test_groups_as_in_kite(value: float | D, text: str) -> None:
    assert grouped(value) == text


def test_places_and_signs() -> None:
    assert grouped(D("140000.5"), 2) == "1,40,000.50"
    assert grouped(1500, plus=True) == "+1,500"
    assert grouped(-1500.25, 1, plus=True) == f"{MINUS}1,500.2"
    assert grouped(-0.001, 2, plus=True) == "0.00"
    assert crore(-123456789) == f"{MINUS}12.35"
    assert crore(12_345_678_901_234, plus=True) == "+12,34,567.89"
    assert percent(0.12345) == "12.35%"
    assert percent(-0.5, 0, plus=True) == f"{MINUS}50%"
    assert percent(0.00004, plus=True) == "0.00%"
