"""Price and share factors per corporate action (spec 02 s6.3).

``r`` multiplies every price strictly before the ex-date; ``m`` is shares after per share
before. Pure functions of the action's terms and, where the spec says so, of a price.
Factors are stored at 14 decimals (``NUMERIC(24,14)``).
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

_QUANTUM = Decimal("1E-14")
ONE = Decimal(1)
OBSERVED_TOLERANCE = Decimal("0.005")  # spec 02 s6.2 step 3
MAX_FACTOR = Decimal(50)  # spec 02 Q15


class FactorError(ValueError):
    """The terms cannot give a factor."""


@dataclass(frozen=True, slots=True)
class Factors:
    price: Decimal  # r
    share: Decimal  # m
    method: str


def _q(value: Decimal) -> Decimal:
    return value.quantize(_QUANTUM)


def _positive(**values: Decimal) -> None:
    for name, value in values.items():
        if value <= 0:
            raise FactorError(f"{name} must be positive, got {value}")


def split_factors(fv_old: Decimal, fv_new: Decimal) -> Factors:
    """Split or consolidation: ``r = fv_new / fv_old`` (10 -> 2 gives 0.2)."""
    _positive(fv_old=fv_old, fv_new=fv_new)
    return Factors(_q(fv_new / fv_old), _q(fv_old / fv_new), "FV_RATIO")


def bonus_factors(ratio_new: Decimal, ratio_old: Decimal) -> Factors:
    """Bonus x new for y held: ``r = y / (x + y)``. "Bonus 2:1" gives one third."""
    _positive(ratio_new=ratio_new, ratio_old=ratio_old)
    total = ratio_new + ratio_old
    return Factors(_q(ratio_old / total), _q(total / ratio_old), "BONUS_RATIO")


def rights_factors(
    ratio_new: Decimal, ratio_old: Decimal, rights_price: Decimal, cum_close: Decimal
) -> Factors:
    """Rights x:y at S with cum-rights close P: ``r = TERP / P`` when S < P, else 1."""
    _positive(
        ratio_new=ratio_new, ratio_old=ratio_old, rights_price=rights_price, cum_close=cum_close
    )
    if rights_price >= cum_close:
        return Factors(ONE, ONE, "TERP")
    terp = (ratio_old * cum_close + ratio_new * rights_price) / (ratio_new + ratio_old)
    return Factors(_q(terp / cum_close), ONE, "TERP")


def dividend_factors(cash_per_share: Decimal, cum_close: Decimal) -> Factors:
    """Cash dividend: ``r = (P - D) / P``. Total-return series only (spec 02 s6.3)."""
    _positive(cash_per_share=cash_per_share, cum_close=cum_close)
    if cash_per_share >= cum_close:
        raise FactorError(f"dividend {cash_per_share} is not below the close {cum_close}")
    return Factors(_q((cum_close - cash_per_share) / cum_close), ONE, "DIV_CLOSE")


def demerger_factors_preopen(discovered_price: Decimal, prev_close: Decimal) -> Factors:
    """Demerger with a special pre-open session: ``r = discovered / previous close``."""
    _positive(discovered_price=discovered_price, prev_close=prev_close)
    return Factors(_q(discovered_price / prev_close), ONE, "SPECIAL_PREOPEN")


def demerger_factors_child_close(
    cum_close: Decimal, child_first_close: Decimal, child_ratio: Decimal
) -> Factors:
    """Older demergers: value of the child at its first close. Flagged: uses a later price."""
    _positive(cum_close=cum_close, child_first_close=child_first_close, child_ratio=child_ratio)
    carved = child_first_close * child_ratio
    if carved >= cum_close:
        raise FactorError(f"child value {carved} is not below the parent close {cum_close}")
    return Factors(_q((cum_close - carved) / cum_close), ONE, "CHILD_FIRST_CLOSE")


def observed_ratio(prev_close_on_ex_date: Decimal, close_before: Decimal) -> Decimal:
    """What the exchange applied: its adjusted previous close over the last cum close."""
    _positive(prev_close_on_ex_date=prev_close_on_ex_date, close_before=close_before)
    return prev_close_on_ex_date / close_before


def confirms(expected: Decimal, observed: Decimal, tolerance: Decimal = OBSERVED_TOLERANCE) -> bool:
    """Price-gap confirmation: ``|observed / expected - 1| < tolerance``."""
    _positive(expected=expected)
    return abs(observed / expected - 1) < tolerance


def plausible(price_factor: Decimal, *, consolidation: bool = False) -> bool:
    """Spec 02 Q15: factor in (0, 50]; below 1 unless the action is a consolidation."""
    if not 0 < price_factor <= MAX_FACTOR:
        return False
    return consolidation or price_factor < 1
