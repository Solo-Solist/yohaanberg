"""Orders and the rules by which a daily bar fills them (spec 08 s3.2, s3.5; P2-05).

An order can fill only on a session after the one it was decided on. It does not fill
on a session without trades, nor against a locked price; it takes at most a set share
of the session's volume; it pays the half-spread and market impact in its price and
the statutory charges on top. Cash equities only.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Literal

from bt.common.errors import BTError
from bt.common.rules import Segment, Side
from bt.costs.config import OTHER_BUCKET, ExecStyle
from bt.costs.model import CostBreakdown, CostModel

PAISA = Decimal("0.01")
Phase = Literal["AUCTION", "CONTINUOUS", "CLOSE"]
PHASE_OF: dict[ExecStyle, Phase] = {
    "OPEN_NEXT": "AUCTION",
    "VWAP_NEXT": "CONTINUOUS",
    "LIMIT": "CONTINUOUS",
    "CLOSE_NEXT": "CLOSE",
}
Reason = Literal[
    "FILLED",
    "PARTIAL",
    "NO_BAR",
    "ZERO_VOLUME",
    "LOCKED",
    "NO_PRICE",
    "NO_CAPACITY",
    "LIMIT_NOT_REACHED",
    "NO_LIQUIDITY_ESTIMATE",
]


class FillError(BTError):
    """A fill was asked for that the rules forbid outright (same-session execution)."""


@dataclass(frozen=True, slots=True)
class Order:
    order_id: str
    security_id: int
    side: Side
    quantity: int  # still to fill
    style: ExecStyle
    decided_on: dt.date
    eligible_from: dt.date  # first session it may fill on; always after decided_on
    limit_price: Decimal | None = None
    max_participation: float = 0.05
    carry_remainder: bool = True
    reason: str = ""

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError("an order needs a positive quantity")
        if self.eligible_from <= self.decided_on:
            raise FillError(
                f"order {self.order_id} decided on {self.decided_on} may not fill on "
                f"{self.eligible_from}: execution is on a later session"
            )
        if self.style not in PHASE_OF:
            raise ValueError(f"style {self.style!r} cannot be filled by this engine")
        if (self.style == "LIMIT") != (self.limit_price is not None):
            raise ValueError("a LIMIT order, and only a LIMIT order, has a limit_price")
        if not 0 < self.max_participation <= 1:
            raise ValueError("max_participation must be in (0, 1]")


@dataclass(frozen=True, slots=True)
class Bar:
    """One security's unadjusted bar of a session. ``band`` is the day's price band
    (lower, upper) where the exchange file gives one."""

    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    prev_close: Decimal
    volume: int
    vwap: Decimal | None = None
    band: tuple[Decimal, Decimal] | None = None


@dataclass(frozen=True, slots=True)
class Liquidity:
    """Estimates made from earlier sessions only (see ``bt.eval.prices``)."""

    adv_inr: float
    sigma: float
    half_spread: float
    bucket: str = OTHER_BUCKET


@dataclass(frozen=True, slots=True)
class Fill:
    order_id: str
    security_id: int
    side: Side
    quantity: int
    price: Decimal  # paid or received per share, spread and impact included
    reference_price: Decimal  # the bar price the style refers to
    session: dt.date
    phase: Phase
    impact_bps: float  # (price / reference - 1) against the order, in basis points
    costs: CostBreakdown
    decided_on: dt.date  # the session whose close the order was decided after
    style: ExecStyle

    @property
    def value(self) -> Decimal:
        return self.price * self.quantity


@dataclass(frozen=True, slots=True)
class FillOutcome:
    reason: Reason
    fill: Fill | None
    remaining: int


class FillModel:
    def __init__(
        self,
        cost_model: CostModel,
        *,
        exchange: str = "NSE",
        lock_fill_fraction: float = 0.0,
        cost_multiplier: float = 1.0,
    ) -> None:
        if not 0 <= lock_fill_fraction <= 1:
            raise ValueError("lock_fill_fraction must be between 0 and 1")
        if cost_multiplier < 0:
            raise ValueError("cost_multiplier must not be negative")
        self._costs = cost_model
        self._exchange = exchange
        self._lock_fraction = lock_fill_fraction
        self._multiplier = cost_multiplier

    def _capacity_fraction(self, order: Order, bar: Bar) -> float:
        """1 normally; 0 against a one-price session; ``lock_fill_fraction`` when the
        close sits on the band the order pushes against (spec 08 s3.5 rule 3)."""
        buying = order.side is Side.BUY
        if bar.high == bar.low:
            pushed = bar.close > bar.prev_close if buying else bar.close < bar.prev_close
            if pushed:
                return 0.0
        if bar.band is not None:
            lower, upper = bar.band
            if (buying and bar.close >= upper) or (not buying and bar.close <= lower):
                return self._lock_fraction
        return 1.0

    def fill(
        self,
        order: Order,
        session: dt.date,
        bar: Bar | None,
        liquidity: Liquidity | None,
        *,
        dp_charged: bool = False,
        max_quantity: int | None = None,
    ) -> FillOutcome:
        """Try to fill ``order`` on ``session``.

        ``dp_charged`` says the depository charge of this security was already paid on
        an earlier sale of the session. ``max_quantity`` caps the fill (what the book
        can pay for or holds).
        """
        if session < order.eligible_from:
            raise FillError(
                f"order {order.order_id} is not eligible before {order.eligible_from}; "
                f"asked to fill on {session}"
            )

        def none(reason: Reason) -> FillOutcome:
            return FillOutcome(reason, None, order.quantity)

        if bar is None:
            return none("NO_BAR")
        if bar.volume <= 0:
            return none("ZERO_VOLUME")
        fraction = self._capacity_fraction(order, bar)
        if fraction == 0.0:
            return none("LOCKED")
        buying = order.side is Side.BUY
        if order.style == "LIMIT":
            assert order.limit_price is not None
            reached = bar.low < order.limit_price if buying else bar.high > order.limit_price
            if not reached:
                return none("LIMIT_NOT_REACHED")
            reference = order.limit_price
        else:
            price = {"OPEN_NEXT": bar.open, "VWAP_NEXT": bar.vwap, "CLOSE_NEXT": bar.close}
            found = price[order.style]
            if found is None or found <= 0:
                return none("NO_PRICE")
            reference = found
        capacity = int(order.max_participation * fraction * bar.volume)
        quantity = min(order.quantity, capacity)
        if max_quantity is not None:
            quantity = min(quantity, max_quantity)
        if quantity <= 0:
            return none("NO_CAPACITY")
        if liquidity is None or not liquidity.adv_inr > 0:
            return none("NO_LIQUIDITY_ESTIMATE")

        if order.style == "LIMIT":
            price_paid, slip = reference, 0.0
        else:
            implicit = self._costs.implicit(
                participation=float(reference) * quantity / liquidity.adv_inr,
                sigma=liquidity.sigma,
                half_spread=liquidity.half_spread,
                bucket=liquidity.bucket,
                style=order.style,
            )
            slip = implicit.total * self._multiplier
            moved = reference * Decimal(repr(1 + slip if buying else 1 - slip))
            price_paid = moved.quantize(PAISA, rounding=ROUND_CEILING if buying else ROUND_FLOOR)
        costs = self._costs.explicit(
            session,
            self._exchange,
            Segment.EQ_DELIVERY,
            order.side,
            price_paid * quantity,
            dp_debits=0 if dp_charged else None,
        )
        fill = Fill(
            order_id=order.order_id,
            security_id=order.security_id,
            side=order.side,
            quantity=quantity,
            price=price_paid,
            reference_price=reference,
            session=session,
            phase=PHASE_OF[order.style],
            impact_bps=slip * 1e4,
            costs=costs,
            decided_on=order.decided_on,
            style=order.style,
        )
        remaining = order.quantity - quantity
        return FillOutcome("FILLED" if remaining == 0 else "PARTIAL", fill, remaining)
