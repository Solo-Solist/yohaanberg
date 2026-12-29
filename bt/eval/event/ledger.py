"""Positions and cash of a cash-equity book, in whole shares and exact rupees
(spec 08 s3.3 ``Portfolio``, s3.4 steps 2 to 4; ticket P2-05).

Cash is kept in three buckets that always add up (pitfall P12):

- ``free``: settled cash.
- ``blocked``: money of purchases not yet settled. It is still in the account and
  already owed, so it is matched one for one by a payable.
- ``unsettled``: money owed to the book and not yet received (sales, dividends).

A purchase moves its value from free to blocked on the trade date and pays it out on
the settlement date. A sale adds its net proceeds to unsettled on the trade date and to
free on the settlement date. Buying power is free cash plus the configured share of
unsettled sale proceeds.
"""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_FLOOR, Decimal
from typing import Any, Literal

from bt.common.errors import BTError
from bt.common.hashing import hash_object
from bt.data.adjust.engine import DIVIDEND_TYPES, Event
from bt.data.corpactions.subject import CaType

ZERO, ONE = Decimal(0), Decimal(1)
PAISA = Decimal("0.01")
_SHARE_TYPES = frozenset({CaType.SPLIT, CaType.BONUS, CaType.CONSOLIDATION})
FlowKind = Literal["SALE", "PURCHASE", "DIVIDEND", "CORPORATE_ACTION", "DELISTING"]


class LedgerError(BTError):
    """The book was asked to do something it cannot: sell what it does not hold,
    spend what it does not have."""


@dataclass(frozen=True, slots=True)
class CashFlow:
    """Money due on a date. Receivables are positive amounts, payables too."""

    due: dt.date
    amount: Decimal
    kind: FlowKind
    security_id: int | None = None


@dataclass(frozen=True, slots=True)
class ActionResult:
    """What one corporate action did to a holding."""

    security_id: int
    ca_type: CaType
    quantity_before: int
    quantity_after: int
    cash: Decimal  # booked as a receivable


def _money(value: Decimal) -> Decimal:
    return value.quantize(PAISA)


class Ledger:
    def __init__(self, initial_cash: Decimal, *, usable_sale_proceeds: Decimal = ONE) -> None:
        if initial_cash <= 0:
            raise ValueError("initial_cash must be positive")
        if not ZERO <= usable_sale_proceeds <= ONE:
            raise ValueError("usable_sale_proceeds must be between 0 and 1")
        self.free = _money(initial_cash)
        self.blocked = ZERO
        self.positions: dict[int, int] = {}
        self.receivables: list[CashFlow] = []
        self.payables: list[CashFlow] = []
        self._usable = usable_sale_proceeds

    # ----------------------------------------------------------------------- reading

    def quantity(self, security_id: int) -> int:
        return self.positions.get(security_id, 0)

    @property
    def unsettled(self) -> Decimal:
        return sum((flow.amount for flow in self.receivables), ZERO)

    def cash(self, kind: Literal["settled", "unsettled", "blocked", "total"]) -> Decimal:
        """``total`` is what the book would hold in cash once everything pending settles."""
        if kind == "settled":
            return self.free
        if kind == "unsettled":
            return self.unsettled
        if kind == "blocked":
            return self.blocked
        payable = sum((flow.amount for flow in self.payables), ZERO)
        return self.free + self.blocked + self.unsettled - payable

    def buying_power(self) -> Decimal:
        sales = sum((f.amount for f in self.receivables if f.kind == "SALE"), ZERO)
        return self.free + self._usable * sales

    def nav(self, prices: dict[int, float]) -> float:
        """Cash after everything pending settles, plus holdings at ``prices``. The same to
        the last bit in whatever order the positions were opened."""
        held = math.fsum(quantity * prices[sid] for sid, quantity in self.positions.items())
        return float(self.cash("total")) + held

    # ----------------------------------------------------------------------- trading

    def buy(
        self,
        security_id: int,
        quantity: int,
        price: Decimal,
        costs: Decimal,
        *,
        settle_on: dt.date,
    ) -> None:
        if quantity <= 0 or price <= 0 or costs < 0:
            raise ValueError("a purchase needs a positive quantity and price, and costs >= 0")
        value = _money(price * quantity)
        costs = _money(costs)
        if value + costs > self.buying_power():
            raise LedgerError(
                f"purchase of {value + costs} exceeds the buying power {self.buying_power()}"
            )
        self.free -= value + costs
        self.blocked += value
        self.payables.append(CashFlow(settle_on, value, "PURCHASE", security_id))
        self.positions[security_id] = self.quantity(security_id) + quantity

    def sell(
        self,
        security_id: int,
        quantity: int,
        price: Decimal,
        costs: Decimal,
        *,
        settle_on: dt.date,
    ) -> None:
        if quantity <= 0 or price <= 0 or costs < 0:
            raise ValueError("a sale needs a positive quantity and price, and costs >= 0")
        held = self.quantity(security_id)
        if quantity > held:
            raise LedgerError(
                f"sale of {quantity} of security {security_id} with {held} held: shares "
                "cannot be short overnight in the cash market"
            )
        proceeds = _money(price * quantity) - _money(costs)
        self.receivables.append(CashFlow(settle_on, proceeds, "SALE", security_id))
        self._set(security_id, held - quantity)

    def _set(self, security_id: int, quantity: int) -> None:
        if quantity:
            self.positions[security_id] = quantity
        else:
            self.positions.pop(security_id, None)

    # -------------------------------------------------------------------- settlement

    def settle(self, day: dt.date) -> Decimal:
        """Receive and pay everything due on or before ``day``. Returns the net inflow."""
        received = sum((f.amount for f in self.receivables if f.due <= day), ZERO)
        paid = sum((f.amount for f in self.payables if f.due <= day), ZERO)
        self.receivables = [f for f in self.receivables if f.due > day]
        self.payables = [f for f in self.payables if f.due > day]
        self.free += received
        self.blocked -= paid
        return received - paid

    # -------------------------------------------------------------- corporate actions

    def apply_action(
        self, event: Event, cum_close: Decimal, *, cash_due: dt.date
    ) -> ActionResult | None:
        """Apply one corporate action on its ex-date to the shares held before it.

        The arithmetic is the one of ``bt.data.adjust.returns``: a dividend is cash per
        share; a split, bonus or consolidation multiplies the shares; a rights issue
        multiplies them by ``1 / r`` (part of the entitlement is taken as sold to pay
        for the rest); the carved-out part of a demerger is booked in cash at its
        theoretical value (the new company's shares are taken as sold). A fraction of
        a share is paid in cash at the theoretical ex-price. ``cum_close`` is the last
        close before the ex-date.
        """
        held = self.quantity(event.security_id)
        if held == 0 or not event.usable:
            return None
        r, m = event.price_factor, event.share_factor
        cash, after = ZERO, held
        if event.ca_type in DIVIDEND_TYPES:
            if event.cash_per_share is not None:
                per_share = event.cash_per_share
            elif r is not None:
                per_share = cum_close * (ONE - r)
            else:
                return None
            cash = per_share * held
            kind: FlowKind = "DIVIDEND"
        elif r is None:
            return None
        else:
            kind = "CORPORATE_ACTION"
            share = m if m is not None else ONE
            if event.ca_type is CaType.RIGHTS:
                share = ONE / r
            exact = share * held
            after = int(exact.to_integral_value(rounding=ROUND_FLOOR))
            cash = (exact - after) * cum_close * r  # the theoretical ex-price
            if event.ca_type not in _SHARE_TYPES and event.ca_type is not CaType.RIGHTS:
                cash += cum_close * (ONE - r * share) * held
        cash = _money(cash)
        self._set(event.security_id, after)
        if cash:
            self.receivables.append(CashFlow(cash_due, cash, kind, event.security_id))
        return ActionResult(event.security_id, event.ca_type, held, after, cash)

    def delist(self, security_id: int, value_per_share: Decimal, *, cash_due: dt.date) -> Decimal:
        """Turn a holding into cash at its delisting value (pitfall P5). Returns the cash."""
        held = self.quantity(security_id)
        if held == 0:
            return ZERO
        if value_per_share < 0:
            raise ValueError("value_per_share must not be negative")
        cash = _money(value_per_share * held)
        self._set(security_id, 0)
        if cash:
            self.receivables.append(CashFlow(cash_due, cash, "DELISTING", security_id))
        return cash

    # ---------------------------------------------------------------------- identity

    def state(self) -> dict[str, object]:
        def flows(items: list[CashFlow]) -> list[list[object]]:
            return sorted(
                [f.due.isoformat(), str(f.amount), f.kind, f.security_id or 0] for f in items
            )

        return {
            "free": str(self.free),
            "blocked": str(self.blocked),
            "positions": {str(k): v for k, v in sorted(self.positions.items())},
            "receivables": flows(self.receivables),
            "payables": flows(self.payables),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any], *, usable_sale_proceeds: Decimal = ONE) -> Ledger:
        """The ledger that gave this ``state()``."""

        def flows(items: list[list[Any]]) -> list[CashFlow]:
            return [
                CashFlow(dt.date.fromisoformat(due), Decimal(amount), kind, security_id or None)
                for due, amount, kind, security_id in items
            ]

        ledger = cls(ONE, usable_sale_proceeds=usable_sale_proceeds)
        ledger.free, ledger.blocked = Decimal(state["free"]), Decimal(state["blocked"])
        ledger.positions = {int(sid): held for sid, held in state["positions"].items()}
        ledger.receivables = flows(state["receivables"])
        ledger.payables = flows(state["payables"])
        return ledger

    def state_hash(self) -> str:
        return hash_object(self.state())
