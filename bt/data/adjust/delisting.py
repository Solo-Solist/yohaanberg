"""Terminal value of a security that stops trading (spec 02 s6.5, README R4; P1-11).

The last return of a delisted security must include what its holders received. That
value is kept apart from the daily return (CRSP practice) as ``delist_return``, relative
to the last close, with the method that produced it:

=====================  ==================================================================
``EXIT_PRICE``         cash per share is known (reverse book building, cash merger,
                       redemption): ``cash / last close - 1``
``MERGER_CONSIDERATION``  ``(swap ratio x acquirer close + cash) / last close - 1``; the
                       holding carries into the acquirer at the swap ratio
``MERGER_UNVALUED``    swap ratio known, no acquirer price: 0% (R4)
``EXTINGUISHED``       equity extinguished under insolvency: -100%
``REPLACEMENT``        no value known: the configured replacement return (-55%)
``NO_RECORD``          trading stopped and nobody recorded why: the replacement return,
                       and the security is reported for review
=====================  ==================================================================

``floor_return`` is the same number except where the replacement return was used; there it
is the -100% sensitivity that every backtest report shows next to the base case (R4).
"""

from __future__ import annotations

import datetime as dt
import enum
from collections.abc import Iterable
from dataclasses import dataclass, field
from decimal import Decimal

from bt.common.errors import BTError
from bt.data.adjust.config import AdjustmentConfig
from bt.data.adjust.prices import PriceBook

ONE = Decimal(1)
ZERO = Decimal(0)


class DelistingError(BTError):
    """A delisting record is inconsistent."""


class TerminalKind(enum.StrEnum):
    """``ref.security.terminal_event`` (spec 02 s5.1)."""

    MERGED = "MERGED"
    VOL_DELIST = "VOL_DELIST"
    COMP_DELIST = "COMP_DELIST"
    IBC_EXTINGUISHED = "IBC_EXTINGUISHED"
    SUSPENDED_INDEF = "SUSPENDED_INDEF"
    MATURED = "MATURED"


class Method(enum.StrEnum):
    EXIT_PRICE = "EXIT_PRICE"
    MERGER_CONSIDERATION = "MERGER_CONSIDERATION"
    MERGER_UNVALUED = "MERGER_UNVALUED"
    EXTINGUISHED = "EXTINGUISHED"
    REPLACEMENT = "REPLACEMENT"
    NO_RECORD = "NO_RECORD"


@dataclass(frozen=True, slots=True)
class Delisting:
    """What is known about the end of one security."""

    security_id: int
    kind: TerminalKind
    effective_date: dt.date  # delisting, merger or payment date
    published_at: dt.datetime
    entered_by: str
    cash_per_share: Decimal | None = None  # exit price, or the cash part of a merger
    acquirer_security_id: int | None = None
    swap_ratio: Decimal | None = None  # acquirer shares per share held
    note: str | None = None

    def __post_init__(self) -> None:
        if (self.acquirer_security_id is None) != (self.swap_ratio is None):
            raise DelistingError("acquirer and swap ratio are given together or not at all")
        if self.swap_ratio is not None and self.swap_ratio <= 0:
            raise DelistingError(f"swap ratio must be positive, got {self.swap_ratio}")
        if self.acquirer_security_id == self.security_id:
            raise DelistingError("a security cannot merge into itself")
        if self.cash_per_share is not None and self.cash_per_share < 0:
            raise DelistingError(f"cash per share cannot be negative, got {self.cash_per_share}")
        if self.swap_ratio is not None and self.kind is not TerminalKind.MERGED:
            raise DelistingError(f"a swap ratio belongs to a merger, not to {self.kind}")
        if self.kind is TerminalKind.MATURED and self.cash_per_share is None:
            raise DelistingError("a matured security needs its redemption value")
        if not self.entered_by:
            raise DelistingError("entered_by is required")


@dataclass(frozen=True, slots=True)
class TerminalEvent:
    """What a holder of one share on the last trading day ends up with."""

    security_id: int
    kind: str  # a TerminalKind value, or PRESUMED
    method: Method
    exchange: str  # where the last close comes from
    last_trade_date: dt.date
    last_close: Decimal
    effective_date: dt.date
    delist_return: Decimal
    floor_return: Decimal
    cash_per_share: Decimal  # paid in cash per share held
    carry_security_id: int | None = None  # the rest is held on as this security
    carry_ratio: Decimal | None = None

    @property
    def value_per_share(self) -> Decimal:
        return self.last_close * (ONE + self.delist_return)


@dataclass(slots=True)
class TerminalReport:
    events: dict[int, TerminalEvent] = field(default_factory=dict)
    presumed: list[int] = field(default_factory=list)  # no record; NO_RECORD applied
    unpriced: list[int] = field(default_factory=list)  # a record, but never a price
    # A record whose security traded after the effective date: the record is not applied.
    conflicts: list[tuple[int, str]] = field(default_factory=list)


def terminal_event(
    delisting: Delisting, book: PriceBook, config: AdjustmentConfig
) -> TerminalEvent | None:
    """The terminal value for one record; ``None`` when the security has no price at all."""
    rules = config.delisting
    last = book.last_bar(delisting.security_id, config.exchange_priority)
    if last is None:
        return None
    exchange, bar = last
    if bar.trade_date > delisting.effective_date:
        raise DelistingError(
            f"security {delisting.security_id} traded on {bar.trade_date}, after its "
            f"{delisting.kind} effective {delisting.effective_date}"
        )
    cash = delisting.cash_per_share
    carry_id, carry_ratio = None, None
    replacement = rules.decimal("replacement_return")
    floor: Decimal | None = None

    if delisting.swap_ratio is not None and delisting.acquirer_security_id is not None:
        carry_id, carry_ratio = delisting.acquirer_security_id, delisting.swap_ratio
        acquirer = book.first_on_or_after(
            carry_id, delisting.effective_date, config.exchange_priority
        )
        limit = delisting.effective_date + dt.timedelta(days=rules.acquirer_price_max_days)
        if acquirer is not None and acquirer[1].trade_date <= limit:
            value = carry_ratio * acquirer[1].close + (cash or ZERO)
            method, ret = Method.MERGER_CONSIDERATION, value / bar.close - ONE
        else:
            method, ret = Method.MERGER_UNVALUED, rules.decimal("merger_unvalued_return")
    elif cash is not None:
        method, ret = Method.EXIT_PRICE, cash / bar.close - ONE
    elif delisting.kind is TerminalKind.IBC_EXTINGUISHED:
        method, ret = Method.EXTINGUISHED, rules.decimal("extinguished_return")
    else:
        method, ret = Method.REPLACEMENT, replacement
        floor = rules.decimal("sensitivity_return")
    return TerminalEvent(
        security_id=delisting.security_id,
        kind=delisting.kind.value,
        method=method,
        exchange=exchange,
        last_trade_date=bar.trade_date,
        last_close=bar.close,
        effective_date=delisting.effective_date,
        delist_return=ret,
        floor_return=ret if floor is None else floor,
        cash_per_share=cash or ZERO,
        carry_security_id=carry_id,
        carry_ratio=carry_ratio,
    )


def terminal_events(
    delistings: Iterable[Delisting],
    book: PriceBook,
    config: AdjustmentConfig,
    *,
    data_end: dt.date,
) -> TerminalReport:
    """Terminal values for every recorded delisting and every security that just stopped.

    ``data_end`` is the last session the price data covers. A security whose last trade is
    more than ``presumed_after_days`` before it, with no record, is presumed delisted, so
    that no holding ever leaves a backtest without a terminal value.
    """
    report = TerminalReport()
    seen: set[int] = set()
    settled: set[int] = set()  # securities whose record was applied or has no price
    for delisting in sorted(delistings, key=lambda d: d.security_id):
        if delisting.security_id in seen:
            raise DelistingError(f"two delisting records for security {delisting.security_id}")
        seen.add(delisting.security_id)
        try:
            event = terminal_event(delisting, book, config)
        except DelistingError as exc:
            # Not applied. If the security did stop trading, it is presumed below.
            report.conflicts.append((delisting.security_id, str(exc)))
            continue
        settled.add(delisting.security_id)
        if event is None:
            report.unpriced.append(delisting.security_id)
        else:
            report.events[delisting.security_id] = event

    rules = config.delisting
    cutoff = data_end - dt.timedelta(days=rules.presumed_after_days)
    for security_id in book.security_ids():
        if security_id in settled:
            continue
        last = book.last_bar(security_id, config.exchange_priority)
        if last is None or last[1].trade_date >= cutoff:
            continue
        exchange, bar = last
        report.presumed.append(security_id)
        report.events[security_id] = TerminalEvent(
            security_id=security_id,
            kind="PRESUMED",
            method=Method.NO_RECORD,
            exchange=exchange,
            last_trade_date=bar.trade_date,
            last_close=bar.close,
            effective_date=bar.trade_date,
            delist_return=rules.decimal("replacement_return"),
            floor_return=rules.decimal("sensitivity_return"),
            cash_per_share=ZERO,
        )
    return report


def stopped_trading(
    book: PriceBook, config: AdjustmentConfig, *, data_end: dt.date
) -> dict[int, dt.date]:
    """Securities whose last trade is older than the presumption window, with that date."""
    cutoff = data_end - dt.timedelta(days=config.delisting.presumed_after_days)
    stopped: dict[int, dt.date] = {}
    for security_id in book.security_ids():
        last = book.last_bar(security_id, config.exchange_priority)
        if last is not None and last[1].trade_date < cutoff:
            stopped[security_id] = last[1].trade_date
    return stopped


def missing_terminal_events(
    holdings: Iterable[tuple[int, dt.date]],
    events: dict[int, TerminalEvent],
    book: PriceBook,
    config: AdjustmentConfig,
    *,
    data_end: dt.date,
) -> list[int]:
    """Validation pitfall P5: holdings that outlive their security with no terminal value.

    ``holdings`` are ``(security_id, held_on)`` pairs. A holding on or after the last
    trade of a security that stopped trading needs a terminal event.
    """
    stopped = stopped_trading(book, config, data_end=data_end)
    return sorted(
        {
            security_id
            for security_id, held_on in holdings
            if security_id in stopped
            and held_on >= stopped[security_id]
            and security_id not in events
        }
    )
