"""Factors that need a price, and the check against the exchange (spec 02 s6.2, s6.3).

Two passes over the current corporate actions, each writing a new version where something
changes and nothing where it does not, so both can be re-run freely:

- ``fill_price_factors`` gives dividends and rights the factor that depends on the close
  of the last cum day. An action whose factor cannot be right (a dividend not below the
  price) goes to ``pending_review``.
- ``check_against_exchange`` compares the factors of splits, consolidations, bonus shares and
  rights with the prices around the ex-date. An exchange that adjusts its previous close shows
  what it applied. NSE does not adjust it; there the first price of the ex-date has to be near
  the last close times the factor, and nearer to it than to the close alone. Agreement makes
  the action ``verified``; disagreement makes it ``pending_review``, which takes it out of
  every adjusted series until someone looks. In between it stays as it was. A dividend without
  an amount goes to ``pending_review`` when the share opened far lower.

Analyst decisions (``manual_override``, ``rejected``) are never changed by either pass.
"""

from __future__ import annotations

import datetime as dt
import math
from collections import defaultdict
from dataclasses import dataclass, field, replace
from decimal import Decimal

from bt.data.adjust.config import AdjustmentConfig
from bt.data.adjust.engine import DIVIDEND_TYPES, ONE
from bt.data.adjust.prices import Around, Bar, PriceBook
from bt.data.corpactions import factors
from bt.data.corpactions.ingest import CaStore
from bt.data.corpactions.store import USABLE_STATUSES, CaRecord, StoredCa
from bt.data.corpactions.subject import CaType

_FEED_STATUSES = ("auto", "verified")  # what a pass may change
# Types that move the price on the ex-date. One of these next to a checked action, without
# a usable factor of its own, makes the prices unreadable.
PRICE_TYPES = frozenset(
    {
        CaType.SPLIT,
        CaType.CONSOLIDATION,
        CaType.BONUS,
        CaType.RIGHTS,
        CaType.DEMERGER,
        CaType.MERGER,
        CaType.CAPITAL_REDUCTION,
        CaType.OTHER,
    }
)


@dataclass(slots=True)
class FillReport:
    filled: list[StoredCa] = field(default_factory=list)
    failed: list[StoredCa] = field(default_factory=list)  # now pending_review
    no_price: list[StoredCa] = field(default_factory=list)  # no close before the ex-date
    stale_price: list[StoredCa] = field(default_factory=list)  # last close too old


@dataclass(slots=True)
class CheckReport:
    confirmed: list[StoredCa] = field(default_factory=list)
    failed: list[StoredCa] = field(default_factory=list)  # now pending_review
    unchecked: list[tuple[StoredCa, str]] = field(default_factory=list)
    unchanged: int = 0  # confirmed by an earlier run

    @property
    def checked(self) -> int:
        return len(self.confirmed) + len(self.failed) + self.unchanged


def _age_days(around: Around, ex_date: dt.date) -> int:
    return (ex_date - around.cum.trade_date).days


def _wants_fill(record: CaRecord) -> bool:
    if record.factor_status not in _FEED_STATUSES or record.price_factor is not None:
        return False
    if record.ca_type in DIVIDEND_TYPES:
        return record.cash_per_share is not None
    return (
        record.ca_type is CaType.RIGHTS
        and record.ratio_new is not None
        and record.ratio_old is not None
        and record.rights_price is not None
    )


def _price_factor(record: CaRecord, cum_close: Decimal) -> factors.Factors:
    if record.ca_type in DIVIDEND_TYPES and record.cash_per_share is not None:
        return factors.dividend_factors(record.cash_per_share, cum_close)
    if (
        record.ratio_new is not None
        and record.ratio_old is not None
        and record.rights_price is not None
    ):
        return factors.rights_factors(
            record.ratio_new, record.ratio_old, record.rights_price, cum_close
        )
    raise factors.FactorError(f"{record.ca_type} has no terms for a price-based factor")


def _join(*notes: str | None) -> str:
    return "; ".join(n for n in notes if n)


def fill_price_factors(
    store: CaStore,
    book: PriceBook,
    config: AdjustmentConfig,
    *,
    ex_from: dt.date | None = None,
    ex_to: dt.date | None = None,
) -> FillReport:
    report = FillReport()
    for stored in store.current(ex_from=ex_from, ex_to=ex_to):
        record = stored.record
        if not _wants_fill(record):
            continue
        around = book.around(record.security_id, record.ex_date, config.exchange_priority)
        if around is None:
            report.no_price.append(stored)
            continue
        if _age_days(around, record.ex_date) > config.cum_close.max_age_days:
            report.stale_price.append(stored)
            continue
        source = f"cum close {around.cum.close} on {around.cum.trade_date} ({around.exchange})"
        try:
            computed = _price_factor(record, around.cum.close)
        except factors.FactorError as exc:
            failed = replace(
                record, factor_status="pending_review", note=_join(record.note, str(exc), source)
            )
            report.failed.append(store.revise(stored.ca_id, failed))
            continue
        filled = replace(
            record,
            price_factor=computed.price,
            share_factor=computed.share,
            factor_method=computed.method,
            note=_join(record.note, source),
        )
        report.filled.append(store.revise(stored.ca_id, filled))
    return report


def _matches(candidate: Decimal, around: Around, ex: Bar, config: AdjustmentConfig) -> bool:
    observed = factors.observed_ratio(ex.prev_close, around.cum.close)
    within_tolerance = abs(observed / candidate - ONE) <= config.exchange_check.tolerance
    # The exchange rounds an adjusted previous close to the tick, which alone moves a
    # low-priced share by more than the relative tolerance.
    within_tick = abs(ex.prev_close - around.cum.close * candidate) <= config.exchange_check.tick
    return within_tolerance or within_tick


def _opened_near(candidate: Decimal, around: Around, ex: Bar, config: AdjustmentConfig) -> bool:
    base, rule = around.cum.close * candidate, config.exchange_check
    return abs(ex.open - base) <= Decimal(str(rule.open_band)) * base + rule.tick


@dataclass(frozen=True, slots=True)
class _Verdict:
    applied: bool | None  # None: the prices do not tell
    evidence: str


def _judge(
    expected: Decimal, dividend: Decimal, around: Around, ex: Bar, config: AdjustmentConfig
) -> _Verdict:
    """Whether the price changed by ``expected`` on the ex-date, and by the factor of a
    ``dividend`` on the same day."""
    cum, margin = around.cum, config.exchange_check.open_margin
    before = f"close {cum.close} on {cum.trade_date} ({around.exchange})"
    stated = factors.observed_ratio(ex.prev_close, cum.close)
    if not _matches(ONE, around, ex, config):
        # Whether an exchange also takes a same-day dividend out of its previous close is
        # UNVERIFIED, so either reading is accepted and the note says which one matched.
        candidates = [(expected, ""), (expected * dividend, " with the dividend")]
        matched = next((label for c, label in candidates if _matches(c, around, ex, config)), None)
        if matched is not None or abs(stated - ONE) > margin:
            return _Verdict(
                matched is not None,
                f"previous close {ex.prev_close} on {ex.trade_date} over {before} = {stated:.6f}, "
                f"expected {expected:.6f}{matched or ''}",
            )
    expected *= dividend
    observed = factors.observed_ratio(ex.open, cum.close)
    evidence = (
        f"opened at {ex.open} on {ex.trade_date} after a {before}: {observed:.6f}, "
        f"expected {expected:.6f}"
    )
    if not _opened_near(expected, around, ex, config):
        return _Verdict(False, evidence)
    nearer = abs(math.log(observed)) - abs(math.log(observed / expected))
    return _Verdict(nearer > 0 if abs(nearer) > margin else None, evidence)


def check_against_exchange(
    store: CaStore,
    book: PriceBook,
    config: AdjustmentConfig,
    *,
    ex_from: dt.date | None = None,
    ex_to: dt.date | None = None,
) -> CheckReport:
    report = CheckReport()
    groups: dict[tuple[int, dt.date], list[StoredCa]] = defaultdict(list)
    for stored in store.current(ex_from=ex_from, ex_to=ex_to):
        if stored.record.factor_status != "rejected":
            groups[(stored.record.security_id, stored.record.ex_date)].append(stored)

    for (security_id, ex_date), group in sorted(groups.items()):
        moving = [s for s in group if s.record.ca_type in PRICE_TYPES]
        with_factor = [
            s
            for s in moving
            if s.record.price_factor is not None and s.record.factor_status in USABLE_STATUSES
        ]
        judged = [
            s
            for s in with_factor
            if s.record.ca_type in config.exchange_check.types
            and s.record.factor_status in _FEED_STATUSES
        ]
        unknown = [
            s for s in group if s.record.lacks_amount and s.record.factor_status in _FEED_STATUSES
        ]
        if not judged and not unknown:
            continue

        def skip(reason: str, judged: list[StoredCa] = judged) -> None:
            report.unchecked.extend((s, reason) for s in judged)

        blocking = sorted({s.record.ca_type.value for s in moving if s not in with_factor})
        if blocking:
            skip(f"same ex-date as {', '.join(blocking)} without a usable factor")
            continue
        around = book.around(security_id, ex_date, config.exchange_priority)
        if around is None:
            skip("no price before the ex-date")
            continue
        ex = around.ex
        if ex is None:
            skip("did not trade on the ex-date")
            continue
        if _age_days(around, ex_date) > config.cum_close.max_age_days:
            skip(f"last close before the ex-date is {_age_days(around, ex_date)} days old")
            continue

        cum = around.cum.close
        cash = sum(
            (s.record.cash_per_share or Decimal(0) for s in group
             if s.record.ca_type in DIVIDEND_TYPES and s.record.factor_status in USABLE_STATUSES),
            Decimal(0),
        )  # fmt: skip
        dividend = (cum - cash) / cum if 0 < cash < cum else ONE
        expected = math.prod((s.record.price_factor or ONE for s in with_factor), start=ONE)
        found = _judge(expected, dividend, around, ex, config)
        if found.applied is None:
            skip(f"the prices do not tell: {found.evidence}")
        else:
            status = "verified" if found.applied else "pending_review"
            word = "ok" if found.applied else "failed"
            for stored in judged:
                note = f"exchange check {word}: {found.evidence}"
                checked = replace(stored.record, factor_status=status, note=note)
                if checked == stored.record:
                    report.unchanged += 1
                    continue
                written = store.revise(stored.ca_id, checked)
                (report.confirmed if found.applied else report.failed).append(written)
        lower = ONE - ex.open / (cum * expected * dividend)
        if lower > Decimal(str(config.exchange_check.unknown_dividend)):
            for stored in unknown:
                note = f"a dividend without an amount, and {found.evidence}"
                doubtful = replace(stored.record, factor_status="pending_review", note=note)
                report.failed.append(store.revise(stored.ca_id, doubtful))
    return report
