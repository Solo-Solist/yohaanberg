"""Corporate-action ingest: announcements -> versioned records (spec 02 s6.2; P1-09).

For every announcement of one feed document:

1. find the security (ISIN, else symbol and series, else scrip code; never guessed). NSE's
   daily file has nothing but the symbol, as it is on the day of the file (``named_on``);
2. read the subject into typed terms; compute the factor where the terms alone give it
   (split, consolidation, bonus). Dividend and rights factors need the last cum close
   and are filled by the adjustment engine (P1-10). Demergers, mergers, capital
   reductions and anything not understood are stored as ``pending_review``;
3. compare with what the store holds for ``(security, type, ex-date)`` and insert, revise,
   confirm or leave it.

Rules that matter:

- **Two exchanges.** When NSE and BSE report the same action with the same terms, the
  record becomes ``exchange=BOTH`` and ``verified``. When their terms differ it becomes
  ``pending_review``; no factor from either is trusted.
- **A text that says less changes nothing.** A dividend keeps its amount, and an action that
  was understood its terms, when a later text is cut shorter.
- **Analyst decisions hold.** A record that is ``manual_override`` or ``rejected`` is never
  changed by a feed; the report lists it under ``held``.
- **Moved ex-dates** (spec 02 edge case 10) are one action with a new version, not two
  actions. They are recognised only inside the refreshed ``window``: the old ex-date is in
  the window, absent from the document, and the new record has the same terms.
- **Withdrawn records** (in the window, absent from the document, not moved) are reported
  and left as they are. Dropping a factor because one response was incomplete would be
  worse than keeping it until someone looks.
- **``published_at``** is the exchange's broadcast time when the feed has one. Otherwise it
  is the time the document was first fetched, capped at 09:00 IST on the ex-date: an
  action is public by the open of its ex-date, and a backfill must not date old actions
  with today's fetch time.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Protocol

from bt.common.timeutil import IST, to_utc
from bt.data.corpactions import factors
from bt.data.corpactions.store import HELD_STATUSES, CaRecord, StoredCa
from bt.data.corpactions.subject import CaType, ParsedAction, parse_subject
from bt.data.master.identifiers import (
    ISIN_LINE,
    Attr,
    IdentifierIndex,
    Method,
    Miss,
    Resolution,
)
from bt.data.parsers.corporate_actions import CaAnnouncement

EX_DATE_OPEN = dt.time(9, 0)
MAX_EX_DATE_MOVE_DAYS = 31
_DIVIDENDS = (CaType.DIVIDEND, CaType.SPECIAL_DIVIDEND)
Key = tuple[int, CaType, dt.date]


class CaStore(Protocol):
    def current(
        self,
        security_id: int | None = None,
        *,
        ex_from: dt.date | None = None,
        ex_to: dt.date | None = None,
    ) -> list[StoredCa]: ...

    def insert(self, record: CaRecord) -> StoredCa: ...

    def revise(self, ca_id: int, record: CaRecord) -> StoredCa: ...


@dataclass(frozen=True, slots=True)
class Unattached:
    announcement: CaAnnouncement
    miss: Miss


@dataclass(slots=True)
class IngestReport:
    exchange: str
    inserted: list[StoredCa] = field(default_factory=list)
    revised: list[StoredCa] = field(default_factory=list)  # terms or dates changed
    moved: list[StoredCa] = field(default_factory=list)  # ex-date moved by the exchange
    confirmed: list[StoredCa] = field(default_factory=list)  # second exchange agrees
    disputed: list[StoredCa] = field(default_factory=list)  # the two exchanges disagree
    held: list[StoredCa] = field(default_factory=list)  # analyst decision stands
    withdrawn: list[StoredCa] = field(default_factory=list)  # gone from the feed; untouched
    unattached: list[Unattached] = field(default_factory=list)
    unchanged: int = 0
    ignored: int = 0  # meetings and other announcements with no effect on prices

    @property
    def pending_review(self) -> int:
        written = [*self.inserted, *self.revised, *self.moved, *self.confirmed, *self.disputed]
        return sum(1 for ca in written if ca.record.factor_status == "pending_review")

    @property
    def misses(self) -> dict[str, int]:
        return dict(sorted(Counter(u.miss.value for u in self.unattached).items()))


def published(announcement: CaAnnouncement, first_seen_at: dt.datetime) -> tuple[dt.datetime, str]:
    """``(published_at, basis)`` for a record built from ``announcement``."""
    if announcement.broadcast_at is not None:
        return to_utc(announcement.broadcast_at), "BROADCAST"
    ex_open = to_utc(dt.datetime.combine(announcement.ex_date, EX_DATE_OPEN, tzinfo=IST))
    seen = to_utc(first_seen_at)
    return (seen, "FIRST_SEEN") if seen < ex_open else (ex_open, "EX_DATE_OPEN")


def resolve(
    index: IdentifierIndex, announcement: CaAnnouncement, named_on: dt.date | None = None
) -> Resolution:
    """The security an announcement is about, on its ex-date.

    An action that changes the ISIN may be quoted with the ISIN of the last cum day, so
    an identifier unknown on the ex-date is tried once more on the day before. It may also
    be quoted with the ISIN that it brings: then the share is the one with this symbol, if
    the two numbers differ in nothing but the serial part.

    ``named_on``: the document calls each share by its symbol of that day, and that is all.
    """
    if named_on is not None:
        named = index.lookup(Attr.NSE_SYMBOL, announcement.symbol or "", named_on)
        if named is None:
            return Resolution(None, miss=Miss.SYMBOL_UNKNOWN)
        return Resolution(named, Method.SYMBOL_SERIES)
    resolution = Resolution(None, miss=Miss.NO_IDENTIFIER)
    for day in (announcement.ex_date, announcement.ex_date - dt.timedelta(days=1)):
        if announcement.exchange == "BSE":
            resolution = index.resolve_bse(
                trade_date=day, isin=announcement.isin, scrip_code=announcement.scrip_code
            )
        else:
            resolution = index.resolve_nse(
                trade_date=day,
                isin=announcement.isin,
                symbol=announcement.symbol,
                series=announcement.series,
            )
        if resolution.attached:
            return resolution
    if announcement.exchange == "NSE" and announcement.isin and announcement.symbol:
        day = announcement.ex_date
        security_id = index.lookup(Attr.NSE_SYMBOL, announcement.symbol, day)
        held = index.value_of(security_id, Attr.ISIN, day) if security_id is not None else None
        if held is not None and held[:ISIN_LINE] == announcement.isin[:ISIN_LINE]:
            return Resolution(security_id, Method.SYMBOL_SERIES)
    return resolution


def _record(
    action: ParsedAction,
    announcement: CaAnnouncement,
    security_id: int,
    first_seen_at: dt.datetime,
    source_doc_id: int | None,
) -> CaRecord:
    published_at, basis = published(announcement, first_seen_at)
    status, note = ("pending_review", action.note) if action.needs_review else ("auto", "")
    computed: factors.Factors | None = None
    method: str | None = None
    if not action.needs_review:
        if action.fv_old is not None and action.fv_new is not None:
            computed = factors.split_factors(action.fv_old, action.fv_new)
        elif action.ca_type is CaType.BONUS and action.ratio_new and action.ratio_old:
            computed = factors.bonus_factors(action.ratio_new, action.ratio_old)
        elif action.ca_type is CaType.RIGHTS:
            method = "TERP"  # factor needs the cum-rights close (P1-10)
        elif action.ca_type in _DIVIDENDS:
            method = "DIV_CLOSE"  # factor needs the last cum close (P1-10)
            note = action.note
    if computed is not None:
        method = computed.method
        consolidation = action.ca_type is CaType.CONSOLIDATION
        if not factors.plausible(computed.price, consolidation=consolidation):
            status, note = "pending_review", f"factor {computed.price} fails the range check"
            computed = None
    return CaRecord(
        security_id=security_id,
        ca_type=action.ca_type,
        ex_date=announcement.ex_date,
        record_date=announcement.record_date,
        ratio_new=action.ratio_new,
        ratio_old=action.ratio_old,
        fv_old=action.fv_old,
        fv_new=action.fv_new,
        cash_per_share=action.cash_per_share,
        rights_price=action.rights_price,
        price_factor=computed.price if computed else None,
        share_factor=computed.share if computed else None,
        factor_method=method,
        factor_status=status,
        raw_subject=announcement.subject,
        exchange=announcement.exchange,
        published_at=published_at,
        published_basis=basis,
        note=note or None,
        source_doc_id=source_doc_id,
    )


def with_face_value(
    rights: CaRecord, face_value: Decimal, day: dt.date, others: Iterable[CaRecord]
) -> CaRecord | None:
    """A rights issue at a premium on a face value that no file named at the time.

    ``face_value`` is the one of ``day``. ``others`` are the actions of the share: the splits
    since the rights issue lead back to the one of then. ``None`` when they do not.
    """
    splits = [
        one
        for one in others
        if one.ca_type in (CaType.SPLIT, CaType.CONSOLIDATION)
        and rights.ex_date < one.ex_date <= day
    ]
    for split in sorted(splits, key=lambda one: one.ex_date, reverse=True):
        if split.fv_new != face_value or split.fv_old is None:
            return None
        face_value = split.fv_old
    actions = parse_subject(rights.raw_subject or "", face_value=face_value)
    if len(actions) != 1 or actions[0].needs_review or actions[0].rights_price is None:
        return None
    return replace(
        rights,
        rights_price=actions[0].rights_price,
        factor_method="TERP",
        factor_status="auto",
        note=f"with a face value of {face_value:f}, from later files",
    )


def _combine(records: list[CaRecord]) -> CaRecord:
    """Several records of one document for one ``(security, type, ex-date)``."""
    first = records[0]
    if all(r.terms() == first.terms() for r in records):
        return first
    subjects = " | ".join(dict.fromkeys(r.raw_subject or "" for r in records))
    if first.ca_type in _DIVIDENDS and all(r.factor_status == "auto" for r in records):
        amounts = [r.cash_per_share for r in records if r.cash_per_share is not None]
        whole = len(amounts) == len(records)
        return replace(
            first,
            cash_per_share=sum(amounts, Decimal(0)) if whole else None,
            raw_subject=subjects,
            note=f"sum of {len(records)} announcements" + ("" if whole else ", one has no amount"),
        )
    return replace(
        first,
        price_factor=None,
        share_factor=None,
        factor_status="pending_review",
        raw_subject=subjects,
        note=f"{len(records)} announcements with different terms",
    )


def _same(a: CaRecord, b: CaRecord) -> bool:
    return a.terms() == b.terms() and a.record_date == b.record_date


def _says_less(new: CaRecord, old: CaRecord) -> bool:
    if new.factor_status == "pending_review":
        return old.factor_status != "pending_review"
    return new.lacks_amount and not old.lacks_amount


def _merge_exchanges(existing: CaRecord, new: CaRecord) -> CaRecord:
    """The record after a second exchange reported the action.

    Same terms from both: ``verified``. Usable terms from one only: kept, unconfirmed.
    Different terms: ``pending_review`` and no factor.
    """
    earlier = existing if existing.published_at <= new.published_at else new
    at, basis = earlier.published_at, earlier.published_basis
    both = (existing, new)
    parsed = [r for r in both if r.factor_status != "pending_review" and not r.lacks_amount]
    if len(parsed) == 1:
        return replace(parsed[0], exchange="BOTH", published_at=at, published_basis=basis)
    if existing.terms() == new.terms():
        base = existing if existing.record_date is not None else new
        return replace(
            base,
            exchange="BOTH",
            factor_status="verified" if parsed else existing.factor_status,
            note=existing.note or new.note,
            published_at=at,
            published_basis=basis,
        )
    return replace(
        existing,
        exchange="BOTH",
        price_factor=None,
        share_factor=None,
        factor_status="pending_review",
        note=(
            f"{existing.exchange} and {new.exchange} disagree: "
            f"{existing.raw_subject!r} vs {new.raw_subject!r}"
        ),
    )


def ingest_announcements(
    store: CaStore,
    index: IdentifierIndex,
    announcements: Sequence[CaAnnouncement],
    *,
    exchange: str,
    first_seen_at: dt.datetime,
    source_doc_id: int | None = None,
    window: tuple[dt.date, dt.date] | None = None,
    named_on: dt.date | None = None,
) -> IngestReport:
    """Apply one feed document. ``window`` is the ex-date range the document fully covers."""
    report = IngestReport(exchange=exchange)
    grouped: dict[Key, list[CaRecord]] = {}
    for announcement in announcements:
        if announcement.exchange != exchange:
            raise ValueError(f"{announcement.exchange} announcement in a {exchange} document")
        resolution = resolve(index, announcement, named_on)
        if resolution.security_id is None:
            report.unattached.append(
                Unattached(announcement, resolution.miss or Miss.NO_IDENTIFIER)
            )
            continue
        for action in parse_subject(announcement.subject, face_value=announcement.face_value):
            if action.ca_type is CaType.OTHER and not action.needs_review:
                report.ignored += 1
                continue
            record = _record(
                action, announcement, resolution.security_id, first_seen_at, source_doc_id
            )
            grouped.setdefault(record.key, []).append(record)

    incoming = {key: _combine(records) for key, records in grouped.items()}
    securities = sorted({key[0] for key in incoming})
    stored: dict[int, list[StoredCa]] = {sid: store.current(sid) for sid in securities}
    moved_from: set[int] = set()

    for key, record in sorted(incoming.items(), key=lambda item: (item[0][0], item[0][2])):
        same_key = [ca for ca in stored[key[0]] if ca.record.key == key]
        live = [ca for ca in same_key if ca.record.factor_status != "rejected"]
        if not live and same_key:
            report.held.append(same_key[0])  # an analyst rejected exactly this action
            continue
        if not live:
            old = _moved_from(stored[key[0]], record, incoming, window, exchange)
            if old is None:
                report.inserted.append(store.insert(record))
            else:
                moved_from.add(old.ca_id)
                note = f"ex-date moved from {old.record.ex_date}"
                report.moved.append(store.revise(old.ca_id, replace(record, note=note)))
            continue
        current = live[0]
        if current.record.factor_status in HELD_STATUSES:
            report.held.append(current)
        elif current.record.exchange in (exchange, "BOTH"):
            if _same(current.record, record) or _says_less(record, current.record):
                report.unchanged += 1
            else:
                report.revised.append(store.revise(current.ca_id, record))
        else:
            merged = _merge_exchanges(current.record, record)
            written = store.revise(current.ca_id, merged)
            if merged.factor_status == "verified":
                report.confirmed.append(written)
            elif merged.note and "disagree" in merged.note:
                report.disputed.append(written)
            else:
                report.revised.append(written)

    if window is not None:
        low, high = window
        for ca in store.current(ex_from=low, ex_to=high):
            gone = (
                ca.record.key not in incoming
                and ca.ca_id not in moved_from
                and ca.record.exchange in (exchange, "BOTH")
                and ca.record.factor_status not in HELD_STATUSES
                and ca.record.published_basis != "MANUAL"
            )
            if gone:
                report.withdrawn.append(ca)
    return report


def _moved_from(
    current: list[StoredCa],
    record: CaRecord,
    incoming: dict[Key, CaRecord],
    window: tuple[dt.date, dt.date] | None,
    exchange: str,
) -> StoredCa | None:
    """The stored action that ``record`` is the re-dated version of, if exactly one fits."""
    if window is None:
        return None
    low, high = window
    candidates = [
        ca
        for ca in current
        if ca.record.ca_type is record.ca_type
        and ca.record.factor_status not in HELD_STATUSES
        and ca.record.exchange in (exchange, "BOTH")
        and low <= ca.record.ex_date <= high
        and ca.record.key not in incoming
        and ca.record.terms() == record.terms()
        and 0 < abs((ca.record.ex_date - record.ex_date).days) <= MAX_EX_DATE_MOVE_DAYS
    ]
    return candidates[0] if len(candidates) == 1 else None
