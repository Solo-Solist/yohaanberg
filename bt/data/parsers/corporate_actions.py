"""Corporate-action feeds: NSE ``corporates-corporateActions`` and BSE actions JSON (P1-09).

Each feed is a JSON array of announcements. This module only reads them into
:class:`CaAnnouncement`; turning the free-text subject into terms is
``bt.data.corpactions.subject`` and storing is ``bt.data.corpactions.ingest``.

Record layouts:

- NSE (record quoted in spec 02 s3.3): ``symbol, series, faceVal, subject, exDate
  ("17-Oct-2023"), recDate, bcStartDate, bcEndDate, ndStartDate, ndEndDate, comp, isin,
  caBroadcastDate`` (often null), ``"-"`` for an absent date.
- BSE (sample of the open-source ``bse`` client, see ADR 0025): ``scrip_code, short_name,
  long_name, Purpose, Ex_date ("25 Oct 2023"), exdate ("20231025"), RD_Date, BCRD_FROM,
  BCRD_TO, ND_START_DATE, ND_END_DATE, payment_date``. The BSE record has no ISIN.

As everywhere in the spine, every source record ends as an announcement or in the
quarantine with a reason. A record without an ex-date is quarantined: the ex-date is read,
never derived from the record date (spec 02 edge case 11).
"""

from __future__ import annotations

import datetime as dt
import enum
import json
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from bt.common.errors import BTError
from bt.common.timeutil import IST
from bt.data.master.identifiers import is_valid_isin

PARSER_VERSION = "corporate_actions/1"
_MONTHS = {
    name: number
    for number, name in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1
    )
}
_ABSENT = {"", "-", "--", "NA", "N.A.", "NULL", "NONE"}
_BROADCAST_FORMATS = (
    "%d-%b-%Y %H:%M:%S",
    "%d-%b-%Y %H:%M",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S",
    "%d-%m-%Y %H:%M:%S",
)
NSE_KNOWN_KEYS = frozenset(
    {
        "symbol", "series", "ind", "faceVal", "subject", "exDate", "recDate", "bcStartDate",
        "bcEndDate", "ndStartDate", "ndEndDate", "comp", "isin", "caBroadcastDate",
    }
)  # fmt: skip
BSE_KNOWN_KEYS = frozenset(
    {
        "scrip_code", "short_name", "long_name", "Purpose", "Ex_date", "exdate", "RD_Date",
        "BCRD_FROM", "BCRD_TO", "ND_START_DATE", "ND_END_DATE", "payment_date",
    }
)  # fmt: skip


class CaFeedError(BTError):
    """The document is not a corporate-action feed."""


class CaReason(enum.StrEnum):
    NOT_AN_OBJECT = "NOT_AN_OBJECT"
    NO_SUBJECT = "NO_SUBJECT"
    NO_IDENTIFIER = "NO_IDENTIFIER"
    NO_EX_DATE = "NO_EX_DATE"
    BAD_DATE = "BAD_DATE"
    BAD_ISIN = "BAD_ISIN"


@dataclass(frozen=True, slots=True)
class CaAnnouncement:
    exchange: str  # NSE or BSE
    subject: str
    ex_date: dt.date
    record_date: dt.date | None
    symbol: str | None = None
    series: str | None = None
    isin: str | None = None
    scrip_code: str | None = None
    company: str | None = None
    face_value: Decimal | None = None
    broadcast_at: dt.datetime | None = None
    index: int = 0  # position in the source array


@dataclass(frozen=True, slots=True)
class QuarantinedAnnouncement:
    index: int
    reason: CaReason
    detail: str
    raw: Mapping[str, Any] | str


@dataclass(frozen=True, slots=True)
class CaFeedResult:
    exchange: str
    announcements: tuple[CaAnnouncement, ...]
    quarantined: tuple[QuarantinedAnnouncement, ...]
    source_rows: int
    duplicates_dropped: int
    stats: Mapping[str, object] = field(default_factory=dict)
    parser_version: str = PARSER_VERSION

    @property
    def reconciles(self) -> bool:
        return (
            self.source_rows
            == len(self.announcements) + len(self.quarantined) + self.duplicates_dropped
        )


class _Reject(Exception):
    def __init__(self, reason: CaReason, detail: str) -> None:
        super().__init__(detail)
        self.reason, self.detail = reason, detail


def _text(record: Mapping[str, Any], key: str) -> str | None:
    value = record.get(key)
    if value is None:
        return None
    text = str(value).strip()
    return None if text.upper() in _ABSENT else text


def _date(text: str | None, name: str) -> dt.date | None:
    """``17-Oct-2023``, ``25 Oct 2023`` or ``20231025``."""
    if text is None:
        return None
    try:
        if len(text) == 8 and text.isdigit():
            return dt.date(int(text[:4]), int(text[4:6]), int(text[6:]))
        parts = text.replace("-", " ").split()
        if len(parts) != 3:
            raise ValueError(text)
        return dt.date(int(parts[2]), _MONTHS[parts[1][:3].upper()], int(parts[0]))
    except (KeyError, ValueError):
        raise _Reject(CaReason.BAD_DATE, f"{name}={text!r}") from None


def _broadcast(text: str | None) -> tuple[dt.datetime | None, bool]:
    """Exchange wall-clock time in IST. Returns ``(value, unparsed)``."""
    if text is None:
        return None, False
    for fmt in _BROADCAST_FORMATS:
        try:
            return dt.datetime.strptime(text, fmt).replace(tzinfo=IST), False
        except ValueError:
            continue
    return None, True


def _face_value(text: str | None) -> Decimal | None:
    if text is None:
        return None
    try:
        value = Decimal(text)
    except InvalidOperation:
        return None
    return value if value.is_finite() and value > 0 else None


def _records(content: bytes, wrappers: tuple[str, ...]) -> list[Any]:
    try:
        document = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CaFeedError(f"not JSON: {exc}") from None
    if isinstance(document, dict):
        for key in wrappers:
            if isinstance(document.get(key), list):
                return list(document[key])
        raise CaFeedError(f"JSON object without a record list; keys: {sorted(document)[:10]}")
    if not isinstance(document, list):
        raise CaFeedError(f"expected a JSON array, got {type(document).__name__}")
    return document


def _finish(
    exchange: str,
    source_rows: int,
    parsed: list[CaAnnouncement],
    quarantined: list[QuarantinedAnnouncement],
    stats: dict[str, object],
) -> CaFeedResult:
    unique: dict[tuple[object, ...], CaAnnouncement] = {}
    for announcement in parsed:
        key = (
            announcement.symbol,
            announcement.series,
            announcement.isin,
            announcement.scrip_code,
            announcement.subject,
            announcement.ex_date,
            announcement.record_date,
        )
        unique.setdefault(key, announcement)
    stats["quarantine"] = dict(sorted(Counter(q.reason.value for q in quarantined).items()))
    return CaFeedResult(
        exchange=exchange,
        announcements=tuple(unique.values()),
        quarantined=tuple(quarantined),
        source_rows=source_rows,
        duplicates_dropped=len(parsed) - len(unique),
        stats=stats,
    )


def parse_nse_corporate_actions(content: bytes) -> CaFeedResult:
    records = _records(content, ("data",))
    parsed: list[CaAnnouncement] = []
    quarantined: list[QuarantinedAnnouncement] = []
    unknown_keys: Counter[str] = Counter()
    unparsed_broadcast = 0
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            quarantined.append(
                QuarantinedAnnouncement(index, CaReason.NOT_AN_OBJECT, "", str(record))
            )
            continue
        unknown_keys.update(key for key in record if key not in NSE_KNOWN_KEYS)
        try:
            subject = _text(record, "subject")
            if subject is None:
                raise _Reject(CaReason.NO_SUBJECT, "")
            symbol, isin = _text(record, "symbol"), _text(record, "isin")
            if symbol is None and isin is None:
                raise _Reject(CaReason.NO_IDENTIFIER, "neither symbol nor isin")
            if isin is not None and not is_valid_isin(isin):
                raise _Reject(CaReason.BAD_ISIN, isin)
            ex_date = _date(_text(record, "exDate"), "exDate")
            if ex_date is None:
                raise _Reject(CaReason.NO_EX_DATE, subject)
            broadcast_at, unparsed = _broadcast(_text(record, "caBroadcastDate"))
            unparsed_broadcast += unparsed
            parsed.append(
                CaAnnouncement(
                    exchange="NSE",
                    subject=subject,
                    ex_date=ex_date,
                    record_date=_date(_text(record, "recDate"), "recDate"),
                    symbol=symbol,
                    series=_text(record, "series"),
                    isin=isin,
                    company=_text(record, "comp"),
                    face_value=_face_value(_text(record, "faceVal")),
                    broadcast_at=broadcast_at,
                    index=index,
                )
            )
        except _Reject as exc:
            quarantined.append(QuarantinedAnnouncement(index, exc.reason, exc.detail, record))
    stats: dict[str, object] = {
        # A key this parser does not know means the feed changed: reported, not fatal.
        "unknown_keys": dict(sorted(unknown_keys.items())),
        "broadcast_unparsed": unparsed_broadcast,
        "with_broadcast_time": sum(1 for a in parsed if a.broadcast_at is not None),
    }
    return _finish("NSE", len(records), parsed, quarantined, stats)


def parse_bse_corporate_actions(content: bytes) -> CaFeedResult:
    records = _records(content, ("Table", "data"))
    parsed: list[CaAnnouncement] = []
    quarantined: list[QuarantinedAnnouncement] = []
    unknown_keys: Counter[str] = Counter()
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            quarantined.append(
                QuarantinedAnnouncement(index, CaReason.NOT_AN_OBJECT, "", str(record))
            )
            continue
        unknown_keys.update(key for key in record if key not in BSE_KNOWN_KEYS)
        try:
            subject = _text(record, "Purpose")
            if subject is None:
                raise _Reject(CaReason.NO_SUBJECT, "")
            scrip_code = _text(record, "scrip_code")
            if scrip_code is None or not scrip_code.isdigit():
                raise _Reject(CaReason.NO_IDENTIFIER, f"scrip_code={scrip_code!r}")
            ex_date = _date(_text(record, "exdate"), "exdate") or _date(
                _text(record, "Ex_date"), "Ex_date"
            )
            if ex_date is None:
                raise _Reject(CaReason.NO_EX_DATE, subject)
            parsed.append(
                CaAnnouncement(
                    exchange="BSE",
                    subject=subject,
                    ex_date=ex_date,
                    record_date=_date(_text(record, "RD_Date"), "RD_Date"),
                    symbol=_text(record, "short_name"),
                    scrip_code=scrip_code,
                    company=_text(record, "long_name"),
                    index=index,
                )
            )
        except _Reject as exc:
            quarantined.append(QuarantinedAnnouncement(index, exc.reason, exc.detail, record))
    stats: dict[str, object] = {"unknown_keys": dict(sorted(unknown_keys.items()))}
    return _finish("BSE", len(records), parsed, quarantined, stats)
