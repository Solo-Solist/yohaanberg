"""NSE cash-market bhavcopy parser: legacy format (spec 02 s3.1, s6.1, s7; P1-04).

The parser turns one exchange file into canonical rows, in INR:

- Every source line ends up in exactly one place: a canonical row, the quarantine (with a
  reason), or the count of exact duplicates dropped. ``ParseResult.reconciles`` checks it.
- Columns are found by header name, never by position, after stripping whitespace.
- The date inside the file must be the date asked for. The archive serves the previous
  session's file for some non-session dates; that is a file-level error, not data.
- Two rows with one ``(symbol, series)`` and different content are both quarantined
  (spec 02 edge case 21). Identical repeats keep one copy.
- Nothing is rounded silently: a price with more than four decimals is quarantined;
  turnover beyond paise is rounded half-even and counted in ``stats``.

Structural checks only. Range and cross-source checks belong to the DQ framework (P1-18).
"""

from __future__ import annotations

import csv
import datetime as dt
import enum
import io
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation

from bt.common.errors import BTError

PARSER_VERSION = "cm_bhavcopy/1"
MAX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024  # a CM bhavcopy is well under 1 MiB

_PRICE_QUANTUM = Decimal("0.0001")  # canonical DECIMAL(18,4)
_PAISE = Decimal("0.01")  # canonical DECIMAL(24,2)
_ISIN_SHAPE = re.compile(r"^[A-Z0-9]{12}$")
_MONTHS = {
    m: i
    for i, m in enumerate(
        ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"), 1
    )
}


class CmFormat(enum.StrEnum):
    LEGACY = "NSE_CM_LEGACY"
    UDIFF = "NSE_CM_UDIFF"


class BhavcopyFormatError(BTError):
    """The file as a whole is not what was asked for; nothing in it is used."""


class WrongTradeDateError(BhavcopyFormatError):
    def __init__(self, expected: dt.date, found: dt.date) -> None:
        super().__init__(f"file is for {found}, expected {expected}")
        self.expected = expected
        self.found = found


class Reason(enum.StrEnum):
    FIELD_COUNT = "FIELD_COUNT"  # the line does not have one field per header column
    MISSING_FIELD = "MISSING_FIELD"  # a required field is blank
    BAD_NUMBER = "BAD_NUMBER"  # not a finite, non-negative number of the expected kind
    BAD_DATE = "BAD_DATE"
    DATE_MISMATCH = "DATE_MISMATCH"  # a row dated differently from the rest of the file
    BAD_ISIN = "BAD_ISIN"
    WRONG_SEGMENT = "WRONG_SEGMENT"  # UDiFF row of another segment or exchange
    DUPLICATE_CONFLICT = "DUPLICATE_CONFLICT"  # same (symbol, series), different content


@dataclass(frozen=True, slots=True)
class EqEodRow:
    """One canonical ``eq_eod`` row before a ``security_id`` is attached."""

    trade_date: dt.date
    exchange: str
    symbol: str
    series: str
    isin: str | None
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    last: Decimal | None
    prev_close: Decimal
    volume: int
    turnover_inr: Decimal
    trades: int | None
    line: int  # 1-based line in the source file, header = 1

    @property
    def key(self) -> tuple[str, str]:
        return (self.symbol, self.series)

    def content(self) -> tuple[object, ...]:
        """Everything except the line number: what "identical" means for duplicates."""
        return (
            self.trade_date,
            self.symbol,
            self.series,
            self.isin,
            self.open,
            self.high,
            self.low,
            self.close,
            self.last,
            self.prev_close,
            self.volume,
            self.turnover_inr,
            self.trades,
        )


@dataclass(frozen=True, slots=True)
class QuarantinedRow:
    line: int
    reason: Reason
    detail: str
    raw: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ParseResult:
    source_format: CmFormat
    trade_date: dt.date
    rows: tuple[EqEodRow, ...]
    quarantined: tuple[QuarantinedRow, ...]
    source_rows: int  # non-blank data lines in the file
    duplicates_dropped: int
    stats: Mapping[str, object] = field(default_factory=dict)
    parser_version: str = PARSER_VERSION

    @property
    def reconciles(self) -> bool:
        """Every source line is a row, a quarantined line or a dropped exact duplicate."""
        return self.source_rows == len(self.rows) + len(self.quarantined) + self.duplicates_dropped

    def by_key(self) -> dict[tuple[str, str], EqEodRow]:
        return {row.key: row for row in self.rows}


class _RowError(Exception):
    def __init__(self, reason: Reason, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


# --- file handling ---------------------------------------------------------------------


def read_csv_payload(content: bytes) -> str:
    """The CSV text inside ``content``: a zip with exactly one member, or plain CSV."""
    if content[:2] == b"PK":
        try:
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                members = [m for m in archive.infolist() if not m.is_dir()]
                if len(members) != 1:
                    raise BhavcopyFormatError(
                        f"expected one file in the archive, found {len(members)}"
                    )
                member = members[0]
                if member.file_size > MAX_UNCOMPRESSED_BYTES:
                    raise BhavcopyFormatError(
                        f"{member.filename} would unpack to {member.file_size} bytes"
                    )
                with archive.open(member) as fh:
                    # Do not trust the declared size: stop reading at the limit.
                    payload = fh.read(MAX_UNCOMPRESSED_BYTES + 1)
        except zipfile.BadZipFile as exc:
            raise BhavcopyFormatError(f"corrupt zip archive: {exc}") from exc
        if len(payload) > MAX_UNCOMPRESSED_BYTES:
            raise BhavcopyFormatError("archive member exceeds the size limit")
    else:
        payload = content
        if len(payload) > MAX_UNCOMPRESSED_BYTES:
            raise BhavcopyFormatError("file exceeds the size limit")
    try:
        return payload.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise BhavcopyFormatError(f"not UTF-8 text: {exc}") from exc


def _read_table(content: bytes) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """Header names and ``(line number, fields)`` for every non-blank data line."""
    text = read_csv_payload(content)
    reader = csv.reader(io.StringIO(text, newline=""), strict=True)
    try:
        lines = [(reader.line_num, record) for record in reader]
    except csv.Error as exc:
        raise BhavcopyFormatError(f"malformed CSV near line {reader.line_num}: {exc}") from exc
    lines = [(n, rec) for n, rec in lines if any(cell.strip() for cell in rec)]
    if not lines:
        raise BhavcopyFormatError("empty file")
    header = [name.strip() for name in lines[0][1]]
    return header, lines[1:]


def _columns(
    header: Sequence[str],
    required: Sequence[str],
    optional: Sequence[str],
    ignorable: Callable[[str], bool],
) -> dict[str, int]:
    seen: dict[str, int] = {}
    for position, name in enumerate(header):
        if ignorable(name):
            continue
        if name in seen:
            raise BhavcopyFormatError(f"column {name!r} appears twice")
        seen[name] = position
    missing = [name for name in required if name not in seen]
    if missing:
        raise BhavcopyFormatError(f"missing columns {missing}; header is {list(header)}")
    unknown = sorted(set(seen) - set(required) - set(optional))
    if unknown:
        # A new column means the exchange changed the format: stop and look at it.
        raise BhavcopyFormatError(f"unknown columns {unknown}; header is {list(header)}")
    return seen


# --- field parsing ---------------------------------------------------------------------


def _text(record: Sequence[str], columns: Mapping[str, int], name: str) -> str:
    return record[columns[name]].strip()


def _required(record: Sequence[str], columns: Mapping[str, int], name: str) -> str:
    value = _text(record, columns, name)
    if not value:
        raise _RowError(Reason.MISSING_FIELD, name)
    return value


def _decimal(value: str, name: str) -> Decimal:
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise _RowError(Reason.BAD_NUMBER, f"{name}={value!r}") from None
    if not number.is_finite() or number < 0:
        raise _RowError(Reason.BAD_NUMBER, f"{name}={value!r}")
    return number


def _price(value: str, name: str) -> Decimal:
    number = _decimal(value, name)
    quantised = number.quantize(_PRICE_QUANTUM)
    if quantised != number:
        raise _RowError(Reason.BAD_NUMBER, f"{name}={value!r} has more than 4 decimals")
    return quantised


def _integer(value: str, name: str) -> int:
    number = _decimal(value, name)
    if number != number.to_integral_value():
        raise _RowError(Reason.BAD_NUMBER, f"{name}={value!r} is not a whole number")
    return int(number)


def _isin(value: str) -> str | None:
    if not value:
        return None
    if not _ISIN_SHAPE.fullmatch(value):
        raise _RowError(Reason.BAD_ISIN, value)
    return value


def _legacy_date(value: str) -> dt.date:
    """``05-JUL-2024``; month names are English whatever the locale."""
    parts = value.split("-")
    try:
        if len(parts) != 3:
            raise ValueError(value)
        return dt.date(int(parts[2]), _MONTHS[parts[1].upper()], int(parts[0]))
    except (KeyError, ValueError):
        raise _RowError(Reason.BAD_DATE, value) from None


def _iso_date(value: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise _RowError(Reason.BAD_DATE, value) from None


# --- shared driver ---------------------------------------------------------------------

_RowParser = Callable[[Sequence[str], int], EqEodRow]


def _parse(
    content: bytes,
    trade_date: dt.date,
    source_format: CmFormat,
    prepare: Callable[[list[str]], tuple[_RowParser, dict[str, object]]],
    turnover_rounded: list[int],
) -> ParseResult:
    header, lines = _read_table(content)
    parse_row, stats = prepare(header)
    if not lines:
        raise BhavcopyFormatError("header only, no data rows")

    parsed: list[EqEodRow] = []
    quarantined: list[QuarantinedRow] = []
    raw = {line: tuple(record) for line, record in lines}
    for line, record in lines:
        if len(record) != len(header):
            quarantined.append(
                QuarantinedRow(
                    line,
                    Reason.FIELD_COUNT,
                    f"{len(record)} fields, header has {len(header)}",
                    tuple(record),
                )
            )
            continue
        try:
            parsed.append(parse_row(record, line))
        except _RowError as exc:
            quarantined.append(QuarantinedRow(line, exc.reason, exc.detail, tuple(record)))

    # The file must be about the requested date. A file wholly for another date is the
    # stale-copy case; a few stray rows are quarantined.
    dates = Counter(row.trade_date for row in parsed)
    if dates and trade_date not in dates:
        raise WrongTradeDateError(trade_date, dates.most_common(1)[0][0])
    if not parsed:
        raise BhavcopyFormatError(
            f"no usable rows; first problem: {quarantined[0].reason} {quarantined[0].detail}"
        )
    on_date: list[EqEodRow] = []
    for row in parsed:
        if row.trade_date == trade_date:
            on_date.append(row)
        else:
            quarantined.append(
                QuarantinedRow(
                    row.line, Reason.DATE_MISMATCH, row.trade_date.isoformat(), raw[row.line]
                )
            )

    groups: dict[tuple[str, str], list[EqEodRow]] = defaultdict(list)
    for row in on_date:
        groups[row.key].append(row)
    rows: list[EqEodRow] = []
    duplicates_dropped = 0
    for key, group in groups.items():
        if len({row.content() for row in group}) > 1:
            lines_hit = ", ".join(str(r.line) for r in group)
            quarantined.extend(
                QuarantinedRow(
                    row.line,
                    Reason.DUPLICATE_CONFLICT,
                    f"{key[0]}/{key[1]} on lines {lines_hit}",
                    raw[row.line],
                )
                for row in group
            )
            continue
        rows.append(group[0])
        duplicates_dropped += len(group) - 1

    stats = {
        **stats,
        "turnover_rounded": turnover_rounded[0],
        "series": dict(sorted(Counter(row.series for row in rows).items())),
        "quarantine": dict(sorted(Counter(q.reason.value for q in quarantined).items())),
    }
    return ParseResult(
        source_format=source_format,
        trade_date=trade_date,
        rows=tuple(sorted(rows, key=lambda r: r.key)),
        quarantined=tuple(sorted(quarantined, key=lambda q: q.line)),
        source_rows=len(lines),
        duplicates_dropped=duplicates_dropped,
        stats=stats,
    )


def _turnover(value: str, name: str, multiplier: Decimal, rounded: list[int]) -> Decimal:
    exact = _decimal(value, name) * multiplier
    paise = exact.quantize(_PAISE, rounding=ROUND_HALF_EVEN)
    if paise != exact:
        rounded[0] += 1
    return paise


# --- legacy (until 2024-07-05) ---------------------------------------------------------

LEGACY_REQUIRED = (
    "SYMBOL",
    "SERIES",
    "OPEN",
    "HIGH",
    "LOW",
    "CLOSE",
    "LAST",
    "PREVCLOSE",
    "TOTTRDQTY",
    "TOTTRDVAL",
    "TIMESTAMP",
)
# Absent in the oldest files (spec 02 s3.1, UNVERIFIED which dates): parsed when present.
LEGACY_OPTIONAL = ("TOTALTRADES", "ISIN")


def parse_cm_legacy(content: bytes, trade_date: dt.date) -> ParseResult:
    """Parse ``cmDDMONYYYYbhav.csv[.zip]``. ``TOTTRDVAL`` is already in INR."""
    rounded = [0]

    def prepare(header: list[str]) -> tuple[_RowParser, dict[str, object]]:
        # Legacy lines end with a comma, which yields one unnamed trailing column.
        columns = _columns(header, LEGACY_REQUIRED, LEGACY_OPTIONAL, lambda name: name == "")
        has_trades, has_isin = "TOTALTRADES" in columns, "ISIN" in columns

        def parse_row(record: Sequence[str], line: int) -> EqEodRow:
            trades = _text(record, columns, "TOTALTRADES") if has_trades else ""
            return EqEodRow(
                trade_date=_legacy_date(_required(record, columns, "TIMESTAMP")),
                exchange="NSE",
                symbol=_required(record, columns, "SYMBOL"),
                series=_required(record, columns, "SERIES"),
                isin=_isin(_text(record, columns, "ISIN")) if has_isin else None,
                open=_price(_required(record, columns, "OPEN"), "OPEN"),
                high=_price(_required(record, columns, "HIGH"), "HIGH"),
                low=_price(_required(record, columns, "LOW"), "LOW"),
                close=_price(_required(record, columns, "CLOSE"), "CLOSE"),
                last=_price(_required(record, columns, "LAST"), "LAST"),
                prev_close=_price(_required(record, columns, "PREVCLOSE"), "PREVCLOSE"),
                volume=_integer(_required(record, columns, "TOTTRDQTY"), "TOTTRDQTY"),
                turnover_inr=_turnover(
                    _required(record, columns, "TOTTRDVAL"), "TOTTRDVAL", Decimal(1), rounded
                ),
                trades=_integer(trades, "TOTALTRADES") if trades else None,
                line=line,
            )

        return parse_row, {"has_isin": has_isin, "has_trades": has_trades}

    return _parse(content, trade_date, CmFormat.LEGACY, prepare, rounded)
