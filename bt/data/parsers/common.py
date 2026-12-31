"""Shared pieces of the exchange CSV parsers (P1-04 to P1-08).

File handling (zip or plain CSV, size limit, header lookup by name), field parsing that
never rounds or guesses silently, and the quarantine record every parser uses.
"""

from __future__ import annotations

import csv
import datetime as dt
import enum
import io
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from typing import Protocol

from bt.common.errors import BTError

MAX_UNCOMPRESSED_BYTES = 64 * 1024 * 1024  # daily exchange files are a few MiB at most

_PRICE_QUANTUM = Decimal("0.0001")  # canonical DECIMAL(18,4)
_PAISE = Decimal("0.01")  # canonical DECIMAL(24,2)
_ISIN_SHAPE = re.compile(r"^[A-Z0-9]{12}$")
_NAMES = (
    "JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST", "SEPTEMBER",
    "OCTOBER", "NOVEMBER", "DECEMBER",
)  # fmt: skip
# By name, in full or cut off after three letters or more.
_MONTHS = {
    name[:letters]: number
    for number, name in enumerate(_NAMES, 1)
    for letters in range(3, len(name) + 1)
}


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
    DUPLICATE_CONFLICT = "DUPLICATE_CONFLICT"  # same key, different content
    UNKNOWN_INSTRUMENT = "UNKNOWN_INSTRUMENT"  # F&O instrument code not in the mapping
    BAD_CONTRACT = "BAD_CONTRACT"  # strike/option type inconsistent with the instrument


@dataclass(frozen=True, slots=True)
class QuarantinedRow:
    line: int
    reason: Reason
    detail: str
    raw: tuple[str, ...]


class RowError(Exception):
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


def read_member(bundle: bytes, name: str) -> bytes:
    """The one file of a zip archive whose name fits the pattern ``name``. Reading stops at
    the size limit, which the next step then refuses."""
    try:
        with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
            found = [
                n
                for n in archive.namelist()
                if re.fullmatch(name, n.rsplit("/", 1)[-1], re.IGNORECASE)
            ]
            if len(found) != 1:
                raise BhavcopyFormatError(f"{len(found)} files like {name} in the archive")
            with archive.open(found[0]) as fh:
                return fh.read(MAX_UNCOMPRESSED_BYTES + 1)
    except zipfile.BadZipFile as exc:
        raise BhavcopyFormatError(f"corrupt zip archive: {exc}") from exc


def read_table(content: bytes) -> tuple[list[str], list[tuple[int, list[str]]]]:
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


def map_columns(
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


def field_text(record: Sequence[str], columns: Mapping[str, int], name: str) -> str:
    return record[columns[name]].strip()


def field_required(record: Sequence[str], columns: Mapping[str, int], name: str) -> str:
    value = field_text(record, columns, name)
    if not value:
        raise RowError(Reason.MISSING_FIELD, name)
    return value


def parse_decimal(value: str, name: str) -> Decimal:
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise RowError(Reason.BAD_NUMBER, f"{name}={value!r}") from None
    if not number.is_finite() or number < 0:
        raise RowError(Reason.BAD_NUMBER, f"{name}={value!r}")
    return number


def parse_price(value: str, name: str) -> Decimal:
    number = parse_decimal(value, name)
    quantised = number.quantize(_PRICE_QUANTUM)
    if quantised != number:
        raise RowError(Reason.BAD_NUMBER, f"{name}={value!r} has more than 4 decimals")
    return quantised


def parse_integer(value: str, name: str) -> int:
    number = parse_decimal(value, name)
    if number != number.to_integral_value():
        raise RowError(Reason.BAD_NUMBER, f"{name}={value!r} is not a whole number")
    return int(number)


def parse_signed_integer(value: str, name: str) -> int:
    """A whole number that may be negative (change in open interest)."""
    try:
        number = Decimal(value)
    except InvalidOperation:
        raise RowError(Reason.BAD_NUMBER, f"{name}={value!r}") from None
    if not number.is_finite() or number != number.to_integral_value():
        raise RowError(Reason.BAD_NUMBER, f"{name}={value!r} is not a whole number")
    return int(number)


def parse_isin(value: str) -> str | None:
    if not value:
        return None
    if not _ISIN_SHAPE.fullmatch(value):
        raise RowError(Reason.BAD_ISIN, value)
    return value


def parse_dmy_date(value: str) -> dt.date:
    """``05-JUL-2024`` or ``05-July-2024``; month names are English whatever the locale."""
    parts = value.split("-")
    try:
        if len(parts) != 3:
            raise ValueError(value)
        return dt.date(int(parts[2]), _MONTHS[parts[1].upper()], int(parts[0]))
    except (KeyError, ValueError):
        raise RowError(Reason.BAD_DATE, value) from None


def parse_iso_date(value: str) -> dt.date:
    try:
        return dt.date.fromisoformat(value)
    except ValueError:
        raise RowError(Reason.BAD_DATE, value) from None


def parse_turnover(value: str, name: str, multiplier: Decimal, rounded: list[int]) -> Decimal:
    exact = parse_decimal(value, name) * multiplier
    paise = exact.quantize(_PAISE, rounding=ROUND_HALF_EVEN)
    if paise != exact:
        rounded[0] += 1
    return paise


# --- shared driver ---------------------------------------------------------------------


class DatedRow(Protocol):
    """What the driver needs from a parsed row."""

    @property
    def trade_date(self) -> dt.date: ...

    @property
    def line(self) -> int: ...

    @property
    def key(self) -> Hashable:
        """Identity within one file; two rows with one key are duplicates."""
        ...

    def content(self) -> tuple[object, ...]:
        """Everything except the line number: what "identical" means for duplicates."""
        ...


@dataclass(frozen=True, slots=True)
class Parsed[R]:
    rows: tuple[R, ...]  # sorted by key
    quarantined: tuple[QuarantinedRow, ...]  # sorted by line
    source_rows: int  # non-blank data lines in the file, without totals
    duplicates_dropped: int

    @property
    def reconciles(self) -> bool:
        """Every source line is a row, a quarantined line or a dropped exact duplicate."""
        return self.source_rows == len(self.rows) + len(self.quarantined) + self.duplicates_dropped

    @property
    def quarantine_counts(self) -> dict[str, int]:
        return dict(sorted(Counter(q.reason.value for q in self.quarantined).items()))


def parse_file[R: DatedRow](
    content: bytes,
    trade_date: dt.date,
    prepare: Callable[[list[str]], Callable[[Sequence[str], int], R | None]],
    may_lack: str | None = None,
) -> Parsed[R]:
    """Parse one daily file for ``trade_date``.

    ``prepare`` receives the stripped header, validates it and returns the row parser, which
    answers ``None`` for a line that is no row of the file, like a total: that one is not
    counted. ``may_lack`` names a last column that is in the header but not in every line.
    Rules applied here for every source:

    - a line with the wrong number of fields, or one the row parser rejects, is quarantined;
    - a file wholly for another date is the stale-copy case and raises
      :class:`WrongTradeDateError`; a few stray rows of another date are quarantined;
    - rows sharing a key with different content are all quarantined (spec 02 edge case
      21); identical repeats keep one copy and are counted.
    """
    header, lines = read_table(content)
    parse_row = prepare(header)
    if not lines:
        raise BhavcopyFormatError("header only, no data rows")

    parsed: list[R] = []
    quarantined: list[QuarantinedRow] = []
    raw = {line: tuple(record) for line, record in lines}
    fewest = len(header) - (header[-1] == may_lack)
    others = 0
    for line, record in lines:
        if not fewest <= len(record) <= len(header):
            detail = f"{len(record)} fields, header has {len(header)}"
            quarantined.append(QuarantinedRow(line, Reason.FIELD_COUNT, detail, tuple(record)))
            continue
        try:
            row = parse_row(record, line)
        except RowError as exc:
            quarantined.append(QuarantinedRow(line, exc.reason, exc.detail, tuple(record)))
            continue
        if row is None:
            others += 1
        else:
            parsed.append(row)

    dates = Counter(row.trade_date for row in parsed)
    if dates and trade_date not in dates:
        raise WrongTradeDateError(trade_date, dates.most_common(1)[0][0])
    if not parsed:
        why = f"{quarantined[0].reason} {quarantined[0].detail}" if quarantined else "no row at all"
        raise BhavcopyFormatError(f"no usable rows; first problem: {why}")
    groups: dict[Hashable, list[R]] = defaultdict(list)
    for row in parsed:
        if row.trade_date == trade_date:
            groups[row.key].append(row)
        else:
            quarantined.append(
                QuarantinedRow(
                    row.line, Reason.DATE_MISMATCH, row.trade_date.isoformat(), raw[row.line]
                )
            )

    rows: list[R] = []
    duplicates_dropped = 0
    for key, group in groups.items():
        if len({row.content() for row in group}) > 1:
            label = "/".join(str(part) for part in key) if isinstance(key, tuple) else str(key)
            lines_hit = ", ".join(str(r.line) for r in group)
            quarantined.extend(
                QuarantinedRow(
                    row.line,
                    Reason.DUPLICATE_CONFLICT,
                    f"{label} on lines {lines_hit}",
                    raw[row.line],
                )
                for row in group
            )
            continue
        rows.append(group[0])
        duplicates_dropped += len(group) - 1

    return Parsed(
        rows=tuple(sorted(rows, key=lambda r: _sort_key(r.key))),
        quarantined=tuple(sorted(quarantined, key=lambda q: q.line)),
        source_rows=len(lines) - others,
        duplicates_dropped=duplicates_dropped,
    )


def _sort_key(key: Hashable) -> tuple[str, ...]:
    """Order keys as text so that tuples holding ``None`` or mixed types still sort."""
    parts = key if isinstance(key, tuple) else (key,)
    return tuple("" if part is None else str(part) for part in parts)
