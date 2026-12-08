"""Index change events and constituent lists as files (spec 02 s6.6; P1-12).

Two inputs feed the membership rebuild:

- **The change file**: one row per security added to or removed from an index, transcribed
  from the index provider's press releases (announcement date, effective date, "excluded"
  and "included" tables with company name and symbol, no ISIN). Columns::

      index_code, announced_on, announced_time, effective_date, action, symbol, company,
      is_dummy, resolve_on, source_url

  ``announced_time`` (HH:MM, IST) may be empty: a press release carries only a date.
  ``action`` is INCLUDE or EXCLUDE. ``is_dummy`` marks a demerger's dummy constituent.
  ``resolve_on`` overrides the day on which the symbol is looked up, for a dummy that has
  no symbol yet when it enters. The file is curated, so any bad row fails the whole file.

- **The constituent list** the index provider publishes for today (``Company Name,
  Industry, Symbol, Series, ISIN Code``; column names UNVERIFIED, read by name).

A press-release symbol is the symbol on the announcement date; symbols get renamed, so it
is resolved to a ``security_id`` on that date and never on today's.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from bt.common.errors import BTError
from bt.common.timeutil import IST
from bt.data.master.identifiers import Attr, IdentifierIndex, is_valid_isin
from bt.data.master.index_membership import Change

CHANGE_COLUMNS = (
    "index_code", "announced_on", "announced_time", "effective_date", "action", "symbol",
    "company", "is_dummy", "resolve_on", "source_url",
)  # fmt: skip
_CONSTITUENT_COLUMNS = ("Company Name", "Industry", "Symbol", "Series", "ISIN Code")
_TRUE, _FALSE = frozenset({"true", "yes", "y", "1"}), frozenset({"", "false", "no", "n", "0"})


class IndexFileError(BTError):
    """A change file or constituent list cannot be read."""


@dataclass(frozen=True, slots=True)
class RawEntry:
    symbol: str
    company: str
    include: bool
    is_dummy: bool
    resolve_on: dt.date | None
    line: int


@dataclass(frozen=True, slots=True)
class RawChange:
    """One announcement's effect on one index, securities still as symbols."""

    index_code: str
    announced_at: dt.datetime
    effective_date: dt.date
    entries: tuple[RawEntry, ...]
    source_url: str | None = None


@dataclass(frozen=True, slots=True)
class ConstituentRow:
    symbol: str
    series: str
    isin: str
    company: str
    industry: str
    line: int


def _reader(content: bytes, required: Sequence[str], what: str) -> csv.DictReader[str]:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise IndexFileError(f"{what}: not UTF-8 text") from exc
    reader = csv.DictReader(io.StringIO(text))
    names = [name.strip() for name in reader.fieldnames or []]
    reader.fieldnames = names
    missing = [name for name in required if name not in names]
    if missing:
        raise IndexFileError(f"{what}: missing columns {missing}")
    return reader


def _date(text: str, line: int, column: str) -> dt.date:
    try:
        return dt.date.fromisoformat(text)
    except ValueError as exc:
        raise IndexFileError(f"line {line}: {column} {text!r} is not a YYYY-MM-DD date") from exc


def parse_change_file(content: bytes, *, default_time: dt.time) -> list[RawChange]:
    """Rows grouped into one change per ``(index, announcement, effective date)``."""
    reader = _reader(content, CHANGE_COLUMNS, "change file")
    unknown = [name for name in reader.fieldnames or [] if name not in CHANGE_COLUMNS]
    if unknown:
        raise IndexFileError(f"change file: unknown columns {unknown}")
    Key = tuple[str, dt.datetime, dt.date]
    grouped: dict[Key, list[RawEntry]] = defaultdict(list)
    urls: dict[Key, str | None] = {}
    seen: dict[tuple[Key, str], int] = {}
    for line, raw in enumerate(reader, start=2):
        if None in raw:
            raise IndexFileError(f"line {line}: more fields than columns")
        row = {name: (value or "").strip() for name, value in raw.items()}
        if not any(row.values()):
            continue
        for column in ("index_code", "symbol", "action"):
            if not row[column]:
                raise IndexFileError(f"line {line}: {column} is empty")
        action = row["action"].upper()
        if action not in ("INCLUDE", "EXCLUDE"):
            raise IndexFileError(f"line {line}: action {row['action']!r} is not INCLUDE or EXCLUDE")
        flag = row["is_dummy"].lower()
        if flag not in _TRUE | _FALSE:
            raise IndexFileError(f"line {line}: is_dummy {row['is_dummy']!r} is not true or false")
        is_dummy = flag in _TRUE
        if is_dummy and action != "INCLUDE":
            raise IndexFileError(f"line {line}: is_dummy belongs on the INCLUDE row")
        announced_on = _date(row["announced_on"], line, "announced_on")
        effective = _date(row["effective_date"], line, "effective_date")
        time = default_time
        if row["announced_time"]:
            try:
                time = dt.time.fromisoformat(row["announced_time"])
            except ValueError as exc:
                raise IndexFileError(
                    f"line {line}: announced_time {row['announced_time']!r} is not HH:MM"
                ) from exc
        announced_at = dt.datetime.combine(announced_on, time, tzinfo=IST)
        if effective < announced_on:
            raise IndexFileError(
                f"line {line}: effective {effective} is before the announcement {announced_on}"
            )
        key = (row["index_code"].upper(), announced_at, effective)
        symbol = row["symbol"].upper()
        if (key, symbol) in seen:
            raise IndexFileError(
                f"line {line}: {symbol} already appears on line {seen[(key, symbol)]} "
                f"for {key[0]} effective {effective}"
            )
        seen[(key, symbol)] = line
        grouped[key].append(
            RawEntry(
                symbol=symbol,
                company=row["company"],
                include=action == "INCLUDE",
                is_dummy=is_dummy,
                resolve_on=_date(row["resolve_on"], line, "resolve_on")
                if row["resolve_on"]
                else None,
                line=line,
            )
        )
        urls.setdefault(key, row["source_url"] or None)
    return [
        RawChange(index_code, announced_at, effective, tuple(entries), urls[key])
        for key, entries in sorted(grouped.items(), key=lambda item: (item[0][2], item[0][0]))
        for index_code, announced_at, effective in [key]
    ]


def parse_constituent_list(content: bytes) -> list[ConstituentRow]:
    reader = _reader(content, _CONSTITUENT_COLUMNS, "constituent list")
    rows: list[ConstituentRow] = []
    seen: dict[str, int] = {}
    for line, raw in enumerate(reader, start=2):
        row = {name: (value or "").strip() for name, value in raw.items() if name is not None}
        if not any(row.values()):
            continue
        symbol, isin = row["Symbol"].upper(), row["ISIN Code"].upper()
        if not symbol:
            raise IndexFileError(f"line {line}: Symbol is empty")
        if not is_valid_isin(isin):
            raise IndexFileError(f"line {line}: {isin!r} is not a valid ISIN")
        if isin in seen:
            raise IndexFileError(f"line {line}: {isin} already appears on line {seen[isin]}")
        seen[isin] = line
        rows.append(
            ConstituentRow(symbol, row["Series"], isin, row["Company Name"], row["Industry"], line)
        )
    if not rows:
        raise IndexFileError("constituent list: no rows")
    return rows


@dataclass(frozen=True, slots=True)
class Unresolved:
    index_code: str
    symbol: str
    looked_up_on: dt.date
    line: int


@dataclass(slots=True)
class ResolvedChanges:
    changes: list[Change] = field(default_factory=list)
    unresolved: list[Unresolved] = field(default_factory=list)


def resolve_changes(
    raw_changes: Sequence[RawChange],
    index: IdentifierIndex,
    *,
    source: str = "PRESS_RELEASE",
    source_doc_id: int | None = None,
) -> ResolvedChanges:
    """Symbols to securities, each on its announcement date (or ``resolve_on``).

    A change with any unresolved symbol is left out whole and its symbols are reported:
    half a change would corrupt every earlier list.
    """
    result = ResolvedChanges()
    for raw in raw_changes:
        announced_on = raw.announced_at.astimezone(IST).date()
        included: list[int] = []
        excluded: list[int] = []
        dummies: set[int] = set()
        missing: list[Unresolved] = []
        for entry in raw.entries:
            day = entry.resolve_on or announced_on
            security_id = index.lookup(Attr.NSE_SYMBOL, entry.symbol, day)
            if security_id is None:
                missing.append(Unresolved(raw.index_code, entry.symbol, day, entry.line))
                continue
            (included if entry.include else excluded).append(security_id)
            if entry.is_dummy:
                dummies.add(security_id)
        if missing:
            result.unresolved.extend(missing)
            continue
        result.changes.append(
            Change(
                index_code=raw.index_code,
                effective_date=raw.effective_date,
                announced_at=raw.announced_at,
                included=tuple(included),
                excluded=tuple(excluded),
                dummies=frozenset(dummies),
                source=source,
                source_doc_id=source_doc_id,
            )
        )
    return result


def resolve_seed(
    rows: Sequence[ConstituentRow], index: IdentifierIndex, day: dt.date
) -> tuple[list[int], list[ConstituentRow]]:
    """Security ids of a constituent list valid on ``day``, and the rows not found (by ISIN)."""
    found: list[int] = []
    missing: list[ConstituentRow] = []
    for row in rows:
        security_id = index.lookup(Attr.ISIN, row.isin, day)
        if security_id is None:
            missing.append(row)
        else:
            found.append(security_id)
    return found, missing
