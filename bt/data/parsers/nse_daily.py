"""The small daily files of NSE next to the bhavcopy (spec 02 s3.1, s3.2; ticket P4-03).

    parse_market_cap      mcap*.csv in the bundle PR{ddmmyy}.zip   shares, face value, size
    parse_band_hits       bh*.csv in the same bundle               who closed a day at a limit
    parse_actions         bc*.csv in the same bundle               dividends, splits, meetings
    parse_index_levels    pd*.csv in the same bundle               levels of the indices
    parse_index_closes    ind_close_all_{ddmmyyyy}.csv             the same with P/E, at night
    parse_index_members   ind_nifty500list.csv and its sisters     members today, with industry
    parse_price_bands     sec_list_{ddmmyyyy}.csv                  price band of each share
    parse_surveillance    REG1_IND{ddmmyy}.csv                     ASM, GSM and ESM stages
    parse_fo_ban          fo_secban_{ddmmyyyy}.csv                 F&O ban period

The rules of ``parse_file`` hold for all but the last. A file that does not carry its date
(members, bands, surveillance) gets the date it was asked for. Every layout was compared with
real files of 2011 to 2026 (ADR 0094).
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from decimal import Decimal
from typing import Literal, NamedTuple

from bt.data.parsers.common import (
    BhavcopyFormatError,
    Parsed,
    Reason,
    RowError,
    WrongTradeDateError,
    field_required,
    field_text,
    map_columns,
    parse_decimal,
    parse_dmy_date,
    parse_file,
    parse_integer,
    parse_isin,
    parse_price,
    parse_turnover,
    read_csv_payload,
    read_member,
)

PARSER_VERSION = "nse_daily/1"
CRORE = Decimal(10_000_000)
NOT_UNDER_MEASURE = 100  # REG1_IND: the security is not in this kind of surveillance
_EMPTY = frozenset({"", "-"})


def _date(value: str) -> dt.date:
    """``20 Nov 2025``, ``20-NOV-2025``, ``20/11/2025`` or ``2025-11-20``."""
    parts = re.split(r"[ /-]+", value)
    if len(parts) == 3 and all(part.isdigit() for part in parts):
        year, month, day = parts if len(parts[0]) == 4 else parts[::-1]
        try:
            return dt.date(int(year), int(month), int(day))
        except ValueError:
            raise RowError(Reason.BAD_DATE, value) from None
    return parse_dmy_date("-".join(parts))


def _optional[T](value: str, name: str, read: Callable[[str, str], T]) -> T | None:
    return None if value in _EMPTY else read(value, name)


def _find_columns(
    header: Sequence[str], wanted: Mapping[str, str], optional: Collection[str] = ()
) -> dict[str, int]:
    """The one column that looks like each pattern, for files whose exact header is not
    known. The other columns are not looked at."""
    found = {}
    for name, pattern in wanted.items():
        hits = [i for i, text in enumerate(header) if re.search(pattern, text, re.IGNORECASE)]
        if len(hits) == 1:
            found[name] = hits[0]
        elif hits or name not in optional:
            raise BhavcopyFormatError(
                f"{len(hits)} columns look like {name}; header is {list(header)}"
            )
    return found


# ------------------------------------------------------------------------- the PR bundle


def _bundled(bundle: bytes, prefix: str, day: dt.date) -> bytes:
    """``{prefix}{ddmmyyyy}.csv`` of the bundle (``ddmmyy`` in older ones)."""
    return read_member(bundle, rf"{prefix}({day:%d%m%Y}|{day:%d%m%y})\.csv")


class SizeRow(NamedTuple):
    trade_date: dt.date
    symbol: str
    series: str
    name: str
    face_value: Decimal
    shares: int  # issued
    close: Decimal
    mcap_inr: Decimal  # all shares, not only the free float
    line: int

    @property
    def key(self) -> tuple[str, str]:
        return (self.symbol, self.series)

    def content(self) -> tuple[object, ...]:
        return self[:-1]


MCAP_COLUMNS = (
    "Trade Date",
    "Symbol",
    "Series",
    "Security Name",
    "Category",
    "Last Trade Date",
    "Face Value(Rs.)",
    "Issue Size",
    "Close Price/Paid up value(Rs.)",
    "Market Cap(Rs.)",
)


# The last lines of the file, in the column of the symbol. They have no series.
_TOTALS = frozenset({"LISTED", "PERMITTED", "TOTAL"})


def parse_market_cap(bundle: bytes, trade_date: dt.date) -> Parsed[SizeRow]:
    def prepare(header: list[str]) -> Callable[[Sequence[str], int], SizeRow | None]:
        columns = map_columns(header, MCAP_COLUMNS, (), lambda name: name == "")

        def row(record: Sequence[str], line: int) -> SizeRow | None:
            def text(name: str) -> str:
                return field_required(record, columns, name)

            if not field_text(record, columns, "Series") and text("Symbol").upper() in _TOTALS:
                return None
            return SizeRow(
                trade_date=_date(text("Trade Date")),
                symbol=text("Symbol"),
                series=text("Series"),
                name=text("Security Name"),
                face_value=parse_price(text("Face Value(Rs.)"), "Face Value(Rs.)"),
                shares=parse_integer(text("Issue Size"), "Issue Size"),
                close=parse_price(text("Close Price/Paid up value(Rs.)"), "Close Price"),
                mcap_inr=parse_turnover(text("Market Cap(Rs.)"), "Market Cap", Decimal(1), [0]),
                line=line,
            )

        return row

    return parse_file(_bundled(bundle, "mcap", trade_date), trade_date, prepare)


class BandHit(NamedTuple):
    trade_date: dt.date
    symbol: str
    series: str
    side: Literal["HIGH", "LOW"]
    line: int

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.symbol, self.series, self.side)

    def content(self) -> tuple[object, ...]:
        return self[:-1]


def parse_band_hits(bundle: bytes, trade_date: dt.date) -> Parsed[BandHit]:
    def prepare(header: list[str]) -> Callable[[Sequence[str], int], BandHit]:
        columns = _find_columns(
            header, {"symbol": r"^symbol$", "series": r"^(series|sr)$", "side": r"high"}
        )

        def row(record: Sequence[str], line: int) -> BandHit:
            side = field_required(record, columns, "side").upper()
            if side not in ("H", "L", "HIGH", "LOW"):
                raise RowError(Reason.BAD_NUMBER, f"High/Low={side!r}")
            return BandHit(
                trade_date,
                field_required(record, columns, "symbol"),
                field_required(record, columns, "series"),
                "HIGH" if side.startswith("H") else "LOW",
                line,
            )

        return row

    content = _bundled(bundle, "bh", trade_date)
    return parse_file(content, trade_date, prepare, may_lack="INDEX FLAG")


class ActionRow(NamedTuple):
    """One corporate action in one series of a security, in the words of the exchange."""

    trade_date: dt.date  # the day of the file; it names actions of some weeks around it
    symbol: str
    series: str
    company: str
    purpose: str  # never longer than 25 characters
    ex_date: dt.date | None  # None: not fixed yet
    record_date: dt.date | None
    line: int

    @property
    def key(self) -> tuple[object, ...]:
        return self[:-1]

    def content(self) -> tuple[object, ...]:
        return self[:-1]


ACTION_COLUMNS = (
    "SERIES",
    "SYMBOL",
    "SECURITY",
    "RECORD_DT",
    "BC_STRT_DT",
    "BC_END_DT",
    "EX_DT",
    "ND_STRT_DT",
    "ND_END_DT",
    "PURPOSE",
)


def parse_actions(bundle: bytes, trade_date: dt.date) -> Parsed[ActionRow]:
    def prepare(header: list[str]) -> Callable[[Sequence[str], int], ActionRow]:
        columns = map_columns(header, ACTION_COLUMNS, (), lambda name: name == "")

        def row(record: Sequence[str], line: int) -> ActionRow:
            def date(name: str) -> dt.date | None:
                return _optional(field_text(record, columns, name), name, lambda v, _: _date(v))

            return ActionRow(
                trade_date,
                field_required(record, columns, "SYMBOL"),
                field_required(record, columns, "SERIES"),
                field_text(record, columns, "SECURITY"),
                field_required(record, columns, "PURPOSE"),
                date("EX_DT"),
                date("RECORD_DT"),
                line,
            )

        return row

    return parse_file(_bundled(bundle, "bc", trade_date), trade_date, prepare)


# ------------------------------------------------------------------------------- indices


class IndexRow(NamedTuple):
    trade_date: dt.date
    name: str  # as published that day: "Nifty 50", "CNX Nifty" before November 2015
    open: Decimal | None
    high: Decimal | None
    low: Decimal | None
    close: Decimal
    volume: int | None
    turnover_inr: Decimal | None
    price_earnings: Decimal | None
    price_book: Decimal | None
    dividend_yield: Decimal | None  # percent
    line: int

    @property
    def key(self) -> tuple[str]:
        return (self.name,)

    def content(self) -> tuple[object, ...]:
        return self[:-1]


PRICE_COLUMNS = (
    "MKT",
    "SERIES",
    "SYMBOL",
    "SECURITY",
    "PREV_CL_PR",
    "OPEN_PRICE",
    "HIGH_PRICE",
    "LOW_PRICE",
    "CLOSE_PRICE",
    "NET_TRDVAL",
    "NET_TRDQTY",
    "IND_SEC",
    "CORP_IND",
    "TRADES",
    "HI_52_WK",
    "LO_52_WK",
)
_INDICES = "Y"  # the market of the lines without a symbol


def parse_index_levels(bundle: bytes, trade_date: dt.date) -> Parsed[IndexRow]:
    """The lines of the indices among the prices of all securities. The bundle is there hours
    before the file of the indices, and has them since before that file began."""

    def prepare(header: list[str]) -> Callable[[Sequence[str], int], IndexRow | None]:
        columns = map_columns(header, PRICE_COLUMNS, (), lambda name: name == "")

        def row(record: Sequence[str], line: int) -> IndexRow | None:
            def level(name: str) -> Decimal | None:
                return _optional(field_text(record, columns, name), name, parse_price)

            market, symbol = (field_text(record, columns, name) for name in ("MKT", "SYMBOL"))
            if market != _INDICES or symbol:
                return None
            return IndexRow(
                trade_date,
                field_required(record, columns, "SECURITY"),
                level("OPEN_PRICE"),
                level("HIGH_PRICE"),
                level("LOW_PRICE"),
                parse_price(field_required(record, columns, "CLOSE_PRICE"), "CLOSE_PRICE"),
                None,
                None,
                None,
                None,
                None,
                line,
            )

        return row

    return parse_file(_bundled(bundle, "pd", trade_date), trade_date, prepare)


INDEX_COLUMNS = (
    "Index Name",
    "Index Date",
    "Open Index Value",
    "High Index Value",
    "Low Index Value",
    "Closing Index Value",
    "Points Change",
    "Change(%)",
    "Volume",
    "Turnover (Rs. Cr.)",
    "P/E",
    "P/B",
    "Div Yield",
)


def parse_index_closes(content: bytes, trade_date: dt.date) -> Parsed[IndexRow]:
    def prepare(header: list[str]) -> Callable[[Sequence[str], int], IndexRow]:
        columns = map_columns(header, INDEX_COLUMNS, (), lambda name: name == "")

        def row(record: Sequence[str], line: int) -> IndexRow:
            def text(name: str) -> str:
                return field_text(record, columns, name)

            def crores(value: str, name: str) -> Decimal:
                return parse_turnover(value, name, CRORE, [0])

            return IndexRow(
                trade_date=_date(field_required(record, columns, "Index Date")),
                name=field_required(record, columns, "Index Name"),
                open=_optional(text("Open Index Value"), "Open", parse_price),
                high=_optional(text("High Index Value"), "High", parse_price),
                low=_optional(text("Low Index Value"), "Low", parse_price),
                close=parse_price(text("Closing Index Value"), "Closing Index Value"),
                volume=_optional(text("Volume"), "Volume", parse_integer),
                turnover_inr=_optional(text("Turnover (Rs. Cr.)"), "Turnover", crores),
                price_earnings=_optional(text("P/E"), "P/E", parse_decimal),
                price_book=_optional(text("P/B"), "P/B", parse_decimal),
                dividend_yield=_optional(text("Div Yield"), "Div Yield", parse_decimal),
                line=line,
            )

        return row

    return parse_file(content, trade_date, prepare)


class MemberRow(NamedTuple):
    trade_date: dt.date  # the day the list was read; the file has no date
    company: str
    industry: str
    symbol: str
    series: str
    isin: str | None
    line: int

    @property
    def key(self) -> tuple[str]:
        return (self.symbol,)

    def content(self) -> tuple[object, ...]:
        return self[:-1]


MEMBER_COLUMNS = ("Company Name", "Industry", "Symbol", "Series", "ISIN Code")


def parse_index_members(content: bytes, day: dt.date) -> Parsed[MemberRow]:
    def prepare(header: list[str]) -> Callable[[Sequence[str], int], MemberRow]:
        columns = map_columns(header, MEMBER_COLUMNS, (), lambda name: name == "")

        def row(record: Sequence[str], line: int) -> MemberRow:
            company, industry, symbol, series = (
                field_required(record, columns, name) for name in MEMBER_COLUMNS[:4]
            )
            isin = parse_isin(field_text(record, columns, "ISIN Code"))
            return MemberRow(day, company, industry, symbol, series, isin, line)

        return row

    return parse_file(content, day, prepare)


# --------------------------------------------------------------------- bands and flags


class BandRow(NamedTuple):
    trade_date: dt.date  # the day asked for; the file has no date
    symbol: str
    series: str
    band: Decimal | None  # share of the previous close; None: no fixed band
    line: int

    @property
    def key(self) -> tuple[str, str]:
        return (self.symbol, self.series)

    def content(self) -> tuple[object, ...]:
        return self[:-1]


BAND_COLUMNS = ("Symbol", "Series", "Security Name", "Band", "Remarks")


def parse_price_bands(content: bytes, day: dt.date) -> Parsed[BandRow]:
    def prepare(header: list[str]) -> Callable[[Sequence[str], int], BandRow]:
        columns = map_columns(header, BAND_COLUMNS, (), lambda name: name == "")

        def row(record: Sequence[str], line: int) -> BandRow:
            band = field_required(record, columns, "Band")
            free = band.upper() == "NO BAND"
            return BandRow(
                day,
                field_required(record, columns, "Symbol"),
                field_required(record, columns, "Series"),
                None if free else parse_decimal(band, "Band") / 100,
                line,
            )

        return row

    return parse_file(content, day, prepare)


class SurveillanceRow(NamedTuple):
    trade_date: dt.date  # the day asked for; the file has no date
    symbol: str
    series: str
    status: str  # A active, S suspended, I inactive
    gsm: int | None  # stage; None when not under the measure
    asm_long: int | None
    asm_short: int | None
    esm: int | None
    line: int

    @property
    def key(self) -> tuple[str, str]:
        return (self.symbol, self.series)

    def content(self) -> tuple[object, ...]:
        return self[:-1]


_SURVEILLANCE = {
    "symbol": r"^symbol$",
    "series": r"^series$",
    "status": r"^status$",
    "gsm": r"\bgsm\b",
    "asm_long": r"long.*(asm|surveillance)",
    "asm_short": r"short.*(asm|surveillance)",
    "esm": r"\besm\b",  # since June 2023
}


def _stage(value: str, name: str) -> int | None:
    stage = _optional(value, name, parse_integer)
    return None if stage == NOT_UNDER_MEASURE else stage


def parse_surveillance(content: bytes, day: dt.date) -> Parsed[SurveillanceRow]:
    def prepare(header: list[str]) -> Callable[[Sequence[str], int], SurveillanceRow]:
        columns = _find_columns(header, _SURVEILLANCE, optional=("esm",))

        def row(record: Sequence[str], line: int) -> SurveillanceRow:
            symbol, series, status = (
                field_required(record, columns, name) for name in ("symbol", "series", "status")
            )
            gsm, asm_long, asm_short, esm = (
                _stage(field_text(record, columns, name), name) if name in columns else None
                for name in ("gsm", "asm_long", "asm_short", "esm")
            )
            return SurveillanceRow(
                day, symbol, series, status.upper(), gsm, asm_long, asm_short, esm, line
            )

        return row

    return parse_file(content, day, prepare)


def parse_fo_ban(content: bytes, session: dt.date) -> tuple[str, ...]:
    """Symbols in the ban period of ``session``: a title line with the date, then one line
    with number and symbol for each. ``NIL`` stands for nothing."""
    lines = [line.strip() for line in read_csv_payload(content).splitlines() if line.strip()]
    dated = re.search(r"\d{1,2}-[A-Z]{3,9}-\d{4}", lines[0], re.IGNORECASE) if lines else None
    if dated is None:
        raise BhavcopyFormatError(f"no trade date in the first line: {lines[:1]}")
    try:
        found = parse_dmy_date(dated.group())
    except RowError as exc:
        raise BhavcopyFormatError(f"no trade date in the first line: {exc}") from exc
    if found != session:
        raise WrongTradeDateError(session, found)
    symbols = set()
    for line in lines[1:]:
        number, _, symbol = line.rstrip(", ").rpartition(",")
        if symbol.strip().upper() == "NIL":
            continue
        if not number.strip().isdigit() or not symbol.strip():
            raise BhavcopyFormatError(f"not a line of the ban list: {line!r}")
        symbols.add(symbol.strip())
    return tuple(sorted(symbols))
