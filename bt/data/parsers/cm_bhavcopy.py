"""NSE cash-market bhavcopy parsers: legacy and UDiFF (spec 02 s3.1, s6.1, s7; P1-04, P1-05).

Both parsers turn one exchange file into the same canonical rows, in INR:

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

import datetime as dt
import enum
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from bt.data.parsers.common import (
    BhavcopyFormatError,
    QuarantinedRow,
    Reason,
    RowError,
    WrongTradeDateError,
    field_required,
    field_text,
    map_columns,
    parse_dmy_date,
    parse_file,
    parse_integer,
    parse_isin,
    parse_iso_date,
    parse_price,
    parse_turnover,
    read_csv_payload,
)

__all__ = [
    "BhavcopyFormatError",
    "CmFormat",
    "EqEodRow",
    "ParseResult",
    "QuarantinedRow",
    "Reason",
    "WrongTradeDateError",
    "parse_cm_bhavcopy",
    "parse_cm_legacy",
    "parse_cm_udiff",
    "parse_udiff_cm",
    "read_csv_payload",
    "route_cm_format",
]

PARSER_VERSION = "cm_bhavcopy/1"


class CmFormat(enum.StrEnum):
    LEGACY = "NSE_CM_LEGACY"
    UDIFF = "NSE_CM_UDIFF"
    BSE_LEGACY = "BSE_CM_LEGACY"  # parsers in bt.data.parsers.bse_bhavcopy (P1-08)
    BSE_UDIFF = "BSE_CM_UDIFF"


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
    # BSE only: the scrip code, which is the exchange's stable identifier. On BSE rows
    # ``series`` holds the group (A, B, T, X, ...).
    scrip_code: str | None = None
    exch_token: int | None = None  # number of the instrument at the exchange, UDiFF only

    @property
    def key(self) -> tuple[str, str]:
        """Identity within one file: ``(symbol, series)``, or the scrip code on BSE rows."""
        return (self.scrip_code or self.symbol, self.series)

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
            self.scrip_code,
        )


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

    @property
    def has_isins(self) -> bool:
        """NSE's files had no such column at first. When it came is not known."""
        return any(row.isin for row in self.rows)

    def by_key(self) -> dict[tuple[str, str], EqEodRow]:
        return {row.key: row for row in self.rows}


# --- shared driver ---------------------------------------------------------------------

RowParser = Callable[[Sequence[str], int], EqEodRow]


def parse_rows(
    content: bytes,
    trade_date: dt.date,
    source_format: CmFormat,
    prepare: Callable[[list[str]], tuple[RowParser, dict[str, object]]],
    turnover_rounded: list[int],
) -> ParseResult:
    stats: dict[str, object] = {}

    def prepare_rows(header: list[str]) -> RowParser:
        parse_row, extra = prepare(header)
        stats.update(extra)
        return parse_row

    parsed = parse_file(content, trade_date, prepare_rows)
    stats.update(
        turnover_rounded=turnover_rounded[0],
        series=dict(sorted(Counter(row.series for row in parsed.rows).items())),
        quarantine=parsed.quarantine_counts,
    )
    return ParseResult(
        source_format=source_format,
        trade_date=trade_date,
        rows=parsed.rows,
        quarantined=parsed.quarantined,
        source_rows=parsed.source_rows,
        duplicates_dropped=parsed.duplicates_dropped,
        stats=stats,
    )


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

    def prepare(header: list[str]) -> tuple[RowParser, dict[str, object]]:
        # Legacy lines end with a comma, which yields one unnamed trailing column.
        columns = map_columns(header, LEGACY_REQUIRED, LEGACY_OPTIONAL, lambda name: name == "")
        has_trades, has_isin = "TOTALTRADES" in columns, "ISIN" in columns

        def parse_row(record: Sequence[str], line: int) -> EqEodRow:
            trades = field_text(record, columns, "TOTALTRADES") if has_trades else ""
            return EqEodRow(
                trade_date=parse_dmy_date(field_required(record, columns, "TIMESTAMP")),
                exchange="NSE",
                symbol=field_required(record, columns, "SYMBOL"),
                series=field_required(record, columns, "SERIES"),
                isin=parse_isin(field_text(record, columns, "ISIN")) if has_isin else None,
                open=parse_price(field_required(record, columns, "OPEN"), "OPEN"),
                high=parse_price(field_required(record, columns, "HIGH"), "HIGH"),
                low=parse_price(field_required(record, columns, "LOW"), "LOW"),
                close=parse_price(field_required(record, columns, "CLOSE"), "CLOSE"),
                last=parse_price(field_required(record, columns, "LAST"), "LAST"),
                prev_close=parse_price(field_required(record, columns, "PREVCLOSE"), "PREVCLOSE"),
                volume=parse_integer(field_required(record, columns, "TOTTRDQTY"), "TOTTRDQTY"),
                turnover_inr=parse_turnover(
                    field_required(record, columns, "TOTTRDVAL"), "TOTTRDVAL", Decimal(1), rounded
                ),
                trades=parse_integer(trades, "TOTALTRADES") if trades else None,
                line=line,
            )

        return parse_row, {"has_isin": has_isin, "has_trades": has_trades}

    return parse_rows(content, trade_date, CmFormat.LEGACY, prepare, rounded)


# --- UDiFF (from 2024-07-08) -----------------------------------------------------------

UDIFF_COLUMNS = (
    "TradDt",
    "BizDt",
    "Sgmt",
    "Src",
    "FinInstrmTp",
    "FinInstrmId",
    "ISIN",
    "TckrSymb",
    "SctySrs",
    "XpryDt",
    "FininstrmActlXpryDt",
    "StrkPric",
    "OptnTp",
    "FinInstrmNm",
    "OpnPric",
    "HghPric",
    "LwPric",
    "ClsPric",
    "LastPric",
    "PrvsClsgPric",
    "UndrlygPric",
    "SttlmPric",
    "OpnIntrst",
    "ChngInOpnIntrst",
    "TtlTradgVol",
    "TtlTrfVal",
    "TtlNbOfTxsExctd",
    "SsnId",
    "NewBrdLotQty",
    "Rmks",
)
UDIFF_RESERVED = 4  # Rsvd1..Rsvd4 (spelled Rsvd01..Rsvd04 in the common UDiFF annexure)


def parse_cm_udiff(
    content: bytes, trade_date: dt.date, *, turnover_multiplier: Decimal = Decimal(1)
) -> ParseResult:
    """Parse ``BhavCopy_NSE_CM_0_0_0_YYYYMMDD_F_0000.csv[.zip]`` (34 columns).

    ``TtlTrfVal`` is taken as INR: the common UDiFF format states amounts in rupees.
    Acceptance test AT-02 confirms it against ``TURNOVER_LACS`` once real files are loaded;
    ``turnover_multiplier`` exists so that a different finding is a config change.
    """
    return parse_udiff_cm(
        content,
        trade_date,
        exchange="NSE",
        source_format=CmFormat.UDIFF,
        turnover_multiplier=turnover_multiplier,
    )


def parse_udiff_cm(
    content: bytes,
    trade_date: dt.date,
    *,
    exchange: str,
    source_format: CmFormat,
    turnover_multiplier: Decimal = Decimal(1),
) -> ParseResult:
    """The cash-market UDiFF layout, shared by NSE and BSE (``Src`` names the exchange).

    ``FinInstrmId`` is the exchange's number of the instrument. On BSE rows it is the scrip
    code too, and is required.
    """
    rounded = [0]
    with_scrip_code = exchange == "BSE"

    def prepare(header: list[str]) -> tuple[RowParser, dict[str, object]]:
        columns = map_columns(header, UDIFF_COLUMNS, (), lambda name: name.startswith("Rsvd"))
        reserved = sum(1 for name in header if name.startswith("Rsvd"))
        if reserved != UDIFF_RESERVED or len(header) != len(UDIFF_COLUMNS) + UDIFF_RESERVED:
            raise BhavcopyFormatError(
                f"expected {len(UDIFF_COLUMNS) + UDIFF_RESERVED} columns, header is {header}"
            )
        instrument_types: Counter[str] = Counter()
        sessions: Counter[str] = Counter()

        def parse_row(record: Sequence[str], line: int) -> EqEodRow:
            segment, source = (
                field_text(record, columns, "Sgmt"),
                field_text(record, columns, "Src"),
            )
            if (segment, source) != ("CM", exchange):
                raise RowError(Reason.WRONG_SEGMENT, f"Sgmt={segment!r} Src={source!r}")
            last = field_text(record, columns, "LastPric")
            trades = field_text(record, columns, "TtlNbOfTxsExctd")
            field = field_required if with_scrip_code else field_text
            text = field(record, columns, "FinInstrmId")
            token = parse_integer(text, "FinInstrmId") if text else None
            row = EqEodRow(
                trade_date=parse_iso_date(field_required(record, columns, "TradDt")),
                exchange=exchange,
                symbol=field_required(record, columns, "TckrSymb"),
                series=field_required(record, columns, "SctySrs"),
                isin=parse_isin(field_text(record, columns, "ISIN")),
                open=parse_price(field_required(record, columns, "OpnPric"), "OpnPric"),
                high=parse_price(field_required(record, columns, "HghPric"), "HghPric"),
                low=parse_price(field_required(record, columns, "LwPric"), "LwPric"),
                close=parse_price(field_required(record, columns, "ClsPric"), "ClsPric"),
                last=parse_price(last, "LastPric") if last else None,
                prev_close=parse_price(
                    field_required(record, columns, "PrvsClsgPric"), "PrvsClsgPric"
                ),
                volume=parse_integer(field_required(record, columns, "TtlTradgVol"), "TtlTradgVol"),
                turnover_inr=parse_turnover(
                    field_required(record, columns, "TtlTrfVal"),
                    "TtlTrfVal",
                    turnover_multiplier,
                    rounded,
                ),
                trades=parse_integer(trades, "TtlNbOfTxsExctd") if trades else None,
                line=line,
                scrip_code=str(token) if with_scrip_code else None,
                exch_token=token,
            )
            instrument_types[field_text(record, columns, "FinInstrmTp")] += 1
            sessions[field_text(record, columns, "SsnId")] += 1
            return row

        # The counters fill while rows parse; the driver reads them afterwards. The code
        # lists for FinInstrmTp and SsnId are UNVERIFIED, so they are reported, not enforced.
        return parse_row, {"fin_instrm_tp": instrument_types, "ssn_id": sessions}

    result = parse_rows(content, trade_date, source_format, prepare, rounded)
    stats = dict(result.stats)
    for name in ("fin_instrm_tp", "ssn_id"):
        counter = stats[name]
        assert isinstance(counter, Counter)
        stats[name] = dict(sorted(counter.items()))
    return ParseResult(
        result.source_format,
        result.trade_date,
        result.rows,
        result.quarantined,
        result.source_rows,
        result.duplicates_dropped,
        stats,
    )


# --- router ----------------------------------------------------------------------------


def route_cm_format(trade_date: dt.date, switch_date: dt.date) -> CmFormat:
    """Spec 02 s6.1: before the switch date the legacy file, from it on UDiFF."""
    return CmFormat.LEGACY if trade_date < switch_date else CmFormat.UDIFF


def parse_cm_bhavcopy(content: bytes, trade_date: dt.date, source_format: CmFormat) -> ParseResult:
    """NSE files only; BSE files go through ``bse_bhavcopy.parse_bse_bhavcopy``."""
    if source_format is CmFormat.LEGACY:
        return parse_cm_legacy(content, trade_date)
    if source_format is CmFormat.UDIFF:
        return parse_cm_udiff(content, trade_date)
    raise ValueError(f"not an NSE cash-market format: {source_format}")
