"""NSE full bhavcopy with delivery, ``sec_bhavdata_full_DDMMYYYY.csv`` (spec 02 s3.1; P1-06).

Adds what the plain bhavcopy lacks: average price (VWAP), delivered quantity and delivery
percent. Known quirks, all handled here:

- every comma is followed by a space, in the header too: all names and values are stripped;
- ``TURNOVER_LACS`` is in lakhs of rupees and is converted to INR (x 100,000);
- series without delivery data carry ``-`` in ``DELIV_QTY`` and ``DELIV_PER``: stored as null;
- the archive answers some non-session dates with the previous session's file: a file whose
  ``DATE1`` is another date raises ``WrongTradeDateError``.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal

from bt.data.parsers.cm_bhavcopy import EqEodRow
from bt.data.parsers.common import (
    Parsed,
    QuarantinedRow,
    Reason,
    RowError,
    field_required,
    field_text,
    map_columns,
    parse_decimal,
    parse_dmy_date,
    parse_file,
    parse_integer,
    parse_price,
    parse_turnover,
)

SOURCE = "NSE_SEC_BHAVDATA"
PARSER_VERSION = "cm_delivery/1"
LAKH = Decimal(100000)
# TURNOVER_LACS carries two decimals: a value can be off by half of 0.01 lakh (Rs 500).
TURNOVER_RESOLUTION_INR = LAKH / 200
_PCT_QUANTUM = Decimal("0.01")
_PLACEHOLDER = "-"

COLUMNS = (
    "SYMBOL",
    "SERIES",
    "DATE1",
    "PREV_CLOSE",
    "OPEN_PRICE",
    "HIGH_PRICE",
    "LOW_PRICE",
    "LAST_PRICE",
    "CLOSE_PRICE",
    "AVG_PRICE",
    "TTL_TRD_QNTY",
    "TURNOVER_LACS",
    "NO_OF_TRADES",
    "DELIV_QTY",
    "DELIV_PER",
)


@dataclass(frozen=True, slots=True)
class DeliveryRow:
    trade_date: dt.date
    symbol: str
    series: str
    prev_close: Decimal
    open: Decimal
    high: Decimal
    low: Decimal
    last: Decimal | None
    close: Decimal
    vwap: Decimal
    volume: int
    turnover_inr: Decimal
    trades: int | None
    deliv_qty: int | None
    deliv_pct: Decimal | None  # percent, as published (two decimals)
    line: int

    @property
    def key(self) -> tuple[str, str]:
        return (self.symbol, self.series)

    def content(self) -> tuple[object, ...]:
        return (
            self.trade_date,
            self.symbol,
            self.series,
            self.prev_close,
            self.open,
            self.high,
            self.low,
            self.last,
            self.close,
            self.vwap,
            self.volume,
            self.turnover_inr,
            self.trades,
            self.deliv_qty,
            self.deliv_pct,
        )

    def as_eod_row(self) -> EqEodRow:
        """The fields this file shares with the plain bhavcopy, for cross-checks (AT-02)."""
        return EqEodRow(
            trade_date=self.trade_date,
            exchange="NSE",
            symbol=self.symbol,
            series=self.series,
            isin=None,
            open=self.open,
            high=self.high,
            low=self.low,
            close=self.close,
            last=self.last,
            prev_close=self.prev_close,
            volume=self.volume,
            turnover_inr=self.turnover_inr,
            trades=self.trades,
            line=self.line,
        )


@dataclass(frozen=True, slots=True)
class DeliveryResult:
    trade_date: dt.date
    rows: tuple[DeliveryRow, ...]
    quarantined: tuple[QuarantinedRow, ...]
    source_rows: int
    duplicates_dropped: int
    stats: Mapping[str, object] = field(default_factory=dict)
    parser_version: str = PARSER_VERSION

    @property
    def reconciles(self) -> bool:
        return self.source_rows == len(self.rows) + len(self.quarantined) + self.duplicates_dropped

    def by_key(self) -> dict[tuple[str, str], DeliveryRow]:
        return {row.key: row for row in self.rows}

    def eod_rows(self) -> dict[tuple[str, str], EqEodRow]:
        return {row.key: row.as_eod_row() for row in self.rows}


def _optional(value: str) -> str:
    return "" if value == _PLACEHOLDER else value


def _percent(value: str) -> Decimal:
    number = parse_decimal(value, "DELIV_PER")
    if number > 100 or number.quantize(_PCT_QUANTUM) != number:
        raise RowError(Reason.BAD_NUMBER, f"DELIV_PER={value!r}")
    return number.quantize(_PCT_QUANTUM)


def implied_delivery_pct(deliv_qty: int, volume: int) -> Decimal | None:
    """Delivery percent recomputed from the two quantities; ``None`` without volume."""
    if volume <= 0:
        return None
    return Decimal(deliv_qty) * 100 / Decimal(volume)


def _pct_agrees(row: DeliveryRow) -> bool:
    """Published percent within 0.01 of delivered/traded (the rounding rule is unverified)."""
    if row.deliv_qty is None or row.deliv_pct is None:
        return True
    implied = implied_delivery_pct(row.deliv_qty, row.volume)
    return implied is not None and abs(implied - row.deliv_pct) <= _PCT_QUANTUM


def parse_cm_delivery(content: bytes, trade_date: dt.date) -> DeliveryResult:
    rounded = [0]

    def prepare(header: list[str]) -> Callable[[Sequence[str], int], DeliveryRow]:
        columns = map_columns(header, COLUMNS, (), lambda name: name == "")

        def parse_row(record: Sequence[str], line: int) -> DeliveryRow:
            last = _optional(field_text(record, columns, "LAST_PRICE"))
            trades = _optional(field_text(record, columns, "NO_OF_TRADES"))
            deliv_qty = _optional(field_text(record, columns, "DELIV_QTY"))
            deliv_pct = _optional(field_text(record, columns, "DELIV_PER"))
            volume = parse_integer(field_required(record, columns, "TTL_TRD_QNTY"), "TTL_TRD_QNTY")
            delivered = parse_integer(deliv_qty, "DELIV_QTY") if deliv_qty else None
            return DeliveryRow(
                trade_date=parse_dmy_date(field_required(record, columns, "DATE1")),
                symbol=field_required(record, columns, "SYMBOL"),
                series=field_required(record, columns, "SERIES"),
                prev_close=parse_price(field_required(record, columns, "PREV_CLOSE"), "PREV_CLOSE"),
                open=parse_price(field_required(record, columns, "OPEN_PRICE"), "OPEN_PRICE"),
                high=parse_price(field_required(record, columns, "HIGH_PRICE"), "HIGH_PRICE"),
                low=parse_price(field_required(record, columns, "LOW_PRICE"), "LOW_PRICE"),
                last=parse_price(last, "LAST_PRICE") if last else None,
                close=parse_price(field_required(record, columns, "CLOSE_PRICE"), "CLOSE_PRICE"),
                vwap=parse_price(field_required(record, columns, "AVG_PRICE"), "AVG_PRICE"),
                volume=volume,
                turnover_inr=parse_turnover(
                    field_required(record, columns, "TURNOVER_LACS"), "TURNOVER_LACS", LAKH, rounded
                ),
                trades=parse_integer(trades, "NO_OF_TRADES") if trades else None,
                deliv_qty=delivered,
                deliv_pct=_percent(deliv_pct) if deliv_pct else None,
                line=line,
            )

        return parse_row

    parsed: Parsed[DeliveryRow] = parse_file(content, trade_date, prepare)
    with_delivery = [r for r in parsed.rows if r.deliv_qty is not None and r.deliv_pct is not None]
    stats = {
        "turnover_rounded": rounded[0],
        "with_delivery": len(with_delivery),
        "without_delivery": len(parsed.rows) - len(with_delivery),
        # Cross-field oddities are data-quality signals (P1-18), not parse failures.
        "deliv_pct_inconsistent": sum(1 for r in with_delivery if not _pct_agrees(r)),
        "deliv_exceeds_volume": sum(1 for r in with_delivery if (r.deliv_qty or 0) > r.volume),
        "quarantine": parsed.quarantine_counts,
    }
    return DeliveryResult(
        trade_date=trade_date,
        rows=parsed.rows,
        quarantined=parsed.quarantined,
        source_rows=parsed.source_rows,
        duplicates_dropped=parsed.duplicates_dropped,
        stats=stats,
    )
