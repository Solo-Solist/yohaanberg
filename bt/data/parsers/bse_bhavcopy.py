"""BSE cash-market bhavcopy parsers: legacy ``EQ_ISINCODE`` and UDiFF (spec 02 s3.5; P1-08).

BSE matters for names that list only there, and as a second opinion on closes of names
listed on both exchanges. Rows come out as the same canonical ``EqEodRow`` as NSE rows,
with ``exchange="BSE"``, the BSE group in ``series`` and the scrip code in ``scrip_code``.

What is known and what is not:

- UDiFF: BSE uses the common 34-column layout with ``Src=BSE``; ``FinInstrmId`` is the
  scrip code and ``SctySrs`` the group. File name and path are those used by independent
  third-party downloaders (see ADR 0023). Units are taken as rupees, as for NSE.
- Legacy: the file name ``EQ_ISINCODE_ddmmyy`` is confirmed; the column list below is
  UNVERIFIED (from memory). Columns are read by name, so a different layout is a loud
  file-level error, never silently wrong data. Older files are reported to carry no
  ``TRADING_DATE``; then the rows take the requested date and ``stats["has_trading_date"]``
  is false, and only the RAW stale-copy check guards the date.
- The legacy file has no ticker: ``symbol`` is the scrip code there.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from decimal import Decimal

from bt.data.parsers.cm_bhavcopy import (
    CmFormat,
    EqEodRow,
    ParseResult,
    RowParser,
    parse_rows,
    parse_udiff_cm,
)
from bt.data.parsers.common import (
    Reason,
    RowError,
    field_required,
    field_text,
    map_columns,
    parse_dmy_date,
    parse_integer,
    parse_isin,
    parse_price,
    parse_turnover,
)

EXCHANGE = "BSE"

# UNVERIFIED column list of EQ_ISINCODE_ddmmyy.CSV.
LEGACY_REQUIRED = (
    "SC_CODE",
    "SC_NAME",
    "SC_GROUP",
    "SC_TYPE",
    "OPEN",
    "HIGH",
    "LOW",
    "CLOSE",
    "LAST",
    "PREVCLOSE",
    "NO_TRADES",
    "NO_OF_SHRS",
    "NET_TURNOV",
)
LEGACY_OPTIONAL = ("TDCLOINDI", "ISIN_CODE", "TRADING_DATE")


def _legacy_date(value: str) -> dt.date:
    """``05-Jul-24`` or ``05-Jul-2024`` (UNVERIFIED which one the file uses)."""
    parts = value.split("-")
    if len(parts) == 3 and len(parts[2]) == 2 and parts[2].isdigit():
        value = f"{parts[0]}-{parts[1]}-20{parts[2]}"
    return parse_dmy_date(value)


def parse_bse_legacy(
    content: bytes, trade_date: dt.date, *, turnover_multiplier: Decimal = Decimal(1)
) -> ParseResult:
    """Parse ``EQ_ISINCODE_ddmmyy.CSV[.zip]``. ``NET_TURNOV`` is taken as INR (UNVERIFIED)."""
    rounded = [0]

    def prepare(header: list[str]) -> tuple[RowParser, dict[str, object]]:
        columns = map_columns(
            header,
            LEGACY_REQUIRED,
            LEGACY_OPTIONAL,
            lambda name: name == "" or name.startswith("FILLER"),
        )
        has_isin, has_date = "ISIN_CODE" in columns, "TRADING_DATE" in columns

        def parse_row(record: Sequence[str], line: int) -> EqEodRow:
            code = str(parse_integer(field_required(record, columns, "SC_CODE"), "SC_CODE"))
            day = trade_date
            if has_date:
                day = _legacy_date(field_required(record, columns, "TRADING_DATE"))
            return EqEodRow(
                trade_date=day,
                exchange=EXCHANGE,
                symbol=code,  # the legacy file has no ticker
                series=field_required(record, columns, "SC_GROUP"),
                isin=parse_isin(field_text(record, columns, "ISIN_CODE")) if has_isin else None,
                open=parse_price(field_required(record, columns, "OPEN"), "OPEN"),
                high=parse_price(field_required(record, columns, "HIGH"), "HIGH"),
                low=parse_price(field_required(record, columns, "LOW"), "LOW"),
                close=parse_price(field_required(record, columns, "CLOSE"), "CLOSE"),
                last=parse_price(field_required(record, columns, "LAST"), "LAST"),
                prev_close=parse_price(field_required(record, columns, "PREVCLOSE"), "PREVCLOSE"),
                volume=parse_integer(field_required(record, columns, "NO_OF_SHRS"), "NO_OF_SHRS"),
                turnover_inr=parse_turnover(
                    field_required(record, columns, "NET_TURNOV"),
                    "NET_TURNOV",
                    turnover_multiplier,
                    rounded,
                ),
                trades=parse_integer(field_required(record, columns, "NO_TRADES"), "NO_TRADES"),
                line=line,
                scrip_code=code,
            )

        return parse_row, {"has_isin": has_isin, "has_trading_date": has_date}

    return parse_rows(content, trade_date, CmFormat.BSE_LEGACY, prepare, rounded)


def parse_bse_udiff(
    content: bytes, trade_date: dt.date, *, turnover_multiplier: Decimal = Decimal(1)
) -> ParseResult:
    """Parse ``BhavCopy_BSE_CM_0_0_0_YYYYMMDD_F_0000.CSV`` (the common 34 columns)."""
    return parse_udiff_cm(
        content,
        trade_date,
        exchange=EXCHANGE,
        source_format=CmFormat.BSE_UDIFF,
        turnover_multiplier=turnover_multiplier,
    )


def route_bse_format(trade_date: dt.date, switch_date: dt.date) -> CmFormat:
    return CmFormat.BSE_LEGACY if trade_date < switch_date else CmFormat.BSE_UDIFF


def parse_bse_bhavcopy(content: bytes, trade_date: dt.date, source_format: CmFormat) -> ParseResult:
    if source_format is CmFormat.BSE_LEGACY:
        return parse_bse_legacy(content, trade_date)
    if source_format is CmFormat.BSE_UDIFF:
        return parse_bse_udiff(content, trade_date)
    raise ValueError(f"not a BSE cash-market format: {source_format}")


__all__ = [
    "EXCHANGE",
    "Reason",
    "RowError",
    "parse_bse_bhavcopy",
    "parse_bse_legacy",
    "parse_bse_udiff",
    "route_bse_format",
]
