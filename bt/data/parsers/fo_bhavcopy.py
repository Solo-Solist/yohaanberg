"""NSE F&O bhavcopy parsers: legacy and UDiFF (spec 02 s3.2, s5.2, s7 item 13; P1-07).

One row per contract per session: settlement price, open interest, volume, turnover and,
in UDiFF files, the lot size. A contract is identified by
``(underlying symbol, instrument type, expiry, strike, option type)``; the exchange token
(``FinInstrmId``) is reused after expiry and is never part of the identity (AT-13).

Expiries are read from the files, never computed from weekday rules (spec 02 s3.2).

Units, normalised here:

- legacy ``VAL_INLAKH`` is lakhs of rupees -> INR; ``CONTRACTS`` is a number of contracts;
- UDiFF ``TtlTrfVal`` is read as INR; ``TtlTradgVol`` is a quantity or a contract count
  according to ``formats.fo_udiff.volume_unit`` (UNVERIFIED), and the other one is derived
  from the row's lot size when it divides evenly.
"""

from __future__ import annotations

import datetime as dt
import enum
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from bt.data.connectors.config import FoUdiffFormat
from bt.data.parsers.common import (
    BhavcopyFormatError,
    Parsed,
    QuarantinedRow,
    Reason,
    RowError,
    field_required,
    field_text,
    map_columns,
    parse_dmy_date,
    parse_file,
    parse_integer,
    parse_iso_date,
    parse_price,
    parse_signed_integer,
    parse_turnover,
)

PARSER_VERSION = "fo_bhavcopy/1"
LAKH = Decimal(100000)

INSTRUMENT_TYPES = frozenset({"FUTIDX", "FUTSTK", "OPTIDX", "OPTSTK", "FUTIVX"})
# CE/PE are European; CA/PA (American) appear in stock options of older files.
OPTION_TYPES = frozenset({"CE", "PE", "CA", "PA"})
_FUTURES_PLACEHOLDER = "XX"  # legacy OPTION_TYP for futures

VolumeUnit = Literal["quantity", "contracts"]


class FoFormat(enum.StrEnum):
    LEGACY = "NSE_FO_LEGACY"
    UDIFF = "NSE_FO_UDIFF"


ContractKey = tuple[str, str, dt.date, Decimal | None, str | None]


@dataclass(frozen=True, slots=True)
class FoEodRow:
    """One canonical ``fo_eod`` row before a ``contract_id`` is attached."""

    trade_date: dt.date
    exchange: str
    underlying_symbol: str
    instrument_type: str
    expiry_date: dt.date
    strike: Decimal | None
    option_type: str | None
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    settle_price: Decimal
    underlying_price: Decimal | None
    contracts: int | None
    quantity: int | None
    lot_size: int | None
    turnover_inr: Decimal
    oi: int
    oi_change: int
    exch_token: int | None
    line: int

    @property
    def key(self) -> ContractKey:
        return (
            self.underlying_symbol,
            self.instrument_type,
            self.expiry_date,
            self.strike,
            self.option_type,
        )

    @property
    def is_option(self) -> bool:
        return self.instrument_type.startswith("OPT")

    def content(self) -> tuple[object, ...]:
        return (
            self.trade_date,
            *self.key,
            self.open,
            self.high,
            self.low,
            self.close,
            self.settle_price,
            self.underlying_price,
            self.contracts,
            self.quantity,
            self.lot_size,
            self.turnover_inr,
            self.oi,
            self.oi_change,
            self.exch_token,
        )


@dataclass(frozen=True, slots=True)
class FoParseResult:
    source_format: FoFormat
    trade_date: dt.date
    rows: tuple[FoEodRow, ...]
    quarantined: tuple[QuarantinedRow, ...]
    source_rows: int
    duplicates_dropped: int
    stats: Mapping[str, object] = field(default_factory=dict)
    parser_version: str = PARSER_VERSION

    @property
    def reconciles(self) -> bool:
        return self.source_rows == len(self.rows) + len(self.quarantined) + self.duplicates_dropped

    def by_key(self) -> dict[ContractKey, FoEodRow]:
        return {row.key: row for row in self.rows}

    def expiries(self, underlying_symbol: str) -> list[dt.date]:
        """Distinct expiries listed for ``underlying_symbol`` in this file, ascending."""
        return sorted(
            {r.expiry_date for r in self.rows if r.underlying_symbol == underlying_symbol}
        )

    def lot_sizes(self, underlying_symbol: str) -> dict[dt.date, int]:
        """Lot size per expiry for ``underlying_symbol`` (futures and options agree)."""
        lots: dict[dt.date, set[int]] = {}
        for row in self.rows:
            if row.underlying_symbol == underlying_symbol and row.lot_size is not None:
                lots.setdefault(row.expiry_date, set()).add(row.lot_size)
        mixed = {expiry: sizes for expiry, sizes in lots.items() if len(sizes) > 1}
        if mixed:
            raise BhavcopyFormatError(f"{underlying_symbol}: several lot sizes per expiry: {mixed}")
        return {expiry: next(iter(sizes)) for expiry, sizes in sorted(lots.items())}


def _contract_terms(
    instrument_type: str, strike_text: str, option_text: str
) -> tuple[Decimal | None, str | None]:
    """Strike and option type, checked against the instrument type."""
    option = "" if option_text == _FUTURES_PLACEHOLDER else option_text
    if instrument_type.startswith("FUT"):
        strike = parse_price(strike_text, "strike") if strike_text else Decimal(0)
        if option or strike != 0:
            raise RowError(
                Reason.BAD_CONTRACT, f"future with strike={strike_text!r} option={option_text!r}"
            )
        return None, None
    if option not in OPTION_TYPES or not strike_text:
        raise RowError(
            Reason.BAD_CONTRACT, f"option with strike={strike_text!r} option={option_text!r}"
        )
    strike = parse_price(strike_text, "strike")
    if strike <= 0:
        raise RowError(Reason.BAD_CONTRACT, f"option with strike={strike_text!r}")
    return strike, option


def _finish(
    source_format: FoFormat,
    trade_date: dt.date,
    parsed: Parsed[FoEodRow],
    stats: dict[str, object],
    rounded: list[int],
) -> FoParseResult:
    expired = sum(1 for row in parsed.rows if row.expiry_date < trade_date)
    stats.update(
        turnover_rounded=rounded[0],
        instrument_types=dict(sorted(Counter(r.instrument_type for r in parsed.rows).items())),
        underlyings=len({r.underlying_symbol for r in parsed.rows}),
        # A contract cannot trade after it expired: a data-quality signal, not a parse error.
        expired_contracts=expired,
        quarantine=parsed.quarantine_counts,
    )
    return FoParseResult(
        source_format=source_format,
        trade_date=trade_date,
        rows=parsed.rows,
        quarantined=parsed.quarantined,
        source_rows=parsed.source_rows,
        duplicates_dropped=parsed.duplicates_dropped,
        stats=stats,
    )


# --- legacy (until 2024-07-05) ---------------------------------------------------------

# UNVERIFIED against a real file (spec 02 s3.2): the parser reads by name, so a different
# order is harmless and a different name is a loud file-level error.
LEGACY_COLUMNS = (
    "INSTRUMENT",
    "SYMBOL",
    "EXPIRY_DT",
    "STRIKE_PR",
    "OPTION_TYP",
    "OPEN",
    "HIGH",
    "LOW",
    "CLOSE",
    "SETTLE_PR",
    "CONTRACTS",
    "VAL_INLAKH",
    "OPEN_INT",
    "CHG_IN_OI",
    "TIMESTAMP",
)


def parse_fo_legacy(content: bytes, trade_date: dt.date) -> FoParseResult:
    """Parse ``foDDMONYYYYbhav.csv[.zip]``. No lot size and no token in this layout."""
    rounded = [0]

    def prepare(header: list[str]) -> Callable[[Sequence[str], int], FoEodRow]:
        columns = map_columns(header, LEGACY_COLUMNS, (), lambda name: name == "")

        def parse_row(record: Sequence[str], line: int) -> FoEodRow:
            instrument = field_required(record, columns, "INSTRUMENT")
            if instrument not in INSTRUMENT_TYPES:
                raise RowError(Reason.UNKNOWN_INSTRUMENT, instrument)
            strike, option = _contract_terms(
                instrument,
                field_text(record, columns, "STRIKE_PR"),
                field_text(record, columns, "OPTION_TYP"),
            )
            return FoEodRow(
                trade_date=parse_dmy_date(field_required(record, columns, "TIMESTAMP")),
                exchange="NSE",
                underlying_symbol=field_required(record, columns, "SYMBOL"),
                instrument_type=instrument,
                expiry_date=parse_dmy_date(field_required(record, columns, "EXPIRY_DT")),
                strike=strike,
                option_type=option,
                open=parse_price(field_required(record, columns, "OPEN"), "OPEN"),
                high=parse_price(field_required(record, columns, "HIGH"), "HIGH"),
                low=parse_price(field_required(record, columns, "LOW"), "LOW"),
                close=parse_price(field_required(record, columns, "CLOSE"), "CLOSE"),
                settle_price=parse_price(field_required(record, columns, "SETTLE_PR"), "SETTLE_PR"),
                underlying_price=None,
                contracts=parse_integer(field_required(record, columns, "CONTRACTS"), "CONTRACTS"),
                quantity=None,
                lot_size=None,
                turnover_inr=parse_turnover(
                    field_required(record, columns, "VAL_INLAKH"), "VAL_INLAKH", LAKH, rounded
                ),
                oi=parse_integer(field_required(record, columns, "OPEN_INT"), "OPEN_INT"),
                oi_change=parse_signed_integer(
                    field_required(record, columns, "CHG_IN_OI"), "CHG_IN_OI"
                ),
                exch_token=None,
                line=line,
            )

        return parse_row

    parsed = parse_file(content, trade_date, prepare)
    return _finish(FoFormat.LEGACY, trade_date, parsed, {}, rounded)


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
UDIFF_RESERVED = 4


def parse_fo_udiff(
    content: bytes,
    trade_date: dt.date,
    *,
    instrument_types: Mapping[str, str],
    volume_unit: VolumeUnit,
) -> FoParseResult:
    """Parse ``BhavCopy_NSE_FO_0_0_0_YYYYMMDD_F_0000.csv[.zip]``.

    ``instrument_types`` maps ``FinInstrmTp`` codes to instrument types and ``volume_unit``
    says what ``TtlTradgVol`` counts; both come from ``sources.yaml`` (UNVERIFIED there).
    The expiry used is ``FininstrmActlXpryDt`` when present (the date the contract really
    expires after a holiday shift), else ``XpryDt``.
    """
    rounded = [0]
    codes: Counter[str] = Counter()
    shifted = [0]
    indivisible = [0]

    def prepare(header: list[str]) -> Callable[[Sequence[str], int], FoEodRow]:
        columns = map_columns(header, UDIFF_COLUMNS, (), lambda name: name.startswith("Rsvd"))
        reserved = sum(1 for name in header if name.startswith("Rsvd"))
        if reserved != UDIFF_RESERVED or len(header) != len(UDIFF_COLUMNS) + UDIFF_RESERVED:
            raise BhavcopyFormatError(
                f"expected {len(UDIFF_COLUMNS) + UDIFF_RESERVED} columns, header is {header}"
            )

        def parse_row(record: Sequence[str], line: int) -> FoEodRow:
            segment, source = (
                field_text(record, columns, "Sgmt"),
                field_text(record, columns, "Src"),
            )
            if (segment, source) != ("FO", "NSE"):
                raise RowError(Reason.WRONG_SEGMENT, f"Sgmt={segment!r} Src={source!r}")
            code = field_required(record, columns, "FinInstrmTp")
            codes[code] += 1
            instrument = instrument_types.get(code)
            if instrument is None:
                raise RowError(Reason.UNKNOWN_INSTRUMENT, code)
            strike, option = _contract_terms(
                instrument,
                field_text(record, columns, "StrkPric"),
                field_text(record, columns, "OptnTp"),
            )
            nominal = parse_iso_date(field_required(record, columns, "XpryDt"))
            actual_text = field_text(record, columns, "FininstrmActlXpryDt")
            expiry = parse_iso_date(actual_text) if actual_text else nominal
            if expiry != nominal:
                shifted[0] += 1
            lot = parse_integer(field_required(record, columns, "NewBrdLotQty"), "NewBrdLotQty")
            if lot <= 0:
                raise RowError(Reason.BAD_NUMBER, f"NewBrdLotQty={lot}")
            volume = parse_integer(field_required(record, columns, "TtlTradgVol"), "TtlTradgVol")
            if volume_unit == "quantity":
                quantity: int | None = volume
                contracts = volume // lot if volume % lot == 0 else None
            else:
                contracts = volume
                quantity = volume * lot
            if contracts is None:
                indivisible[0] += 1
            underlying = field_text(record, columns, "UndrlygPric")
            token = field_text(record, columns, "FinInstrmId")
            return FoEodRow(
                trade_date=parse_iso_date(field_required(record, columns, "TradDt")),
                exchange="NSE",
                underlying_symbol=field_required(record, columns, "TckrSymb"),
                instrument_type=instrument,
                expiry_date=expiry,
                strike=strike,
                option_type=option,
                open=parse_price(field_required(record, columns, "OpnPric"), "OpnPric"),
                high=parse_price(field_required(record, columns, "HghPric"), "HghPric"),
                low=parse_price(field_required(record, columns, "LwPric"), "LwPric"),
                close=parse_price(field_required(record, columns, "ClsPric"), "ClsPric"),
                settle_price=parse_price(field_required(record, columns, "SttlmPric"), "SttlmPric"),
                underlying_price=parse_price(underlying, "UndrlygPric") if underlying else None,
                contracts=contracts,
                quantity=quantity,
                lot_size=lot,
                turnover_inr=parse_turnover(
                    field_required(record, columns, "TtlTrfVal"), "TtlTrfVal", Decimal(1), rounded
                ),
                oi=parse_integer(field_required(record, columns, "OpnIntrst"), "OpnIntrst"),
                oi_change=parse_signed_integer(
                    field_required(record, columns, "ChngInOpnIntrst"), "ChngInOpnIntrst"
                ),
                exch_token=parse_integer(token, "FinInstrmId") if token else None,
                line=line,
            )

        return parse_row

    parsed = parse_file(content, trade_date, prepare)
    stats: dict[str, object] = {
        "fin_instrm_tp": dict(sorted(codes.items())),
        "expiry_shifted": shifted[0],
        # Volume that is not a whole number of lots: evidence that volume_unit is wrong.
        "volume_not_multiple_of_lot": indivisible[0],
    }
    return _finish(FoFormat.UDIFF, trade_date, parsed, stats, rounded)


# --- router ----------------------------------------------------------------------------


def route_fo_format(trade_date: dt.date, switch_date: dt.date) -> FoFormat:
    return FoFormat.LEGACY if trade_date < switch_date else FoFormat.UDIFF


def parse_fo_bhavcopy(
    content: bytes, trade_date: dt.date, source_format: FoFormat, udiff: FoUdiffFormat
) -> FoParseResult:
    """Either layout; ``udiff`` is ``formats.fo_udiff`` of ``sources.yaml``."""
    if source_format is FoFormat.LEGACY:
        return parse_fo_legacy(content, trade_date)
    return parse_fo_udiff(
        content,
        trade_date,
        instrument_types=udiff.instrument_types,
        volume_unit=udiff.volume_unit,
    )
