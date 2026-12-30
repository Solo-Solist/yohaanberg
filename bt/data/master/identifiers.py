"""Identifier rules: ISIN structure and attaching exchange rows to securities.

Spec 02 s4: a daily row attaches by ISIN valid on the trade date when the row carries an
ISIN, else by (symbol, series) valid on the trade date, else it is not attached. A symbol
is never matched on its own across time.
"""

from __future__ import annotations

import datetime as dt
import enum
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

from bt.data.master.timeline import AttrRow, Period


class Attr(enum.StrEnum):
    ISIN = "ISIN"
    NSE_SYMBOL = "NSE_SYMBOL"
    NSE_SERIES = "NSE_SERIES"
    BSE_SCRIP = "BSE_SCRIP"
    BSE_SYMBOL = "BSE_SYMBOL"
    NAME = "NAME"
    FACE_VALUE = "FACE_VALUE"
    LISTING_STATUS = "LISTING_STATUS"
    FO_ELIGIBLE = "FO_ELIGIBLE"
    LOT_SIZE = "LOT_SIZE"
    SURV_GSM = "SURV_GSM"
    SURV_ASM_LT = "SURV_ASM_LT"
    SURV_ASM_ST = "SURV_ASM_ST"
    SURV_ESM = "SURV_ESM"
    FO_BAN = "FO_BAN"
    SECTOR = "SECTOR"
    PRICE_BAND = "PRICE_BAND"  # share of the previous close, or NONE


# Values that may belong to one security at a time (constraint symbol_unique_in_time).
UNIQUE_IDENTIFIERS = frozenset({Attr.ISIN, Attr.NSE_SYMBOL, Attr.BSE_SCRIP})
# What the index needs to attach NSE and BSE bhavcopy rows.
ATTACH_ATTRS = (Attr.ISIN, Attr.NSE_SYMBOL, Attr.NSE_SERIES, Attr.BSE_SCRIP)

_ISIN_RE = re.compile(r"^[A-Z]{2}[A-Z0-9]{9}[0-9]$")


# The characters of an ISIN before its serial number: country, company, kind of security. A
# split or a consolidation changes only what comes after them.
ISIN_LINE = 9


def is_valid_isin(isin: str) -> bool:
    """ISO 6166 shape and check digit (Luhn over the letter-expanded digits)."""
    if not _ISIN_RE.fullmatch(isin):
        return False
    digits = "".join(str(int(ch, 36)) for ch in isin)
    total = 0
    for position, ch in enumerate(reversed(digits)):
        n = int(ch)
        if position % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def isin_issuer_code(isin: str) -> str | None:
    """The 4-character issuer code of an Indian ISIN, e.g. ``237A`` for ``INE237A01036``.

    Stable across face-value splits, which only change the serial (spec 02 s4). ``None``
    for ISINs that are not Indian or not well formed.
    """
    if not isin.startswith("IN") or not is_valid_isin(isin):
        return None
    return isin[3:7]


class Method(enum.StrEnum):
    ISIN = "ISIN"
    SYMBOL_SERIES = "SYMBOL_SERIES"
    BSE_SCRIP = "BSE_SCRIP"


class Miss(enum.StrEnum):
    NO_IDENTIFIER = "NO_IDENTIFIER"  # the row has neither an ISIN nor a symbol
    ISIN_UNKNOWN = "ISIN_UNKNOWN"  # ISIN not valid for any security on the trade date
    SYMBOL_UNKNOWN = "SYMBOL_UNKNOWN"  # no ISIN on the row and the symbol is not known
    SERIES_MISMATCH = "SERIES_MISMATCH"  # symbol known, but it traded in another series
    SCRIP_UNKNOWN = "SCRIP_UNKNOWN"  # no ISIN on the row and the BSE scrip code is not known


@dataclass(frozen=True, slots=True)
class Resolution:
    security_id: int | None
    method: Method | None = None
    miss: Miss | None = None
    # ISIN matches only: does the master's exchange identifier on that date (NSE symbol,
    # BSE scrip code) equal the row's? False is a data-quality signal (rename not yet
    # recorded, or a wrong ISIN in the file).
    symbol_agrees: bool | None = None

    @property
    def attached(self) -> bool:
        return self.security_id is not None


class IdentifierIndex:
    """In-memory lookup over attribute rows of one system-time belief."""

    def __init__(self, rows: Iterable[AttrRow]) -> None:
        self._by_value: dict[tuple[str, str], list[tuple[Period, int]]] = defaultdict(list)
        self._by_security: dict[tuple[int, str], list[tuple[Period, str]]] = defaultdict(list)
        self._size = 0
        for row in rows:
            self._by_value[(row.attr, row.value)].append((row.period, row.security_id))
            self._by_security[(row.security_id, row.attr)].append((row.period, row.value))
            self._size += 1

    def __len__(self) -> int:
        return self._size

    def lookup(self, attr: str, value: str, day: dt.date) -> int | None:
        """The security holding identifier ``value`` on ``day``."""
        found = {
            sid for period, sid in self._by_value.get((attr, value), ()) if period.contains(day)
        }
        if len(found) > 1:  # impossible under symbol_unique_in_time; never guess
            raise LookupError(
                f"{attr}={value} maps to several securities on {day}: {sorted(found)}"
            )
        return next(iter(found), None)

    def value_of(self, security_id: int, attr: str, day: dt.date) -> str | None:
        for period, value in self._by_security.get((security_id, attr), ()):
            if period.contains(day):
                return value
        return None

    def resolve_nse(
        self,
        *,
        trade_date: dt.date,
        isin: str | None = None,
        symbol: str | None = None,
        series: str | None = None,
    ) -> Resolution:
        if isin:
            security_id = self.lookup(Attr.ISIN, isin, trade_date)
            if security_id is None:
                return Resolution(None, miss=Miss.ISIN_UNKNOWN)
            agrees: bool | None = None
            if symbol:
                known = self.value_of(security_id, Attr.NSE_SYMBOL, trade_date)
                agrees = None if known is None else known == symbol
            return Resolution(security_id, Method.ISIN, symbol_agrees=agrees)
        if not symbol or not series:
            return Resolution(None, miss=Miss.NO_IDENTIFIER)
        security_id = self.lookup(Attr.NSE_SYMBOL, symbol, trade_date)
        if security_id is None:
            return Resolution(None, miss=Miss.SYMBOL_UNKNOWN)
        if self.value_of(security_id, Attr.NSE_SERIES, trade_date) != series:
            return Resolution(None, miss=Miss.SERIES_MISMATCH)
        return Resolution(security_id, Method.SYMBOL_SERIES)

    def resolve_bse(
        self, *, trade_date: dt.date, isin: str | None = None, scrip_code: str | None = None
    ) -> Resolution:
        """ISIN first, as for NSE; else the scrip code, which BSE never reuses lightly.

        There is no series check: a BSE group (A, B, T, ...) is a trading category that
        changes with surveillance, not part of the security's identity.
        """
        if isin:
            security_id = self.lookup(Attr.ISIN, isin, trade_date)
            if security_id is None:
                return Resolution(None, miss=Miss.ISIN_UNKNOWN)
            agrees: bool | None = None
            if scrip_code:
                known = self.value_of(security_id, Attr.BSE_SCRIP, trade_date)
                agrees = None if known is None else known == scrip_code
            return Resolution(security_id, Method.ISIN, symbol_agrees=agrees)
        if not scrip_code:
            return Resolution(None, miss=Miss.NO_IDENTIFIER)
        security_id = self.lookup(Attr.BSE_SCRIP, scrip_code, trade_date)
        if security_id is None:
            return Resolution(None, miss=Miss.SCRIP_UNKNOWN)
        return Resolution(security_id, Method.BSE_SCRIP)
