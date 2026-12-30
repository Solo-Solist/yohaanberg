"""The small daily files of NSE next to the bhavcopy, in the exchange's layouts (P4-03).

Every number is made up. The layouts are as well known as ADR 0066 says; no real file was
at hand.
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal

MCAP_HEADER = (
    "Trade Date,Symbol,Series,Security Name,Category,Last Trade Date,Face Value(Rs.),"
    "Issue Size,Close Price/Paid up value(Rs.),Market Cap(Rs.)"
)
HITS_HEADER = "SYMBOL,SERIES,SECURITY,HIGH/LOW,INDEX FLAG"
INDEX_HEADER = (
    "Index Name,Index Date,Open Index Value,High Index Value,Low Index Value,"
    "Closing Index Value,Points Change,Change(%),Volume,Turnover (Rs. Cr.),P/E,P/B,Div Yield"
)
MEMBERS_HEADER = "Company Name,Industry,Symbol,Series,ISIN Code"
BANDS_HEADER = "Symbol,Series,Security Name,Band,Remarks"
SURVEILLANCE_HEADER = (
    "ScripCode,Symbol,NSE Exclusive,Status,Series,GSM,"
    "Long_Term_Additional_Surveillance_Measure (Long Term ASM),Unsolicited_SMS,"
    "Insolvency_Resolution_Process(IRP),"
    "Short_Term_Additional_Surveillance_Measure (Short Term ASM),Default,ICA,Filler4,Filler5,"
    "Pledge,Add-on_PB,Total Pledge,Social Media Platforms,ESM,Loss making,Filler31"
)


@dataclass(frozen=True)
class Share:
    symbol: str
    series: str
    close: Decimal
    shares: int = 100_000_000
    face_value: str = "10"


def _file(header: str, lines: Iterable[str]) -> str:
    return "\n".join([header, *lines]) + "\n"


def market_cap_csv(day: dt.date, shares: Sequence[Share]) -> str:
    stamp = f"{day:%d %b %Y}"
    return _file(
        MCAP_HEADER,
        (
            f"{stamp},{s.symbol},{s.series},{s.symbol} Limited,Listed,{stamp},{s.face_value},"
            f"{s.shares},{s.close},{s.shares * s.close}"
            for s in shares
        ),
    )


def band_hits_csv(hits: Iterable[tuple[str, str, str]]) -> str:
    return _file(HITS_HEADER, (f"{a},{b},{a} Limited,{side},N" for a, b, side in hits))


def bundle(files: Mapping[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 6, 1, 18, 0, 0)), text)
    return buffer.getvalue()


def pr_bundle(
    day: dt.date, shares: Sequence[Share], hits: Iterable[tuple[str, str, str]] = ()
) -> bytes:
    return bundle(
        {
            "Readme.txt": "made up",
            f"mcap{day:%d%m%Y}.csv": market_cap_csv(day, shares),
            f"bh{day:%d%m%Y}.csv": band_hits_csv(hits),
        }
    )


def index_closes_csv(day: dt.date, closes: Mapping[str, float]) -> str:
    """Levels; an index named VIX has neither turnover nor ratios, as on the real page."""
    lines = []
    for name, close in closes.items():
        rest = "-,-,-,-,-" if "VIX" in name else "250000000,18750.25,22.5,3.61,1.21"
        levels = ",".join(f"{close * k:.2f}" for k in (0.999, 1.01, 0.98, 1))
        lines.append(f"{name},{day:%d-%m-%Y},{levels},10,.05,{rest}")
    return _file(INDEX_HEADER, lines)


def members_csv(rows: Iterable[tuple[str, str, str]]) -> str:
    """Rows are ``(symbol, industry, isin)``."""
    return _file(
        MEMBERS_HEADER,
        (f'"{a} Works, Limited",{industry},{a},EQ,{isin}' for a, industry, isin in rows),
    )


def bands_csv(rows: Iterable[tuple[str, str, str]]) -> str:
    """Rows are ``(symbol, series, band)``, the band in percent or ``No Band``."""
    return _file(BANDS_HEADER, (f"{a},{b},{a} Limited,{band}," for a, b, band in rows))


def surveillance_csv(
    rows: Iterable[tuple[str, str]], stages: Mapping[str, Mapping[str, int]] | None = None
) -> str:
    """Rows are ``(symbol, series)``; ``stages`` gives those that are under a measure, by
    the names ``gsm``, ``asm_long``, ``asm_short`` and ``esm``."""
    lines = []
    for code, (symbol, series) in enumerate(rows, start=1):
        has = (stages or {}).get(symbol, {})
        cells = [str(code), symbol, "N", "A", series, *["100"] * 15, ""]
        for name, column in (("gsm", 5), ("asm_long", 6), ("asm_short", 9), ("esm", 18)):
            cells[column] = str(has.get(name, 100))
        lines.append(",".join(cells))
    return _file(SURVEILLANCE_HEADER, lines)


def fo_ban_csv(session: dt.date, symbols: Sequence[str]) -> str:
    title = f"Securities in Ban For Trade Date {session:%d-%b-%Y}".upper()
    if not symbols:
        return title + ": NIL\n"
    return "\n".join([title + ":", *(f"{i},{s}" for i, s in enumerate(symbols, start=1))]) + "\n"
