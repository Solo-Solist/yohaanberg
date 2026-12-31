"""The small daily files of NSE next to the bhavcopy, in the exchange's layouts (P4-03).

Every number is made up. The layouts are those of real files (ADR 0094).
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import NamedTuple

MCAP_HEADER = (
    "Trade Date,Symbol,Series,Security Name,Category,Last Trade Date,Face Value(Rs.),"
    "Issue Size,Close Price/Paid up value(Rs.),Market Cap(Rs.)"
)
HITS_HEADER = "SYMBOL,SERIES,SECURITY,HIGH/LOW"
ACTIONS_HEADER = (
    "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE"
)
PRICES_HEADER = (
    "MKT,SERIES,SYMBOL,SECURITY,PREV_CL_PR,OPEN_PRICE,HIGH_PRICE,LOW_PRICE,CLOSE_PRICE,"
    "NET_TRDVAL,NET_TRDQTY,IND_SEC,CORP_IND,TRADES,HI_52_WK,LO_52_WK"
)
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


class Action(NamedTuple):
    symbol: str
    purpose: str
    ex_date: dt.date | None
    series: Sequence[str] = ("EQ",)  # one line for each
    record_date: dt.date | None = None


def _file(header: str, lines: Iterable[str]) -> str:
    return "\n".join([header, *lines]) + "\n"


def market_cap_csv(day: dt.date, shares: Sequence[Share]) -> str:
    stamp = f"{day:%d %b %Y}"
    lines = [
        f"{stamp},{s.symbol},{s.series},{s.symbol} Limited,Listed,{stamp},{s.face_value},"
        f"{s.shares},{s.close},{s.shares * s.close}"
        for s in shares
    ]
    whole = sum((s.shares * s.close for s in shares), Decimal(0))
    totals = [f"{stamp},{name},,,,,,,,{whole}" for name in ("Listed", "Permitted", "Total")]
    return _file(MCAP_HEADER, [*lines, *totals])


def band_hits_csv(hits: Iterable[tuple[str, str, str]]) -> str:
    return _file(HITS_HEADER, (f"{a},{b},{a} Limited,{side}" for a, b, side in hits))


def actions_csv(day: dt.date, actions: Iterable[Action]) -> str:
    """The interest of a bond is always among them."""

    def of(date: dt.date | None) -> str:
        return "" if date is None else f"{date:{'%Y-%m-%d' if day.year > 2025 else '%d/%m/%Y'}}"

    bond = Action("BOND", "INTEREST PAYMENT", day, ["N1"])
    return _file(
        ACTIONS_HEADER,
        (
            f"{series},{a.symbol},{a.symbol} Limited,{of(a.record_date)},,,{of(a.ex_date)},,,"
            f"{a.purpose}"
            for a in (bond, *actions)
            for series in a.series
        ),
    )


def levels_of(close: float) -> str:
    """Open, high, low and close of an index."""
    return ",".join(f"{close * k:.2f}" for k in (0.999, 1.01, 0.98, 1))


def prices_csv(shares: Sequence[Share], levels: Mapping[str, float]) -> str:
    """The indices, which have neither series nor symbol, among the shares."""
    lines = [
        f"N,{s.series},{s.symbol},{s.symbol} LIMITED,{s.close},{s.close},{s.close},{s.close},"
        f"{s.close},100000.00,1000,Y,,10,{s.close},{s.close}"
        for s in shares
    ]
    lines += [
        f"Y,,,{name},{close:.2f},{levels_of(close)},187502500000.00,250000000,Y,,,{close:.2f},"
        f"{close:.2f}"
        for name, close in levels.items()
    ]
    return _file(PRICES_HEADER, lines)


def bundle(files: Mapping[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in files.items():
            archive.writestr(zipfile.ZipInfo(name, date_time=(2026, 6, 1, 18, 0, 0)), text)
    return buffer.getvalue()


def pr_bundle(
    day: dt.date,
    shares: Sequence[Share],
    hits: Iterable[tuple[str, str, str]] = (),
    actions: Iterable[Action] = (),
    levels: Mapping[str, float] | None = None,
) -> bytes:
    """Without ``shares`` it has no market values, as in the years before 2023."""
    files = {
        **({"mcap": market_cap_csv(day, shares)} if shares else {}),
        "bh": band_hits_csv(hits),
        "bc": actions_csv(day, actions),
        "pd": prices_csv(shares, levels or {}),
    }
    named = {f"{name}{day:%d%m%Y}.csv": text for name, text in files.items()}
    return bundle({"Readme.txt": "made up", **named})


def index_closes_csv(day: dt.date, closes: Mapping[str, float]) -> str:
    """Levels; an index named VIX has neither turnover nor ratios, as on the real page."""
    lines = []
    for name, close in closes.items():
        rest = "-,-,-,-,-" if "VIX" in name else "250000000,18750.25,22.5,3.61,1.21"
        lines.append(f"{name},{day:%d-%m-%Y},{levels_of(close)},10,.05,{rest}")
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
