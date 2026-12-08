"""Synthetic CM bhavcopy files for parser tests.

The headers and layouts are the exchange's (spec 02 s3.1); every symbol, ISIN and number
is made up. Real files cannot be fetched from CI, so the 20-real-day reconciliation of
P1-04 runs with ``python -m bt.jobs.check_cm_bhavcopy`` from an Indian IP.
"""

from __future__ import annotations

import datetime as dt
import io
import random
import zipfile
from dataclasses import dataclass, replace
from decimal import Decimal

LEGACY_HEADER = (
    "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,"
    "TOTALTRADES,ISIN,"
)
UDIFF_HEADER = (
    "TradDt,BizDt,Sgmt,Src,FinInstrmTp,FinInstrmId,ISIN,TckrSymb,SctySrs,XpryDt,"
    "FininstrmActlXpryDt,StrkPric,OptnTp,FinInstrmNm,OpnPric,HghPric,LwPric,ClsPric,LastPric,"
    "PrvsClsgPric,UndrlygPric,SttlmPric,OpnIntrst,ChngInOpnIntrst,TtlTradgVol,TtlTrfVal,"
    "TtlNbOfTxsExctd,SsnId,NewBrdLotQty,Rmks,Rsvd1,Rsvd2,Rsvd3,Rsvd4"
)
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


@dataclass(frozen=True)
class Truth:
    symbol: str
    series: str
    isin: str
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    last: Decimal
    prev_close: Decimal
    volume: int
    turnover: Decimal
    trades: int


def make_isin(body: str) -> str:
    """Append the ISO 6166 check digit to an 11-character body."""
    assert len(body) == 11
    for digit in "0123456789":
        candidate = body + digit
        digits = "".join(str(int(ch, 36)) for ch in candidate)
        total = 0
        for position, ch in enumerate(reversed(digits)):
            n = int(ch) * (2 if position % 2 else 1)
            total += n - 9 if n > 9 else n
        if total % 10 == 0:
            return candidate
    raise AssertionError("unreachable")


def _money(rng: random.Random, low: float, high: float) -> Decimal:
    return Decimal(round(rng.uniform(low, high) * 20)) / 20  # 0.05 tick


def synthetic_day(seed: int, count: int) -> list[Truth]:
    rng = random.Random(seed)
    rows: list[Truth] = []
    for i in range(count):
        prev_close = _money(rng, 5, 5000)
        open_ = _money(rng, float(prev_close) * 0.97, float(prev_close) * 1.03)
        close = _money(rng, float(open_) * 0.97, float(open_) * 1.03)
        high = max(open_, close) + _money(rng, 0, 5)
        low = max(Decimal("0.05"), min(open_, close) - _money(rng, 0, 5))
        volume = rng.randint(1, 5_000_000)
        rows.append(
            Truth(
                symbol=f"SYN{i:04d}",
                series=rng.choice(["EQ", "EQ", "EQ", "BE", "BZ", "SM"]),
                isin=make_isin(f"INE{i:04d}Z0101"[:11]),
                open=open_,
                high=high,
                low=low,
                close=close,
                last=close,
                prev_close=prev_close,
                volume=volume,
                turnover=(Decimal(volume) * (high + low) / 2).quantize(Decimal("0.01")),
                trades=rng.randint(1, 200_000),
            )
        )
    return rows


def next_day(previous: list[Truth], seed: int) -> list[Truth]:
    """A following session: previous close carries over, prices move a little."""
    rng = random.Random(seed)
    out: list[Truth] = []
    for row in previous:
        close = max(Decimal("0.05"), row.close + _money(rng, -3, 3))
        out.append(
            replace(
                row,
                prev_close=row.close,
                open=row.close,
                high=max(row.close, close),
                low=min(row.close, close),
                close=close,
                last=close,
            )
        )
    return out


def legacy_line(day: dt.date, t: Truth, *, isin: bool = True, trades: bool = True) -> str:
    stamp = f"{day.day:02d}-{_MONTHS[day.month - 1]}-{day.year}"
    fields = [
        t.symbol, t.series, str(t.open), str(t.high), str(t.low), str(t.close), str(t.last),
        str(t.prev_close), str(t.volume), str(t.turnover), stamp,
    ]  # fmt: skip
    if trades:
        fields.append(str(t.trades))
    if isin:
        fields.append(t.isin)
    return ",".join(fields) + ","


def legacy_csv(day: dt.date, truths: list[Truth], *, isin: bool = True, trades: bool = True) -> str:
    header = LEGACY_HEADER
    if not isin:
        header = header.replace("ISIN,", "")
    if not trades:
        header = header.replace("TOTALTRADES,", "")
    lines = [header, *(legacy_line(day, t, isin=isin, trades=trades) for t in truths)]
    return "\n".join(lines) + "\n"


def udiff_line(day: dt.date, t: Truth, *, token: int = 1, segment: str = "CM") -> str:
    iso = day.isoformat()
    fields = [
        iso, iso, segment, "NSE", "STK", str(token), t.isin, t.symbol, t.series, "", "", "", "",
        f"{t.symbol} LIMITED", f"{t.open:.2f}", f"{t.high:.2f}", f"{t.low:.2f}", f"{t.close:.2f}",
        f"{t.last:.2f}", f"{t.prev_close:.2f}", "", f"{t.close:.2f}", "", "", str(t.volume),
        f"{t.turnover:.2f}", str(t.trades), "F1", "1", "", "", "", "", "",
    ]  # fmt: skip
    return ",".join(fields)


def udiff_csv(day: dt.date, truths: list[Truth]) -> str:
    lines = [UDIFF_HEADER, *(udiff_line(day, t, token=i + 1) for i, t in enumerate(truths))]
    return "\n".join(lines) + "\n"


def zipped(name: str, text: str | bytes) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo(name, date_time=(2024, 7, 8, 18, 0, 0)), text)
    return buffer.getvalue()
