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


DELIVERY_HEADER = (
    "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, "
    "CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER"
)
NO_DELIVERY_SERIES = frozenset({"BZ"})  # synthetic choice: these rows carry "-" placeholders


def delivered_qty(t: Truth) -> int:
    """A deterministic delivered quantity between 20% and 100% of volume."""
    return max(1, t.volume * (20 + t.trades % 81) // 100)


def delivery_pct(t: Truth) -> Decimal:
    return (Decimal(delivered_qty(t)) * 100 / t.volume).quantize(Decimal("0.01"))


def vwap(t: Truth) -> Decimal:
    return (t.turnover / t.volume).quantize(Decimal("0.01"))


def delivery_line(day: dt.date, t: Truth) -> str:
    stamp = f"{day.day:02d}-{_MONTHS[day.month - 1].capitalize()}-{day.year}"
    has_delivery = t.series not in NO_DELIVERY_SERIES
    fields = [
        t.symbol, t.series, stamp, str(t.prev_close), str(t.open), str(t.high), str(t.low),
        str(t.last), str(t.close), str(vwap(t)), str(t.volume),
        str((t.turnover / 100000).quantize(Decimal("0.01"))), str(t.trades),
        str(delivered_qty(t)) if has_delivery else "-",
        str(delivery_pct(t)) if has_delivery else "-",
    ]  # fmt: skip
    return ", ".join(fields)  # the real file puts a space after every comma


def delivery_csv(day: dt.date, truths: list[Truth]) -> str:
    return "\n".join([DELIVERY_HEADER, *(delivery_line(day, t) for t in truths)]) + "\n"


# --- BSE (P1-08) -----------------------------------------------------------------------

BSE_LEGACY_HEADER = (
    "SC_CODE,SC_NAME,SC_GROUP,SC_TYPE,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,NO_TRADES,"
    "NO_OF_SHRS,NET_TURNOV,TDCLOINDI,ISIN_CODE,TRADING_DATE,FILLER2,FILLER3"
)
_BSE_GROUPS = {"EQ": "A", "BE": "T", "BZ": "Z", "SM": "M"}


def bse_group(t: Truth) -> str:
    return _BSE_GROUPS[t.series]


def bse_scrip_code(index: int) -> str:
    return str(500001 + index)


def bse_udiff_line(day: dt.date, t: Truth, *, scrip_code: str, source: str = "BSE") -> str:
    """The NSE line with BSE's exchange code, scrip code and group."""
    fields = udiff_line(day, t).split(",")
    fields[3], fields[5], fields[8] = source, scrip_code, bse_group(t)
    return ",".join(fields)


def bse_udiff_csv(day: dt.date, truths: list[Truth]) -> str:
    lines = [
        UDIFF_HEADER,
        *(bse_udiff_line(day, t, scrip_code=bse_scrip_code(i)) for i, t in enumerate(truths)),
    ]
    return "\n".join(lines) + "\n"


def bse_legacy_line(
    day: dt.date, t: Truth, *, scrip_code: str, isin: bool = True, date: bool = True
) -> str:
    fields = [
        scrip_code, f"{t.symbol} LTD.", bse_group(t), "Q", f"{t.open:.2f}", f"{t.high:.2f}",
        f"{t.low:.2f}", f"{t.close:.2f}", f"{t.last:.2f}", f"{t.prev_close:.2f}", str(t.trades),
        str(t.volume), f"{t.turnover:.2f}", "",
    ]  # fmt: skip
    if isin:
        fields.append(t.isin)
    if date:
        fields.append(f"{day.day:02d}-{_MONTHS[day.month - 1].capitalize()}-{day:%y}")
    return ",".join([*fields, "", ""])


def bse_legacy_csv(
    day: dt.date, truths: list[Truth], *, isin: bool = True, date: bool = True
) -> str:
    header = BSE_LEGACY_HEADER
    if not isin:
        header = header.replace("ISIN_CODE,", "")
    if not date:
        header = header.replace("TRADING_DATE,", "")
    lines = [
        header,
        *(
            bse_legacy_line(day, t, scrip_code=bse_scrip_code(i), isin=isin, date=date)
            for i, t in enumerate(truths)
        ),
    ]
    return "\n".join(lines) + "\n"
