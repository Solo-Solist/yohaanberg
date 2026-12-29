"""Synthetic F&O bhavcopy files for parser and contract-master tests.

Layouts are the exchange's (spec 02 s3.2); prices and volumes are made up. The Nifty lot
sizes and expiries around the November 2024 contract-size revision are the published ones:

- NSE circular 143/2024 (NSE/FAOP/64990, 2024-11-08): the revision applies to contracts
  introduced from trade date 2024-11-21, because 2024-11-20 became a trading holiday.
  https://nsearchives.nseindia.com/content/circulars/FAOP64990.pdf
- Lots and the expiry table (Nifty 25 -> 75; last weekly at 25 expires 2024-12-19, first at
  75 expires 2025-01-02; last monthly at 25 expires 2025-01-30, first at 75 expires
  2025-02-27; the quarterly expiring 2025-03-27 is revised at the end of 2024-12-26):
  https://zerodha.com/marketintel/bulletin/393605/revision-in-lot-size-of-index-derivative-contracts-from-november-20-2024
"""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from decimal import Decimal

from tests.unit.data.bhavcopy_fixtures import UDIFF_HEADER

FO_LEGACY_HEADER = (
    "INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,"
    "CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,"
)
FO_UDIFF_HEADER = UDIFF_HEADER  # one 34-column layout for every segment
CODES = {"FUTIDX": "IDF", "FUTSTK": "STF", "OPTIDX": "IDO", "OPTSTK": "STO"}
INSTRUMENT_TYPES = {code: name for name, code in CODES.items()}
_MONTHS = ("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC")


@dataclass(frozen=True)
class FoTruth:
    symbol: str
    instrument: str
    expiry: dt.date
    strike: Decimal | None
    option: str | None
    open: Decimal
    high: Decimal
    low: Decimal
    close: Decimal
    settle: Decimal
    underlying: Decimal
    contracts: int
    lot: int
    turnover: Decimal  # INR
    oi: int
    oi_change: int
    token: int

    @property
    def key(self) -> tuple[str, str, dt.date, Decimal | None, str | None]:
        return (self.symbol, self.instrument, self.expiry, self.strike, self.option)


def future(
    symbol: str, expiry: dt.date, lot: int, *, token: int, price: str = "24000.05"
) -> FoTruth:
    close = Decimal(price)
    contracts = 1000 + token
    return FoTruth(
        symbol=symbol,
        instrument="FUTIDX" if symbol in {"NIFTY", "BANKNIFTY"} else "FUTSTK",
        expiry=expiry,
        strike=None,
        option=None,
        open=close - 10,
        high=close + 25,
        low=close - 30,
        close=close,
        settle=close + Decimal("0.5"),
        underlying=close - 20,
        contracts=contracts,
        lot=lot,
        turnover=(close * contracts * lot).quantize(Decimal("0.01")),
        oi=50 * lot * (token + 1),
        oi_change=-lot * token,
        token=token,
    )


def option(
    symbol: str,
    expiry: dt.date,
    strike: str,
    kind: str,
    lot: int,
    *,
    token: int,
    price: str = "120.35",
) -> FoTruth:
    close = Decimal(price)
    contracts = 200 + token
    return FoTruth(
        symbol=symbol,
        instrument="OPTIDX" if symbol in {"NIFTY", "BANKNIFTY"} else "OPTSTK",
        expiry=expiry,
        strike=Decimal(strike),
        option=kind,
        open=max(Decimal("0.05"), close - 5),
        high=close + 15,
        low=max(Decimal("0.05"), close - 20),
        close=close,
        settle=close,
        underlying=Decimal("23980.05"),
        contracts=contracts,
        lot=lot,
        turnover=((Decimal(strike) + close) * contracts * lot).quantize(Decimal("0.01")),
        oi=10 * lot * (token + 1),
        oi_change=lot * token,
        token=token,
    )


def _dmy(day: dt.date) -> str:
    return f"{day.day:02d}-{_MONTHS[day.month - 1]}-{day.year}"


def fo_legacy_line(day: dt.date, t: FoTruth) -> str:
    fields = [
        t.instrument, t.symbol, _dmy(t.expiry),
        "0" if t.strike is None else str(t.strike), t.option or "XX",
        str(t.open), str(t.high), str(t.low), str(t.close), str(t.settle), str(t.contracts),
        str((t.turnover / 100000).quantize(Decimal("0.01"))), str(t.oi), str(t.oi_change),
        _dmy(day),
    ]  # fmt: skip
    return ",".join(fields) + ","


def fo_legacy_csv(day: dt.date, truths: list[FoTruth]) -> str:
    return "\n".join([FO_LEGACY_HEADER, *(fo_legacy_line(day, t) for t in truths)]) + "\n"


def fo_udiff_line(
    day: dt.date,
    t: FoTruth,
    *,
    volume_unit: str = "quantity",
    actual_expiry: dt.date | None = None,
    segment: str = "FO",
) -> str:
    iso = day.isoformat()
    volume = t.contracts * t.lot if volume_unit == "quantity" else t.contracts
    name = f"{t.symbol}{t.expiry:%y%b}".upper() + (
        "FUT" if t.strike is None else f"{t.strike.normalize():f}{t.option}"
    )
    fields = [
        iso, iso, segment, "NSE", CODES[t.instrument], str(t.token), "", t.symbol, "",
        t.expiry.isoformat(), (actual_expiry or t.expiry).isoformat(),
        "" if t.strike is None else f"{t.strike:.2f}", t.option or "", name,
        f"{t.open:.2f}", f"{t.high:.2f}", f"{t.low:.2f}", f"{t.close:.2f}", f"{t.close:.2f}",
        f"{t.open:.2f}", f"{t.underlying:.2f}", f"{t.settle:.2f}", str(t.oi), str(t.oi_change),
        str(volume), f"{t.turnover:.2f}", str(t.contracts // 3 + 1), "F1", str(t.lot),
        "", "", "", "", "",
    ]  # fmt: skip
    return ",".join(fields)


def fo_udiff_csv(day: dt.date, truths: list[FoTruth], *, volume_unit: str = "quantity") -> str:
    lines = [FO_UDIFF_HEADER, *(fo_udiff_line(day, t, volume_unit=volume_unit) for t in truths)]
    return "\n".join(lines) + "\n"


# --- the Nifty contract-size revision of November 2024 ---------------------------------

OLD_LOT, NEW_LOT = 25, 75
WEEKLY_OLD = dt.date(2024, 12, 19)  # last weekly expiry listed at 25
WEEKLY_NEW = dt.date(2025, 1, 2)  # first weekly expiry listed at 75
MONTHLY_NOV = dt.date(2024, 11, 28)
MONTHLY_DEC = dt.date(2024, 12, 26)
MONTHLY_JAN = dt.date(2025, 1, 30)  # last monthly at 25
MONTHLY_FEB = dt.date(2025, 2, 27)  # first monthly at 75
QUARTERLY_MAR = dt.date(2025, 3, 27)  # 25 until the end of 2024-12-26, then 75
REVISION_DAY = dt.date(2024, 12, 26)
BEFORE_REVISION = dt.date(2024, 11, 19)  # last session before the new contracts
FIRST_NEW_SESSION = dt.date(2024, 11, 21)  # 2024-11-20 was a trading holiday


def nifty_lot(expiry: dt.date, day: dt.date) -> int:
    """Published Nifty lot for a contract expiring on ``expiry`` as traded on ``day``."""
    if expiry == QUARTERLY_MAR:
        return OLD_LOT if day <= REVISION_DAY else NEW_LOT
    return NEW_LOT if expiry in {WEEKLY_NEW, MONTHLY_FEB} else OLD_LOT


def nifty_listed(day: dt.date) -> list[dt.date]:
    """Nifty expiries with at least one contract in the fixture file for ``day``."""
    expiries = [MONTHLY_NOV, WEEKLY_OLD, MONTHLY_DEC, MONTHLY_JAN, QUARTERLY_MAR]
    if day >= FIRST_NEW_SESSION:
        expiries += [WEEKLY_NEW, MONTHLY_FEB]
    return sorted(e for e in expiries if e >= day)


def nifty_day(day: dt.date) -> list[FoTruth]:
    """Futures on monthly expiries, a call and a put on every listed expiry."""
    weekly = {WEEKLY_OLD, WEEKLY_NEW}
    truths: list[FoTruth] = []
    for n, expiry in enumerate(nifty_listed(day)):
        lot = nifty_lot(expiry, day)
        base = 100 * (n + 1)
        if expiry not in weekly:
            truths.append(future("NIFTY", expiry, lot, token=base))
        truths.append(option("NIFTY", expiry, "24000", "CE", lot, token=base + 1))
        truths.append(option("NIFTY", expiry, "24000", "PE", lot, token=base + 2))
    return truths
