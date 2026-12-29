"""Corporate-action feed documents and an in-memory store for tests.

The GENSOL record is the one quoted in spec 02 s3.3. The KOTAKBANK and RELIANCE records
carry the published dates (see the constants); their subject wording follows the NSE
pattern and is not copied from a real response, which cannot be fetched from CI.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import replace
from typing import Any

from bt.common.timeutil import UTC
from bt.data.corpactions.store import CaRecord, CorporateActionError, StoredCa
from bt.data.master.identifiers import IdentifierIndex
from bt.data.master.timeline import AttrRow, Period

GENSOL = {
    "symbol": "GENSOL", "series": "EQ", "ind": "-", "faceVal": "10", "subject": "Bonus 2:1",
    "exDate": "17-Oct-2023", "recDate": "17-Oct-2023", "bcStartDate": "-", "bcEndDate": "-",
    "ndStartDate": "-", "comp": "Gensol Engineering Limited", "isin": "INE06H201014",
    "ndEndDate": "-", "caBroadcastDate": None,
}  # fmt: skip
GENSOL_EX = dt.date(2023, 10, 17)

# NSE circular 0036/2026: sub-division Rs 5 -> Re 1, new ISIN from the ex-date 2026-01-14.
# https://nsearchives.nseindia.com/content/circulars/CML72216.pdf
KOTAK_OLD_ISIN, KOTAK_NEW_ISIN = "INE237A01028", "INE237A01036"
KOTAK_EX = dt.date(2026, 1, 14)
KOTAK_SPLIT = "Face Value Split (Sub-Division) - From Rs 5/- Per Share To Re 1/- Per Share"

# Reliance / Jio Financial Services: record date 2023-07-20, special pre-open that morning.
RIL_ISIN = "INE002A01018"
RIL_EX = dt.date(2023, 7, 20)

SID_GENSOL, SID_KOTAK, SID_RIL, SID_INFY = 101, 102, 103, 104
LISTED = dt.datetime(2010, 1, 1, tzinfo=UTC)


def nse_record(
    symbol: str,
    isin: str | None,
    subject: str,
    ex_date: dt.date | None,
    *,
    record_date: dt.date | None = None,
    face_value: str = "10",
    series: str = "EQ",
    broadcast: str | None = None,
) -> dict[str, Any]:
    def fmt(day: dt.date | None) -> str:
        return "-" if day is None else day.strftime("%d-%b-%Y")

    return {
        "symbol": symbol, "series": series, "ind": "-", "faceVal": face_value,
        "subject": subject, "exDate": fmt(ex_date), "recDate": fmt(record_date or ex_date),
        "bcStartDate": "-", "bcEndDate": "-", "ndStartDate": "-", "comp": f"{symbol} Limited",
        "isin": isin, "ndEndDate": "-", "caBroadcastDate": broadcast,
    }  # fmt: skip


def bse_record(
    scrip_code: int | str,
    short_name: str,
    purpose: str,
    ex_date: dt.date,
    *,
    record_date: dt.date | None = None,
) -> dict[str, Any]:
    def fmt(day: dt.date) -> str:
        return day.strftime("%d %b %Y")

    return {
        "scrip_code": scrip_code, "short_name": short_name, "Ex_date": fmt(ex_date),
        "Purpose": purpose, "RD_Date": fmt(record_date or ex_date), "BCRD_FROM": "",
        "BCRD_TO": "", "ND_START_DATE": fmt(ex_date - dt.timedelta(days=7)),
        "ND_END_DATE": fmt(ex_date), "payment_date": "", "exdate": ex_date.strftime("%Y%m%d"),
        "long_name": f"{short_name} Ltd.",
    }  # fmt: skip


def doc(records: list[Any]) -> bytes:
    return json.dumps(records).encode()


def master_index() -> IdentifierIndex:
    """Four securities; Kotak's ISIN changes on its split ex-date."""
    start = Period(dt.date(2010, 1, 1))
    rows = [
        AttrRow(SID_KOTAK, "ISIN", KOTAK_OLD_ISIN, Period(dt.date(2010, 1, 1), KOTAK_EX), LISTED),
        AttrRow(SID_KOTAK, "ISIN", KOTAK_NEW_ISIN, Period(KOTAK_EX), LISTED),
    ]
    listed = (
        (SID_GENSOL, "INE06H201014", "GENSOL", "542851"),
        (SID_KOTAK, None, "KOTAKBANK", "500247"),
        (SID_RIL, RIL_ISIN, "RELIANCE", "500325"),
        (SID_INFY, "INE009A01021", "INFY", "500209"),
    )
    for sid, isin, symbol, scrip in listed:
        if isin is not None:
            rows.append(AttrRow(sid, "ISIN", isin, start, LISTED))
        rows += [
            AttrRow(sid, "NSE_SYMBOL", symbol, start, LISTED),
            AttrRow(sid, "NSE_SERIES", "EQ", start, LISTED),
            AttrRow(sid, "BSE_SCRIP", scrip, start, LISTED),
        ]
    return IdentifierIndex(rows)


class MemoryStore:
    """The store's write rules without a database."""

    def __init__(self) -> None:
        self.versions: list[StoredCa] = []
        self._next_id = 1
        self._tick = 0

    def _now(self) -> dt.datetime:
        self._tick += 1
        return dt.datetime(2030, 1, 1, tzinfo=UTC) + dt.timedelta(seconds=self._tick)

    def current(
        self,
        security_id: int | None = None,
        *,
        ex_from: dt.date | None = None,
        ex_to: dt.date | None = None,
    ) -> list[StoredCa]:
        return [
            ca
            for ca in self.versions
            if ca.superseded_at is None
            and (security_id is None or ca.record.security_id == security_id)
            and (ex_from is None or ca.record.ex_date >= ex_from)
            and (ex_to is None or ca.record.ex_date <= ex_to)
        ]

    def _check_key(self, record: CaRecord, ca_id: int | None) -> None:
        if record.factor_status == "rejected":
            return
        for ca in self.current(record.security_id):
            clash = ca.record.key == record.key and ca.record.factor_status != "rejected"
            if clash and ca.ca_id != ca_id:
                raise CorporateActionError(f"a live action already exists for {record.key}")

    def insert(self, record: CaRecord) -> StoredCa:
        self._check_key(record, None)
        stored = StoredCa(self._next_id, 1, record, self._now(), None)
        self._next_id += 1
        self.versions.append(stored)
        return stored

    def revise(self, ca_id: int, record: CaRecord) -> StoredCa:
        self._check_key(record, ca_id)
        stamp = self._now()
        for i, ca in enumerate(self.versions):
            if ca.ca_id == ca_id and ca.superseded_at is None:
                self.versions[i] = replace(ca, superseded_at=stamp)
                stored = StoredCa(ca_id, ca.version + 1, record, stamp, None)
                self.versions.append(stored)
                return stored
        raise CorporateActionError(f"no current version of corporate action {ca_id}")

    def history(self, ca_id: int) -> list[StoredCa]:
        return sorted((ca for ca in self.versions if ca.ca_id == ca_id), key=lambda c: c.version)
