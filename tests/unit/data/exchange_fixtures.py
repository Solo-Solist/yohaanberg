"""A made-up NSE that answers the evening run: every file of a session by its address (P4-03).

``Exchange.publish`` puts all files of one session there, consistent with each other. A test
then changes or removes what it is about. An address without a file answers 404.
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal as D
from typing import Any

import httpx2 as httpx

from bt.data.connectors.config import SourcesConfig, load_sources
from bt.data.connectors.http import HttpxTransport, PoliteClient
from tests.conftest import CONFIG_DIR
from tests.unit.data.bhavcopy_fixtures import Truth, delivery_csv, make_isin, udiff_csv, zipped
from tests.unit.data.fo_fixtures import FoTruth, fo_udiff_csv, future
from tests.unit.data.nse_fixtures import (
    Action,
    Share,
    bands_csv,
    fo_ban_csv,
    index_closes_csv,
    members_csv,
    pr_bundle,
    surveillance_csv,
)

SOURCES = load_sources(CONFIG_DIR)
LEVELS = {"Nifty 50": 24000.0, "Nifty 500": 22000.0, "India VIX": 14.5, "Nifty Bank": 52000.0}


def trade(
    symbol: str, close: str, prev: str | None = None, first: str | None = None, **more: Any
) -> Truth:
    """One share for one session, traded between its ``first`` price (that of the previous
    close when not given) and the close."""
    last, before = D(close), D(prev or close)
    begin = D(first) if first else before
    more = {"series": "EQ", "volume": 1000, "trades": 10, "isin": isin(symbol), **more}
    return Truth(
        symbol=symbol,
        open=begin,
        high=max(last, begin),
        low=min(last, begin),
        close=last,
        last=last,
        prev_close=before,
        turnover=last * more["volume"],
        **more,
    )


def isin(symbol: str, kind: str = "01", serial: str = "01") -> str:
    """The number of a share, always the same for the same symbol."""
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    pick = random.Random(symbol)
    issuer = f"{pick.randrange(1000):03d}{pick.choice(letters)}"
    return make_isin(f"INE{issuer}{kind}{serial}")


@dataclass
class Exchange:
    sources: SourcesConfig = SOURCES
    files: dict[str, bytes] = field(default_factory=dict)
    status: dict[str, int] = field(default_factory=dict)  # by the start of the address
    modified: dict[str, str] = field(default_factory=dict)  # Last-Modified, by the address
    asked: list[str] = field(default_factory=list)

    def put(self, source: str, day: dt.date, content: bytes | str) -> None:
        data = content.encode() if isinstance(content, str) else content
        self.files[self.sources.url_for(source, day)[1]] = data

    def drop(self, source: str, day: dt.date) -> bytes:
        return self.files.pop(self.sources.url_for(source, day)[1])

    def hold(self, day: dt.date, following: dt.date) -> dict[str, bytes]:
        """The files of ``day`` that come at night, taken away. Put them back with
        ``files.update``."""
        days = dict.fromkeys(("NSE_INDEX_CLOSE", "NSE_SEC_BHAVDATA", "NSE_FO_UDIFF"), day)
        held = [self.sources.url_for(*one)[1] for one in {**days, "NSE_FO_BAN": following}.items()]
        return {address: self.files.pop(address) for address in held}

    def publish(
        self,
        day: dt.date,
        following: dt.date,
        shares: Sequence[Truth],
        *,
        members: Iterable[str] = (),
        futures: Sequence[FoTruth] | None = None,
        levels: Mapping[str, float] = LEVELS,
        hits: Iterable[tuple[str, str, str]] = (("ELSEWHERE", "BE", "H"),),
        actions: Iterable[Action] = (),
        bands: Mapping[str, str] | None = None,
        stages: Mapping[str, Mapping[str, int]] | None = None,
        banned: Sequence[str] = (),
        sizes: Sequence[Share] | None = None,
        industry: Mapping[str, str] | None = None,
    ) -> None:
        """Every file of the evening of ``day``. ``members`` are symbols; ``bands`` are in
        percent, 20 when not given; ``industry`` is Banks when not given. With ``sizes=[]`` the
        bundle has no market values."""
        main = [t for t in shares if t.series in ("EQ", "BE", "BZ")]
        if futures is None:
            expiry = dt.date(2026, 7, 28)
            futures = [replace(future("NIFTY", expiry, 75, token=1), oi_change=0)] + [
                replace(future(t.symbol, expiry, 100, token=2 + i, price=str(t.close)),
                        underlying=t.close, oi_change=0)
                for i, t in enumerate(main[:2])
            ]  # fmt: skip
        self.put("NSE_CM_UDIFF", day, zipped("cm.csv", udiff_csv(day, list(shares))))
        self.put("NSE_SEC_BHAVDATA", day, delivery_csv(day, list(shares)))
        self.put("NSE_FO_UDIFF", day, zipped("fo.csv", fo_udiff_csv(day, list(futures))))
        self.put("NSE_INDEX_CLOSE", day, index_closes_csv(day, levels))
        if sizes is None:
            sizes = [Share(t.symbol, t.series, t.close) for t in main]
        self.put("NSE_PR_BUNDLE", day, pr_bundle(day, sizes, hits, actions, levels))
        rows = [(t.symbol, t.series, (bands or {}).get(t.symbol, "20")) for t in main]
        self.put("NSE_PRICE_BANDS", day, bands_csv(rows))
        self.put("NSE_SURVEILLANCE", day, surveillance_csv(
            [(t.symbol, t.series) for t in main], stages
        ))  # fmt: skip
        self.put("NSE_FO_BAN", following, fo_ban_csv(following, banned))
        numbers = {t.symbol: t.isin for t in main}
        listed = [
            (name, (industry or {}).get(name, "Banks"), numbers.get(name) or isin(name))
            for name in members
        ]
        self.put("NSE_MEMBERS_500", day, members_csv(listed))
        self.put("NSE_MEMBERS_ALL", day, members_csv(listed))

    def answer(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        self.asked.append(path)
        for start, status in self.status.items():
            if path.startswith(start):
                return httpx.Response(status)
        if path in self.files:
            headers = {"Last-Modified": self.modified[path]} if path in self.modified else {}
            return httpx.Response(200, content=self.files[path], headers=headers)
        return httpx.Response(200 if path == "/" else 404, content=b"<html></html>")

    def client(self, _: SourcesConfig | None = None) -> PoliteClient:
        return PoliteClient(
            self.sources,
            transport_factory=lambda name, host: HttpxTransport(httpx.MockTransport(self.answer)),
            monotonic=lambda: 0.0,
            sleep=lambda seconds: None,
            rng=random.Random(1),
        )
