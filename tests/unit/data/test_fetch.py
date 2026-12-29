from __future__ import annotations

import datetime as dt
import io
import random
import zipfile
from collections.abc import Callable
from pathlib import Path

import httpx2 as httpx
import pytest

from bt.common.timeutil import UTC, FixedClock
from bt.data.connectors.config import load_sources
from bt.data.connectors.fetch import FetchResult, FetchStatus, fetch_to_raw
from bt.data.connectors.http import CircuitOpenError, HttpxTransport, PoliteClient
from bt.data.store.raw import LocalBackend, LocalCatalog, RawStore
from tests.conftest import CONFIG_DIR

NOW = dt.datetime(2024, 7, 8, 13, 0, tzinfo=UTC)
D0 = dt.date(2024, 7, 8)
CONFIG = load_sources(CONFIG_DIR)
Handler = Callable[[httpx.Request], httpx.Response]


def zipped(text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(zipfile.ZipInfo("file.csv", date_time=(2024, 7, 8, 18, 0, 0)), text)
    return buffer.getvalue()


class Rig:
    def __init__(self, tmp_path: Path, handler: Handler) -> None:
        self.requests: list[str] = []

        def record(request: httpx.Request) -> httpx.Response:
            self.requests.append(str(request.url))
            return handler(request)

        self.catalog = LocalCatalog(tmp_path)
        self.store = RawStore(LocalBackend(tmp_path), self.catalog)
        self.client = PoliteClient(
            CONFIG,
            transport_factory=lambda n, c: HttpxTransport(httpx.MockTransport(record)),
            monotonic=lambda: 0.0,
            sleep=lambda s: None,
            rng=random.Random(1),
        )

    def fetch(self, day: dt.date = D0, *, refetch: bool = False) -> FetchResult:
        return fetch_to_raw(
            self.client,
            self.store,
            CONFIG,
            source="NSE_CM_UDIFF",
            business_date=day,
            refetch=refetch,
            clock=FixedClock(NOW),
        )

    def outcomes(self) -> list[str]:
        return [e["outcome"] for e in self.catalog.read_fetch_log(NOW.date())]


def test_fetch_stores_once_and_then_serves_from_raw(tmp_path: Path) -> None:
    body = zipped("TradDt\n2024-07-08\n")
    rig = Rig(
        tmp_path,
        lambda r: httpx.Response(
            200, content=body, headers={"Last-Modified": "Mon, 08 Jul 2024 12:35:10 GMT"}
        ),
    )
    first = rig.fetch()
    second = rig.fetch()

    assert first.status is FetchStatus.STORED
    doc = first.document
    assert doc.business_date == D0
    assert doc.fetched_at == NOW
    assert doc.published_at == dt.datetime(2024, 7, 8, 12, 35, 10, tzinfo=UTC)
    assert doc.url.endswith("/content/cm/BhavCopy_NSE_CM_0_0_0_20240708_F_0000.csv.zip")
    assert rig.store.read(doc) == body
    assert second.status is FetchStatus.CACHED
    assert second.document == doc
    assert len(rig.requests) == 1  # nothing is fetched twice
    assert rig.outcomes() == ["STORED"]


def test_refetch_reports_unchanged_or_a_reissued_file(tmp_path: Path) -> None:
    bodies = [zipped("v1"), zipped("v1"), zipped("v2 corrected")]
    rig = Rig(tmp_path, lambda r: httpx.Response(200, content=bodies.pop(0)))

    assert rig.fetch().status is FetchStatus.STORED
    assert rig.fetch(refetch=True).status is FetchStatus.UNCHANGED
    reissued = rig.fetch(refetch=True)
    assert reissued.status is FetchStatus.STORED
    assert len(rig.store.find_by_date("NSE_CM_UDIFF", D0)) == 2
    assert rig.outcomes() == ["STORED", "DUPLICATE", "STORED"]


def test_stale_copy_served_for_a_holiday_is_detected(tmp_path: Path) -> None:
    body = zipped("TradDt\n2024-07-08\n")
    rig = Rig(tmp_path, lambda r: httpx.Response(200, content=body))
    rig.fetch(D0)

    holiday = rig.fetch(dt.date(2024, 7, 9))

    assert holiday.status is FetchStatus.STALE_COPY
    assert holiday.detail == "same bytes as 2024-07-08"
    assert rig.store.find_by_date("NSE_CM_UDIFF", dt.date(2024, 7, 9)) == []


@pytest.mark.parametrize(
    ("response", "status", "outcome", "detail"),
    [
        (httpx.Response(404), FetchStatus.NOT_FOUND, "NOT_FOUND", None),
        (httpx.Response(204), FetchStatus.REJECTED, "REJECTED", "HTTP 204"),
        (httpx.Response(200, content=b""), FetchStatus.REJECTED, "REJECTED", "empty body"),
        (
            httpx.Response(200, content=b"\n <!DOCTYPE html><html>Access Denied</html>"),
            FetchStatus.REJECTED,
            "REJECTED",
            "markup instead of the file",
        ),
        (
            httpx.Response(200, content=b"SYMBOL,SERIES\n"),
            FetchStatus.REJECTED,
            "REJECTED",
            "not a zip archive",
        ),
    ],
)
def test_responses_that_are_not_the_file_are_logged_not_stored(
    tmp_path: Path, response: httpx.Response, status: FetchStatus, outcome: str, detail: str | None
) -> None:
    rig = Rig(tmp_path, lambda r: response)
    result = rig.fetch()
    assert result.status is status
    assert result.detail == detail
    assert result.document is None
    assert rig.outcomes() == [outcome]
    assert rig.store.find_by_date("NSE_CM_UDIFF", D0) == []
    assert not list(tmp_path.glob("NSE_CM_UDIFF/**/*"))


def test_client_failure_is_logged_and_raised(tmp_path: Path) -> None:
    rig = Rig(tmp_path, lambda r: httpx.Response(403))
    with pytest.raises(CircuitOpenError):
        rig.fetch()
    (entry,) = rig.catalog.read_fetch_log(NOW.date())
    assert entry["outcome"] == "ERROR"
    assert entry["detail"].startswith("CircuitOpenError")
    assert entry["http_status"] is None


def test_dates_outside_the_configured_range_are_never_requested(tmp_path: Path) -> None:
    rig = Rig(tmp_path, lambda r: httpx.Response(200, content=zipped("stale copy")))
    before_udiff = rig.fetch(dt.date(2023, 12, 29))
    assert before_udiff.status is FetchStatus.OUT_OF_RANGE
    assert before_udiff.detail == "NSE_CM_UDIFF covers 2024-01-02 to ..."
    assert before_udiff.document is None

    after_legacy = fetch_to_raw(
        rig.client, rig.store, CONFIG, source="NSE_CM_LEGACY", business_date=dt.date(2024, 7, 8)
    )
    assert after_legacy.status is FetchStatus.OUT_OF_RANGE
    assert rig.requests == []
    assert rig.outcomes() == []
    assert not list(tmp_path.glob("NSE_CM_*/**/*"))
