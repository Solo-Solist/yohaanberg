"""Fetch a configured source for one business date into the RAW store (P1-01 + P1-02).

Nothing is fetched twice: a ``(source, business_date)`` already in RAW is returned from
the catalog unless ``refetch`` is set (used to detect a file the exchange re-issued).
Every attempt lands in the fetch log, including 404s and failures.
"""

from __future__ import annotations

import datetime as dt
import enum
from dataclasses import dataclass

from bt.common.timeutil import Clock, SystemClock
from bt.data.connectors.config import SourcesConfig
from bt.data.connectors.http import HttpError, PoliteClient
from bt.data.store.raw import FetchOutcome, RawDocument, RawStore


class FetchStatus(enum.StrEnum):
    OUT_OF_RANGE = "OUT_OF_RANGE"  # date outside the source's configured range; no request
    CACHED = "CACHED"  # already in RAW for this date; no request sent
    STORED = "STORED"  # new bytes stored
    UNCHANGED = "UNCHANGED"  # refetch returned the bytes already stored for this date
    STALE_COPY = "STALE_COPY"  # bytes are another date's file (served on a non-session day)
    NOT_FOUND = "NOT_FOUND"  # 404: holiday, not published yet, or outside the archive
    REJECTED = "REJECTED"  # a response that is not the file (block page, empty, odd status)


@dataclass(frozen=True, slots=True)
class FetchResult:
    status: FetchStatus
    source: str
    business_date: dt.date
    url: str
    document: RawDocument | None = None
    http_status: int | None = None
    detail: str | None = None


def _looks_like_markup(content: bytes) -> bool:
    return content.lstrip()[:1] == b"<"


def fetch_to_raw(
    client: PoliteClient,
    store: RawStore,
    config: SourcesConfig,
    *,
    source: str,
    business_date: dt.date,
    refetch: bool = False,
    clock: Clock | None = None,
) -> FetchResult:
    clock = clock or SystemClock()
    spec = config.sources[source]
    host, path = config.url_for(source, business_date)
    url = config.hosts[host].base_url + path

    if not spec.covers(business_date):
        # Never ask a source for a date it does not publish: the archive can answer with
        # another session's file, which would then be filed under the wrong date.
        covered = f"{source} covers {spec.available_from or '...'} to {spec.available_to or '...'}"
        return FetchResult(FetchStatus.OUT_OF_RANGE, source, business_date, url, detail=covered)

    if not refetch:
        cached = store.find_by_date(source, business_date)
        if cached:
            return FetchResult(FetchStatus.CACHED, source, business_date, url, cached[-1])

    try:
        response = client.get(host, path)
    except HttpError as exc:
        store.record_miss(
            source=source,
            url=url,
            fetched_at=clock.now(),
            outcome=FetchOutcome.ERROR,
            business_date=business_date,
            detail=f"{type(exc).__name__}: {exc}",
        )
        raise
    fetched_at = clock.now()

    def miss(outcome: FetchOutcome, status: FetchStatus, detail: str | None) -> FetchResult:
        store.record_miss(
            source=source,
            url=response.url,
            fetched_at=fetched_at,
            outcome=outcome,
            http_status=response.status,
            business_date=business_date,
            detail=detail,
        )
        return FetchResult(
            status, source, business_date, response.url, None, response.status, detail
        )

    if response.status == 404:
        return miss(FetchOutcome.NOT_FOUND, FetchStatus.NOT_FOUND, None)
    if response.status != 200:
        return miss(FetchOutcome.REJECTED, FetchStatus.REJECTED, f"HTTP {response.status}")
    if not response.content:
        return miss(FetchOutcome.REJECTED, FetchStatus.REJECTED, "empty body")
    if spec.ext not in ("html", "xml") and _looks_like_markup(response.content):
        # A block or error page served with status 200 instead of the file.
        return miss(FetchOutcome.REJECTED, FetchStatus.REJECTED, "markup instead of the file")
    if spec.ext.endswith("zip") and not response.content.startswith(b"PK"):
        return miss(FetchOutcome.REJECTED, FetchStatus.REJECTED, "not a zip archive")

    result = store.put(
        source=source,
        content=response.content,
        ext=spec.ext,
        url=response.url,
        fetched_at=fetched_at,
        http_status=response.status,
        http_headers=response.headers,
        business_date=business_date,
        published_at=response.last_modified,
    )
    document = result.document
    if not result.deduplicated:
        status = FetchStatus.STORED
    elif document.business_date == business_date:
        status = FetchStatus.UNCHANGED
    else:
        status = FetchStatus.STALE_COPY
    detail = f"same bytes as {document.business_date}" if status is FetchStatus.STALE_COPY else None
    return FetchResult(
        status, source, business_date, response.url, document, response.status, detail
    )
