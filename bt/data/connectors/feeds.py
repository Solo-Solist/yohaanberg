"""Fetch a windowed JSON feed into the RAW store (P1-09)."""

from __future__ import annotations

import datetime as dt

from bt.common.errors import BTError
from bt.common.timeutil import Clock, SystemClock
from bt.data.connectors.config import SourcesConfig
from bt.data.connectors.http import HttpError, PoliteClient
from bt.data.store.raw import FetchOutcome, RawDocument, RawStore


class FeedError(BTError):
    """The endpoint did not return the feed."""


def fetch_feed_to_raw(
    client: PoliteClient,
    store: RawStore,
    config: SourcesConfig,
    *,
    feed: str,
    start: dt.date,
    end: dt.date,
    clock: Clock | None = None,
) -> RawDocument:
    """GET ``feed`` for ``start..end`` and store the body. ``business_date`` is ``end``.

    A feed is fetched every time it is asked for: the answer for a window changes as the
    exchange adds and revises records. Identical bytes are stored once.
    """
    clock = clock or SystemClock()
    spec = config.feeds[feed]
    url = config.hosts[spec.host].base_url + spec.path

    def miss(outcome: FetchOutcome, status: int | None, detail: str) -> FeedError:
        store.record_miss(
            source=feed,
            url=url,
            fetched_at=clock.now(),
            outcome=outcome,
            http_status=status,
            business_date=end,
            detail=detail,
        )
        return FeedError(f"{feed} {start}..{end}: {detail}")

    try:
        response = client.get(spec.host, spec.path, params=spec.query(start, end))
    except HttpError as exc:
        raise miss(FetchOutcome.ERROR, None, f"{type(exc).__name__}: {exc}") from exc
    if response.status != 200:
        raise miss(FetchOutcome.REJECTED, response.status, f"HTTP {response.status}")
    body = response.content.lstrip()
    if not body or body[:1] not in (b"[", b"{"):
        # A block page or an empty answer served with status 200.
        raise miss(FetchOutcome.REJECTED, response.status, "body is not JSON")
    return store.put(
        source=feed,
        content=response.content,
        ext="json",
        url=response.url,
        fetched_at=clock.now(),
        http_status=response.status,
        http_headers=response.headers,
        business_date=end,
    ).document
