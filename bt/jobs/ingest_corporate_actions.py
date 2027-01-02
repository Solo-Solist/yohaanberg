"""Fetch and ingest NSE corporate actions for an ex-date window (P1-09).

    python -m bt.jobs.ingest_corporate_actions --from 2026-11-01 --to 2026-12-31

No other job needs it: the evening takes corporate actions from the daily bundle, because
NSE's website refuses programs with 403, in India too (2026-12-31, ADR 0094). It needs a
security master that knows the securities; announcements for unknown securities are reported,
not stored.
The window is split into the chunks the endpoint accepts. Exit status 1 when a chunk
could not be fetched or a record could not be read.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import psycopg

from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging, get_logger
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock
from bt.data.connectors.config import SourcesConfig, load_sources
from bt.data.connectors.feeds import fetch_feed_to_raw
from bt.data.connectors.http import PoliteClient
from bt.data.corpactions.ingest import CaStore, IngestReport, ingest_announcements
from bt.data.corpactions.store import CorporateActionStore
from bt.data.master.identifiers import IdentifierIndex
from bt.data.master.security_master import SecurityMaster
from bt.data.parsers.corporate_actions import parse_nse_corporate_actions
from bt.data.store import open_raw_store
from bt.data.store.raw import RawStore

log = get_logger(__name__)
FEED = "NSE_CA_API"


@dataclass(frozen=True, slots=True)
class WindowResult:
    start: dt.date
    end: dt.date
    ok: bool
    detail: str
    report: IngestReport | None = None
    quarantined: int = 0


def windows(start: dt.date, end: dt.date, max_days: int) -> Iterator[tuple[dt.date, dt.date]]:
    """``start..end`` in consecutive chunks of at most ``max_days`` days."""
    low = start
    while low <= end:
        high = min(end, low + dt.timedelta(days=max_days - 1))
        yield low, high
        low = high + dt.timedelta(days=1)


def run(
    client: PoliteClient,
    raw: RawStore,
    store: CaStore,
    index: IdentifierIndex,
    config: SourcesConfig,
    start: dt.date,
    end: dt.date,
    *,
    clock: Clock | None = None,
    commit: Callable[[], None] | None = None,
) -> list[WindowResult]:
    """Ingest ``start..end`` chunk by chunk. ``commit`` runs after each chunk, so a
    failure later in the range does not undo the chunks already stored."""
    clock = clock or SystemClock()
    results: list[WindowResult] = []
    for low, high in windows(start, end, config.feeds[FEED].max_window_days):
        try:
            document = fetch_feed_to_raw(
                client, raw, config, feed=FEED, start=low, end=high, clock=clock
            )
            feed = parse_nse_corporate_actions(raw.read(document))
        except BTError as exc:
            results.append(WindowResult(low, high, False, f"{type(exc).__name__}: {exc}"))
            if commit is not None:
                commit()  # keeps the fetch-log entry for the miss
            continue
        report = ingest_announcements(
            store,
            index,
            feed.announcements,
            exchange="NSE",
            first_seen_at=document.fetched_at,
            source_doc_id=document.doc_id,
            window=(low, high),
        )
        detail = (
            f"inserted={len(report.inserted)} revised={len(report.revised)} "
            f"moved={len(report.moved)} unchanged={report.unchanged} held={len(report.held)} "
            f"withdrawn={len(report.withdrawn)} pending_review={report.pending_review} "
            f"unattached={report.misses} ignored={report.ignored} "
            f"quarantined={feed.stats['quarantine']} unknown_keys={feed.stats['unknown_keys']}"
        )
        ok = not feed.quarantined
        results.append(WindowResult(low, high, ok, detail, report, len(feed.quarantined)))
        if commit is not None:
            commit()
    for result in results:
        log.info(
            "corporate_actions.window",
            start=result.start.isoformat(),
            end=result.end.isoformat(),
            ok=result.ok,
            detail=result.detail,
        )
    return results


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--to", dest="end", type=dt.date.fromisoformat, required=True)
    args = parser.parse_args(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json)
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set; corporate actions are stored in Postgres")
    config = load_sources(settings.config_dir)
    with psycopg.connect(str(settings.postgres_dsn)) as conn, PoliteClient(config) as client:
        results = run(
            client,
            open_raw_store(settings, conn),
            CorporateActionStore(conn),
            SecurityMaster(conn).identifier_index(),
            config,
            args.start,
            args.end,
            commit=conn.commit,
        )
    return 0 if results and all(r.ok for r in results) else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
