"""Acceptance run for the CM bhavcopy parsers against real exchange files (P1-04, P1-05).

Run from the Indian egress IP; the archive is not reachable from CI.

    python -m bt.jobs.check_cm_bhavcopy --from 2010-01-04 --to 2024-07-05 --days 20
    python -m bt.jobs.check_cm_bhavcopy --from 2024-07-01 --to 2024-07-05 --overlap
    python -m bt.jobs.check_cm_bhavcopy --from 2024-07-01 --to 2024-07-12 --delivery
    python -m bt.jobs.check_cm_bhavcopy --exchange BSE --from 2017-07-03 --to 2024-12-31
    python -m bt.jobs.check_cm_bhavcopy --exchange BSE --from 2024-06-24 --to 2024-07-19 --overlap

The first form picks random regular sessions (seeded, so a run can be repeated), fetches
each file into RAW through the polite client, parses it with the routed parser and checks
that every source line is accounted for. ``--overlap`` parses both formats for each
session in the range and compares them field by field. ``--delivery`` checks the full
bhavcopy with delivery against the routed bhavcopy for each session, which also settles
the UDiFF turnover unit (AT-02). ``--exchange BSE`` runs the first two forms on BSE files
(P1-08); its ``--overlap`` over the weeks around the switch shows on which sessions each
BSE format exists. Exit status 1 if any day fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import random
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from bt.common.calendars import TradingCalendar
from bt.common.errors import BTError
from bt.common.logging import configure_logging, get_logger
from bt.common.settings import Settings, get_settings
from bt.data.connectors.config import SourcesConfig, load_sources
from bt.data.connectors.fetch import FetchStatus, fetch_to_raw
from bt.data.connectors.http import PoliteClient
from bt.data.parsers import cm_delivery
from bt.data.parsers.bse_bhavcopy import parse_bse_bhavcopy, route_bse_format
from bt.data.parsers.cm_bhavcopy import (
    CmFormat,
    ParseResult,
    parse_cm_bhavcopy,
    route_cm_format,
)
from bt.data.parsers.cm_delivery import DeliveryResult, parse_cm_delivery
from bt.data.quality.reconcile import FormatComparison, compare_formats, compare_rows
from bt.data.store import open_raw_store
from bt.data.store.raw import RawStore

log = get_logger(__name__)

_BSE_FORMATS = (CmFormat.BSE_LEGACY, CmFormat.BSE_UDIFF)


@dataclass(frozen=True, slots=True)
class DayCheck:
    trade_date: str
    source: str
    ok: bool
    detail: str
    source_rows: int = 0
    rows: int = 0
    quarantined: int = 0
    duplicates_dropped: int = 0
    sha256: str | None = None


def sample_sessions(
    calendar: TradingCalendar, start: dt.date, end: dt.date, count: int, seed: int
) -> list[dt.date]:
    """``count`` regular sessions in ``[start, end]``, chosen reproducibly from ``seed``."""
    sessions = calendar.sessions_in_range(start, end, regular_only=True)
    if len(sessions) <= count:
        return list(sessions)
    return sorted(random.Random(seed).sample(list(sessions), count))  # noqa: S311 - sampling


def _load(
    client: PoliteClient, store: RawStore, config: SourcesConfig, source: CmFormat, day: dt.date
) -> tuple[ParseResult | None, DayCheck]:
    try:
        fetched = fetch_to_raw(client, store, config, source=source.value, business_date=day)
        if fetched.document is None or fetched.status is FetchStatus.STALE_COPY:
            detail = f"fetch {fetched.status.value}: {fetched.detail or fetched.http_status}"
            return None, DayCheck(day.isoformat(), source.value, False, detail)
        parse = parse_bse_bhavcopy if source in _BSE_FORMATS else parse_cm_bhavcopy
        result = parse(store.read(fetched.document), day, source)
    except BTError as exc:
        return None, DayCheck(day.isoformat(), source.value, False, f"{type(exc).__name__}: {exc}")
    check = DayCheck(
        trade_date=day.isoformat(),
        source=source.value,
        ok=result.reconciles,
        detail="reconciled" if result.reconciles else "source rows not accounted for",
        source_rows=result.source_rows,
        rows=len(result.rows),
        quarantined=len(result.quarantined),
        duplicates_dropped=result.duplicates_dropped,
        sha256=fetched.document.sha256,
    )
    return result, check


def _load_delivery(
    client: PoliteClient, store: RawStore, config: SourcesConfig, day: dt.date
) -> tuple[DeliveryResult | None, DayCheck]:
    source = cm_delivery.SOURCE
    try:
        fetched = fetch_to_raw(client, store, config, source=source, business_date=day)
        if fetched.document is None or fetched.status is FetchStatus.STALE_COPY:
            detail = f"fetch {fetched.status.value}: {fetched.detail or fetched.http_status}"
            return None, DayCheck(day.isoformat(), source, False, detail)
        result = parse_cm_delivery(store.read(fetched.document), day)
    except BTError as exc:
        return None, DayCheck(day.isoformat(), source, False, f"{type(exc).__name__}: {exc}")
    detail = (
        f"with_delivery={result.stats['with_delivery']} "
        f"deliv_pct_inconsistent={result.stats['deliv_pct_inconsistent']}"
    )
    check = DayCheck(
        trade_date=day.isoformat(),
        source=source,
        ok=result.reconciles,
        detail=detail,
        source_rows=result.source_rows,
        rows=len(result.rows),
        quarantined=len(result.quarantined),
        duplicates_dropped=result.duplicates_dropped,
        sha256=fetched.document.sha256,
    )
    return result, check


def _comparison(day: dt.date, label: str, report: FormatComparison, names: str) -> DayCheck:
    left, right = names.split("/")
    detail = (
        f"common={report.common} match_rate={report.match_rate:.6f} "
        f"only_{left}={len(report.only_left)} only_{right}={len(report.only_right)} "
        f"by_field={report.by_field}"
    )
    return DayCheck(day.isoformat(), label, report.identical, detail)


def run(
    client: PoliteClient,
    store: RawStore,
    config: SourcesConfig,
    sessions: Sequence[dt.date],
    *,
    overlap: bool = False,
    delivery: bool = False,
    exchange: str = "NSE",
) -> list[DayCheck]:
    if exchange == "BSE" and delivery:
        raise ValueError("the delivery check is for NSE files")
    legacy_format, udiff_format = (
        _BSE_FORMATS if exchange == "BSE" else (CmFormat.LEGACY, CmFormat.UDIFF)
    )
    checks: list[DayCheck] = []
    for day in sessions:
        if exchange == "BSE":
            routed = route_bse_format(day, config.routing.bse_udiff_switch_date)
        else:
            routed = route_cm_format(day, config.routing.cm_udiff_switch_date)
        if delivery:
            bhavcopy, bhavcopy_check = _load(client, store, config, routed, day)
            full, full_check = _load_delivery(client, store, config, day)
            checks += [bhavcopy_check, full_check]
            if bhavcopy is not None and full is not None:
                report = compare_rows(
                    bhavcopy.by_key(),
                    full.eod_rows(),
                    turnover_abs_tol=cm_delivery.TURNOVER_RESOLUTION_INR,
                )
                checks.append(_comparison(day, "BHAVCOPY_VS_DELIVERY", report, "bhavcopy/delivery"))
            continue
        if not overlap:
            checks.append(_load(client, store, config, routed, day)[1])
            continue
        legacy, legacy_check = _load(client, store, config, legacy_format, day)
        udiff, udiff_check = _load(client, store, config, udiff_format, day)
        checks += [legacy_check, udiff_check]
        if legacy is not None and udiff is not None:
            report = compare_formats(legacy, udiff)
            checks.append(_comparison(day, "LEGACY_VS_UDIFF", report, "legacy/udiff"))
    for check in checks:
        log.info("cm_bhavcopy.check", **asdict(check))
    return checks


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--to", dest="end", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20240705)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--overlap", action="store_true")
    mode.add_argument("--delivery", action="store_true")
    parser.add_argument("--exchange", choices=("NSE", "BSE"), default="NSE")
    args = parser.parse_args(argv)
    if args.exchange == "BSE" and args.delivery:
        parser.error("--delivery is for NSE files")

    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json)
    config = load_sources(settings.config_dir)
    calendar = TradingCalendar.from_seed(settings.config_dir / "calendars", args.exchange)
    if args.overlap or args.delivery:
        sessions = list(calendar.sessions_in_range(args.start, args.end, regular_only=True))
    else:
        sessions = sample_sessions(calendar, args.start, args.end, args.days, args.seed)
    with PoliteClient(config) as client:
        checks = run(
            client,
            open_raw_store(settings),
            config,
            sessions,
            overlap=args.overlap,
            delivery=args.delivery,
            exchange=args.exchange,
        )
    failed = [c for c in checks if not c.ok]
    log.info(
        "cm_bhavcopy.check.summary", days=len(sessions), checks=len(checks), failed=len(failed)
    )
    return 1 if failed or not checks else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
