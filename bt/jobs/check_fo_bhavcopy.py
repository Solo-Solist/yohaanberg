"""Acceptance run for the F&O bhavcopy parsers against real exchange files (P1-07).

Run from the Indian egress IP; the archive is not reachable from CI.

    python -m bt.jobs.check_fo_bhavcopy --from 2010-01-04 --to 2024-07-05 --days 20
    python -m bt.jobs.check_fo_bhavcopy --from 2024-11-19 --to 2024-12-27 --all

Each session's file is fetched into RAW through the polite client and parsed with the
routed parser. A day fails when a source line is unaccounted for, when the file uses an
instrument code the configuration does not map, or when UDiFF volumes are not whole lots
(the sign that ``formats.fo_udiff.volume_unit`` is wrong). The detail line lists the
instrument codes seen and the lot size per expiry of ``--underlying``, to be compared
with the exchange's circulars. Exit status 1 if any day fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Sequence
from dataclasses import asdict

from bt.common.calendars import TradingCalendar
from bt.common.errors import BTError
from bt.common.logging import configure_logging, get_logger
from bt.common.settings import Settings, get_settings
from bt.data.connectors.config import SourcesConfig, load_sources
from bt.data.connectors.fetch import FetchStatus, fetch_to_raw
from bt.data.connectors.http import PoliteClient
from bt.data.parsers.common import Reason
from bt.data.parsers.fo_bhavcopy import (
    FoFormat,
    FoParseResult,
    parse_fo_legacy,
    parse_fo_udiff,
    route_fo_format,
)
from bt.data.store import open_raw_store
from bt.data.store.raw import RawStore
from bt.jobs.check_cm_bhavcopy import DayCheck, sample_sessions

log = get_logger(__name__)


def parse_fo_bhavcopy(
    content: bytes, day: dt.date, source: FoFormat, config: SourcesConfig
) -> FoParseResult:
    if source is FoFormat.LEGACY:
        return parse_fo_legacy(content, day)
    fmt = config.formats.fo_udiff
    return parse_fo_udiff(
        content, day, instrument_types=fmt.instrument_types, volume_unit=fmt.volume_unit
    )


def _verdict(result: FoParseResult, underlying: str) -> tuple[bool, str]:
    problems: list[str] = []
    if not result.reconciles:
        problems.append("source rows not accounted for")
    unknown = sum(1 for q in result.quarantined if q.reason is Reason.UNKNOWN_INSTRUMENT)
    if unknown:
        problems.append(f"unmapped instrument code on {unknown} rows")
    indivisible = result.stats.get("volume_not_multiple_of_lot", 0)
    if indivisible:
        problems.append(f"volume not a whole number of lots on {indivisible} rows")
    codes = result.stats.get("fin_instrm_tp", result.stats["instrument_types"])
    try:
        lots = {e.isoformat(): lot for e, lot in result.lot_sizes(underlying).items()}
    except BTError as exc:
        problems.append(str(exc))
        lots = {}
    expiries = [e.isoformat() for e in result.expiries(underlying)]
    detail = (
        f"{'; '.join(problems) or 'reconciled'} codes={codes} "
        f"{underlying}_expiries={expiries} {underlying}_lots={lots}"
    )
    return not problems, detail


def run(
    client: PoliteClient,
    store: RawStore,
    config: SourcesConfig,
    sessions: Sequence[dt.date],
    *,
    underlying: str = "NIFTY",
) -> list[DayCheck]:
    checks: list[DayCheck] = []
    for day in sessions:
        source = route_fo_format(day, config.routing.fo_udiff_switch_date)
        try:
            fetched = fetch_to_raw(client, store, config, source=source.value, business_date=day)
            if fetched.document is None or fetched.status is FetchStatus.STALE_COPY:
                detail = f"fetch {fetched.status.value}: {fetched.detail or fetched.http_status}"
                checks.append(DayCheck(day.isoformat(), source.value, False, detail))
                continue
            result = parse_fo_bhavcopy(store.read(fetched.document), day, source, config)
        except BTError as exc:
            detail = f"{type(exc).__name__}: {exc}"
            checks.append(DayCheck(day.isoformat(), source.value, False, detail))
            continue
        ok, detail = _verdict(result, underlying)
        checks.append(
            DayCheck(
                trade_date=day.isoformat(),
                source=source.value,
                ok=ok,
                detail=detail,
                source_rows=result.source_rows,
                rows=len(result.rows),
                quarantined=len(result.quarantined),
                duplicates_dropped=result.duplicates_dropped,
                sha256=fetched.document.sha256,
            )
        )
    for check in checks:
        log.info("fo_bhavcopy.check", **asdict(check))
    return checks


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="start", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--to", dest="end", type=dt.date.fromisoformat, required=True)
    parser.add_argument("--days", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20240705)
    parser.add_argument("--all", action="store_true", help="every session in the range")
    parser.add_argument("--underlying", default="NIFTY")
    args = parser.parse_args(argv)

    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json)
    config = load_sources(settings.config_dir)
    calendar = TradingCalendar.from_seed(settings.config_dir / "calendars", "NSE")
    if args.all:
        sessions = list(calendar.sessions_in_range(args.start, args.end, regular_only=True))
    else:
        sessions = sample_sessions(calendar, args.start, args.end, args.days, args.seed)
    with PoliteClient(config) as client:
        checks = run(client, open_raw_store(settings), config, sessions, underlying=args.underlying)
    failed = [c for c in checks if not c.ok]
    log.info(
        "fo_bhavcopy.check.summary", days=len(sessions), checks=len(checks), failed=len(failed)
    )
    return 1 if failed or not checks else 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
