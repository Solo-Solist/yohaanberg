"""Load the trading-calendar seed into ``ref.trading_calendar``.

Idempotent. Rows whose evidence is BHAVCOPY_PRESENT are never overwritten: once the
backfill has seen a file for a date, the exchange's own data outranks the seed
(spec 02 edge case 12). Run: ``python -m bt.jobs.seed_calendar``.
"""

from __future__ import annotations

import psycopg

from bt.common.calendars import TradingCalendar
from bt.common.errors import ConfigError
from bt.common.logging import configure_logging, get_logger
from bt.common.settings import Settings, get_settings

EXCHANGES = ("NSE", "BSE")
SEGMENTS = ("CM", "FO")

_UPSERT = """
INSERT INTO ref.trading_calendar (exchange, segment, session_date, session_type, evidence)
SELECT exchange, segment, session_date, session_type, evidence FROM calendar_seed
ON CONFLICT (exchange, segment, session_date) DO UPDATE
   SET session_type = EXCLUDED.session_type, evidence = EXCLUDED.evidence
 WHERE ref.trading_calendar.evidence <> 'BHAVCOPY_PRESENT'
   AND (ref.trading_calendar.session_type, ref.trading_calendar.evidence)
       IS DISTINCT FROM (EXCLUDED.session_type, EXCLUDED.evidence)
"""

log = get_logger(__name__)


def seed_rows(settings: Settings) -> list[tuple[str, str, object, str, str]]:
    rows: list[tuple[str, str, object, str, str]] = []
    for exchange in EXCHANGES:
        calendar = TradingCalendar.from_seed(settings.config_dir / "calendars", exchange)
        for day in calendar.days():
            for segment in SEGMENTS:
                rows.append(
                    (
                        exchange,
                        segment,
                        day.session_date,
                        day.session_type.value,
                        day.evidence.value,
                    )
                )
    return rows


def seed_calendar(settings: Settings) -> tuple[int, int]:
    """Upsert the seed. Returns ``(rows_in_seed, rows_inserted_or_changed)``."""
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set; cannot seed ref.trading_calendar")
    rows = seed_rows(settings)
    with psycopg.connect(str(settings.postgres_dsn)) as conn, conn.cursor() as cur:
        cur.execute("CREATE TEMP TABLE calendar_seed (LIKE ref.trading_calendar) ON COMMIT DROP")
        with cur.copy(
            "COPY calendar_seed (exchange, segment, session_date, session_type, evidence) "
            "FROM STDIN"
        ) as copy:
            for row in rows:
                copy.write_row(row)
        cur.execute(_UPSERT)
        changed = cur.rowcount
    return len(rows), changed


def main() -> None:
    settings = get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="seed_calendar")
    total, changed = seed_calendar(settings)
    log.info("calendar_seeded", rows=total, changed=changed)


if __name__ == "__main__":
    main()
