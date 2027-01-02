"""Rules Q01 to Q09 on ``eq_eod`` (spec 02 s8).

Each function judges one session and returns a :class:`CheckResult`. ``eq`` holds the
canonical rows of that session; ``previous`` holds rows of earlier sessions (at least the
one before), from which the last close of each security is taken.
"""

from __future__ import annotations

import datetime as dt
import statistics
from collections.abc import Collection, Mapping, Sequence
from decimal import Decimal
from typing import Any

import pyarrow as pa

from bt.common.calendars import TradingCalendar
from bt.data.quality.config import EqEodChecks
from bt.data.quality.result import CheckResult, Severity, result
from bt.data.quality.sql import SERIES_FILTER, id_table, rows, series_table

DATASET = "eq_eod"
# A threshold bound as an exact decimal, so that a move of exactly the threshold passes.
_SHARE = "CAST(? AS DECIMAL(9, 6))"

# The last close of each (exchange, security, series) before the session being judged.
_LAST = (
    "last AS (SELECT exchange, security_id, series, arg_max(close, trade_date) AS close, "
    "max(trade_date) AS trade_date FROM previous WHERE trade_date < ? "
    "GROUP BY exchange, security_id, series)"
)


def q01_ohlc(eq: pa.Table, day: dt.date, config: EqEodChecks) -> CheckResult:
    """``0 < low <= min(open, close) <= max(open, close) <= high``."""
    bad = rows(
        "SELECT exchange, symbol, series, open, high, low, close FROM eq "
        "WHERE NOT (low > 0 AND low <= least(open, close) AND greatest(open, close) <= high) "
        "ORDER BY exchange, symbol, series",
        {"eq": eq},
    )
    share = len(bad) / eq.num_rows if eq.num_rows else 0.0
    severity = Severity.BLOCK if share > config.ohlc_block_fraction else Severity.WARN
    return result("Q01", DATASET, day, severity, bad, eq.num_rows)


def q02_unique(eq: pa.Table, day: dt.date) -> CheckResult:
    """One row per ``(exchange, trade_date, security_id, series)``."""
    bad = rows(
        "SELECT exchange, trade_date, security_id, series, count(*) AS n, "
        "list(symbol ORDER BY symbol) AS symbols FROM eq "
        "GROUP BY exchange, trade_date, security_id, series HAVING count(*) > 1 "
        "ORDER BY exchange, trade_date, security_id, series",
        {"eq": eq},
    )
    return result("Q02", DATASET, day, Severity.BLOCK, bad, eq.num_rows)


def q03_row_count(
    day: dt.date, row_count: int, history: Sequence[int], config: EqEodChecks
) -> CheckResult:
    """Row count within the tolerance of the median of the trailing sessions.

    ``history`` holds the row counts of earlier sessions, oldest first.
    """
    rule = config.row_count
    recent = list(history[-rule.window_sessions :])
    if len(recent) < rule.min_history_sessions:
        note = f"{len(recent)} earlier sessions, {rule.min_history_sessions} needed"
        return CheckResult("Q03", DATASET, day, Severity.WARN, 0, 0, note=note)
    median = statistics.median(recent)
    off = abs(row_count - median) > rule.tolerance * median
    detail = {"rows": row_count, "median": median, "sessions": len(recent)}
    return result("Q03", DATASET, day, Severity.WARN, [detail] if off else [], 1)


def q04_calendar(
    calendar: TradingCalendar,
    exchange: str,
    dates_with_data: Collection[dt.date],
    start: dt.date,
    end: dt.date,
) -> CheckResult:
    """Every session from ``start`` to ``end`` has data, and no other day has."""
    sessions = set(calendar.sessions_in_range(start, end))
    present = {d for d in dates_with_data if start <= d <= end}
    bad: list[dict[str, Any]] = [
        {"exchange": exchange, "date": d, "problem": "session without data"}
        for d in sorted(sessions - present)
    ]
    bad += [
        {"exchange": exchange, "date": d, "problem": "data on a non-session"}
        for d in sorted(present - sessions)
    ]
    bad.sort(key=lambda row: row["date"])
    return result("Q04", DATASET, end, Severity.BLOCK, bad, len(sessions | present))


def q05_prev_close(
    eq: pa.Table, previous: pa.Table, day: dt.date, ca_security_ids: Collection[int]
) -> CheckResult:
    """Previous close equals the last close, unless a corporate action goes ex today.

    NSE does not adjust it on an ex-date (ADR 0094), so a mismatch there is a wrong price or a
    session that is missing in between. The sample carries ``prev_close / last close``.
    """
    tables = {"eq": eq, "previous": previous, "ca": id_table(list(ca_security_ids))}
    joined = (
        f"WITH {_LAST} SELECT t.exchange, t.security_id, t.symbol, t.series, "
        "last.trade_date AS last_date, last.close AS last_close, t.prev_close, "
        "CAST(t.prev_close AS DOUBLE) / CAST(last.close AS DOUBLE) AS ratio "
        "FROM eq t JOIN last USING (exchange, security_id, series) "
        "WHERE t.security_id NOT IN (SELECT security_id FROM ca)"
    )
    compared = rows(f"SELECT count(*) AS n FROM ({joined})", tables, [day])[0]["n"]
    bad = rows(
        f"SELECT * FROM ({joined}) WHERE prev_close <> last_close "
        "ORDER BY exchange, security_id, series",
        tables,
        [day],
    )
    return result("Q05", DATASET, day, Severity.WARN, bad, compared)


def q06_jump(
    eq: pa.Table,
    previous: pa.Table,
    day: dt.date,
    ca_security_ids: Collection[int],
    config: EqEodChecks,
) -> CheckResult:
    """Close-to-close move above the threshold with no corporate action: manual review. So is an
    opening price further from the last close than any price band lets it.

    A security with no earlier close (a listing) has no return and is not judged.
    """
    tables = {
        "eq": eq,
        "previous": previous,
        "ca": id_table(list(ca_security_ids)),
        "allowed": series_table(config.jump.series),
    }
    joined = (
        f"WITH {_LAST} SELECT t.exchange, t.security_id, t.symbol, t.series, "
        "last.trade_date AS last_date, last.close AS last_close, t.open, t.close, "
        "CAST(t.close AS DOUBLE) / CAST(last.close AS DOUBLE) - 1 AS ret "
        "FROM eq t JOIN last USING (exchange, security_id, series) "
        f"WHERE t.security_id NOT IN (SELECT security_id FROM ca) AND {SERIES_FILTER}"
    )
    compared = rows(f"SELECT count(*) AS n FROM ({joined})", tables, [day])[0]["n"]
    bad = rows(
        f"SELECT * FROM ({joined}) WHERE abs(close - last_close) > {_SHARE} * last_close "
        f"OR abs(open - last_close) > {_SHARE} * last_close "
        "ORDER BY exchange, security_id, series",
        tables,
        [day, *(Decimal(str(share)) for share in (config.jump.threshold, config.jump.at_open))],
    )
    return result("Q06", DATASET, day, Severity.WARN, bad, compared)


def q07_delivery(eq: pa.Table, day: dt.date) -> CheckResult:
    """``deliv_qty <= volume`` and ``0 <= deliv_pct <= 100`` where delivery data exists."""
    judged = rows(
        "SELECT count(*) AS n FROM eq WHERE deliv_qty IS NOT NULL OR deliv_pct IS NOT NULL",
        {"eq": eq},
    )[0]["n"]
    bad = rows(
        "SELECT exchange, symbol, series, volume, deliv_qty, deliv_pct FROM eq "
        "WHERE deliv_qty > volume OR deliv_qty < 0 OR deliv_pct < 0 OR deliv_pct > 100 "
        "ORDER BY exchange, symbol, series",
        {"eq": eq},
    )
    return result("Q07", DATASET, day, Severity.BLOCK, bad, judged)


def q08_unmapped(
    day: dt.date,
    attached: int,
    unattached: Sequence[Mapping[str, Any]],
    config: EqEodChecks,
) -> CheckResult:
    """Rows with no security. They are quarantined; too many of them block the publish."""
    total = attached + len(unattached)
    share = len(unattached) / total if total else 0.0
    blocks = share >= config.unmapped_publish_fraction
    severity = Severity.BLOCK if blocks else Severity.WARN
    return result("Q08", DATASET, day, severity, unattached, total)


def q09_cross_exchange(eq: pa.Table, day: dt.date, config: EqEodChecks) -> CheckResult:
    """Close on the two exchanges within the tolerance, for a security traded on both."""
    rule = config.cross_exchange
    left, right = rule.pair
    tables = {"eq": eq, "allowed": series_table(rule.series)}
    joined = (
        "SELECT t.security_id, t.symbol, t.series, t.close AS left_close, "
        "o.series AS right_series, o.close AS right_close, "
        "CAST(t.close AS DOUBLE) / CAST(o.close AS DOUBLE) - 1 AS gap "
        "FROM eq t JOIN eq o USING (security_id, trade_date) "
        f"WHERE t.exchange = ? AND o.exchange = ? AND {SERIES_FILTER} "
        f"AND {SERIES_FILTER.replace('t.', 'o.')}"
    )
    compared = rows(f"SELECT count(*) AS n FROM ({joined})", tables, [left, right])[0]["n"]
    bad = rows(
        f"SELECT * FROM ({joined}) WHERE abs(left_close - right_close) > {_SHARE} * right_close "
        "ORDER BY security_id, series, right_series",
        tables,
        [left, right, Decimal(str(rule.tolerance))],
    )
    return result("Q09", DATASET, day, Severity.WARN, bad, compared)
