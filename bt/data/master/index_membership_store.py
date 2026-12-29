"""``ref.index_membership``: the rebuilt history of each index (P1-12).

``replace`` stores the result of a rebuild for one index. Intervals that are already
stored unchanged stay as they are; the others are closed in system time and the new ones
written, so an earlier run can still be read as the database stood then. The caller owns
the transaction.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from typing import Any

import psycopg
from psycopg.types.range import Range

from bt.data.master.index_membership import Interval, MembershipError

_COLUMNS = (
    "index_code, security_id, lower(valid_period), upper(valid_period), entry_observed, "
    "announced_at, exit_announced_at, is_dummy, source, source_doc_id"
)
_SELECT = f"SELECT {_COLUMNS} FROM ref.index_membership"  # noqa: S608 - fixed column list


def _interval(row: Sequence[Any]) -> Interval:
    return Interval(
        index_code=row[0],
        security_id=row[1],
        start=row[2],
        end=row[3],
        entry_observed=row[4],
        announced_at=row[5],
        exit_announced_at=row[6],
        is_dummy=row[7],
        source=row[8],
        source_doc_id=row[9],
    )


class IndexMembershipStore:
    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    def intervals(self, index_code: str, *, system_ts: dt.datetime | None = None) -> list[Interval]:
        """The stored history of one index, now or as the database stood at ``system_ts``."""
        rows = self._conn.execute(
            _SELECT + " WHERE index_code = %s "
            "AND sys_period @> coalesce(%s::timestamptz, clock_timestamp()) "
            "ORDER BY security_id, lower(valid_period)",
            (index_code, system_ts),
        ).fetchall()
        return [_interval(row) for row in rows]

    def members_on(
        self, index_code: str, day: dt.date, *, system_ts: dt.datetime | None = None
    ) -> list[Interval]:
        rows = self._conn.execute(
            _SELECT + " WHERE index_code = %s AND valid_period @> %s::date "
            "AND sys_period @> coalesce(%s::timestamptz, clock_timestamp()) "
            "ORDER BY security_id",
            (index_code, day, system_ts),
        ).fetchall()
        return [_interval(row) for row in rows]

    def replace(self, index_code: str, intervals: Sequence[Interval]) -> tuple[int, int]:
        """Make ``intervals`` the history of ``index_code``. Returns (closed, written)."""
        for interval in intervals:
            if interval.index_code != index_code:
                raise MembershipError(f"interval of {interval.index_code} given to {index_code}")
        with self._conn.transaction():
            stored = set(self.intervals(index_code))
            wanted = set(intervals)
            if len(wanted) != len(intervals):
                raise MembershipError(f"{index_code}: the same interval is given twice")
            stale = stored - wanted
            fresh = wanted - stored
            row = self._conn.execute("SELECT clock_timestamp()").fetchone()
            if row is None:  # pragma: no cover
                raise MembershipError("no clock")
            stamp: dt.datetime = row[0]
            for interval in stale:
                self._conn.execute(
                    "UPDATE ref.index_membership "
                    "SET sys_period = tstzrange(lower(sys_period), %s) "
                    "WHERE index_code = %s AND security_id = %s "
                    "AND lower(valid_period) = %s AND upper_inf(sys_period)",
                    (stamp, index_code, interval.security_id, interval.start),
                )
            for interval in sorted(fresh, key=lambda i: (i.security_id, i.start)):
                try:
                    self._conn.execute(
                        "INSERT INTO ref.index_membership (index_code, security_id, "
                        "valid_period, entry_observed, announced_at, exit_announced_at, "
                        "is_dummy, source, source_doc_id, sys_period) "
                        "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, tstzrange(%s, NULL))",
                        (
                            index_code,
                            interval.security_id,
                            Range(interval.start, interval.end, "[)"),
                            interval.entry_observed,
                            interval.announced_at,
                            interval.exit_announced_at,
                            interval.is_dummy,
                            interval.source,
                            interval.source_doc_id,
                            stamp,
                        ),
                    )
                except psycopg.errors.ExclusionViolation as exc:
                    raise MembershipError(
                        f"{index_code}: two stays of security {interval.security_id} overlap "
                        f"around {interval.start}"
                    ) from exc
            return len(stale), len(fresh)
