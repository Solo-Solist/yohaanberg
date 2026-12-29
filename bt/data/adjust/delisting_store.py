"""``ref.delisting``: versioned delisting records (P1-11).

One live version per security. A correction writes a new version and closes the system
period of the one before; a record entered in error is withdrawn, not deleted. The live
record also sets ``ref.security.terminal_event``. The caller owns the transaction.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import psycopg

from bt.data.adjust.delisting import Delisting, DelistingError, TerminalKind

_FIELDS = (
    "security_id", "terminal_event", "effective_date", "cash_per_share",
    "acquirer_security_id", "swap_ratio", "published_at", "entered_by", "note",
)  # fmt: skip
_SELECT = (
    f"SELECT version, withdrawn, lower(sys_period), {', '.join(_FIELDS)} "  # noqa: S608 - fixed column list
    "FROM ref.delisting"
)
_INSERT = (
    f"INSERT INTO ref.delisting (version, withdrawn, sys_period, {', '.join(_FIELDS)}) "  # noqa: S608 - fixed column list
    "VALUES (%s, %s, tstzrange(coalesce(%s::timestamptz, clock_timestamp()), NULL), "
    f"{', '.join(['%s'] * len(_FIELDS))}) RETURNING lower(sys_period)"
)


@dataclass(frozen=True, slots=True)
class StoredDelisting:
    version: int
    withdrawn: bool
    recorded_at: dt.datetime
    delisting: Delisting


def _stored(row: Sequence[Any]) -> StoredDelisting:
    values = dict(zip(_FIELDS, row[3:], strict=True))
    values["kind"] = TerminalKind(values.pop("terminal_event"))
    return StoredDelisting(row[0], row[1], row[2], Delisting(**values))


class DelistingStore:
    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    def _write(self, delisting: Delisting, *, withdrawn: bool) -> StoredDelisting:
        with self._conn.transaction():
            # clock_timestamp(): two versions written in one transaction need distinct times.
            closed = self._conn.execute(
                "UPDATE ref.delisting SET sys_period = tstzrange(lower(sys_period), "
                "clock_timestamp()) WHERE security_id = %s AND upper_inf(sys_period) "
                "RETURNING version, upper(sys_period)",
                (delisting.security_id,),
            ).fetchone()
            version = 1 if closed is None else int(closed[0]) + 1
            values = {
                "security_id": delisting.security_id,
                "terminal_event": delisting.kind.value,
                "effective_date": delisting.effective_date,
                "cash_per_share": delisting.cash_per_share,
                "acquirer_security_id": delisting.acquirer_security_id,
                "swap_ratio": delisting.swap_ratio,
                "published_at": delisting.published_at,
                "entered_by": delisting.entered_by,
                "note": delisting.note,
            }
            try:
                row = self._conn.execute(
                    _INSERT,
                    (
                        version,
                        withdrawn,
                        None if closed is None else closed[1],
                        *(values[name] for name in _FIELDS),
                    ),
                ).fetchone()
            except psycopg.errors.ForeignKeyViolation as exc:
                raise DelistingError(f"unknown security in {delisting}") from exc
            if row is None:  # pragma: no cover
                raise DelistingError("delisting was not written")
            self._conn.execute(
                "UPDATE ref.security SET terminal_event = %s WHERE security_id = %s",
                (None if withdrawn else delisting.kind.value, delisting.security_id),
            )
            return StoredDelisting(version, withdrawn, row[0], delisting)

    def record(self, delisting: Delisting) -> StoredDelisting:
        """Enter or correct the delisting of one security."""
        return self._write(delisting, withdrawn=False)

    def withdraw(self, security_id: int, *, entered_by: str, note: str) -> StoredDelisting:
        """Take back a record (entered in error, or a suspension that was revoked)."""
        live = self.get(security_id)
        if live is None:
            raise DelistingError(f"security {security_id} has no delisting record to withdraw")
        return self._write(
            replace(live.delisting, entered_by=entered_by, note=note), withdrawn=True
        )

    def get(self, security_id: int) -> StoredDelisting | None:
        """The live record of one security, if it has one that is not withdrawn."""
        row = self._conn.execute(
            _SELECT + " WHERE security_id = %s AND upper_inf(sys_period) AND NOT withdrawn",
            (security_id,),
        ).fetchone()
        return None if row is None else _stored(row)

    def current(self, *, system_ts: dt.datetime | None = None) -> list[Delisting]:
        """Records in force now, or as this database stood at ``system_ts``."""
        rows = self._conn.execute(
            _SELECT
            + " WHERE sys_period @> coalesce(%s::timestamptz, clock_timestamp()) AND NOT withdrawn "
            "ORDER BY security_id",
            (system_ts,),
        ).fetchall()
        return [_stored(row).delisting for row in rows]

    def history(self, security_id: int) -> list[StoredDelisting]:
        rows = self._conn.execute(
            _SELECT + " WHERE security_id = %s ORDER BY version", (security_id,)
        ).fetchall()
        return [_stored(row) for row in rows]
