"""Security master on Postgres: issuers, securities and their time-ranged attributes.

Bitemporal rule (spec 02 s5.1): a correction closes the old row's ``sys_period`` and
inserts the new row in the same transaction; nothing is ever deleted. ``security_id`` is
permanent and survives ISIN changes, renames and series changes (spec 02 s4).

The caller owns the connection and commits. Each write runs in a savepoint, so a rejected
fact (for example an identifier that belongs to another security) leaves the surrounding
transaction usable.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable, Iterable
from typing import Any

import psycopg
from psycopg import errors as pg_errors

from bt.common.errors import BTError
from bt.common.timeutil import ensure_aware
from bt.data.master.identifiers import (
    ATTACH_ATTRS,
    Attr,
    IdentifierIndex,
    Resolution,
    is_valid_isin,
    isin_issuer_code,
)
from bt.data.master.timeline import AttrRow, Period, Plan, plan_assertion, plan_end

ASSET_CLASSES = frozenset(
    {"EQUITY", "ETF", "REIT", "INVIT", "INDEX", "PREF", "DEBT", "MF", "OTHER"}
)

_ROW_COLUMNS = (
    "security_id, attr, value, lower(valid_period), upper(valid_period), published_at, "
    "source_doc_id"
)


class SecurityMasterError(BTError):
    """A fact was rejected by the master's rules."""


class IdentifierConflictError(SecurityMasterError):
    """The identifier belongs to another security in an overlapping period."""


class IssuerMismatchError(SecurityMasterError):
    """A new ISIN carries another issuer code than the security's current ISIN."""


def _row(record: tuple[Any, ...]) -> AttrRow:
    return AttrRow(
        security_id=record[0],
        attr=record[1],
        value=record[2],
        period=Period(record[3], record[4]),
        published_at=record[5],
        source_doc_id=record[6],
    )


class SecurityMaster:
    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    # -- issuers and securities -----------------------------------------------------

    def create_issuer(self, *, isin_issuer_code: str | None = None, cin: str | None = None) -> int:
        if isin_issuer_code is not None and len(isin_issuer_code) != 4:
            raise SecurityMasterError(f"issuer code must be 4 characters: {isin_issuer_code!r}")
        row = self._conn.execute(
            "INSERT INTO ref.issuer (isin_issuer_code, cin) VALUES (%s, %s) RETURNING issuer_id",
            (isin_issuer_code, cin),
        ).fetchone()
        assert row is not None
        return int(row[0])

    def issuers_with_code(self, isin_issuer_code: str) -> list[int]:
        rows = self._conn.execute(
            "SELECT issuer_id FROM ref.issuer WHERE isin_issuer_code = %s ORDER BY issuer_id",
            (isin_issuer_code,),
        ).fetchall()
        return [int(r[0]) for r in rows]

    def create_security(
        self,
        *,
        asset_class: str,
        issuer_id: int | None = None,
        first_trade_date: dt.date | None = None,
    ) -> int:
        if asset_class not in ASSET_CLASSES:
            raise SecurityMasterError(f"unknown asset_class: {asset_class!r}")
        row = self._conn.execute(
            "INSERT INTO ref.security (issuer_id, asset_class, first_trade_date) "
            "VALUES (%s, %s, %s) RETURNING security_id",
            (issuer_id, asset_class, first_trade_date),
        ).fetchone()
        assert row is not None
        return int(row[0])

    def identify(self, security_id: int, *, asset_class: str, issuer_id: int | None) -> None:
        """What a security is that was known by its symbol alone: its first ISIN says it."""
        self._conn.execute(
            "UPDATE ref.security SET (asset_class, issuer_id) = (%s, %s) WHERE security_id = %s",
            (asset_class, issuer_id, security_id),
        )

    def securities(self) -> dict[int, tuple[str, dt.date | None]]:
        """Asset class and last session with a trade of every security."""
        rows = self._conn.execute(
            "SELECT security_id, asset_class, last_trade_date FROM ref.security"
        ).fetchall()
        return {row[0]: (row[1], row[2]) for row in rows}

    def traded(self, security_ids: Iterable[int], session: dt.date) -> None:
        """These securities had a trade in ``session``, the latest one so far."""
        self._conn.execute(
            "UPDATE ref.security SET last_trade_date = %s WHERE security_id = ANY(%s)",
            (session, list(security_ids)),
        )

    # -- attributes -----------------------------------------------------------------

    def set_attr(
        self,
        security_id: int,
        attr: Attr,
        value: str,
        *,
        valid_from: dt.date,
        valid_to: dt.date | None = None,
        published_at: dt.datetime,
        source_doc_id: int | None = None,
    ) -> Plan:
        """Assert that ``attr`` is ``value`` on ``[valid_from, valid_to)``.

        Another value on overlapping dates is superseded from ``valid_from``: that is how
        an ISIN change, a rename or a series change is recorded. Repeating a known fact
        changes nothing.
        """
        if attr is Attr.ISIN and not is_valid_isin(value):
            raise SecurityMasterError(f"not a valid ISIN: {value!r}")
        fact = AttrRow(
            security_id,
            attr.value,
            value,
            Period(valid_from, valid_to),
            ensure_aware(published_at),
            source_doc_id,
        )
        return self._apply(security_id, attr, lambda current: plan_assertion(current, fact))

    def end_attr(self, security_id: int, attr: Attr, *, valid_to: dt.date) -> Plan:
        """Record that ``attr`` has no value on or after ``valid_to``."""
        return self._apply(security_id, attr, lambda current: plan_end(current, valid_to))

    def change_isin(
        self,
        security_id: int,
        new_isin: str,
        *,
        effective: dt.date,
        published_at: dt.datetime,
        source_doc_id: int | None = None,
        allow_issuer_change: bool = False,
    ) -> Plan:
        """New ISIN for the same economic line (split, consolidation): same ``security_id``.

        The issuer code inside the ISIN is stable across such events (spec 02 s4), so a
        different code is refused unless the caller has confirmed it from the corporate
        action record.
        """
        old_isin = self.value(security_id, Attr.ISIN, on=effective)
        if old_isin is not None and not allow_issuer_change:
            old_code, new_code = isin_issuer_code(old_isin), isin_issuer_code(new_isin)
            if old_code != new_code:
                raise IssuerMismatchError(
                    f"security {security_id}: {old_isin} -> {new_isin} changes the issuer code "
                    f"({old_code} -> {new_code}); confirm with the corporate action record"
                )
        return self.set_attr(
            security_id,
            Attr.ISIN,
            new_isin,
            valid_from=effective,
            published_at=published_at,
            source_doc_id=source_doc_id,
        )

    def current_rows(self, security_id: int, attr: Attr) -> list[AttrRow]:
        """Rows of the current belief, ordered by valid time."""
        rows = self._conn.execute(
            f"SELECT {_ROW_COLUMNS} FROM ref.security_attr "  # noqa: S608 - fixed column list
            "WHERE security_id = %s AND attr = %s AND upper_inf(sys_period) "
            "ORDER BY lower(valid_period)",
            (security_id, attr.value),
        ).fetchall()
        return [_row(r) for r in rows]

    def rows_as_of(
        self,
        attrs: Iterable[Attr],
        *,
        system_ts: dt.datetime | None = None,
        knowledge_ts: dt.datetime | None = None,
        security_id: int | None = None,
    ) -> list[AttrRow]:
        """Attribute rows believed at ``system_ts`` (default: now) and published by
        ``knowledge_ts`` (default: no limit). Spec 02 s5.1 point-in-time read."""
        where = ["attr = ANY(%s)"]
        params: list[Any] = [[a.value for a in attrs]]
        if system_ts is None:
            where.append("upper_inf(sys_period)")
        else:
            where.append("sys_period @> %s::timestamptz")
            params.append(ensure_aware(system_ts))
        if knowledge_ts is not None:
            where.append("published_at <= %s")
            params.append(ensure_aware(knowledge_ts))
        if security_id is not None:
            where.append("security_id = %s")
            params.append(security_id)
        rows = self._conn.execute(
            f"SELECT {_ROW_COLUMNS} FROM ref.security_attr WHERE {' AND '.join(where)} "  # noqa: S608 - fixed fragments, values bound
            "ORDER BY security_id, attr, lower(valid_period)",
            params,
        ).fetchall()
        return [_row(r) for r in rows]

    def value(
        self,
        security_id: int,
        attr: Attr,
        *,
        on: dt.date,
        system_ts: dt.datetime | None = None,
        knowledge_ts: dt.datetime | None = None,
    ) -> str | None:
        """What ``attr`` was on date ``on``, as believed at ``system_ts`` using only
        information published by ``knowledge_ts``."""
        rows = self.rows_as_of(
            [attr], system_ts=system_ts, knowledge_ts=knowledge_ts, security_id=security_id
        )
        for row in rows:
            if row.period.contains(on):
                return row.value
        return None

    def identifier_index(
        self,
        *,
        system_ts: dt.datetime | None = None,
        knowledge_ts: dt.datetime | None = None,
    ) -> IdentifierIndex:
        """Snapshot for attaching many rows without a query per row."""
        return IdentifierIndex(
            self.rows_as_of(ATTACH_ATTRS, system_ts=system_ts, knowledge_ts=knowledge_ts)
        )

    def resolve_nse(
        self,
        *,
        trade_date: dt.date,
        isin: str | None = None,
        symbol: str | None = None,
        series: str | None = None,
    ) -> Resolution:
        return self.identifier_index().resolve_nse(
            trade_date=trade_date, isin=isin, symbol=symbol, series=series
        )

    def resolve_bse(
        self, *, trade_date: dt.date, isin: str | None = None, scrip_code: str | None = None
    ) -> Resolution:
        return self.identifier_index().resolve_bse(
            trade_date=trade_date, isin=isin, scrip_code=scrip_code
        )

    # -- internals ------------------------------------------------------------------

    def _apply(
        self, security_id: int, attr: Attr, planner: Callable[[list[AttrRow]], Plan]
    ) -> Plan:
        try:
            with self._conn.transaction():
                locked = self._conn.execute(
                    f"SELECT {_ROW_COLUMNS} FROM ref.security_attr "  # noqa: S608 - fixed column list
                    "WHERE security_id = %s AND attr = %s AND upper_inf(sys_period) "
                    "ORDER BY lower(valid_period) FOR UPDATE",
                    (security_id, attr.value),
                ).fetchall()
                plan = planner([_row(r) for r in locked])
                if plan.is_noop:
                    return plan
                # Taken after the row locks: later than the sys_period start of every row
                # this transaction can see, so closing a row never inverts its range.
                stamp_row = self._conn.execute("SELECT clock_timestamp()").fetchone()
                assert stamp_row is not None
                stamp = stamp_row[0]
                for row in plan.close:
                    self._conn.execute(
                        "UPDATE ref.security_attr "
                        "SET sys_period = tstzrange(lower(sys_period), %s) "
                        "WHERE security_id = %s AND attr = %s AND upper_inf(sys_period) "
                        "AND lower(valid_period) = %s",
                        (stamp, row.security_id, row.attr, row.period.start),
                    )
                for row in plan.insert:
                    self._conn.execute(
                        "INSERT INTO ref.security_attr (security_id, attr, value, valid_period, "
                        "published_at, sys_period, source_doc_id) "
                        "VALUES (%s, %s, %s, daterange(%s, %s, '[)'), %s, tstzrange(%s, NULL), %s)",
                        (
                            row.security_id,
                            row.attr,
                            row.value,
                            row.period.start,
                            row.period.end,
                            row.published_at,
                            stamp,
                            row.source_doc_id,
                        ),
                    )
                return plan
        except pg_errors.ExclusionViolation as exc:
            if exc.diag.constraint_name == "symbol_unique_in_time":
                raise IdentifierConflictError(
                    f"{attr.value} for security {security_id} is held by another security in "
                    f"an overlapping period: {exc.diag.message_detail}"
                ) from exc
            raise
