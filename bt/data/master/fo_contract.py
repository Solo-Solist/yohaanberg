"""F&O contract master: stable contract ids, lot-size history, observed expiries (P1-07).

A contract is ``(exchange, underlying symbol, instrument type, expiry, strike, option
type)``. The exchange token is not part of it: tokens are reused after expiry, so a reused
token on a new contract gets a new ``contract_id`` (spec 02 AT-13).

Lot sizes are a dated attribute of a contract, not part of its identity. An exchange lot
revision changes the lot of a listed contract without changing what the contract is (the
far-month Nifty contracts went from 25 to 75 while listed), so the history is a list of
change points ``(effective_date, lot_size)`` per contract.

Expiries come from the files, never from weekday rules (spec 02 s3.2). ``observed_expiries``
turns the master into the input ``bt.common.calendars.ExpiryCalendar`` expects.

The planning half of this module is pure; ``FoContractMaster`` applies plans to Postgres.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import psycopg

from bt.common.calendars import Cycle, ObservedExpiries
from bt.data.parsers.fo_bhavcopy import ContractKey, FoEodRow

LotPoint = tuple[dt.date, int]  # the lot size seen from this date on


class FoContractError(Exception):
    """A contract-master rule was violated."""


class LotHistoryConflictError(FoContractError):
    """A late-ingested session contradicts the lot history built from later sessions.

    Change points are exact when sessions arrive in date order. A session ingested out of
    order that disagrees with them cannot be placed without the per-day lot sizes, which
    live in ``fo_eod``: rebuild the contract's history from there.
    """


@dataclass(frozen=True, slots=True)
class Contract:
    contract_id: int
    exchange: str
    key: ContractKey
    first_trade_date: dt.date
    last_trade_date: dt.date
    lots: tuple[LotPoint, ...] = ()  # ascending by date, no two neighbours equal

    def lot_on(self, day: dt.date) -> int | None:
        """Lot size in force on ``day``; ``None`` before the first observation."""
        current: int | None = None
        for effective, lot in self.lots:
            if effective > day:
                break
            current = lot
        return current


def observe_lot(
    lots: Sequence[LotPoint], last_trade_date: dt.date | None, day: dt.date, lot: int
) -> tuple[LotPoint, ...]:
    """Lot history after seeing ``lot`` on ``day``.

    ``last_trade_date`` is the latest session already applied to the contract (``None``
    for a new contract). In date order this is a plain append-on-change. A same-day
    re-ingest corrects that day's point. An earlier session may extend the history
    backwards; one that contradicts it raises :class:`LotHistoryConflictError`.
    """
    if lot <= 0:
        raise FoContractError(f"lot size must be positive, got {lot}")
    points = dict(lots)
    before = [d for d in points if d <= day]
    in_force = points[max(before)] if before else None
    in_order = last_trade_date is None or day >= last_trade_date
    if in_force == lot:
        return tuple(lots)
    if not in_order and before and max(before) != day:
        raise LotHistoryConflictError(
            f"lot {lot} on {day} contradicts lot {in_force} in force since {max(before)}"
        )
    points[day] = lot
    out: list[LotPoint] = []
    for effective in sorted(points):
        if out and out[-1][1] == points[effective]:
            continue
        out.append((effective, points[effective]))
    return tuple(out)


@dataclass(frozen=True, slots=True)
class NewContract:
    key: ContractKey
    trade_date: dt.date
    lot_size: int | None


@dataclass(frozen=True, slots=True)
class LotUpdate:
    contract_id: int
    lots: tuple[LotPoint, ...]  # the whole history, replacing what is stored


@dataclass(frozen=True, slots=True)
class DayPlan:
    """What one session's file changes in the master."""

    trade_date: dt.date
    new: tuple[NewContract, ...] = ()
    extend: tuple[int, ...] = ()  # contract ids whose first/last trade date moves
    lot_updates: tuple[LotUpdate, ...] = ()
    unchanged: int = 0


def plan_day(
    known: Mapping[ContractKey, Contract], rows: Iterable[FoEodRow], trade_date: dt.date
) -> DayPlan:
    """Plan the master changes for the rows of one session (one row per contract)."""
    new: list[NewContract] = []
    extend: list[int] = []
    lot_updates: list[LotUpdate] = []
    unchanged = 0
    seen: set[ContractKey] = set()
    for row in rows:
        if row.trade_date != trade_date:
            raise FoContractError(f"row dated {row.trade_date} in the plan for {trade_date}")
        if row.key in seen:
            raise FoContractError(f"contract listed twice on {trade_date}: {row.key}")
        seen.add(row.key)
        contract = known.get(row.key)
        if contract is None:
            new.append(NewContract(row.key, trade_date, row.lot_size))
            continue
        touched = False
        if not contract.first_trade_date <= trade_date <= contract.last_trade_date:
            extend.append(contract.contract_id)
            touched = True
        if row.lot_size is not None:
            lots = observe_lot(contract.lots, contract.last_trade_date, trade_date, row.lot_size)
            if lots != contract.lots:
                lot_updates.append(LotUpdate(contract.contract_id, lots))
                touched = True
        unchanged += not touched
    return DayPlan(trade_date, tuple(new), tuple(extend), tuple(lot_updates), unchanged)


# --- observed expiries -----------------------------------------------------------------


def classify_expiries(
    contracts: Iterable[tuple[str, dt.date]],
) -> tuple[tuple[dt.date, Cycle], ...]:
    """Monthly or weekly for each expiry of one underlying, from the contracts listed.

    ``contracts`` is ``(instrument_type, expiry_date)`` pairs. An expiry that carries a
    future is a monthly one (futures list monthly expiries only). With options alone, the
    last expiry of a calendar month is the monthly one and the rest are weekly.
    """
    with_future: set[dt.date] = set()
    expiries: set[dt.date] = set()
    for instrument_type, expiry in contracts:
        expiries.add(expiry)
        if instrument_type.startswith("FUT"):
            with_future.add(expiry)
    last_of_month: dict[tuple[int, int], dt.date] = {}
    for expiry in expiries:
        month = (expiry.year, expiry.month)
        last_of_month[month] = max(expiry, last_of_month.get(month, expiry))
    futures_months = {(e.year, e.month) for e in with_future}
    out: list[tuple[dt.date, Cycle]] = []
    for expiry in sorted(expiries):
        month = (expiry.year, expiry.month)
        monthly = expiry in with_future or (
            month not in futures_months and expiry == last_of_month[month]
        )
        out.append((expiry, Cycle.MONTHLY if monthly else Cycle.WEEKLY))
    return tuple(out)


# --- Postgres --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class IngestReport:
    trade_date: dt.date
    created: int
    extended: int
    lot_changes: int
    unchanged: int
    contract_ids: Mapping[ContractKey, int] = field(default_factory=dict)


_COLUMNS = (
    "contract_id, exchange, underlying_symbol, instrument_type, expiry_date, strike, "
    "option_type, first_trade_date, last_trade_date"
)


class FoContractMaster:
    """``ref.fo_contract`` and ``ref.fo_contract_lot``. The caller owns the transaction."""

    def __init__(self, conn: psycopg.Connection[tuple[Any, ...]]) -> None:
        self._conn = conn

    def _contracts(self, where: str, params: Sequence[object]) -> list[Contract]:
        rows = self._conn.execute(
            f"SELECT {_COLUMNS} FROM ref.fo_contract WHERE {where} ORDER BY contract_id",  # noqa: S608
            params,
        ).fetchall()
        ids = [row[0] for row in rows]
        lots: dict[int, list[LotPoint]] = {}
        if ids:
            for contract_id, effective, lot in self._conn.execute(
                "SELECT contract_id, effective_date, lot_size FROM ref.fo_contract_lot "
                "WHERE contract_id = ANY(%s) ORDER BY contract_id, effective_date",
                (ids,),
            ):
                lots.setdefault(contract_id, []).append((effective, lot))
        return [
            Contract(
                contract_id=row[0],
                exchange=row[1],
                key=(row[2], row[3], row[4], _strike(row[5]), row[6]),
                first_trade_date=row[7],
                last_trade_date=row[8],
                lots=tuple(lots.get(row[0], ())),
            )
            for row in rows
        ]

    def for_expiries(
        self, exchange: str, expiries: Iterable[dt.date]
    ) -> dict[ContractKey, Contract]:
        """Every contract of ``exchange`` expiring on one of ``expiries``."""
        found = self._contracts(
            "exchange = %s AND expiry_date = ANY(%s)", (exchange, sorted(set(expiries)))
        )
        return {contract.key: contract for contract in found}

    def get(self, contract_id: int) -> Contract:
        found = self._contracts("contract_id = %s", (contract_id,))
        if not found:
            raise FoContractError(f"no contract {contract_id}")
        return found[0]

    def find(self, exchange: str, key: ContractKey) -> Contract | None:
        underlying, instrument_type, expiry, strike, option_type = key
        found = self._contracts(
            "exchange = %s AND underlying_symbol = %s AND instrument_type = %s "
            "AND expiry_date = %s AND strike IS NOT DISTINCT FROM %s "
            "AND option_type IS NOT DISTINCT FROM %s",
            (exchange, underlying, instrument_type, expiry, strike, option_type),
        )
        return found[0] if found else None

    def ingest_day(
        self, exchange: str, trade_date: dt.date, rows: Sequence[FoEodRow]
    ) -> IngestReport:
        """Apply one session's rows and return the ``contract_id`` of each of them."""
        known = self.for_expiries(exchange, {row.expiry_date for row in rows})
        plan = plan_day(known, rows, trade_date)
        ids = {key: contract.contract_id for key, contract in known.items()}
        with self._conn.transaction(), self._conn.cursor() as cur:
            if plan.new:
                cur.executemany(
                    "INSERT INTO ref.fo_contract (exchange, underlying_symbol, instrument_type, "
                    "expiry_date, strike, option_type, first_trade_date, last_trade_date) "
                    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING contract_id",
                    [(exchange, *new.key, trade_date, trade_date) for new in plan.new],
                    returning=True,
                )
                created: list[tuple[int, NewContract]] = []
                for new in plan.new:
                    row = cur.fetchone()
                    if row is None:
                        raise FoContractError("insert returned no contract_id")
                    created.append((row[0], new))
                    cur.nextset()
                ids.update({new.key: contract_id for contract_id, new in created})
                with_lot = [(cid, trade_date, n.lot_size) for cid, n in created if n.lot_size]
                if with_lot:
                    cur.executemany(
                        "INSERT INTO ref.fo_contract_lot (contract_id, effective_date, lot_size) "
                        "VALUES (%s, %s, %s)",
                        with_lot,
                    )
            if plan.extend:
                cur.execute(
                    "UPDATE ref.fo_contract SET "
                    "first_trade_date = LEAST(first_trade_date, %s), "
                    "last_trade_date = GREATEST(last_trade_date, %s) "
                    "WHERE contract_id = ANY(%s)",
                    (trade_date, trade_date, list(plan.extend)),
                )
            if plan.lot_updates:
                cur.execute(
                    "DELETE FROM ref.fo_contract_lot WHERE contract_id = ANY(%s)",
                    ([update.contract_id for update in plan.lot_updates],),
                )
                cur.executemany(
                    "INSERT INTO ref.fo_contract_lot (contract_id, effective_date, lot_size) "
                    "VALUES (%s, %s, %s)",
                    [
                        (update.contract_id, effective, lot)
                        for update in plan.lot_updates
                        for effective, lot in update.lots
                    ],
                )
        return IngestReport(
            trade_date=trade_date,
            created=len(plan.new),
            extended=len(plan.extend),
            lot_changes=len(plan.lot_updates),
            unchanged=plan.unchanged,
            contract_ids={row.key: ids[row.key] for row in rows},
        )

    def lot_size(self, contract_id: int, day: dt.date) -> int | None:
        row = self._conn.execute(
            "SELECT lot_size FROM ref.fo_contract_lot WHERE contract_id = %s "
            "AND effective_date <= %s ORDER BY effective_date DESC LIMIT 1",
            (contract_id, day),
        ).fetchone()
        return None if row is None else int(row[0])

    def observed_expiries(self, exchange: str, underlying_symbol: str) -> ObservedExpiries | None:
        """Expiries of every contract listed for the underlying, for ``ExpiryCalendar``.

        Coverage runs from the first session a contract of the underlying traded to the
        last expiry known: inside it the master is the only truth, outside it the calendar
        falls back to rules. ``None`` when the master has no contract for the underlying.
        """
        rows = self._conn.execute(
            "SELECT DISTINCT instrument_type, expiry_date FROM ref.fo_contract "
            "WHERE exchange = %s AND underlying_symbol = %s",
            (exchange, underlying_symbol),
        ).fetchall()
        if not rows:
            return None
        span = self._conn.execute(
            "SELECT min(first_trade_date), max(expiry_date) FROM ref.fo_contract "
            "WHERE exchange = %s AND underlying_symbol = %s",
            (exchange, underlying_symbol),
        ).fetchall()[0]
        return ObservedExpiries(
            coverage_start=span[0],
            coverage_end=span[1],
            expiries=classify_expiries((row[0], row[1]) for row in rows),
        )


def _strike(value: Decimal | None) -> Decimal | None:
    return None if value is None else value.quantize(Decimal("0.0001"))
