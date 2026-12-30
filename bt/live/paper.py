"""Paper books: every decision of a strategy filled with the code of the backtester (spec
11 s4.3, spec 08 s8.4; ticket P4-04).

Each evening ``close`` takes a book through the session that ended, ``context`` is what the
strategy then sees, and ``decide`` turns its target into orders for a later session. Both
writes are one row of an append-only log, and the book is read back from the last one.

``shadow`` and ``signal_parity`` compare the record with a backtest over the same sessions.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import math
from collections import Counter
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from decimal import Decimal
from typing import Any
from uuid import UUID

from psycopg import sql
from psycopg.types.json import Jsonb
from pydantic import TypeAdapter

from bt.common.errors import BTError
from bt.eval.event.engine import (
    Book,
    Context,
    DayRecord,
    EventConfig,
    EventEngine,
    EventResult,
    Strategy,
    TargetPortfolio,
)
from bt.eval.event.fills import Order
from bt.eval.event.ledger import Ledger
from bt.eval.registry import TrialRegistry
from bt.live.chain import Connection

NAV_DAILY, DECISIONS = "live.paper_nav_daily", "live.paper_decisions"  # chained logs
# Spec 08 s8.4: at most 0.5% of NAV on 95% of the days and never more than 2%.
USUAL, SHARE, WORST = 0.005, 0.95, 0.02

_ORDERS = TypeAdapter(list[Order])
_TARGET = TypeAdapter(TargetPortfolio)
_dumps = functools.partial(json.dumps, allow_nan=False, default=str)
_Weights = Mapping[int, float]


class PaperError(BTError):
    """A step that does not follow from what is on record."""


@dataclass(frozen=True)
class Parity:
    """Distance between two books for each session: the sum over all names of the
    difference in weight (L1), as a share of NAV."""

    distance: Mapping[dt.date, float]

    def __post_init__(self) -> None:
        if not self.distance:
            raise PaperError("there is no session to compare")

    @property
    def usual(self) -> float:
        """Share of the sessions on which the books agree within 0.5% of NAV."""
        return sum(d <= USUAL for d in self.distance.values()) / len(self.distance)

    @property
    def worst(self) -> float:
        return max(self.distance.values())

    @property
    def passed(self) -> bool:
        return self.usual >= SHARE and self.worst <= WORST


def _parity(ours: Mapping[dt.date, _Weights], theirs: Mapping[dt.date, _Weights]) -> Parity:
    distance = {}
    for day in sorted(ours.keys() | theirs.keys()):
        a, b = ours.get(day, {}), theirs.get(day, {})
        distance[day] = math.fsum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in a.keys() | b.keys())
    return Parity(distance)


def _weights(quantities: Mapping[int, int], marks: Mapping[int, Decimal], nav: float) -> _Weights:
    return {sid: held * float(marks[sid]) / nav for sid, held in quantities.items()}


def _target_weights(target: TargetPortfolio, marks: Mapping[int, Decimal], nav: float) -> _Weights:
    if target.weights is not None:
        return target.weights
    assert target.quantities is not None
    return _weights(target.quantities, marks, nav)


@dataclass(frozen=True)
class _Close:
    """One row of the record, with the decision that followed."""

    session: dt.date
    nav: float
    settings: Mapping[str, str]
    book: Book
    target: TargetPortfolio | None


class PaperBook:
    """The book ``name``. ``config.data_snapshot_id`` is the release of the evening; every
    other setting stays what it was on the first day."""

    def __init__(self, conn: Connection, name: str, config: EventConfig, code_git_sha: str) -> None:
        self._conn = conn
        self.name = name
        self.config = config
        self._sha = code_git_sha
        self._settings = {k: v for k, v in config.settings().items() if k != "data_snapshot_id"}

    def standing(self) -> tuple[dt.date | None, frozenset[int]]:
        """The last session on record, and what the book holds or has orders for."""
        last = self._last()
        if last is None:
            return None, frozenset()
        orders = frozenset(order.security_id for order in last.book.orders)
        return last.session, orders | last.book.ledger.positions.keys()

    def values(self) -> dict[dt.date, float]:
        """NAV at each close on record."""
        return dict(
            self._conn.execute(
                "SELECT session, nav FROM live.paper_nav_daily WHERE book = %s ORDER BY session",
                [self.name],
            ).fetchall()
        )

    # ------------------------------------------------------------------------ evening

    def close(self, engine: EventEngine, session: dt.date) -> DayRecord:
        """Corporate actions, settlement, fills and marks of ``session``. The first call
        opens the book. The session after the last one on record is the only one that can
        follow, and it needs bars: check the day's data before."""
        last = self._last()
        if last is None:
            book = Book.opened(self.config)
        else:
            book, following = last.book, engine.calendar.shift(last.session, 1)
            if session != following:
                raise PaperError(f"{self.name}: the next session is {following}, not {session}")
        if not engine.market.bars(session):
            raise PaperError(f"{self.name}: there are no bars for {session}")
        result = EventResult(self.config.hypothesis_id, [], [], [])
        day = engine.trade(book, session, self.config, result, Counter())
        self._insert(
            NAV_DAILY,
            session=session,
            settings=self._settings,
            nav=day.nav,
            free=day.free,
            blocked=day.blocked,
            unsettled=day.unsettled,
            costs=day.costs,
            slip=day.slip,
            stale=day.stale,
            fills=[asdict(fill) for fill in result.fills],
            actions=[asdict(action) for action in result.actions],
            payouts=[asdict(payout) for payout in result.payouts],
            state={
                "ledger": book.ledger.state(),
                "marks": book.marks,
                "orders": _ORDERS.dump_python(book.orders, mode="json"),
            },
        )
        return day

    def context(self, engine: EventEngine, session: dt.date) -> Context:
        """What the strategy sees on the evening of ``session``."""
        last = self._closed(session)
        return engine.context(last.book, session, last.nav, self.config)

    def decide(
        self, engine: EventEngine, session: dt.date, target: TargetPortfolio, run_id: UUID
    ) -> list[Order]:
        """Orders towards ``target`` in place of all open ones. The database refuses a
        decision that comes after the open of the day on which it would fill. Without a
        decision the open orders stay."""
        last = self._closed(session)
        if last.target is not None:
            raise PaperError(f"{self.name}: {session} has its decision already")
        eligible = engine.calendar.shift(session, self.config.delay_days)
        engine.decide(last.book, session, eligible, target, last.nav, self.config)
        self._insert(
            DECISIONS,
            session=session,
            eligible_from=eligible,
            run_id=run_id,
            target=_TARGET.dump_python(target, mode="json"),
            orders=_ORDERS.dump_python(last.book.orders, mode="json"),
        )
        return last.book.orders

    # ----------------------------------------------------------------- against a backtest

    def shadow(self, engine: EventEngine) -> Parity:
        """The holdings of every day against one backtest that gets the same targets.
        ``engine`` has the market data of exactly the sessions on record."""
        record = self._record(engine)
        held: dict[dt.date, _Weights] = {}

        def watch(day: DayRecord, book: Book, _: TargetPortfolio | None) -> None:
            held[day.session] = _weights(book.ledger.positions, book.marks, day.nav)

        engine.replay({c.session: c.target for c in record if c.target}, self.config, watch)
        ours = {c.session: _weights(c.book.ledger.positions, c.book.marks, c.nav) for c in record}
        return _parity(ours, held)

    def signal_parity(
        self, engine: EventEngine, strategy: Strategy, registry: TrialRegistry | None = None
    ) -> Parity:
        """The targets on record against those of the strategy in a backtest over the same
        sessions. That run is a trial of its hypothesis."""
        record = self._record(engine)
        decided: dict[dt.date, _Weights] = {}

        def watch(day: DayRecord, book: Book, target: TargetPortfolio | None) -> None:
            if target is not None:
                decided[day.session] = _target_weights(target, book.marks, day.nav)

        engine.run(strategy, self.config, registry=registry, on_day=watch)
        # The backtest takes no decision that could only fill after its last session.
        ours = {
            c.session: _target_weights(c.target, c.book.marks, c.nav)
            for c in record[: -self.config.delay_days]
            if c.target is not None
        }
        return _parity(ours, decided)

    # --------------------------------------------------------------------------- record

    def _insert(self, log: str, **values: object) -> None:
        row = {
            "book": self.name,
            "code_git_sha": self._sha,
            "data_snapshot_id": self.config.data_snapshot_id,
            **values,
        }
        query = sql.SQL("INSERT INTO {} ({}) VALUES ({})").format(
            sql.Identifier(*log.split(".")),
            sql.SQL(", ").join(map(sql.Identifier, row)),
            sql.SQL(", ").join(sql.Placeholder() * len(row)),
        )
        cells = [
            Jsonb(cell, dumps=_dumps) if isinstance(cell, dict | list | tuple) else cell
            for cell in row.values()
        ]
        self._conn.execute(query, cells)

    def _rows(self, last_only: bool = False) -> list[_Close]:
        rows = self._conn.execute(
            """
            SELECT session, nav, settings, state, target, orders
              FROM live.paper_nav_daily LEFT JOIN live.paper_decisions USING (book, session)
             WHERE book = %s ORDER BY session DESC LIMIT %s
            """,
            (self.name, 1 if last_only else None),
        ).fetchall()
        return [self._read(*row) for row in reversed(rows)]

    def _read(
        self,
        session: dt.date,
        nav: float,
        settings: Mapping[str, str],
        state: Mapping[str, Any],
        target: Mapping[str, Any] | None,
        orders: list[dict[str, Any]] | None,
    ) -> _Close:
        if settings != self._settings:
            changed = sorted(k for k in self._settings if settings.get(k) != self._settings[k])
            raise PaperError(f"{self.name}: {changed} changed; a changed book needs a new name")
        open_orders = state["orders"] if orders is None else orders
        book = Book(
            Ledger.from_state(
                state["ledger"], usable_sale_proceeds=self.config.usable_sale_proceeds
            ),
            {int(sid): Decimal(mark) for sid, mark in state["marks"].items()},
            _ORDERS.validate_python(open_orders),
        )
        decided = None if target is None else _TARGET.validate_python(target)
        return _Close(session, nav, settings, book, decided)

    def _last(self) -> _Close | None:
        return next(iter(self._rows(last_only=True)), None)

    def _closed(self, session: dt.date) -> _Close:
        last = self._last()
        if last is None or last.session != session:
            closed = "never" if last is None else last.session
            raise PaperError(f"{self.name}: {session} is not the last closed session ({closed})")
        return last

    def _record(self, engine: EventEngine) -> list[_Close]:
        record = self._rows()
        if tuple(c.session for c in record) != engine.market.sessions:
            raise PaperError(f"{self.name}: the market data has other sessions than the record")
        return record
