"""``live.plans``: what each evening decided for each book, or why it decided nothing (the
``target_portfolios`` of spec 11 s4.1; ticket P4-03).

The next evening takes the exposure of the last plan from here, the alarms their forecast of
the day (``bt/live/nav.py``), and the terminal the targets.
"""

from __future__ import annotations

import datetime as dt
import functools
import json
import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Self
from uuid import UUID

from psycopg.types.json import Jsonb
from pydantic import TypeAdapter

from bt.live.chain import Connection
from bt.live.tickets import Sheet
from bt.portfolio.limits import Limit, in_words
from bt.portfolio.route import Kind
from bt.portfolio.sizing import Exposure

_dumps = functools.partial(json.dumps, allow_nan=False)


@dataclass(frozen=True)
class Run:
    """What everything has in common that a run puts on record."""

    run_id: UUID
    as_of: dt.datetime
    strategy_id: str
    strategy_version: str
    code_git_sha: str
    data_snapshot_id: str  # release of the lake


@dataclass(frozen=True)
class Position:
    """A share that the book has or is to have. Weights are shares of NAV."""

    symbol: str
    security_id: int
    held: int
    target: int  # once the tickets are filled
    weight: float | None  # none without a price
    goal: float
    benchmark: float
    expected: float | None  # return against the market until the horizon of the strategy
    waits: str = ""  # why it does not trade in the session


@dataclass(frozen=True)
class Level:
    """A measure of the book against its limits, once the tickets are filled."""

    name: str
    where: str
    value: float | None  # none: no end to it, as the days to sell a share without trades
    soft: float | None
    hard: float | None
    action: str

    @classmethod
    def of(cls, limit: Limit) -> Self:
        value = limit.value if math.isfinite(limit.value) else None
        return cls(limit.name, limit.where, value, limit.soft, limit.hard, limit.action)

    def __str__(self) -> str:
        level = self.soft if self.hard is None or self.action == "alert" else self.hard
        value = math.inf if self.value is None else self.value
        return in_words(self.name, self.where, value, level or 0.0)


@dataclass(frozen=True)
class Report:
    exposure: Exposure
    positions: tuple[Position, ...]
    limits: tuple[Level, ...]
    missing: tuple[str, ...]  # scenarios that could not be run
    factors: Mapping[int, Mapping[str, float]]  # their weights in the score, by horizon
    sheet: Sheet


@dataclass(frozen=True)
class Made:
    """The plan of one book for one session."""

    kind: Kind
    nav: float
    volatility: float  # expected in that session, a share of NAV
    var: float  # one day, 99%, the same
    report: Report


_REPORT = TypeAdapter(Report)


def write(
    conn: Connection, run: Run, book: str, session: dt.date, plan: Made | str, *, paper: bool
) -> None:
    """``plan``: a text says why there is none."""
    row = {**asdict(run), "book": book, "session": session, "paper": paper}
    if isinstance(plan, str):
        row |= dict.fromkeys(("kind", "nav", "volatility", "var", "report")) | {"problem": plan}
    else:
        row |= {name: getattr(plan, name) for name in ("kind", "nav", "volatility", "var")}
        report = _REPORT.dump_python(plan.report, mode="json")
        row |= {"problem": None, "report": Jsonb(report, dumps=_dumps)}
    conn.execute(
        """
        INSERT INTO live.plans (run_id, as_of, strategy_id, strategy_version, code_git_sha,
                                data_snapshot_id, book, session, paper, problem, kind, nav,
                                volatility, var, report)
        VALUES (%(run_id)s, %(as_of)s, %(strategy_id)s, %(strategy_version)s, %(code_git_sha)s,
                %(data_snapshot_id)s, %(book)s, %(session)s, %(paper)s, %(problem)s, %(kind)s,
                %(nav)s, %(volatility)s, %(var)s, %(report)s)
        """,
        row,
    )


def read(report: Mapping[str, object]) -> Report:
    return _REPORT.validate_python(report)


def made_from(conn: Connection, book: str, session: dt.date) -> set[str]:
    """The releases from which the book has a plan for ``session``."""
    query = """
        SELECT data_snapshot_id FROM live.plans
         WHERE book = %s AND session = %s AND problem IS NULL
    """
    return {release for (release,) in conn.execute(query, [book, session]).fetchall()}


def last(conn: Connection, book: str) -> dt.date | None:
    """The last session that the book has a plan for."""
    query = "SELECT max(session) FROM live.plans WHERE book = %s AND problem IS NULL"
    session: dt.date | None
    [(session,)] = conn.execute(query, [book]).fetchall()
    return session


def before(conn: Connection, book: str, session: dt.date) -> tuple[Exposure | None, dt.date | None]:
    """Of the plans for earlier sessions: the exposure of the last one, and the last session
    that had the tickets of a full plan."""
    exposure = conn.execute(
        "SELECT report -> 'exposure' FROM live.plans "
        "WHERE book = %s AND session < %s AND problem IS NULL ORDER BY seq DESC LIMIT 1",
        [book, session],
    ).fetchone()
    [(full,)] = conn.execute(
        "SELECT max(session) FROM live.plans WHERE book = %s AND session < %s AND kind <> 'risk'",
        [book, session],
    ).fetchall()
    return Exposure(**exposure[0]) if exposure else None, full
