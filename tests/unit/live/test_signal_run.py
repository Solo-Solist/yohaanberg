"""P4-03: what the signal run puts on record and what it says, without a database."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal
from types import SimpleNamespace as Some
from typing import Any
from uuid import UUID

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.errors import BTError
from bt.common.timeutil import IST
from bt.eval.event.engine import EventConfig, TargetPortfolio
from bt.jobs import signals as job
from bt.live.plans import Level, Made, Position, Report, Run
from bt.live.tickets import Sheet
from bt.portfolio.sizing import Exposure
from bt.strategies import e2
from tests.unit.live.test_ticket_export import SALE, SHEET
from tests.unit.signals.market_fixtures import made_up
from tests.unit.strategies.test_e2 import CONFIG

NAN = float("nan")
TUE, WED = dt.date(2026, 12, 22), dt.date(2026, 12, 23)
RUN = Run(UUID(int=7), dt.datetime(2026, 12, 21, 20, 45, tzinfo=IST), "E2", "1", "a" * 40, "snap")


@pytest.mark.parametrize(
    ("now", "session"),
    [
        ("2026-12-21 20:45", "2026-12-22"),
        ("2026-12-22 08:59", "2026-12-22"),
        ("2026-12-22 09:00", "2026-12-23"),
        ("2026-12-25 08:00", "2026-12-28"),  # Christmas, a Friday
        ("2026-12-27 08:00", "2026-12-28"),
    ],
)
def test_the_next_session_to_decide_on(nse: TradingCalendar, now: str, session: str) -> None:
    then = dt.datetime.fromisoformat(now).replace(tzinfo=IST)
    assert job.upcoming(nse, then) == dt.date.fromisoformat(session)


def tonight(**outlook: Any) -> Any:
    return Some(run=RUN, outlook=Some(symbols={1: "A", 2: "B", 3: "C", 4: "D"}, **outlook))


def test_the_score_of_each_share_goes_on_record() -> None:
    before = np.full(3, 9.0)
    signals = Some(
        ids=(1, 2, 3),
        score=np.array([before, [0.123456789, NAN, -1.5]]),
        factors={"VOL_252": np.array([before, [NAN, 1.0, 2.0]]), "MOM": np.array([before, before])},
        calibrated=Some(
            expected={5: np.array([before, [0.01, 0.02, 0.03]]), 21: np.array([before, before])},
            top=np.array([before, [0.4, 0.5, 0.6]]),
            bottom=np.array([before, [0.3, 0.2, 0.1]]),
        ),
    )
    first, last = job.scores(tonight(signals=signals))
    assert (first.symbol, first.security_id, first.value) == ("A", 1, 0.123457)
    assert (last.symbol, last.security_id, last.value) == ("C", 3, -1.5)
    assert first.feature_refs == ("VOL_252", "MOM")
    assert first.payload == {
        "expected": {"5": 0.01, "21": 9.0},
        "top": 0.4,
        "bottom": 0.3,
        "factors": [None, 9.0],
    }


def test_every_share_that_a_book_has_or_is_to_have_is_in_its_plan() -> None:
    outlook = {
        "inputs": Some(risk=Some(ids=(1, 2, 3, 4)), benchmark=np.array([0.4, 0.3, 0.2, 0.1])),
        "price": np.array([100.0, 200.0, 50.0, 10.0]),
        "expected": np.array([0.01, -0.02, 0.03, 0.0]),
        "waits": {2: "no price", 4: "not in the book"},
        "signals": Some(fits={21: [Some(weights={"MOM": 0.1}), Some(weights={"MOM": 0.7})]}),
    }
    sheet = Sheet(WED, RUN.as_of, (), (), 1.0)
    limit = Some(
        name="top10_gross", where="", value=float("inf"), soft=None, hard=1, action="block"
    )
    decision: Any = Some(
        kind="risk",
        plan=Some(exposure=Exposure(0.9, 1.0, 1.0)),
        target={1: 10, 3: 20},
        after=Some(limits=(limit,), missing=("IL&FS",)),
        sheet=sheet,
        volatility=0.011,
        var=0.02,
    )
    account = e2.Account({1: 10, 2: 5, 999: 7}, 10_000.0, {}, None, None)
    plan = job.made(tonight(**outlook), account, decision)
    assert (plan.kind, plan.nav, plan.volatility, plan.var) == ("risk", 10_000.0, 0.011, 0.02)
    assert plan.report == Report(
        Exposure(0.9, 1.0, 1.0),
        (
            Position("A", 1, 10, 10, 0.1, 0.1, 0.4, 0.01),
            Position("C", 3, 0, 20, 0.0, 0.1, 0.2, 0.03),
            Position("999", 999, 7, 0, None, 0.0, 0.0, None, "not in the risk model"),
            Position("B", 2, 5, 0, 0.1, 0.0, 0.3, -0.02, "no price"),
        ),
        (Level("top10_gross", "", None, None, 1, "block"),),
        ("IL&FS",),
        {21: {"MOM": 0.7}},
        sheet,
    )


def test_a_paper_book_goes_through_the_days_as_the_market_did(nse: TradingCalendar) -> None:
    """Bought on Monday, split on Tuesday."""
    market = made_up(nse, rows=120, names=4)
    market.split(0, 119, 2)
    evening: Any = Some(view=market.view(), config=CONFIG, calendar=nse)
    engine = job.paper_engine(evening, market.ids, 3)
    held = dict[dt.date, dict[int, int]]()
    engine.replay(
        {market.days[-3]: TargetPortfolio(quantities={101: 1000, 102: 1000})},
        EventConfig("E2-1", Decimal(10_000_000), data_snapshot_id="snap"),
        lambda day, book, _: held.update({day.session: dict(book.ledger.positions)}),
    )
    assert [held[day] for day in market.days[-3:]] == [
        {},
        {101: 1000, 102: 1000},
        {101: 2000, 102: 1000},
    ]


# --------------------------------------------------------------------------- the messages


def paper(orders: int = 0, filled: int = 0) -> job.Paper:
    book = job.Paper(None, CONFIG, RUN)  # type: ignore[arg-type]
    book.orders, book.filled = orders, filled
    return book


def broker(before: Any = None) -> job.Broker:
    book = job.Broker(None, "E2", None, None, ())  # type: ignore[arg-type]
    book.before = before
    return book


POSITIONS = (
    Position("INFY", 1, 10, 10, 0.4, 0.45, 0.1, 0.01),
    Position("TCS", 2, 10, 10, 0.4, 0.45, 0.1, 0.01, "in the ban period"),
    Position("NEW", 3, 0, 0, 0.0, 0.0, 0.1, 0.01, "no price"),
)
LEVELS = (
    Level("var_1d_99", "", 0.021, 0.015, 0.02, "block"),
    Level("single_name_long", "INFY", 0.042, 0.02, 0.03, "block"),
    Level("days_to_liquidate_name", "TCS", None, 1.0, 5.0, "alert"),
    Level("cvar_1d_975", "", 0.01, 0.015, 0.02, "none"),
)
PLAN = Made(
    "rebalance",
    12_345_678.0,
    0.0112,
    0.0251,
    Report(Exposure(1.0, 1.0, 1.0), POSITIONS, LEVELS, (), {}, SHEET),
)
ONE = replace(PLAN, report=replace(PLAN.report, sheet=replace(SHEET, tickets=(SALE,))))


def test_what_is_said_of_a_book() -> None:
    head = (
        "E2: the plan of the week, 2 trades, 1 left out. Rs 1,23,45,678, 90% in shares "
        "afterwards, expected to move 1.12% in the day, VaR 2.51%."
    )
    rest = [
        "Over a hard level: VaR of a day 2.10% (at most 2.00%), weight of INFY 4.2% (at most 3.0%)",
        "Over a soft level: days to sell TCS without end (at most 1.0)",
        "TCS waits: in the ban period",
    ]
    tickets = [
        "1. SELL 30,001 M&M, limit 2,985.00",
        "2. SELL 40,400 INFY26JUNFUT, limit 1,500.05",
    ]
    assert job.lines_of(broker(), PLAN) == [head, *rest, *tickets]
    name = CONFIG.strategy.paper_book
    filled = "Orders of the day before: 19 of 20 filled."
    assert job.lines_of(paper(20, 19), PLAN) == [
        head.replace("E2", name),
        *rest[:2],
        filled,
        rest[2],
    ]
    assert job.lines_of(paper(), PLAN) == [head.replace("E2", name), *rest]


def test_a_book_that_is_being_built_is_far_from_the_index_in_everything() -> None:
    first, wait = job.lines_of(paper(), replace(PLAN, kind="build"))
    assert "a book that is being built, 2 trades" in first
    assert wait == "TCS waits: in the ban period"


def test_one_message_for_all_books() -> None:
    alert = job.told(TUE, [(paper(), ONE), (broker(), PLAN)])
    assert (alert.key, alert.severity) == ("signals:2026-12-22", "P3")
    assert alert.title == "Tue 22 Dec: 1 trade on paper, 2 tickets for E2"
    assert alert.body.splitlines() == job.lines_of(paper(), ONE) + job.lines_of(broker(), PLAN)


@pytest.mark.parametrize(
    ("before", "severity", "title"),
    [
        (SHEET.tickets, "P3", "the tickets for E2 stay as they are"),
        ((SALE,), "P2", "2 tickets for E2, not those of before"),
        ((), "P2", "2 tickets for E2, not those of before"),
    ],
)
def test_the_trader_hears_when_tickets_have_changed(before: Any, severity: str, title: str) -> None:
    alert = job.told(TUE, [(broker(before), PLAN)])
    assert (alert.severity, alert.title) == (severity, f"Tue 22 Dec: {title}")


def test_a_book_without_a_plan() -> None:
    wrong, young = BTError("no money on record"), e2.NoSignal("no weights yet")
    alert = job.untold(WED, {"E2": wrong, "P": young}, {"E2": TUE, "P": WED})
    assert (alert.key, alert.severity) == ("signals:2026-12-23:problem", "P1")
    assert alert.title == "Wed 23 Dec: no new targets for E2, P"
    assert alert.body.splitlines() == [
        "E2: no money on record. It gets no tickets; its last targets are those for Tue 22 Dec.",
        "P: no weights yet. What was planned before stays in force.",
        "Once it is settled, before 09:00 of the day: python -m bt.jobs.signals",
    ]


@pytest.mark.parametrize(
    ("problems", "old", "severity"),
    [
        ([e2.NoSignal("young"), e2.NoSignal("young")], [None, None], "P3"),
        ([e2.NoSignal("young"), BTError("wrong")], [None, None], "P1"),
        ([e2.NoSignal("young"), e2.NoSignal("young")], [None, TUE], "P1"),
    ],
)
def test_a_history_that_is_too_short_at_first_is_expected(
    problems: list[BTError], old: list[dt.date | None], severity: str
) -> None:
    names = ("E2", "P")
    alert = job.untold(
        WED, dict(zip(names, problems, strict=True)), dict(zip(names, old, strict=True))
    )
    assert alert.severity == severity


def test_a_known_problem_is_said_in_its_words_and_any_other_is_in_the_log() -> None:
    problem = BTError("no money on record")
    assert job.known(problem) is problem
    assert str(job.known(KeyError("S101"))) == "KeyError, see the log"
