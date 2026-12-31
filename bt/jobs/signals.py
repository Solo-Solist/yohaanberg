"""The signal run: targets and tickets for the next session (spec 11 s4.1; ticket P4-03).

    python -m bt.jobs.signals

Runs after ``bt.jobs.evening``, from 19:00. It works out the score and the expected return of
every share from the last release, takes the paper book through the session that ended, and
plans the next one for it and for the book at the broker, if ``config/strategies/E2.yaml``
names one. Only that one gets tickets. Run again after a later release (a corrected file, the
lists of the morning), it plans the book at the broker anew; a paper book keeps its first
decision. Exit code:

0   the next session has its targets
3   it is too early: the data of a session counts as known from 19:00
1   a book has none; a P1 message says why and what to do. Its old targets stay on record as
    those of their day, and it gets no tickets
"""

from __future__ import annotations

import argparse
import datetime as dt
import math
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from uuid import uuid4

import psycopg

from bt.common.calendars import TradingCalendar
from bt.common.config import RiskConfig, load_config
from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging, get_logger
from bt.common.metrics import git_sha
from bt.common.numbers import grouped
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, ist_date, ist_datetime, to_ist
from bt.data import evening
from bt.data.evening import Rules, few
from bt.data.master.identifiers import Attr
from bt.data.master.security_master import SecurityMaster
from bt.data.portal import PortalView
from bt.data.released import open_portal
from bt.data.store.release import Release, latest_release
from bt.eval.event.engine import EventConfig, EventEngine, MarketData, TargetPortfolio
from bt.jobs import WAIT
from bt.live import nav, plans
from bt.live.chain import Connection
from bt.live.messages import say_once
from bt.live.notifier import Alert, Severity, send_alert
from bt.live.paper import PaperBook
from bt.live.plans import Level, Made, Position, Report, Run
from bt.live.signal_log import Signal, append_signals
from bt.live.tickets import Ticket, given, issue, obstacles
from bt.signals.review import review
from bt.strategies import e2

PRE_OPEN = dt.time(9)  # the decision for a day has to be on record before
RAW = ("open", "high", "low", "close", "prev_close", "volume", "vwap", "turnover_inr")
SCORE = "score"

log = get_logger(__name__)


class SignalRunError(BTError):
    """There can be no targets."""


def upcoming(calendar: TradingCalendar, now: dt.datetime) -> dt.date:
    """The next session that a decision can still be made for."""
    today = ist_date(now)
    early = to_ist(now).time() < PRE_OPEN
    return today if early and calendar.is_session(today) else calendar.next_session(today)


@dataclass(frozen=True)
class Tonight:
    """What the books of a run have in common."""

    run: Run
    config: e2.Settings
    calendar: TradingCalendar
    view: PortalView
    outlook: e2.Outlook


# ------------------------------------------------------------------------------ on record


def _short(value: float) -> float | None:
    return float(f"{value:.6g}") if math.isfinite(value) else None


def scores(tonight: Tonight) -> list[Signal]:
    """One row for each share with a score. Its factors are in the order of ``feature_refs``."""
    signals, run = tonight.outlook.signals, tonight.run
    returns, chances = signals.calibrated.expected, signals.calibrated
    rows = []
    for j, security_id in enumerate(signals.ids):
        score = _short(signals.score[-1, j])
        if score is None:
            continue
        payload = {
            "expected": {str(h): _short(panel[-1, j]) for h, panel in returns.items()},
            "top": _short(chances.top[-1, j]),
            "bottom": _short(chances.bottom[-1, j]),
            "factors": [_short(panel[-1, j]) for panel in signals.factors.values()],
        }
        rows.append(
            Signal(
                run.as_of,
                run.strategy_id,
                run.strategy_version,
                run.code_git_sha,
                run.data_snapshot_id,
                tonight.outlook.symbols[security_id],
                SCORE,
                score,
                security_id=security_id,
                feature_refs=tuple(signals.factors),
                payload=payload,
            )
        )
    return rows


def made(tonight: Tonight, account: e2.Account, decision: e2.Decision) -> Made:
    outlook, target = tonight.outlook, decision.target
    benchmark = outlook.inputs.benchmark
    assert benchmark is not None
    place = {security_id: i for i, security_id in enumerate(outlook.inputs.risk.ids)}
    positions = []
    for security_id in account.held.keys() | target.keys():
        held, to, i = (
            account.held.get(security_id, 0),
            target.get(security_id, 0),
            place.get(security_id),
        )
        symbol = outlook.symbols.get(security_id, str(security_id))
        if i is None:
            why = "not in the risk model"
            positions.append(Position(symbol, security_id, held, 0, None, 0.0, 0.0, None, why))
            continue
        share = float(outlook.price[i]) / account.nav
        positions.append(
            Position(
                symbol,
                security_id,
                held,
                to,
                held * share,
                to * share,
                float(benchmark[i]),
                float(outlook.expected[i]),
                outlook.waits.get(security_id, ""),
            )
        )
    report = Report(
        decision.plan.exposure,
        tuple(sorted(positions, key=lambda p: (-p.goal, p.symbol))),
        tuple(map(Level.of, decision.after.limits)),
        decision.after.missing,
        {horizon: fits[-1].weights for horizon, fits in outlook.signals.fits.items()},
        decision.sheet,
    )
    return Made(decision.kind, account.nav, decision.volatility, decision.var, report)


# ------------------------------------------------------------------------------ the books


def paper_engine(tonight: Tonight, ids: Sequence[int], sessions: int) -> EventEngine:
    """The last ``sessions`` for a book of ``ids``."""
    view, config = tonight.view, tonight.config
    prices = e2.liquidity(view, ids, e2.RECENT + sessions, config)
    return EventEngine(
        MarketData.from_tables(view.bars(ids, RAW, sessions, "none"), prices),
        calendar=tonight.calendar,
        rules=config.rules,
        cost_model=config.costs,
        events=view.events(),
    )


class Paper:
    """Follows every decision by itself, whatever the trader does."""

    paper = True

    def __init__(self, conn: Connection, config: e2.Settings, run: Run) -> None:
        self.name = config.strategy.paper_book
        self._conn = conn
        settings = EventConfig(
            f"{run.strategy_id}-{run.strategy_version}",
            Decimal(config.strategy.paper_capital_inr),
            data_snapshot_id=run.data_snapshot_id,
        )
        self._book = PaperBook(conn, self.name, settings, run.code_git_sha)
        self.orders = self.filled = 0  # of the session that ended

    def holds(self) -> Collection[int]:
        return self._book.standing()[1]

    def plan(self, tonight: Tonight) -> Made:
        outlook, book, calendar = tonight.outlook, self._book, tonight.calendar
        last, names = book.standing()
        if unknown := names & outlook.unexplained:
            who = few(sorted(outlook.symbols[i] for i in unknown))
            raise SignalRunError(
                f"the exchange changed the price of {who} and nobody has said why, so the book "
                "cannot go through the session: python -m bt.jobs.corporate_actions"
            )
        missed: Sequence[dt.date] = [outlook.session]
        if last is not None:
            missed = calendar.sessions_in_range(last + dt.timedelta(days=1), outlook.session)
        ids = sorted({*outlook.inputs.risk.ids, *names})
        engine = paper_engine(tonight, ids, max(len(missed), 1))
        for day in missed:
            book.close(engine, day)
        query = """
            SELECT count(DISTINCT o.order_id), count(DISTINCT f.order_id)
              FROM live.paper_orders AS o
              LEFT JOIN live.paper_fills AS f USING (book, order_id)
             WHERE o.book = %s AND o.eligible_from = %s
        """
        values = [self.name, outlook.session]
        [(self.orders, self.filled)] = self._conn.execute(query, values).fetchall()
        seen = book.context(engine, outlook.session)
        before = plans.before(self._conn, self.name, outlook.following)
        account = e2.Account(seen.positions, seen.nav, book.values(), *before)
        decision = e2.decide(outlook, account, tonight.config)
        target = TargetPortfolio(quantities=decision.target)
        book.decide(engine, outlook.session, target, tonight.run.run_id)
        return made(tonight, account, decision)


class Broker:
    """The book at the broker: the trader follows its tickets by hand."""

    paper = False

    def __init__(
        self,
        conn: Connection,
        name: str,
        risk: RiskConfig,
        release: Release,
        days: Sequence[dt.date],
    ) -> None:
        self.name = name
        self._conn, self._risk, self._release, self._days = conn, risk, release, days
        self.before: tuple[Ticket, ...] | None = None  # the tickets it had for the session

    def holds(self) -> dict[int, int]:
        """Shares by security id. When a symbol passes to another share overnight, it means
        the one of today."""
        master = SecurityMaster(self._conn)
        names = master.rows_as_of([Attr.NSE_SYMBOL], system_ts=self._release.created_at)
        numbers = dict[str, int]()
        for day in reversed(self._days):
            numbers |= {row.value: row.security_id for row in names if row.period.contains(day)}
        query = "SELECT symbol, quantity FROM live.positions WHERE book = %s ORDER BY symbol"
        held: dict[str, int] = dict(self._conn.execute(query, [self.name]).fetchall())
        if strange := [s for s, quantity in held.items() if quantity < 0 or s not in numbers]:
            raise SignalRunError(f"{self.name} has what {e2.ID} cannot hold: {few(strange)}")
        return {numbers[symbol]: quantity for symbol, quantity in held.items()}

    def plan(self, tonight: Tonight) -> Made:
        outlook, conn, run = tonight.outlook, self._conn, tonight.run
        if self._risk.book_mode != "long_only":
            raise SignalRunError(
                f"book_mode in config/risk.yaml is {self._risk.book_mode}: the alarms would "
                f"judge {self.name} by the wrong levels"
            )
        if found := obstacles(conn, self.name, outlook.following, smaller=True):
            raise SignalRunError("; ".join(found))
        stopped = bool(obstacles(conn, self.name, outlook.following, logs=()))
        value, growth = nav.closed(conn, self.name, outlook.session)
        before = plans.before(conn, self.name, outlook.following)
        account = e2.Account(self.holds(), value, growth, *before, stopped)
        decision = e2.decide(outlook, account, tonight.config)
        self.before = given(conn, self.name, outlook.following)
        if self.before != decision.sheet.tickets:
            issue(
                conn,
                self.name,
                decision.sheet,
                run_id=run.run_id,
                code_git_sha=run.code_git_sha,
                data_snapshot_id=run.data_snapshot_id,
            )
        return made(tonight, account, decision)


Book = Paper | Broker


def known(error: Exception) -> BTError:
    if isinstance(error, BTError):
        return error
    log.exception("no_targets", exc_info=error)
    return SignalRunError(f"{type(error).__name__}, see the log")


# ---------------------------------------------------------------------------- the messages

KINDS = {
    "build": "a book that is being built",
    "rebalance": "the plan of the week",
    "risk": "only what a limit asks for",
}


def _count(number: int, what: str) -> str:
    return f"{number} {what}{'' if number == 1 else 's'}"


def lines_of(book: Book, plan: Made) -> list[str]:
    report, tickets = plan.report, plan.report.sheet.tickets
    goal = math.fsum(position.goal for position in report.positions)
    lines = [
        f"{book.name}: {KINDS[plan.kind]}, {_count(len(tickets), 'trade')}, "
        f"{len(report.sheet.left_out)} left out. Rs {grouped(plan.nav)}, {goal:.0%} in shares "
        f"afterwards, expected to move {plan.volatility:.2%} in the day, VaR {plan.var:.2%}."
    ]
    if plan.kind != "build":  # before it is built it is far from the index in everything
        for action, what in (("block", "hard"), ("alert", "soft")):
            if over := [str(level) for level in report.limits if level.action == action]:
                lines.append(f"Over a {what} level: {few(over, 3)}")
    if isinstance(book, Paper) and book.orders:
        lines.append(f"Orders of the day before: {book.filled} of {book.orders} filled.")
    lines += [f"{p.symbol} waits: {p.waits}" for p in report.positions if p.waits and p.held]
    if isinstance(book, Broker):
        lines += [
            f"{t.rank}. {t.side} {grouped(t.quantity)} {t.instrument.symbol}, limit "
            f"{grouped(t.limit, 2)}"
            for t in tickets
        ]
    return lines


def told(session: dt.date, done: Sequence[tuple[Book, Made]], weak: Sequence[str] = ()) -> Alert:
    titles, lines, severity = [], list[str](), Severity.P3
    for book, plan in done:
        count = len(plan.report.sheet.tickets)
        if isinstance(book, Paper):
            titles.append(f"{_count(count, 'trade')} on paper")
        elif book.before is None:
            titles.append(f"{_count(count, 'ticket')} for {book.name}")
        elif book.before == plan.report.sheet.tickets:
            titles.append(f"the tickets for {book.name} stay as they are")
        else:
            titles.append(f"{_count(count, 'ticket')} for {book.name}, not those of before")
            severity = Severity.P2
        lines += lines_of(book, plan)
    title = f"{session:%a %d %b}: {', '.join(titles)}"
    text = "\n".join([*lines, *weak])
    return Alert(f"signals:{session}", severity, title, text, "signals")


def untold(
    session: dt.date, problems: Mapping[str, BTError], old: Mapping[str, dt.date | None]
) -> Alert:
    """``old``: the last session for which each book has a plan."""
    lines = []
    for name, error in problems.items():
        after = ""
        if old[name] == session:
            after = " What was planned before stays in force."
        elif last := old[name]:
            after = f" It gets no tickets; its last targets are those for {last:%a %d %b}."
        lines.append(f"{name}: {error}.{after}")
    lines.append("Once it is settled, before 09:00 of the day: python -m bt.jobs.signals")
    new = not any(old.values()) and all(isinstance(e, e2.NoSignal) for e in problems.values())
    title = f"{session:%a %d %b}: no new targets for {', '.join(problems)}"
    severity = Severity.P3 if new else Severity.P1
    return Alert(f"signals:{session}:problem", severity, title, "\n".join(lines), "signals")


# --------------------------------------------------------------------------------- the run


def prepare(
    conn: Connection,
    settings: Settings,
    rules: Rules,
    config: e2.Settings,
    run: Run,
    release: Release,
    held: Collection[int],
) -> Tonight:
    session = evening.last_session(release)
    history = config.strategy.history_sessions
    portal = open_portal(conn, settings.lake_root, rules, release, history, held)
    conn.commit()  # what follows takes minutes and needs no database
    view = portal.at(run.as_of, session)
    return Tonight(run, config, rules.calendar, view, e2.prepare(view, config, held))


def run(conn: Connection, settings: Settings, clock: Clock, out: Callable[[Alert], object]) -> int:
    if not evening.alone(conn, "bt.signals"):
        sys.stdout.write("another run is at work\n")
        return WAIT
    rules, config = Rules.load(settings.config_dir), e2.Settings.load(settings.config_dir)
    now, paper, broker = clock.now(), config.strategy.paper_book, config.strategy.broker_book
    following = upcoming(rules.calendar, now)
    session = rules.calendar.previous_session(following)
    if now < ist_datetime(session, rules.known_at):
        sys.stdout.write(f"too early: the data of {session} counts from {rules.known_at:%H:%M}\n")
        return WAIT
    release = latest_release(settings.lake_root)
    snapshot = release.snapshot_id if release else "none"
    names = [] if plans.made_from(conn, paper, following) else [paper]
    if broker and snapshot not in plans.made_from(conn, broker, following):
        names.append(broker)
    if not names:
        say_once(conn, now, "signals", out)
        sys.stdout.write(f"nothing to do: {following} has its targets\n")
        return 0
    this = Run(uuid4(), now, e2.ID, config.strategy.version, git_sha(), snapshot)
    problems, done, weak = dict[str, BTError](), list[tuple[Book, Made]](), list[str]()
    try:
        if release is None or evening.last_session(release) != session:
            raise SignalRunError(f"the data of {session} is not in: python -m bt.jobs.evening")
        books, held = list[Book](), set[int]()
        for name in names:
            try:
                book: Book
                if name == paper:
                    book = Paper(conn, config, this)
                else:
                    risk = load_config(settings.config_dir).risk
                    book = Broker(conn, name, risk, release, (session, following))
                held |= {*book.holds()}
                books.append(book)
            except Exception as error:
                problems[name] = known(error)
        if books:
            tonight = prepare(conn, settings, rules, config, this, release, held)
            append_signals(conn, this.run_id, scores(tonight))
            last = plans.last(conn, paper)  # made after the session before it
            conn.commit()
            since = rules.calendar.previous_session(last) if last else dt.date.min
            weak = review(tonight.outlook.signals.history[e2.HORIZON], since)
        for book in books:
            try:
                plan = book.plan(tonight)
                plans.write(conn, this, book.name, following, plan, paper=book.paper)
                conn.commit()
                done.append((book, plan))
            except Exception as error:
                conn.rollback()
                problems[book.name] = known(error)
    except Exception as error:
        conn.rollback()
        problems |= {name: known(error) for name in names if name not in problems}
    say_once(conn, now, "signals", out, *([told(following, done, weak)] if done else []))
    if problems:
        out(untold(following, problems, {name: plans.last(conn, name) for name in problems}))
        for name, problem in problems.items():
            plans.write(conn, this, name, following, str(problem), paper=name == paper)
        conn.commit()
    for name in names:
        sys.stdout.write(f"{name}: {problems.get(name, 'done')}\n")
    return int(bool(problems))


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Callable[[Alert, Settings], object] = send_alert,
    clock: Clock | None = None,
) -> int:
    argparse.ArgumentParser(prog="python -m bt.jobs.signals").parse_args(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="signals")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    with psycopg.connect(str(settings.postgres_dsn)) as conn:
        return run(conn, settings, clock or SystemClock(), lambda alert: send(alert, settings))


if __name__ == "__main__":
    sys.exit(main())
