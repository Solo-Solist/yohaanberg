"""The alarms of a live book (ticket P4-09).

    python -m bt.jobs.alarms money E1 10000000 "start: cash and shares"
    python -m bt.jobs.alarms money E1 12500 "dividend INFY" --income
    python -m bt.jobs.alarms watch E1
    python -m bt.jobs.alarms close E1
    python -m bt.jobs.alarms stop E1 "no power"
    python -m bt.jobs.alarms list E1 --out baskets
    python -m bt.jobs.alarms resume E1 "reviewed: one bad day, the model is fine"

``watch`` runs once a minute from 09:16 to 15:29: it asks Kite for prices and sends a P1
message, with what to do, for each level that is reached. ``close`` runs after the last
comparison with the broker, puts the value of the book on record and checks the levels once
more. Exit code 1 says that there was an alarm; 3 that ``close`` got no answer from Kite, and
the schedule tries again and tells it (P4-13).

A stop (K1 to K4 for the book, K5 by ``stop``) holds back new tickets until ``resume``.
``list`` has the trades that are left to cut or close the book, from what is in the account
at that moment. The first amount of ``money`` is the value of everything in the account;
shares that were there before are entered at the same prices (``trades adjust``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from pathlib import Path

import psycopg

from bt.common.calendars import SessionType, TradingCalendar
from bt.common.config import RiskConfig, load_config
from bt.common.errors import BTError, ConfigError
from bt.common.logging import configure_logging
from bt.common.numbers import grouped
from bt.common.rules.models import Segment, Side
from bt.common.rules.registry import MarketRules
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, ist_date, ist_datetime, to_ist
from bt.costs.model import CostModel, ExplicitTerms
from bt.jobs import WAIT
from bt.live import nav
from bt.live.alarms import (
    INDICES,
    STEPS,
    STOPS,
    VIX,
    Alarm,
    AlarmError,
    ending,
    instruments,
    judge,
    judge_prices,
    judge_tickets,
    last_goal,
    lines,
    message,
    read,
    record,
    resume,
    smaller,
    untold,
)
from bt.live.broker import Ask, BrokerError, ask_kite, held, quotes, trades_of_today
from bt.live.chain import Connection
from bt.live.minutes import View, remember
from bt.live.nav import listing, look, stale
from bt.live.notifier import Alert, Outcome, Severity, send_alert
from bt.live.ticket_export import kite_baskets
from bt.live.tickets import MARKET_CLOSE, MARKET_OPEN, Sheet, way_out
from bt.risk.scenario_config import VarConfig, load_scenarios

Send = Callable[[Alert, Settings], object]
NEVER = dt.datetime.min.replace(tzinfo=dt.UTC)


@dataclass(frozen=True)
class Desk:
    """The rules and settings of a run."""

    risk: RiskConfig
    rules: MarketRules
    calendar: TradingCalendar
    var: VarConfig
    costs: CostModel

    @classmethod
    def load(cls, config_dir: Path) -> Desk:
        rules = MarketRules.from_config(config_dir)
        return cls(
            load_config(config_dir).risk,
            rules,
            TradingCalendar.from_seed(config_dir / "calendars"),
            load_scenarios(config_dir).var,
            CostModel.from_config(config_dir, rules),
        )

    def charges(self) -> nav.Charges:
        @cache
        def terms(day: dt.date, segment: Segment, side: Side) -> ExplicitTerms:
            return self.costs.explicit_terms(day, "NSE", segment, side)

        return lambda day, segment, side, value: float(terms(day, segment, side).cost(value))


def _view(
    conn: Connection, book: str, now: dt.datetime, ask: Ask, desk: Desk, *, closed: bool
) -> View | None:
    """Nothing for a book without positions and open tickets."""
    session = ist_date(now)
    query = """
        SELECT symbol FROM live.positions WHERE book = %s
        UNION SELECT symbol FROM live.trades WHERE book = %s AND traded_at >= %s
        UNION SELECT symbol FROM live.ticket_results
               WHERE book = %s AND session = %s AND status = 'open'
    """
    midnight = ist_datetime(session, dt.time())
    rows = conn.execute(query, [book, book, midnight, book, session]).fetchall()
    trades = trades_of_today(ask("trades"))
    symbols = {symbol for (symbol,) in rows} | {trade.symbol for trade in trades}
    if not symbols:
        return None
    prices = quotes(ask, {*map(listing, symbols), VIX, *INDICES})
    worth = look(conn, book, session, trades, prices, desk.calendar, desk.charges(), desk.var)
    breaker = desk.rules.circuit_breaker(session).levels[0].trigger
    readings = read(worth, prices, breaker, desk.risk)
    alarms = judge(readings)
    if closed:
        most = desk.risk.kill_ladder.k1_sleeve_intraday.stale_quote_held_fraction
        old = stale(worth.held, prices, ist_datetime(session, MARKET_OPEN))
        if len(old) > most * len(worth.held):
            raise AlarmError(f"no price of {session} for {len(old)} positions: {', '.join(old)}")
    else:
        alarms += judge_prices(symbols, prices, now, desk.risk)
        alarms += judge_tickets(conn, book, session, trades, prices, now, desk.risk)
    return View(worth, prices, readings, alarms)


def tell(
    conn: Connection,
    book: str,
    now: dt.datetime,
    view: View | None,
    alarms: Sequence[Alarm],
    desk: Desk,
    send: Callable[[Alert], object],
) -> None:
    """One message for all alarms that stop the book, with what the gravest asks for, then one
    for each other thing to do. They go on record whatever becomes of the message; one that
    did not go out is sent again the next time."""
    session, share = ist_date(now), desk.risk.kill_ladder.k3_drawdown.gross_multiplier
    groups = [[alarm for alarm in alarms if alarm.stops]]
    groups += [[alarm for alarm in alarms if alarm.do == do] for do in STEPS if do not in STOPS]
    for some in filter(None, groups):
        do = max((alarm.do for alarm in some), key=list(STEPS).index)
        orders = ending(conn, book, session, do) if do in STOPS else {}
        goal = way = None
        if view is not None and do in ("cut", "close"):
            has = view.worth.held
            listed = instruments(conn, has, view.prices, desk.rules, session)
            goal = smaller(has, share, listed) if do == "cut" else {}
            way = way_out(has, goal, listed, session, now, desk.risk)
        worth = None if view is None else view.worth
        told = False
        try:
            text = message(book, do, some, orders.values(), worth, way, share)
            told = send(text) is not Outcome.FAILED
        finally:
            record(conn, book, some, orders, told=told, goal=goal)
            conn.commit()


def observe(
    conn: Connection,
    book: str,
    now: dt.datetime,
    ask: Ask,
    desk: Desk,
    send: Callable[[Alert], object],
    *,
    closed: bool,
) -> tuple[str, int]:
    """``watch``, or ``close`` when the market has ``closed``: a line of text and the exit code."""
    view, alarms = None, list[Alarm]()
    try:
        session = ist_date(now)
        trading = desk.calendar.is_session(session)
        if not closed:
            trading &= desk.calendar.session_type(session) is not SessionType.MUHURAT
            trading &= MARKET_OPEN <= to_ist(now).time() < MARKET_CLOSE
        if not trading:
            return "the market is closed", 0
        if closed and any(day.session == session for day in nav.days(conn, book)):
            return f"the value of {book} is on record for today", 0
        view = _view(conn, book, now, ask, desk, closed=closed)
        if view is None:
            return f"{book} has no positions and no open tickets", 0
        remember(conn, book, now, view)
        alarms = [*view.alarms]
    except BTError as error:
        if closed:
            raise
        alarms = [Alarm("K1", "prices", str(error), "prices")]
    new = untold(conn, book, alarms, now, view.worth.peak_at if view else NEVER)
    tell(conn, book, now, view, new, desk, send)
    text = [f"{alarm.level}: {alarm.text}" for alarm in alarms]
    if view is not None:
        if closed:
            nav.close(conn, book, ist_date(now), view.worth)
        text.insert(0, f"{book}: {view.worth}, {len(view.worth.held)} positions")
    return "\n".join(text), int(bool(alarms))


def to_trade(
    conn: Connection, book: str, now: dt.datetime, ask: Ask, desk: Desk, *, close_all: bool
) -> Sheet:
    """The trades that are left to cut or close the book, from what is in the account and not
    from the book, which may not have the last trades yet."""
    goal = {} if close_all else last_goal(conn, book)
    account = held(ask("holdings"), ask("positions"))
    prices = quotes(ask, map(listing, account))
    listed = instruments(conn, account, prices, desk.rules, ist_date(now))
    return way_out(account, goal, listed, ist_date(now), now, desk.risk)


def remaining(
    conn: Connection, book: str, now: dt.datetime, ask: Ask, desk: Desk, args: argparse.Namespace
) -> str:
    way = to_trade(conn, book, now, ask, desk, close_all=args.close_all)
    text = lines(way) or ["nothing is left to trade"]
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for number, basket in enumerate(kite_baskets(way), start=1):
            path = args.out / f"{book}-{number}.json"
            path.write_text(basket, encoding="utf-8")
            text.append(f"wrote {path}")
    return "\n".join(text)


def arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m bt.jobs.alarms")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("watch", "hold the book against the levels at the prices of the moment"),
        ("close", "put the value of the book on record after the close"),
        ("list", "the trades that are left to cut or close the book"),
        ("stop", "K5: no more tickets"),
        ("resume", "go on after a stop"),
        ("money", "money paid in or, below zero, taken out"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("book")
        if name == "money":
            command.add_argument("amount", type=Decimal, help="rupees")
            command.add_argument("--income", action="store_true", help="a dividend or the like")
        if name in ("stop", "resume", "money"):
            command.add_argument("note")
        if name == "list":
            command.add_argument("--close-all", action="store_true", help="without an alarm")
            command.add_argument("--out", type=Path, help="write baskets for Kite there")
    return parser.parse_args(argv)


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    send: Send = send_alert,
    clock: Clock | None = None,
    ask: Ask = ask_kite,
) -> int:
    args = arguments(argv)
    settings = settings or get_settings()
    configure_logging(level=settings.log_level, json=settings.log_json, service="alarms")
    if settings.postgres_dsn is None:
        raise ConfigError("BT_POSTGRES_DSN is not set")
    now, code = (clock or SystemClock()).now(), 0
    desk = Desk.load(settings.config_dir)

    def out(alert: Alert) -> object:
        return send(alert, settings)

    try:
        with psycopg.connect(str(settings.postgres_dsn)) as conn:
            match args.command:
                case "watch" | "close":
                    closed = args.command == "close"
                    text, code = observe(conn, args.book, now, ask, desk, out, closed=closed)
                case "list":
                    text = remaining(conn, args.book, now, ask, desk, args)
                case "stop":
                    alarm = Alarm("K5", "by hand", args.note, "everything")
                    tell(conn, args.book, now, None, [alarm], desk, out)
                    text = f"{args.book} is stopped"
                case "resume":
                    text = "\n".join(["ended:", *resume(conn, args.book, args.note)])
                case _:
                    nav.pay_in(conn, args.book, args.amount, args.note, income=args.income)
                    text = f"{args.book}: Rs {grouped(args.amount, 2, plus=True)}"
    except (BTError, psycopg.errors.IntegrityError) as error:
        sys.stderr.write(f"not done: {error}\n")
        if args.command == "close":
            if isinstance(error, BrokerError):
                return WAIT
            title = f"{args.book}: the value of the day is not on record"
            out(Alert(f"alarm:{args.book}:close", Severity.P1, title, str(error), "alarms"))
        return 1
    sys.stdout.write(f"{text}\n")
    return code


if __name__ == "__main__":
    sys.exit(main())
