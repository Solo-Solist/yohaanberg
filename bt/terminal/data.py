"""What the screens show, read from the logs and from what the watch saw (ticket P4-12).

Nothing here writes, and nothing is judged a second time: levels and alarms are those of the
last minute of the watch.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any, Literal
from uuid import UUID

from psycopg.rows import dict_row
from pydantic import TypeAdapter

from bt.common.calendars import TradingCalendar
from bt.common.config import RiskConfig
from bt.common.timeutil import ist_date, ist_datetime, to_ist
from bt.data.store.publish import EQ_EOD
from bt.live import nav
from bt.live.chain import Connection
from bt.live.nav import listing
from bt.live.ticket_export import RISK_FROM, WINDOW, parts
from bt.live.tickets import (
    MARKET_CLOSE,
    MARKET_OPEN,
    LeftOut,
    Sheet,
    Ticket,
    obstacles,
    rest,
    start_price,
)

Row = dict[str, Any]
LATE = dt.timedelta(seconds=90)  # the watch runs once a minute
WATCHED = dt.time(9, 16, 30)  # from then on its first minute is on record
# Comparisons with the broker, and the close that puts the value of the day on record.
MORNING, AFTERNOON, EVENING = dt.time(8, 20), dt.time(15, 45), dt.time(16, 20)
# How often something was written down for ticket ``r``.
WRITTEN = """
    ((SELECT count(*) FROM live.fills AS f WHERE f.ticket_id = r.ticket_id)
     + (SELECT count(*) FROM live.overrides AS o WHERE o.ticket_id = r.ticket_id))
"""

_TICKET, _LEFT_OUT = TypeAdapter(Ticket), TypeAdapter(tuple[LeftOut, ...])


def rows(conn: Connection, query: str, values: Sequence[object] = ()) -> list[Row]:
    with conn.cursor(row_factory=dict_row) as cursor:
        return cursor.execute(query, values).fetchall()


def books(conn: Connection) -> list[str]:
    """Those with money, then the paper books."""
    query = """
        SELECT book FROM live.money UNION SELECT book FROM live.fills
        UNION SELECT book FROM live.ticket_sheets ORDER BY book
    """
    return [*(row["book"] for row in rows(conn, query)), *paper_books(conn)]


def paper_books(conn: Connection) -> list[str]:
    query = "SELECT DISTINCT book FROM live.plans WHERE paper ORDER BY book"
    return [row["book"] for row in rows(conn, query)]


def written(conn: Connection, book: str, log: Literal["live.money", "live.fills"]) -> int:
    """The number of rows: a form knows it from its page, see ``forms``."""
    query = f"SELECT count(*) AS count FROM {log} WHERE book = %s"  # noqa: S608
    [row] = rows(conn, query, [book])
    return int(row["count"])


def first_row(conn: Connection, log: str) -> dt.datetime | None:
    """When it was written."""
    found = rows(conn, f"SELECT created_at FROM {log} ORDER BY seq LIMIT 1")  # noqa: S608
    return found[0]["created_at"] if found else None


def last_release(conn: Connection) -> Row | None:
    """With the last session whose prices it holds."""
    query = """
        SELECT r.release_id, r.created_at, max(f.max_date) AS session FROM ops.release AS r
          LEFT JOIN ops.release_file AS f ON (f.release_id, f.dataset) = (r.release_id, %s)
         GROUP BY r.release_id ORDER BY r.release_id DESC LIMIT 1
    """
    return next(iter(rows(conn, query, [EQ_EOD.name])), None)


def last_checks(conn: Connection) -> Row | None:
    """What the last run of the data checks found."""
    query = """
        SELECT run_at AS at, count(*) AS checks,
               count(*) FILTER (WHERE n_fail > 0 AND severity = 'BLOCK') AS blocks,
               count(*) FILTER (WHERE n_fail > 0 AND severity <> 'BLOCK') AS warnings
          FROM ops.dq_result GROUP BY run_at ORDER BY run_at DESC LIMIT 1
    """
    return next(iter(rows(conn, query)), None)


# -------------------------------------------------------------------------- the book now


@dataclass(frozen=True)
class Now:
    """The book at the last prices there are."""

    at: dt.datetime | None = None  # of the prices
    nav: float | None = None
    today: float | None = None  # nothing before the first prices of the day
    drawdown: float = 0.0
    fresh: bool = False  # the market is open and the prices are of the last minute
    late: bool = False  # they are not, although the watch has something to look at
    positions: Sequence[Row] = ()  # the largest first
    prices: Mapping[str, Row] = field(default_factory=dict)
    readings: Sequence[Row] = ()
    alarms: Sequence[Row] = ()

    @property
    def share(self) -> float:
        """Made today, of the value at yesterday's close."""
        return self.today / (self.nav - self.today) if self.nav and self.today else 0.0


def is_open(now: dt.datetime, calendar: TradingCalendar) -> bool:
    return calendar.is_session(ist_date(now)) and (MARKET_OPEN <= to_ist(now).time() < MARKET_CLOSE)


def see(
    conn: Connection, book: str, now: dt.datetime, calendar: TradingCalendar, *, paper: bool = False
) -> Now:
    held = (
        _on_paper(conn, book)
        if paper
        else rows(conn, "SELECT * FROM live.positions WHERE book = %s", [book])
    )
    recorded = {row["symbol"]: row["quantity"] for row in held}
    query = "SELECT * FROM live.minutes WHERE book = %s ORDER BY at DESC LIMIT 1"
    last, day = rows(conn, query, [book]), ist_date(now)
    seen, names = dict[str, Row](), {*recorded}
    if last and ist_date(last[0]["at"]) == day:
        [minute] = last
        seen = minute["positions"]
        names |= {*seen}  # also what was closed today, or is not written down yet
        found = Now(
            minute["at"], minute["nav"], minute["today"], minute["drawdown"],
            fresh=is_open(now, calendar) and minute["at"] >= now - LATE,
            prices=minute["prices"], readings=minute["readings"], alarms=minute["alarms"],
        )  # fmt: skip
    elif closes := history(conn, book):
        [*_, close] = closes
        seen = {symbol: {"mark": mark} for symbol, mark in close["marks"].items()}
        found = Now(close["at"], close["nav"], drawdown=close["drawdown"])
    else:
        found = Now()
    positions = []
    for symbol in names:
        mine = recorded.get(symbol, 0)
        row = {"mark": None, "today": None, "quantity": mine} | seen.get(symbol, {})
        value = None
        if row["mark"] is not None or row["quantity"] == 0:
            value = row["quantity"] * (row["mark"] or 0.0)
        weight = value / found.nav if value is not None and found.nav else None
        positions.append(
            row | {"symbol": symbol, "recorded": mine, "value": value, "weight": weight}
        )
    positions.sort(key=lambda row: (-abs(row["value"] or 0.0), row["symbol"]))
    query = """
        SELECT 1 FROM live.ticket_results
         WHERE book = %s AND session = %s AND status = 'open' LIMIT 1
    """
    due = not paper and is_open(now, calendar) and to_ist(now).time() >= WATCHED
    late = due and not found.fresh and bool(positions or rows(conn, query, [book, day]))
    return replace(found, positions=positions, late=late)


def _on_paper(conn: Connection, book: str) -> list[Row]:
    """What a paper book holds, with the last prices. The plans have the symbols."""
    query = """
        SELECT coalesce(n.symbol, p.security_id::text) AS symbol, p.quantity,
               p.close::float8 AS close
          FROM live.paper_positions AS p
          LEFT JOIN (
            SELECT q.symbol, q.security_id
              FROM live.plans AS l,
                   jsonb_to_recordset(l.report -> 'positions') AS q (
                     symbol text, security_id bigint)
             WHERE l.seq = (SELECT max(seq) FROM live.plans
                             WHERE book = %(book)s AND problem IS NULL)
          ) AS n USING (security_id)
         WHERE p.book = %(book)s
           AND p.session = (SELECT max(session) FROM live.paper_nav_daily WHERE book = %(book)s)
    """
    return conn.cursor(row_factory=dict_row).execute(query, {"book": book}).fetchall()


def _paper_days(conn: Connection, book: str) -> list[nav.Day]:
    """It opens in cash, so its first day has made nothing. Only the last close has prices."""
    query = """
        SELECT session, nav, nav - lag(nav, 1, nav) OVER (ORDER BY session) AS pnl
          FROM live.paper_nav_daily WHERE book = %s ORDER BY session
    """
    days = [
        nav.Day(
            row["session"], row["nav"], row["pnl"], {}, None, None,
            ist_datetime(row["session"], MARKET_CLOSE),
        )
        for row in rows(conn, query, [book])
    ]  # fmt: skip
    marks = {row["symbol"]: row["close"] for row in _on_paper(conn, book)}
    return [*days[:-1], *(replace(day, marks=marks) for day in days[-1:])]


def history(conn: Connection, book: str) -> list[Row]:
    """Each close, and the drawdown free of deposits."""
    found, index, top, before = list[Row](), 1.0, 1.0, 0.0
    for close in nav.days(conn, book) or _paper_days(conn, book):
        index *= close.growth
        top = max(top, index)
        found.append(
            {
                "session": close.session, "nav": close.nav, "pnl": close.pnl,
                "share": close.growth - 1.0, "paid": close.nav - close.pnl - before,
                "index": index, "drawdown": 1.0 - index / top, "marks": close.marks,
                "at": close.created_at,
            }
        )  # fmt: skip
        before = close.nav
    return found


def periods(closes: Sequence[Row], now: Now, today: dt.date) -> list[tuple[str, float, float]]:
    """Rupees made and return since yesterday, in this month, in this year and in all."""
    made = [(row["session"], row["pnl"], 1.0 + row["share"]) for row in closes]
    if now.today is not None and (not made or made[-1][0] < today):
        made.append((today, now.today, 1.0 + now.share))
    found = []
    for name, first in (
        ("today", today),
        ("this month", today.replace(day=1)),
        ("this year", today.replace(month=1, day=1)),
        ("since the start", dt.date.min),
    ):
        growth, inr = 1.0, 0.0
        for session, pnl, factor in made:
            if session >= first:
                growth, inr = growth * factor, inr + pnl
        found.append((name, inr, growth - 1.0))
    return found


# --------------------------------------------------------------------------- the tickets


@dataclass(frozen=True)
class Tickets:
    """A sheet as the trader has to see it now."""

    session: dt.date
    number: int
    sheets: int  # of that day
    made_at: dt.datetime
    given_at: dt.datetime
    done: float  # share of the way to the plan
    sheet: Sheet
    lines: Sequence[Row]

    @property
    def open(self) -> list[Row]:
        return [line for line in self.lines if line["status"] == "open"]


def session_of(conn: Connection, book: str, now: dt.datetime) -> dt.date:
    """The day whose tickets matter now: the last one, for there is no sheet of a day before
    every earlier ticket has its result. Without one from today on it is today."""
    today = ist_date(now)
    query = "SELECT max(session) AS day FROM live.ticket_sheets WHERE book = %s AND session >= %s"
    return rows(conn, query, [book, today])[0]["day"] or today


def tickets(
    conn: Connection,
    book: str,
    session: dt.date,
    number: int | None,
    seen: Now,
    risk: RiskConfig,
) -> Tickets | None:
    query = """
        SELECT number, made_at, created_at, left_out, done, count(*) OVER () AS sheets
          FROM live.ticket_sheets WHERE book = %s AND session = %s ORDER BY number DESC
    """
    sheets = rows(conn, query, [book, session])
    head = next((row for row in sheets if number in (None, row["number"])), None)
    if head is None:
        return None
    query = f"""
        SELECT t.*, r.filled, r.price AS paid, r.status, r.reason AS why_not, r.outside_limits,
               {WRITTEN} AS written
          FROM live.tickets AS t
          JOIN live.ticket_results AS r USING (book, session, number, ticket_id)
         WHERE t.book = %s AND t.session = %s AND t.number = %s ORDER BY t.rank
    """  # noqa: S608
    wrong = {alarm["measure"]: alarm["text"] for alarm in seen.alarms}
    oldest = dt.timedelta(seconds=risk.kill_ladder.k1_sleeve_intraday.stale_quote_seconds)
    lines, given = [], []
    for row in rows(conn, query, [book, session, head["number"]]):
        ticket = _TICKET.validate_python({name: row[name] for name in Ticket.__dataclass_fields__})
        given.append(ticket)
        quote = seen.prices.get(listing(row["symbol"]))
        price = at = None
        if quote is not None:
            price, at = Decimal(quote["price"]), dt.datetime.fromisoformat(quote["at"])
        good = seen.fresh and at is not None and seen.at is not None and at >= seen.at - oldest
        left = rest(ticket, row["filled"])
        if good and price is not None:
            left = replace(
                left, limit=start_price(ticket, replace(ticket.instrument, price=price), risk)
            )
        _, _, problem = wrong.get(row["ticket_id"], "").partition(": ")
        problem, _, _ = problem.partition("; the price is")  # which has a column of its own
        lines.append(
            row
            | {"now": price, "now_at": at, "stale": not good, "rest": left, "wrong": problem}
            | {"at": RISK_FROM if ticket.urgency == "risk" else WINDOW, "value": ticket.value_inr}
            | {"split": parts(left.orders if left.orders else ticket.orders)}
        )
    sheet = Sheet(
        session,
        head["made_at"],
        tuple(given),
        _LEFT_OUT.validate_python(head["left_out"]),
        head["done"],
    )
    return Tickets(
        session, head["number"], head["sheets"], head["made_at"], head["created_at"],
        head["done"], sheet, lines,
    )  # fmt: skip


def to_place(found: Tickets) -> Sheet:
    """What is left of the open tickets, at the start prices of the moment and without those
    that must not be placed: for a basket."""
    left = (line["rest"] for line in found.open if not line["wrong"])
    return replace(found.sheet, tickets=tuple(ticket for ticket in left if ticket.orders))


# ------------------------------------------------------------------------------- the day


@dataclass(frozen=True)
class Step:
    time: dt.time
    text: str
    state: Literal["done", "now", "later", "wrong"]
    result: str
    page: str


def _results(lines: Iterable[Row]) -> tuple[int, int]:
    states = [line["status"] != "open" for line in lines]
    return sum(states), len(states)


def steps(
    conn: Connection, book: str, now: dt.datetime, found: Tickets | None, calendar: TradingCalendar
) -> list[Step]:
    """The course of a session, and how far it has come; ``found`` are its tickets."""
    today, clock = ist_date(now), to_ist(now).time()

    def state(done: bool, due: dt.time) -> Literal["done", "now", "later"]:
        return "done" if done else "now" if clock >= due else "later"

    query = """
        SELECT created_at AS at, jsonb_array_length(differences) AS differences
          FROM live.recon_runs WHERE book = %s AND created_at >= %s ORDER BY seq
    """
    runs = rows(conn, query, [book, ist_datetime(today, dt.time())])
    traded = rows(
        conn,
        "SELECT max(created_at) AS at FROM live.fills WHERE book = %s AND traded_at >= %s",
        [book, ist_datetime(today, MARKET_OPEN)],
    )[0]["at"]
    closing = ist_datetime(today, MARKET_CLOSE)
    early, late = (
        [run for run in runs if (run["at"] >= closing) is after] for after in (False, True)
    )

    def compared(run: Row | None, due: dt.time, text: str, waiting: str) -> Step:
        if run is None:
            return Step(due, text, state(False, due), waiting, "RECON")
        if run["differences"]:
            return Step(due, text, "wrong", f"differences: {run['differences']}", "RECON")
        return Step(due, text, "done", f"no difference at {to_ist(run['at']):%H:%M}", "RECON")

    # What was wrong in the morning is right again after a later comparison without a difference.
    first = [*early[-1:], *late]
    good = next((run for run in first if not run["differences"]), None)
    out = [
        compared(
            good or next(iter(first), None),
            MORNING,
            "Compare with the broker",
            "tickets wait for it",
        )
    ]
    if found is None or not found.lines:
        waits = [] if found or not good or now >= closing else obstacles(conn, book, today, logs=())
        text = "nothing has to be traded today" if found else "there are none for today"
        text = "; ".join(waits) or text
        over = found is not None or (good is not None and clock >= MARKET_OPEN)
        out.append(
            Step(MORNING, "Tickets", "wrong" if waits else state(over, MARKET_CLOSE), text, "TKT")
        )
    else:
        for urgency, due, text in (
            ("risk", dt.time.fromisoformat(RISK_FROM), "Trade the urgent tickets"),
            ("normal", dt.time.fromisoformat(WINDOW), "Trade the other tickets until 15:20"),
        ):
            done, count = _results(line for line in found.lines if line["urgency"] == urgency)
            if count:
                result = f"{done} of {count} have a result"
                out.append(Step(due, text, state(done == count, due), result, "TKT"))
    last, waits_for = next(reversed(late), None), "after the last trade"
    if last and not last["differences"] and traded is not None and last["at"] < traded:
        last, waits_for = None, "trades were added since"
    text = "Read the trades of the day from Kite and compare again"
    out.append(compared(last, AFTERNOON, text, waits_for))
    query = "SELECT nav FROM live.nav_daily WHERE book = %s AND session = %s"
    closed = bool(rows(conn, query, [book, today]))
    result = "on record" if closed else "the job alarms close puts it on record"
    out.append(Step(EVENING, "Value of the day", state(closed, EVENING), result, "PNL"))
    return out


def waiting(conn: Connection, book: str, today: dt.date) -> list[Row]:
    """Tickets of earlier sessions without a result."""
    query = """
        SELECT session, count(*) AS tickets FROM live.ticket_results
         WHERE book = %s AND session < %s AND status = 'open' GROUP BY session ORDER BY session
    """
    return rows(conn, query, [book, today])


# ----------------------------------------------------------------------- the other pages


def stops(conn: Connection, book: str) -> list[Row]:
    return rows(conn, "SELECT * FROM live.stops WHERE book = %s ORDER BY level DESC, seq", [book])


def ended(conn: Connection, book: str, stops: Sequence[Row]) -> list[Row]:
    """The tickets that ended with the stops."""
    query = """
        SELECT t.side, t.symbol, t.quantity - r.filled AS quantity
          FROM live.overrides AS o JOIN live.ticket_results AS r USING (ticket_id)
          JOIN live.tickets AS t USING (ticket_id)
         WHERE r.book = %s AND o.reason = ANY(%s) AND o.created_at >= %s AND r.status <> 'done'
         ORDER BY ticket_id
    """
    reasons = [f"{stop['level']}: {stop['detail']}" for stop in stops]
    since = min((stop["created_at"] for stop in stops), default=None)
    return rows(conn, query, [book, reasons, since])


def alarms(conn: Connection, book: str) -> list[Row]:
    query = "SELECT * FROM live.alarms WHERE book = %s ORDER BY seq DESC LIMIT 30"
    return rows(conn, query, [book])


def trades(conn: Connection, book: str, session: dt.date) -> list[Row]:
    """Everything written down for that day, also what was taken back."""
    query = """
        SELECT f.*, t."limit" AS start, t.low, t.high, t.rank,
               (SELECT back.note FROM live.fills AS back WHERE back.cancels = f.seq) AS taken_back
          FROM live.fills AS f LEFT JOIN live.tickets AS t USING (ticket_id)
         WHERE f.book = %s AND f.cancels IS NULL
           AND (f.traded_at AT TIME ZONE 'Asia/Kolkata')::date = %s
         ORDER BY f.traded_at DESC, f.seq DESC
    """
    found = rows(conn, query, [book, session])
    for row in found:
        sign = 1 if row["side"] == "BUY" else -1
        start = row["start"]
        row["slip"] = None if start is None else sign * float(row["price"] / start - 1) * 1e4
    return found


def comparisons(conn: Connection, book: str) -> list[Row]:
    query = "SELECT * FROM live.recon_runs WHERE book = %s ORDER BY seq DESC LIMIT 20"
    return rows(conn, query, [book])


def money(conn: Connection, book: str) -> list[Row]:
    return rows(conn, "SELECT * FROM live.money WHERE book = %s ORDER BY seq DESC", [book])


def last_watch(conn: Connection, book: str) -> dt.datetime | None:
    last = rows(conn, "SELECT max(at) AS at FROM live.minutes WHERE book = %s", [book])
    found: dt.datetime | None = last[0]["at"]
    return found


def minutes(conn: Connection, book: str, today: dt.date) -> list[Row]:
    """The course of the day."""
    query = """
        SELECT at, today, today / nullif(nav - today, 0) AS share FROM live.minutes
         WHERE book = %s AND at >= %s ORDER BY at
    """
    return rows(conn, query, [book, ist_datetime(today, dt.time())])


# ---------------------------------------------------------------- the plans and the signals


def plans_of(conn: Connection, book: str, session: dt.date) -> list[Row]:
    """What the evening runs decided for a session, the last one first."""
    query = "SELECT * FROM live.plans WHERE book = %s AND session = %s ORDER BY seq DESC"
    return rows(conn, query, [book, session])


def last_plan(conn: Connection, book: str) -> Row | None:
    query = "SELECT * FROM live.plans WHERE book = %s ORDER BY seq DESC LIMIT 1"
    return next(iter(rows(conn, query, [book])), None)


def orders(conn: Connection, book: str, session: dt.date) -> list[Row]:
    """Those of a paper book, in the form of ticket lines."""
    query = """
        SELECT o.security_id, o.side, o.quantity,
               CASE WHEN f.quantity >= o.quantity THEN 'done' WHEN f.quantity > 0 THEN 'partial'
                    WHEN n.session IS NULL THEN 'open' ELSE 'skipped' END AS status
          FROM live.paper_orders AS o
          LEFT JOIN live.paper_fills AS f
                 ON (f.book, f.order_id, f.session) = (o.book, o.order_id, o.eligible_from)
          LEFT JOIN live.paper_nav_daily AS n ON (n.book, n.session) = (o.book, o.eligible_from)
         WHERE o.book = %s AND o.eligible_from = %s
    """
    return rows(conn, query, [book, session])


def runs(conn: Connection) -> list[Row]:
    """The last run of each strategy."""
    query = """
        SELECT DISTINCT ON (strategy_id) strategy_id, strategy_version, run_id, as_of, created_at,
               data_snapshot_id, code_git_sha
          FROM live.signal_log ORDER BY strategy_id, seq DESC
    """
    return rows(conn, query)


HORIZON = "21"  # sessions of the expected return that comes first


def signals(conn: Connection, run: Row) -> tuple[list[str], list[str], list[Row]]:
    """The names of the numbers of a run, the horizons of its expected returns, and a row for
    each symbol."""
    query = """
        SELECT symbol, signal_name, value, payload FROM live.signal_log
         WHERE run_id = %s AND strategy_id = %s ORDER BY seq
    """
    names, horizons, found = list[str](), set[str](), dict[str, Row]()
    for row in rows(conn, query, [run["run_id"], run["strategy_id"]]):
        if row["signal_name"] not in names:
            names.append(row["signal_name"])
        empty = {"symbol": row["symbol"], "values": {}, "expected": {}, "top": None, "bottom": None}
        mine = found.setdefault(row["symbol"], empty)
        mine["values"][row["signal_name"]] = row["value"]
        mine |= {key: row["payload"][key] for key in empty if key in row["payload"]}
        horizons |= mine["expected"].keys()

    def order(row: Row) -> tuple[float, str]:
        expected = row["expected"].get(HORIZON)
        return -expected if expected is not None else float("inf"), row["symbol"]

    return names, sorted(horizons, key=int), sorted(found.values(), key=order)


def signals_of(conn: Connection, symbol: str) -> list[Row]:
    query = """
        SELECT run_id, as_of, strategy_id, signal_name, value, feature_refs, payload
          FROM live.signal_log WHERE symbol = %s ORDER BY seq DESC LIMIT 100
    """
    return rows(conn, query, [symbol])


def weights(conn: Connection, run_id: UUID) -> dict[str, dict[str, float]]:
    """The weights of the factors in the score of a run, by horizon."""
    query = """
        SELECT report -> 'factors' AS factors FROM live.plans
         WHERE run_id = %s AND problem IS NULL LIMIT 1
    """
    return next((row["factors"] for row in rows(conn, query, [run_id])), {})
