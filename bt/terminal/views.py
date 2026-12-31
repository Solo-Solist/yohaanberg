"""What each page of the terminal shows (ticket P4-12)."""

from __future__ import annotations

import datetime as dt
import math
import shutil
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import cached_property
from importlib import metadata
from pathlib import Path
from typing import Any

import httpx2 as httpx
from pydantic import AnyHttpUrl

from bt.common.metrics import git_sha
from bt.common.numbers import grouped, percent
from bt.common.settings import Settings
from bt.common.timeutil import ist_date, ist_datetime, to_ist
from bt.jobs.alarms import Desk
from bt.jobs.backup import last_copy, last_night
from bt.jobs.signals import KINDS
from bt.live import nav, plans, schedule
from bt.live.alarms import STEPS, STOPS, Do
from bt.live.broker import Ask
from bt.live.chain import LOGS, Connection
from bt.live.executions import REPLACED
from bt.live.nav import NavError, underlying
from bt.live.notifier import Alert
from bt.live.reconcile import ACTIONS
from bt.live.ticket_export import RULES, kite_baskets
from bt.live.tickets import MARKET_CLOSE, MARKET_OPEN, TicketError, obstacles
from bt.portfolio.limits import called as called_in_words
from bt.portfolio.limits import written
from bt.terminal import data, text
from bt.terminal.commands import PAGES
from bt.terminal.text import InputError

Query = Mapping[str, str]
PLANNED = dt.time(21)  # by then the evening run has the targets of the next session
NIGHT = dt.time(23, 50)  # and by then the heads of the logs are stored
COPYING = dt.timedelta(minutes=30)  # what the copy of the night may take
ROOM = 0.25  # of a disk that should be free (spec 11 s4.1)
AHEAD = dt.timedelta(days=30)
STOP: Mapping[str, Do] = {  # what each level asks for
    "K1": "reduce",
    "K2": "reduce",
    "K3": "cut",
    "K4": "close",
    "K5": "everything",
}


@dataclass(frozen=True)
class Context:
    """A book at a moment, and what it takes to do something with it."""

    conn: Connection
    book: str
    now: dt.datetime
    desk: Desk
    settings: Settings
    ask: Ask
    send: Callable[[Alert], object]

    @property
    def day(self) -> dt.date:
        return ist_date(self.now)

    @cached_property
    def paper(self) -> bool:
        return self.book in data.paper_books(self.conn)

    @property
    def account(self) -> bool:
        """It is one at the broker. Before the first book there is none, and ``book`` is empty."""
        return bool(self.book) and not self.paper

    @cached_property
    def seen(self) -> data.Now:
        return data.see(self.conn, self.book, self.now, self.desk.calendar, paper=self.paper)

    @cached_property
    def tickets(self) -> data.Tickets | None:
        """Those that matter now."""
        session = data.session_of(self.conn, self.book, self.now)
        return data.tickets(self.conn, self.book, session, None, self.seen, self.desk.risk)

    @cached_property
    def stops(self) -> list[data.Row]:
        return data.stops(self.conn, self.book)

    def waits(self, session: dt.date) -> list[str]:
        """Why there are no new tickets, apart from the stops, which every page shows."""
        told = {f"{stop['level']}: {stop['detail']}" for stop in self.stops}
        found = obstacles(self.conn, self.book, session, logs=())
        return [text for text in found if text not in told]

    def last_due(self, time: dt.time) -> dt.date:
        """The last session whose day has come to this time."""
        day = self.desk.calendar.session_on_or_before(self.day)
        late = self.now >= ist_datetime(day, time)
        return day if late else self.desk.calendar.previous_session(day)

    @property
    def planned(self) -> dt.date:
        """The session for which there have to be targets by now."""
        return self.desk.calendar.next_session(self.last_due(PLANNED))

    @property
    def market(self) -> str:
        calendar = self.desk.calendar
        if data.is_open(self.now, calendar):
            return f"open until {MARKET_CLOSE:%H:%M}"
        if calendar.is_session(self.day) and to_ist(self.now).time() < MARKET_OPEN:
            return f"opens at {MARKET_OPEN:%H:%M}"
        return f"closed, opens on {text.day(calendar.next_session(self.day))}"


def _date(query: Query, usual: dt.date) -> dt.date:
    if not (word := query.get("session", "")):
        return usual
    try:
        return dt.date.fromisoformat(word)
    except ValueError as error:
        raise InputError(f"{word!r} is not a day") from error


def _around(at: Context, table: str, column: str, day: dt.date) -> dict[str, dt.date | None]:
    """The days with rows before and after ``day``."""
    query = f"""
        SELECT max({column}) FILTER (WHERE {column} < %s) AS before,
               min({column}) FILTER (WHERE {column} > %s) AS after
          FROM {table} WHERE book = %s
    """  # noqa: S608
    return data.rows(at.conn, query, [day, day, at.book])[0]


# ------------------------------------------------------------------------------- the pages


def _levels(at: Context) -> list[data.Row]:
    """How much of each level is used up."""
    return [
        row
        | {
            "text": row["text"].partition("}")[2].strip().removeprefix("of NAV "),
            "used": None if row["value"] is None else max(row["value"], 0.0) / row["limit"],
        }
        for row in at.seen.readings
    ]


def _axis(days: Sequence[dt.date]) -> list[tuple[int, str]]:
    """The first session of each month, or of each week when there are few months."""
    long = len(days) > 1 and (days[-1] - days[0]).days > 300
    for period in ("%m", "%V"):
        found = [
            i for i in range(1, len(days)) if f"{days[i]:{period}}" != f"{days[i - 1]:{period}}"
        ]
        if len(found) > 1:
            break
    return [(i, f"{days[i]:%b %Y}" if long else f"{days[i].day} {days[i]:%b}") for i in found]


def today(at: Context, _: Query) -> dict[str, Any]:
    made = [row for row in at.seen.positions if row["today"]]
    made.sort(key=lambda row: row["today"])
    session = at.desk.calendar.is_session(at.day)
    mine = data.tickets(at.conn, at.book, at.day, None, at.seen, at.desk.risk)
    return {
        "session": session,
        "steps": data.steps(at.conn, at.book, at.now, mine, at.desk.calendar) if session else [],
        "ready": at.tickets if at.tickets and at.tickets.session != at.day else None,
        "waiting": data.waiting(at.conn, at.book, at.day),
        "lost": [row for row in made if row["today"] < 0][:6],
        "gained": [row for row in reversed(made) if row["today"] > 0][:6],
        "curve": _day_curve(at),
        "closest": sorted(_levels(at), key=lambda row: -(row["used"] or 0.0))[:3],
    }


def _day_curve(at: Context) -> dict[str, Any] | None:
    points = data.minutes(at.conn, at.book, at.day)
    if len(points) < 2:
        return None
    limits = {
        row["level"]: row["limit"]
        for row in at.seen.readings
        if row["measure"] == "loss" and row["do"] in STOPS
    }
    times = [f"{to_ist(row['at']):%H:%M}" for row in points]
    return {
        "form": "percent",
        "points": [
            [time, row["share"], grouped(row["today"], plus=True)]
            for time, row in zip(times, points, strict=True)
        ],
        "axis": [(i, time) for i, time in enumerate(times) if time.endswith(":00")],
        "levels": [[level, -limit] for level, limit in sorted(limits.items())],
    }


def tkt(at: Context, query: Query) -> dict[str, Any]:
    usual = at.tickets.session if at.tickets else data.session_of(at.conn, at.book, at.now)
    session = _date(query, usual)
    number = int(query["sheet"]) if query.get("sheet", "").isdecimal() else None
    found = at.tickets
    if found is None or (session, number) != (found.session, None):
        found = data.tickets(at.conn, at.book, session, number, at.seen, at.desk.risk)
    shown: dict[str, Any] = {
        "found": found,
        "session": session,
        **_around(at, "live.ticket_sheets", "session", session),
        "waits": at.waits(session) if session >= at.day else [],
        "done": None,
    }
    if found is None:
        return shown
    waiting = [line["ticket_id"] for line in found.open]
    done = next((line for line in found.lines if line["ticket_id"] == query.get("done")), None)
    later = [ticket for ticket in waiting if done and ticket > done["ticket_id"]]
    current = query.get("ticket")
    if current not in waiting:
        current = next(iter([*later, *waiting]), None)
    sheet = data.to_place(found)
    try:
        baskets = len(kite_baskets(sheet))
        no_basket = ""
    except TicketError as error:
        baskets, no_basket = 0, str(error)
    count = {
        status: sum(line["status"] == status for line in found.lines)
        for status in ("open", "done", "partial", "skipped")
    }
    return shown | {
        "current": current,
        "done": done,
        "count": count,
        "bought": sum(line["value"] for line in found.lines if line["side"] == "BUY"),
        "sold": sum(line["value"] for line in found.lines if line["side"] == "SELL"),
        "cost": sum(line["cost_inr"] for line in found.lines),
        "baskets": baskets,
        "no_basket": no_basket,
        "to_place": sheet,
        "rules": RULES,
        "held_back": [line["symbol"] for line in found.open if line["wrong"]],
    }


def execs(at: Context, query: Query) -> dict[str, Any]:
    session = _date(query, at.day)
    everything = data.trades(at.conn, at.book, session)
    found = [row for row in everything if row["taken_back"] != REPLACED]
    good = [row for row in found if row["taken_back"] is None]
    day = "(traded_at AT TIME ZONE 'Asia/Kolkata')::date"
    return {
        "session": session,
        "trades": found,
        "replaced": len(everything) - len(found),
        **_around(at, "live.fills", day, session),
        **{
            side: sum(row["quantity"] * row["price"] for row in good if row["side"] == side)
            for side in ("BUY", "SELL")
        },
        "back": query.get("back"),
        "imported": None,
    }


def pos(at: Context, _: Query) -> dict[str, Any]:
    values = [row["value"] for row in at.seen.positions if row["value"] is not None]
    return {
        "long": sum(value for value in values if value > 0),
        "short": -sum(value for value in values if value < 0),
        "missing": sum(row["value"] is None for row in at.seen.positions),
        "apart": sum(row["recorded"] != row["quantity"] for row in at.seen.positions),
        "written": data.written(at.conn, at.book, "live.fills"),
    }


def pnl(at: Context, _: Query) -> dict[str, Any]:
    closes = data.history(at.conn, at.book)
    points = [[text.day(row["session"]), row["index"], row["drawdown"]] for row in closes]
    ladder = at.desk.risk.kill_ladder
    axis = _axis([row["session"] for row in closes])
    charts = None
    if len(points) > 1:
        charts = {
            "value": {
                "form": "index",
                "points": [
                    [name, 100 * index, percent(index - 1, plus=True)] for name, index, _ in points
                ],
                "axis": axis,
                "levels": [["start", 100.0]],
            },
            "drawdown": {
                "form": "percent",
                "points": [[name, -below, ""] for name, _, below in points],
                "axis": axis,
                "levels": [
                    ["K3", -ladder.k3_drawdown.drawdown_from_hwm],
                    ["K4", -ladder.k4_drawdown.drawdown_from_hwm],
                ],
            },
        }
    return {
        "closes": closes[::-1],
        "periods": data.periods(closes, at.seen, at.day),
        "charts": charts,
        "money": data.money(at.conn, at.book),
        "written": data.written(at.conn, at.book, "live.money"),
    }


def risk(at: Context, _: Query) -> dict[str, Any]:
    stops = at.stops
    steps = STEPS[STOP[stops[0]["level"]]][1] if stops else ()
    return {
        "to_do": [step.format(book=at.book) for step in steps],
        "ended": data.ended(at.conn, at.book, stops),
        "readings": _levels(at),
        "ends": any((stop["level"], stop["measure"]) == ("K4", "drawdown") for stop in stops),
        "cut": any(stop["goal"] is not None for stop in stops),
        "log": data.alarms(at.conn, at.book),
        "left": None,
        "everything": False,
        "baskets": 0,
    }


def recon(at: Context, _: Query) -> dict[str, Any]:
    runs = data.comparisons(at.conn, at.book)
    found = runs[0]["differences"] if runs else []
    return {
        "runs": runs,
        "actions": {kind: ACTIONS[kind] for kind in dict.fromkeys(row["kind"] for row in found)},
        "waits": at.waits(at.day),
    }


def sig(at: Context, query: Query) -> dict[str, Any]:
    if symbol := underlying(query.get("symbol", "")):
        found = data.signals_of(at.conn, symbol)
        return {"symbol": symbol, "rows": found, "runs": [], **_made_of(at, symbol, found)}
    runs = []
    for run in data.runs(at.conn):
        names, horizons, found = data.signals(at.conn, run)
        chances = any(row["top"] is not None for row in found)
        runs.append(run | {"names": names, "horizons": horizons, "rows": found, "chances": chances})
    return {"symbol": "", "runs": runs}


def _made_of(at: Context, symbol: str, found: Sequence[data.Row]) -> dict[str, Any]:
    """The factors behind the last score of a share, and its place in the last plan."""
    last = next((row for row in found if row["payload"].get("factors")), None)
    factors, weights = list[data.Row](), dict[str, dict[str, float]]()
    if last is not None:
        weights = data.weights(at.conn, last["run_id"])
        factors = [
            {"name": name, "value": value, "weights": [each.get(name) for each in weights.values()]}
            for name, value in zip(last["feature_refs"], last["payload"]["factors"], strict=True)
        ]
    plan = data.last_plan(at.conn, at.book)
    place = None
    if plan is not None and plan["report"]:
        positions = plans.read(plan["report"]).positions
        place = next((one for one in positions if one.symbol == symbol), None)
    return {
        "factors": factors,
        "horizons": [*weights],
        "planned": plan["session"] if plan else None,
        "place": place,
    }


def tgt(at: Context, query: Query) -> dict[str, Any]:
    """The plan for a session against what is held now."""
    last = data.last_plan(at.conn, at.book)
    session = _date(query, last["session"] if last else at.day)
    runs = data.plans_of(at.conn, at.book, session)
    plan = next((row for row in runs if row["report"]), None)
    late = last and last["session"] < at.planned and not query.get("session")
    shown: dict[str, Any] = {
        "session": session,
        **_around(at, "live.plans", "session", session),
        "problem_of_run": runs[0]["problem"] if runs else None,
        "missing": at.planned if late else None,
        "plan": plan,
        "report": None,
    }
    if plan is None:
        return shown
    report = plans.read(plan["report"])
    held, trades = defaultdict[str, list[data.Row]](list), defaultdict[str, list[data.Row]](list)
    for row in at.seen.positions:
        held[underlying(row["symbol"])].append(row)
    called = {one.security_id: one.symbol for one in report.positions}
    if at.paper:
        for line in data.orders(at.conn, at.book, session):
            trades[called[line["security_id"]]].append(line)
    else:
        found = data.tickets(at.conn, at.book, session, None, at.seen, at.desk.risk)
        for line in found.lines if found else ():
            trades[underlying(line["symbol"])].append(line)
    wanted, lines = {one.symbol: one for one in report.positions}, list[data.Row]()
    for name in wanted.keys() | held.keys():
        weights = [row["weight"] for row in held.get(name, ())]
        now = None if None in weights else math.fsum(weights)
        goal = wanted[name].goal if name in wanted else 0.0
        lines.append(
            {
                "symbol": name,
                "plan": wanted.get(name),
                "goal": goal,
                "now": now,
                "gap": None if now is None else goal - now,
                "trades": trades.get(name, []),
            }
        )
    lines.sort(key=lambda row: (-row["goal"], row["symbol"]))
    order = {"block": 0, "alert": 1, "none": 2}
    limits: list[data.Row] = [
        {
            "action": level.action,
            "what": called_in_words(level.name, level.where),
            "value": written(level.name, math.inf if level.value is None else level.value),
            **{
                name: None if value is None else written(level.name, value)
                for name, value in (("soft", level.soft), ("hard", level.hard))
            },
        }
        for level in sorted(report.limits, key=lambda level: order[level.action])
    ]
    return shown | {
        "report": report,
        "kind": KINDS[plan["kind"]],
        "lines": lines,
        "invested": math.fsum(one.goal for one in report.positions),
        "away": math.fsum(abs(row["gap"] or 0.0) for row in lines),
        "limits": limits,
        "against_index": any(each.name == "tracking_error_annual" for each in report.limits),
    }


@dataclass(frozen=True)
class Check:
    name: str
    good: bool | None  # nothing to judge
    text: str
    advice: str = ""


def hlth(at: Context, _: Query) -> dict[str, Any]:
    return {"jobs": _jobs(at), "checks": health(at), "chains": None}


def _jobs(at: Context) -> list[data.Row]:
    """What the schedule starts today, and what became of it."""
    found = []
    for step in schedule.steps(at.conn, at.settings.config_dir, at.day):
        run, state, result = step.run, step.state(at.now), ""
        if run.ended_at is not None:
            result = f"{text.time(run.ended_at)} {run.said}"
        elif run.started_at is not None:
            result = f"started at {text.time(run.started_at)}"
        elif state == "wrong":
            result = "it never started"
        found.append({"time": step.job.at, "name": step.name, "state": state, "result": result})
    return found


def health(at: Context) -> list[Check]:
    return [*_ran(at), *_set_up(at)]


def _when(at: dt.datetime) -> str:
    return f"{text.day(ist_date(at))} {text.time(at)}"


def _ran(at: Context) -> Sequence[Check]:
    """What has to run, and when it did."""
    conn, never = at.conn, "never"
    release = data.last_release(conn)
    checks = data.last_checks(conn)
    plan = data.last_plan(conn, at.book)
    alive = schedule.last_sign(conn)
    due, heads = at.last_due(NIGHT), []
    for log in LOGS:  # one that was empty in that night has no head
        first = data.first_row(conn, log)
        if first is not None and ist_date(first) <= due:
            folder = at.settings.anchor_root / log
            heads.append(max((path.name for path in folder.glob("*.json")), default=""))
    oldest = min(heads)[:10] if heads else None
    return (
        Check(
            "Schedule",
            alive is not None and at.now - alive < schedule.ALIVE,
            _when(alive) if alive else never,
            "python -m bt.jobs.schedule, all the time; it starts everything else",
        ),
        *(_at_the_broker(at) if at.account else ()),
        Check(
            "Data of the day",
            release is not None
            and release["session"] is not None
            and release["session"] >= at.last_due(PLANNED),
            f"{text.day(release['session'])}, release {release['release_id']}"
            if release and release["session"]
            else never,
            "python -m bt.jobs.evening, after 19:00",
        ),
        Check(
            "Checks of the data",
            not checks["blocks"] if checks else None,
            f"{_when(checks['at'])}: {checks['checks']} checks, {checks['blocks']} block, "
            f"{checks['warnings']} warn"
            if checks
            else never,
            "part of bt.jobs.evening",
        ),
        Check(
            "Targets",
            plan["problem"] is None and plan["session"] >= at.planned if plan else None,
            f"for {text.day(plan['session'])}{': none, ' if plan['problem'] else ', '}"
            f"{_when(plan['created_at'])}"
            if plan
            else never,
            "python -m bt.jobs.signals, after bt.jobs.evening and at 08:30",
        ),
        Check(
            "Heads of the logs stored",
            None if oldest is None else bool(oldest) and dt.date.fromisoformat(oldest) >= due,
            text.day(dt.date.fromisoformat(oldest)) if oldest else never,
            "python -m bt.jobs.anchor_logs, every night",
        ),
        _copied(at),
    )


def _copied(at: Context) -> Check:
    copy, name = last_copy(at.conn), "Copy of the night"
    advice = "docker compose logs backup; docs/recovery.md"
    if copy is None:
        return Check(name, False, "never", advice)
    when = _when(copy.started_at)
    if copy.problem or copy.started_at < last_night(at.now - COPYING):
        return Check(
            name, False, f"{when}{': ' if copy.problem else ''}{copy.problem or ''}", advice
        )
    if copy.bytes is None:
        return Check(name, None, f"{when}, not complete yet", advice)
    size = f"{when}, {grouped(round(copy.bytes / 1e6))} MB"
    if copy.same_disk:
        return Check(
            name,
            None,
            f"{size}, on the disk of the database",
            "BT_BACKUP_DIR: a folder on another disk, or both are lost with this one",
        )
    return Check(name, True, size, advice)


def _at_the_broker(at: Context) -> Sequence[Check]:
    seen, conn, never = at.seen, at.conn, "never"
    watched = data.last_watch(conn, at.book)
    runs = data.comparisons(conn, at.book)
    closes = data.history(conn, at.book)
    closed, due = closes[-1]["session"] if closes else None, at.last_due(data.EVENING)
    valued = closed is not None and closed >= due
    if not valued:
        with suppress(NavError):  # a book without shares needs no new value
            nav.closed(conn, at.book, due)
            valued = True
    return (
        Check(
            "Watch",
            bool(watched and ist_date(watched) >= at.last_due(data.WATCHED) and not seen.late)
            if seen.positions
            else None,
            _when(watched) if watched else never,
            f"python -m bt.jobs.alarms watch {at.book}, every minute from 09:16 to 15:29",
        ),
        Check(
            "Comparison with the broker",
            bool(runs) and not runs[0]["differences"],
            _when(runs[0]["created_at"]) if runs else never,
            f"python -m bt.jobs.reconcile {at.book}, at 08:20, 15:45 and 16:20",
        ),
        Check(
            "Value of the day",
            valued,
            text.day(closed) if closed else never,
            f"python -m bt.jobs.alarms close {at.book}, at 16:20",
        ),
    )


def room(folder: Path) -> float:
    """The free share of the disk that ``folder`` is on, or will be."""
    there = next(path for path in (folder, *folder.parents) if path.exists())
    disk = shutil.disk_usage(there)
    return disk.free / disk.total


def _monitoring(url: AnyHttpUrl | None) -> tuple[bool | None, str]:
    """Whether Prometheus and all it asks are at work, and with them whoever passes its messages
    on."""
    if url is None:
        return None, "not set up here"
    try:
        found = httpx.get(
            f"{url}api/v1/query", params={"query": "up"}, timeout=2.0, trust_env=False
        )
        up = {row["metric"]["job"]: row["value"][1] for row in found.json()["data"]["result"]}
    except (httpx.HTTPError, ValueError, KeyError) as error:
        return False, f"no answer from Prometheus ({type(error).__name__})"
    if silent := sorted(job for job, value in up.items() if value != "1"):
        return False, f"no answer from {', '.join(silent)}"
    return True, f"{', '.join(sorted(up))} answer"


def _set_up(at: Context) -> Sequence[Check]:
    kite, end = shutil.which("kite"), at.desk.calendar.coverage_end
    folders = (at.settings.lake_root, at.settings.raw_root, at.settings.anchor_root)
    free, folder = min((room(folder), folder) for folder in folders)
    telegram = bool(at.settings.telegram_bot_token and at.settings.telegram_chat_id)
    revision = data.rows(at.conn, "SELECT version_num FROM alembic_version")[0]["version_num"]
    messages = "messages go out" if telegram else "no bot is set up"
    if telegram and at.settings.telegram_dry_run:
        messages = "messages are only written to the log (BT_TELEGRAM_DRY_RUN)"
    watched, by_whom = _monitoring(at.settings.prometheus_url)
    return (
        Check(
            "Kite on this machine",
            bool(kite) if kite or at.account else None,
            kite or "not found",
            "without it use the jobs on the machine that has it, or compare by hand",
        ),
        Check(
            "Telegram",
            telegram and not at.settings.telegram_dry_run,
            messages,
            "set BT_TELEGRAM_BOT_TOKEN and BT_TELEGRAM_CHAT_ID",
        ),
        Check(
            "Monitoring",
            watched,
            by_whom,
            "Prometheus tells when the schedule hangs or the disk fills up; docker compose ps",
        ),
        Check(
            "When this machine is off",
            None,
            "a service outside tells it" if at.settings.alive_url else "nobody tells it",
            "BT_ALIVE_URL is the address of that service",
        ),
        Check(
            "Login",
            None,
            "a code from the phone every morning"
            if at.settings.login_key
            else "none, so only this machine gets an answer",
            "python -m bt.jobs.login new makes the key",
        ),
        Check(
            "Room on the disk",
            free >= ROOM,
            f"{free:.0%} free for {folder}",
            f"at least {ROOM:.0%} should be",
        ),
        Check(
            "Calendar",
            end - at.day > AHEAD,
            f"to {text.day(end)} {end.year}",
            "config/calendars; the exchange publishes the next year in December",
        ),
        Check("Database", None, f"schema {revision}"),
        Check(
            "Program",
            None,
            f"{metadata.version('bharatterminal')}, {git_sha()[:12]}, {at.settings.env}",
        ),
    )


def helps(_: Context, __: Query) -> dict[str, Any]:
    return {}


VIEWS: Mapping[str, Callable[[Context, Query], dict[str, Any]]] = {
    "TODAY": today,
    "TKT": tkt,
    "EXEC": execs,
    "POS": pos,
    "PNL": pnl,
    "RISK": risk,
    "RECON": recon,
    "SIG": sig,
    "TGT": tgt,
    "HLTH": hlth,
    "HELP": helps,
}
assert VIEWS.keys() == PAGES.keys()
