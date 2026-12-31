"""The schedule (P4-13): whole days, minute by minute, with the jobs and the times that are
shipped. The market, the exchange, the broker and the trader are made up."""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib
import io
import shutil
from bisect import insort
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal as D
from operator import itemgetter
from typing import Any

import psycopg
import pytest

from bt.common.rules.models import Side
from bt.common.settings import Settings
from bt.common.timeutil import FixedClock, ist_date, to_ist
from bt.data.master.identifiers import Attr
from bt.data.master.security_master import SecurityMaster
from bt.data.portal import PortalView
from bt.data.store.release import LakeReader, latest_release
from bt.jobs import BROKE, WAIT, backup
from bt.jobs import schedule as job
from bt.live.broker import BrokerError, Question
from bt.live.notifier import Alert
from bt.strategies import e2
from tests.integration.test_alarms import MARKET as INDICES
from tests.integration.test_backup import copied, server
from tests.integration.test_executions import at
from tests.integration.test_signals import (
    CONFIG,
    MON,
    NAMES,
    TUE,
    TWO_BOOKS,
    WED,
    Desk,
    desk,
    market,
    moment,
    template,
)
from tests.unit.data.bhavcopy_fixtures import Truth
from tests.unit.data.exchange_fixtures import Exchange, isin, trade
from tests.unit.data.fo_fixtures import future
from tests.unit.data.nse_fixtures import Share
from tests.unit.signals.market_fixtures import SECTORS, Market

pytestmark = pytest.mark.integration
__all__ = ["desk", "market", "template"]
OPEN, MINUTES = dt.timedelta(hours=9, minutes=15), 375
OUTLOOKS: dict[dt.date, e2.Outlook] = {}
prepare = e2.prepare


class Over(BaseException):
    """The time of the test has come to its end."""


def files(market: Market, day: dt.date) -> dict[str, Any]:
    """What the exchange publishes on the evening of ``day``."""
    row, last = market.days.index(day), dt.date(2027, 1, 26)
    names = [f"S{i}" for i in market.ids]
    shares, sizes = list[Truth](), list[Share]()
    for j, name in enumerate(names):
        close, before, high, low = (
            f"{panel[row, j]:.2f}"
            for panel in (market.close, market.prev_close, market.high, market.low)
        )
        volume = int(market.value[row, j] / market.close[row, j])
        one = trade(name, close, before, volume=volume)
        shares.append(replace(one, high=D(high), low=D(low)))
        sizes.append(Share(name, "EQ", D(close), int(market.shares[row, j])))
    futures = [replace(future("NIFTY", last, 75, token=1), oi_change=0)] + [
        replace(future(t.symbol, last, 100, token=2 + i, price=str(t.close)),
                underlying=t.close, oi_change=0)
        for i, t in enumerate(shares) if i != 1
    ]  # fmt: skip
    return {
        "shares": shares,
        "sizes": sizes,
        "futures": futures,
        "members": names[: NAMES - 2],
        "industry": {name: SECTORS[j % len(SECTORS)] for j, name in enumerate(names)},
        "bands": {name: "No Band" for j, name in enumerate(names) if j != 1},
        "levels": {
            "Nifty 50": round(market.levels["NIFTY50"][row], 2),
            "Nifty 500": round(market.levels["NIFTY500"][row], 2),
            "India VIX": 14.0,
        },
    }


@dataclass
class World:
    """A machine whose clock only moves when the schedule sleeps or a job is at work."""

    desk: Desk
    time: dt.datetime
    end: dt.datetime
    nse: Exchange = field(default_factory=Exchange)
    trouble: Exception | None = None  # what comes instead of an answer of the broker
    events: list[tuple[dt.datetime, Callable[[], object]]] = field(default_factory=list)
    ran: list[tuple[str, str, int]] = field(default_factory=list)  # time, job, exit code
    sent: list[tuple[str, str, str, str]] = field(default_factory=list)

    @property
    def clock(self) -> str:
        return f"{to_ist(self.time):%a %H:%M}"

    def now(self) -> dt.datetime:
        return self.time

    def sleep(self, seconds: float) -> None:
        self.time += dt.timedelta(seconds=seconds)
        while self.events and self.events[0][0] <= self.time:
            self.events.pop(0)[1]()
        if self.time >= self.end:
            raise Over

    def settings(self, dsn: str) -> Settings:
        home = self.desk.home
        return Settings(
            _env_file=None, env="test", postgres_dsn=dsn,
            lake_root=home / "lake", raw_root=home / "raw", anchor_root=home / "anchors",
            config_dir=home / "config", backup_host=server(dsn),
            telegram_bot_token="1:x", telegram_chat_id="7", telegram_dry_run=False,
        )  # fmt: skip

    def send(self, alert: Alert, _: Settings) -> None:
        self.sent.append((self.clock, alert.severity, alert.title, alert.body))

    def ask(self, what: Question, *names: str) -> str:
        """The broker. Each price goes in a straight line from close to close."""
        if self.trouble is not None:
            raise self.trouble
        kite, market = self.desk.kite, self.desk.market
        kite.now = self.time
        midnight = moment(ist_date(self.time), "00:00")
        done = min(max((self.time - midnight - OPEN) / dt.timedelta(minutes=MINUTES), 0.0), 1.0)
        row = market.days.index(ist_date(self.time))
        for j, i in enumerate(market.ids):
            before = float(market.prev_close[row, j])
            price = before + done * (float(market.close[row, j]) - before)
            kite.price[f"S{i}"] = (round(price, 2), before)
        return kite(what, *names)

    def run(
        self, arguments: Sequence[str], limit: dt.timedelta, alive: Callable[[], None]
    ) -> tuple[int, str]:
        """A job in this process, at the time of this world. It takes a few seconds."""
        name, *argv = arguments
        more: dict[str, Any] = {}
        if name == "evening":
            more = {"connect": self.nse.client}
        elif name in ("reconcile", "alarms"):
            more = {"ask": self.ask}
        started, said = self.clock, io.StringIO()
        settings = self.settings(at(self.desk.dsn, self.time))
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            try:
                main = importlib.import_module(f"bt.jobs.{name}").main
                code = main(argv, settings, self.send, FixedClock(self.time), **more)
            except Exception as error:
                code = BROKE
                said.write(f"\n{type(error).__name__}: {error}")
        self.ran.append((started, " ".join(arguments), code))
        self.time += dt.timedelta(seconds=3)
        return code, job.last_words(said.getvalue(), code)

    def go(self, *events: tuple[dt.datetime, Callable[[], object]]) -> None:
        self.events = sorted([*self.events, *events], key=itemgetter(0))
        with pytest.raises(Over):
            job.main([], self.settings(self.desk.dsn), self.send, self, self.run, self.sleep)

    # ------------------------------------------------------------------ who does what

    def by_hand(self, time: str, words: str) -> None:
        """Before the program starts for the first time."""
        self.time = moment(MON, time)
        assert self.run(words.split(), dt.timedelta(), lambda: None)[0] == 0
        self.ran.clear()
        self.sent.clear()

    def asleep(self, day: dt.date, until: dt.datetime) -> tuple[dt.datetime, Callable[[], None]]:
        """From 19:31 on."""
        return moment(day, "19:31"), lambda: setattr(self, "time", until)

    def copy(self) -> None:
        copied(self.desk.dsn, self.time)

    def publish(self, day: dt.date, following: dt.date, **other: Any) -> None:
        """The files of the evening. Those of the night come just before midnight."""
        self.nse.publish(day, following, **{**files(self.desk.market, day), **other})
        night = self.nse.hold(day, following)
        there = (moment(day, "23:55"), lambda: self.nse.files.update(night))
        insort(self.events, there, key=itemgetter(0))

    def trade(self) -> None:
        """The trader places every open ticket."""
        self.ask("quotes")
        query = """
            SELECT symbol, side, quantity FROM live.ticket_results
             WHERE session = %s AND status = 'open' ORDER BY rank
        """
        for symbol, side, quantity in self.desk.query(query, ist_date(self.time)):
            price = f"{self.desk.kite.price[symbol][0]:.2f}"
            self.desk.kite.trade(symbol, Side(side), quantity, self.time, price)


@pytest.fixture(autouse=True)
def around(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both books are kept, the Kite CLI is there, and so is room on the disk. The long part of
    a signal run is worked out once for a session. The database is its own copy, so it has grown
    since it was copied."""

    def once(view: PortalView, config: e2.Settings, held: Collection[int]) -> e2.Outlook:
        if view.session not in OUTLOOKS:
            OUTLOOKS[view.session] = prepare(view, config, held)
        return replace(OUTLOOKS[view.session], at=view.decision_ts)

    monkeypatch.setattr(e2.Settings, "load", lambda _: TWO_BOOKS)
    monkeypatch.setattr(e2, "prepare", once)
    monkeypatch.setattr(backup, "compare", lambda *_: [])
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/kite")
    monkeypatch.setattr(shutil, "disk_usage", lambda _: shutil._ntuple_diskusage(100, 60, 40))


@pytest.fixture
def machine(desk: Desk) -> World:
    """Monday, on a machine that knows the market. There is a copy of everything, and somebody
    has read the files of the day."""
    market, world = desk.market, World(desk, moment(MON, "12:00"), moment(WED, "09:00"))
    with psycopg.connect(desk.dsn) as conn:
        master = SecurityMaster(conn)
        for security_id in market.ids:
            number = isin(f"S{security_id}")
            told = moment(market.days[0], "19:00")
            master.set_attr(
                security_id, Attr.ISIN, number, valid_from=market.days[0], published_at=told
            )
    indices = desk.home / "config" / "indices.yaml"
    indices.write_text(indices.read_text().replace("NIFTY500: 500", f"NIFTY500: {NAMES - 2}"))
    desk.kite.price |= {symbol: (level, level) for symbol, level in INDICES.items()}
    world.publish(MON, TUE)
    world.by_hand("18:20", "evening --again")
    world.copy()
    return world


@pytest.fixture
def world(machine: World) -> World:
    """The evening of Monday, just before the program starts for the first time. Somebody has
    paid in a crore."""
    machine.by_hand("12:00", "alarms money E2 10000000 start")
    machine.time = moment(MON, "18:55")
    return machine


def test_a_trading_day(world: World) -> None:
    """Acceptance (build plan P4-13). Nobody does anything but place the tickets."""
    world.go(
        (moment(TUE, "02:00"), world.copy),
        (moment(TUE, "12:00"), world.trade),
        (moment(TUE, "18:10"), lambda: world.publish(TUE, WED)),
        (moment(WED, "00:00"), world.desk.kite.night),
        (moment(WED, "02:00"), world.copy),
    )
    watched = [time for time, what, _ in world.ran if what == "alarms watch E2"]
    assert (len(watched), watched[0], watched[-1]) == (374, "Tue 09:16", "Tue 15:29")
    assert [one for one in world.ran if one[1] != "alarms watch E2"] == [
        ("Mon 18:55", "backup", 0),  # until 19:00 it is not too late
        ("Mon 18:55", "reconcile E2", 0),
        ("Mon 18:55", "alarms close E2", 0),
        ("Mon 18:55", "trades day E2", 0),
        ("Mon 18:55", "evening", 0),
        ("Mon 19:00", "signals", 0),
        ("Mon 19:00", "anchor_logs", 0),
        ("Mon 22:00", "evening", 0),
        ("Tue 05:20", "backup", 0),
        ("Tue 05:30", "preflight", 0),
        ("Tue 08:10", "evening --again", 0),
        ("Tue 08:20", "reconcile E2", 0),
        ("Tue 08:30", "signals", 0),
        ("Tue 15:45", "reconcile E2", 0),
        ("Tue 16:20", "reconcile E2", 0),
        ("Tue 16:20", "alarms close E2", 0),
        ("Tue 16:20", "trades day E2", 0),
        ("Tue 17:45", "evening", WAIT),
        ("Tue 17:55", "evening", WAIT),
        ("Tue 18:05", "evening", WAIT),
        ("Tue 18:15", "evening", 0),
        ("Tue 19:00", "signals", 0),
        ("Tue 19:00", "anchor_logs", 0),
        ("Tue 22:00", "evening", 0),
        ("Wed 05:20", "backup", 0),
        ("Wed 05:30", "preflight", 0),
        ("Wed 08:10", "evening --again", 0),
        ("Wed 08:20", "reconcile E2", 0),
        ("Wed 08:30", "signals", 0),
    ]
    assert [one[:3] for one in world.sent] == [
        ("Mon 19:00", "P3", "Tue 22 Dec: 20 trades on paper, 20 tickets for E2"),
        ("Mon 19:00", "P3", "Logs unchanged"),
        ("Tue 08:30", "P3", "Tue 22 Dec: the tickets for E2 stay as they are"),
        ("Tue 16:20", "P3", "E2: every ticket of Tue 22 Dec has a result"),
        ("Tue 18:15", "P3", "2026-12-22: the data is in"),
        ("Tue 19:00", "P3", "Wed 23 Dec: 12 trades on paper, 12 tickets for E2"),
        ("Tue 19:00", "P3", "Logs unchanged"),
        ("Wed 08:30", "P3", "Wed 23 Dec: the tickets for E2 stay as they are"),
    ]


def test_a_computer_that_is_on_in_the_evening_only(
    machine: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """From 17:45 to 19:30, with a book on paper and none at the broker. Nobody hears of the
    jobs of the night and the morning, and what came at night is there in the end."""
    monkeypatch.setattr(e2.Settings, "load", lambda _: CONFIG)
    machine.time, machine.end = moment(MON, "18:55"), moment(WED, "17:55")
    machine.go(
        machine.asleep(MON, moment(TUE, "17:47")),
        (moment(TUE, "17:55"), machine.copy),
        (moment(TUE, "18:40"), lambda: machine.publish(TUE, WED)),
        machine.asleep(TUE, moment(WED, "17:47")),
    )
    assert [one for one in machine.ran if one[2] != WAIT] == [
        ("Mon 18:55", "backup", 0),
        ("Mon 18:55", "evening", 0),
        ("Mon 19:00", "signals", 0),
        ("Mon 19:00", "anchor_logs", 0),
        ("Tue 17:57", "backup", 0),
        ("Tue 18:47", "evening", 0),
        ("Tue 19:00", "signals", 0),
        ("Tue 19:00", "anchor_logs", 0),
    ]
    assert [one[:3] for one in machine.sent] == [
        ("Mon 19:00", "P3", "Tue 22 Dec: 20 trades on paper"),
        ("Mon 19:00", "P3", "Logs unchanged"),
        ("Tue 18:47", "P3", "2026-12-22: the data is in"),
        ("Tue 19:00", "P3", "Wed 23 Dec: 12 trades on paper"),
        ("Tue 19:00", "P3", "Logs unchanged"),
    ]
    lake = machine.desk.home / "lake"
    release = latest_release(lake)
    assert release is not None
    columns = ("trade_date", "deliv_qty")
    rows = LakeReader(lake).load("eq_eod", release.release_id, start=MON, columns=columns)
    there = {(row["trade_date"], row["deliv_qty"] is not None) for row in rows.to_pylist()}
    assert there == {(MON, True), (TUE, False)}


def test_a_bad_day(world: World) -> None:
    """No copy of the night, no login in the morning, a job that breaks off, a machine that is
    asleep when the market closes, and an exchange that is late with a file that looks wrong."""
    logged_out = BrokerError("kite --json orders trades: log in again")

    def becomes(name: str, value: object) -> Callable[[], None]:
        return lambda: setattr(world, name, value)

    def accept() -> None:
        world.run(
            ["evening", "--again", "--accept", "Q22", "--because", "checked with Kite"],
            dt.timedelta(), lambda: None,
        )  # fmt: skip

    def publish() -> None:
        shares = files(world.desk.market, TUE)["shares"]
        wrong = [replace(t, prev_close=t.prev_close * D("1.01")) for t in shares]
        world.publish(TUE, WED, shares=wrong)

    world.go(
        (moment(TUE, "05:00"), becomes("trouble", logged_out)),
        (moment(TUE, "05:52"), world.copy),
        (moment(TUE, "08:48"), becomes("trouble", None)),
        (moment(TUE, "10:00"), becomes("trouble", RuntimeError("no idea"))),
        (moment(TUE, "10:03"), becomes("trouble", None)),
        (moment(TUE, "12:00"), world.trade),
        (moment(TUE, "14:00"), becomes("time", moment(TUE, "17:00"))),
        (moment(TUE, "19:50"), publish),
        (moment(TUE, "21:00"), accept),
        (moment(WED, "00:00"), world.desk.kite.night),
        (moment(WED, "02:00"), world.copy),
    )
    waits = [("evening", WAIT)] * 13
    assert [one[1:] for one in world.ran if one[0] < "Tue 20" and one[1:] == waits[0]] == waits
    assert [one for one in world.ran if one[1:] != waits[0] and one[0] > "Tue"
            and (one[1] != "alarms watch E2" or one[2])] == [
        *((f"Tue 05:{minute}", "backup", WAIT) for minute in (20, 25, 30)),
        ("Tue 05:30", "preflight", 1),
        *((f"Tue 05:{minute}", "backup", WAIT) for minute in (35, 40, 45, 50)),
        ("Tue 05:55", "backup", 0),
        ("Tue 08:10", "evening --again", 0),
        *((f"Tue 08:{minute}", "reconcile E2", WAIT) for minute in (20, 25, 30)),
        ("Tue 08:30", "signals", 0),
        *((f"Tue 08:{minute}", "reconcile E2", WAIT) for minute in (35, 40, 45)),
        ("Tue 08:50", "reconcile E2", 0),
        *((f"Tue 10:0{minute}", "alarms watch E2", BROKE) for minute in range(3)),
        ("Tue 17:00", "reconcile E2", 0),
        ("Tue 17:00", "alarms close E2", 0),
        ("Tue 17:00", "trades day E2", 0),
        ("Tue 19:55", "evening", 1),
        ("Tue 21:00", "evening --again --accept Q22 --because checked with Kite", 0),
        ("Tue 21:00", "signals", 0),
        ("Tue 21:00", "anchor_logs", 0),
        ("Tue 22:00", "evening", 0),
        ("Wed 05:20", "backup", 0),
        ("Wed 05:30", "preflight", 0),
        ("Wed 08:10", "evening --again", 0),
        ("Wed 08:20", "reconcile E2", 0),
        ("Wed 08:30", "signals", 0),
    ]  # fmt: skip
    assert [one[:3] for one in world.sent] == [
        ("Mon 19:00", "P3", "Tue 22 Dec: 20 trades on paper, 20 tickets for E2"),
        ("Mon 19:00", "P3", "Logs unchanged"),
        ("Tue 05:30", "P2", "Before the day: 1 to look at"),
        ("Tue 08:30", "P3", "Tue 22 Dec: the tickets for E2 stay as they are"),
        ("Tue 08:40", "P1", "Comparison before the open, E2: not done"),
        ("Tue 08:45", "P1", "Comparison before the open, E2: not done"),
        ("Tue 08:50", "P3", "Comparison before the open, E2: all right now"),
        ("Tue 10:00", "P1", "Watch, E2: broke off"),
        ("Tue 10:03", "P3", "Watch, E2: all right now"),
        ("Tue 17:00", "P3", "E2: every ticket of Tue 22 Dec has a result"),
        ("Tue 17:00", "P2", "The schedule stood still from Tue 22 Dec 13:59 to 17:00"),
        ("Tue 19:55", "P1", "2026-12-22: the data is not in"),
        ("Tue 21:00", "P3", "2026-12-22: the data is in"),
        ("Tue 21:00", "P3", "Wed 23 Dec: 12 trades on paper, 12 tickets for E2"),
        ("Tue 21:00", "P3", "Logs unchanged"),
        ("Wed 08:30", "P3", "Wed 23 Dec: the tickets for E2 stay as they are"),
    ]
    bodies = {title: body.splitlines() for *_, title, body in world.sent}
    assert bodies["Before the day: 1 to look at"] == [
        "Copy of the night: Mon 21 Dec 18:20 (docker compose logs backup; docs/recovery.md)"
    ]
    assert bodies["Comparison before the open, E2: not done"] == [
        "Comparison before the open, E2: not compared: kite --json orders trades: log in again",
        "Log in on the machine of the jobs: kite auth login. The next try is at most five minutes"
        " away. When that does not work, compare the two in Kite and say so on the page RECON.",
        "It is tried again until 09:10. By hand: python -m bt.jobs.reconcile E2",
    ]
    assert bodies["Watch, E2: broke off"][0] == "Watch, E2: RuntimeError: no idea"
    # The comparison of 15:45 is not told: the one of the evening has made up for it.
    assert bodies["The schedule stood still from Tue 22 Dec 13:59 to 17:00"] == [
        "Watch, E2: the last time at 13:59"
    ]
