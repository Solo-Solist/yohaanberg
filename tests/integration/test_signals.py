"""The signal run (P4-03): evenings in a made-up market, with a paper book and with one at a
made-up broker that the trader keeps by hand."""

from __future__ import annotations

import datetime as dt
import shutil
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field, replace
from decimal import Decimal as D
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np
import psycopg
import pyarrow as pa
import pyarrow.compute as pc
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.config import load_config
from bt.common.errors import ConfigError
from bt.common.numbers import grouped
from bt.common.rules.models import Side
from bt.common.settings import Settings
from bt.common.timeutil import IST, FixedClock
from bt.data.corpactions.store import CorporateActionStore
from bt.data.corpactions.subject import CaType
from bt.data.evening import Rules, alone, new_release
from bt.data.master.identifiers import Attr
from bt.data.master.index_membership_store import IndexMembershipStore
from bt.data.master.security_master import SecurityMaster
from bt.data.portal import DataPortal, PortalView
from bt.data.released import open_portal
from bt.data.store.publish import EQ_EOD, EQ_SIZE, INDEX_EOD, publish
from bt.data.store.release import Release, ReleaseError, latest_release
from bt.jobs import reconcile
from bt.jobs import signals as job
from bt.live import plans
from bt.live.alarms import Alarm, record
from bt.live.chain import LOGS, verify_chain
from bt.live.executions import Trade, adopt, log_fill, override
from bt.live.notifier import Alert, Outcome
from bt.live.reconcile import by_hand
from bt.live.tickets import given
from bt.signals.linear import ICHistory
from bt.strategies import e2
from tests.conftest import CONFIG_DIR
from tests.integration.test_alarms import MARKET as INDICES
from tests.integration.test_alarms import Market as Broker
from tests.integration.test_alarms import alarms
from tests.integration.test_core_stack import _dsn
from tests.integration.test_executions import at, with_clock
from tests.integration.test_reconcile import trades
from tests.integration.test_signal_log import new_database
from tests.integration.test_terminal import Terminal
from tests.unit.adjust.adjust_fixtures import record as record_of
from tests.unit.signals.market_fixtures import Market, made_up
from tests.unit.strategies.test_e2 import CONFIG

pytestmark = pytest.mark.integration
ROWS, NAMES = 765, 50
MON, TUE, WED, THU, XMAS, NEXT_MON, NEXT_TUE = (
    dt.date(2026, 12, day) for day in (21, 22, 23, 24, 25, 28, 29)
)
TWO_BOOKS = replace(CONFIG, strategy=CONFIG.strategy.model_copy(update={"broker_book": "E2"}))


def moment(day: dt.date, text: str) -> dt.datetime:
    return dt.datetime.combine(day, dt.time.fromisoformat(text), IST)


def write_release(
    dsn: str,
    lake: Path,
    market: Market,
    first: dt.date,
    last: dt.date,
    without: Sequence[int] = (),
) -> Release:
    """The sessions of ``market`` from ``first`` to ``last`` on top of the last release.
    ``without``: shares that did not trade."""
    tables = market.tables()
    with psycopg.connect(dsn) as conn:
        with new_release(conn, lake, "daily", "a" * 40, latest_release(lake), "") as builder:
            for spec in (EQ_EOD, EQ_SIZE, INDEX_EOD):
                table = tables[spec.name]
                days = table["trade_date"]
                keep = pc.and_(pc.greater_equal(days, first), pc.less_equal(days, last))
                if spec is EQ_EOD:
                    away = pc.is_in(table["security_id"], pa.array(without, pa.int64()))
                    keep = pc.and_(keep, pc.invert(away))
                publish(builder, spec, table.filter(keep), whole_days=True)
            release = builder.commit()
        conn.commit()
    return release


@dataclass
class Desk:
    """The machine of the trader, who has an account at a broker."""

    dsn: str
    home: Path
    market: Market
    kite: Broker = field(default_factory=Broker)
    sent: list[Alert] = field(default_factory=list)
    deaf: bool = False  # Telegram does not answer

    @property
    def lake(self) -> Path:
        return self.home / "lake"

    def data(self, day: dt.date, without: Sequence[int] = ()) -> Release:
        return write_release(self.dsn, self.lake, self.market, day, day, without)

    def run(self, now: dt.datetime) -> int:
        settings = Settings(
            postgres_dsn=at(self.dsn, now),
            lake_root=self.lake,
            config_dir=self.home / "config",
            _env_file=None,
        )
        return job.main([], settings, self.note, FixedClock(now))

    def release(self) -> Release:
        release = latest_release(self.lake)
        assert release is not None
        return release

    def note(self, alert: Alert, _: Settings) -> Outcome:
        self.sent.append(alert)
        return Outcome.FAILED if self.deaf else Outcome.SENT

    def query(self, sql: str, *values: Any) -> list[tuple[Any, ...]]:
        with psycopg.connect(self.dsn) as conn:
            return conn.execute(sql, values).fetchall()


@pytest.fixture(scope="module")
def market(nse: TradingCalendar) -> Market:
    market = made_up(nse, rows=ROWS, names=NAMES, seed=4, drift=0.0015)
    assert market.days[-6:] == (MON, TUE, WED, THU, NEXT_MON, NEXT_TUE)
    return market


@pytest.fixture(scope="module")
def template(market: Market, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Desk]:
    """The database and the lake as they are on the evening of Monday."""
    home = tmp_path_factory.mktemp("home")
    shutil.copytree(CONFIG_DIR, home / "config")
    risk = home / "config" / "risk.yaml"
    risk.write_text(risk.read_text().replace("book_mode: neutral", "book_mode: long_only"))
    with new_database() as dsn:
        with_clock(dsn)
        with psycopg.connect(dsn) as conn:
            conn.execute(
                "SELECT setval(pg_get_serial_sequence('ref.security', 'security_id'), 100)"
            )
            master = SecurityMaster(conn)
            for security_id in market.ids:
                assert master.create_security(asset_class="EQUITY") == security_id
            for one in market.facts:
                master.set_attr(
                    one.security_id,
                    one.attr,
                    one.value,
                    valid_from=one.period.start,
                    valid_to=one.period.end,
                    published_at=one.published_at,
                )
            IndexMembershipStore(conn).replace("NIFTY500", market.members)
        desk = Desk(dsn, home, market)
        write_release(dsn, desk.lake, market, market.days[0], MON)
        yield desk


@pytest.fixture
def desk(template: Desk, tmp_path: Path) -> Iterator[Desk]:
    """A copy of it for one test."""
    shutil.copytree(template.home, tmp_path / "home")
    name, old = f"bt_test_{uuid4().hex[:12]}", template.dsn.rsplit("/", 1)[1]
    with psycopg.connect(_dsn(), autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name} TEMPLATE {old}")
        try:
            dsn = f"{_dsn().rsplit('/', 1)[0]}/{name}"
            yield Desk(dsn, tmp_path / "home", template.market)
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


def trading_day(desk: Desk, day: dt.date) -> None:
    """The trader follows every ticket at the last price of the day, compares the book with the
    broker, and puts its value on record."""
    market, row = desk.market, desk.market.days.index(day)
    price = {f"S{i}": float(market.close[row, j]) for j, i in enumerate(market.ids)}
    before = {f"S{i}": float(market.prev_close[row, j]) for j, i in enumerate(market.ids)}
    desk.kite.price = {symbol: (price[symbol], before[symbol]) for symbol in price}
    desk.kite.price |= {symbol: (level, level) for symbol, level in INDICES.items()}
    tickets = desk.query(
        "SELECT ticket_id, symbol, side, quantity FROM live.tickets "
        "WHERE session = %s ORDER BY ticket_id",
        day,
    )
    for number, symbol, side, quantity in tickets:
        paid = f"{price[symbol]:.2f}"
        desk.kite.trade(symbol, Side(side), quantity, moment(day, "12:00"), paid)
        words = ("fill", number, str(quantity), paid, "12:00")
        assert trades(desk.dsn, moment(day, "15:40"), desk.kite, *words) == 0
    evening = moment(day, "16:20")
    settings = Settings(_env_file=None, env="test", postgres_dsn=at(desk.dsn, evening))
    assert reconcile.main(["E2"], settings, desk.note, FixedClock(evening), desk.kite) == 0
    assert alarms(desk.dsn, evening, desk.kite, "close", "E2") == (0, [])
    desk.kite.night()


OUTLOOKS: dict[dt.date, e2.Outlook] = {}
prepare = e2.prepare


@pytest.fixture(autouse=True)
def short(monkeypatch: pytest.MonkeyPatch) -> None:
    """A market of three years is enough, both books are kept, and the long part of an evening
    is worked out once."""

    def once(view: PortalView, config: e2.Settings, held: Collection[int]) -> e2.Outlook:
        if view.session not in OUTLOOKS:
            OUTLOOKS[view.session] = prepare(view, config, held)
        return replace(OUTLOOKS[view.session], at=view.decision_ts)

    monkeypatch.setattr(e2.Settings, "load", lambda _: TWO_BOOKS)
    monkeypatch.setattr(e2, "prepare", once)


# ----------------------------------------------------------------------------- acceptance


def evening(desk: Desk, day: dt.date, time: str = "20:45") -> tuple[int, list[Alert]]:
    desk.sent.clear()
    return desk.run(moment(day, time)), [*desk.sent]


def plan(desk: Desk, book: str, session: dt.date) -> tuple[Any, ...]:
    """Kind, NAV, volatility and report of the last one."""
    query = """
        SELECT kind, nav, volatility, report FROM live.plans
         WHERE book = %s AND session = %s ORDER BY seq DESC LIMIT 1
    """
    [row] = desk.query(query, book, session)
    return (*row[:3], plans.read(row[3]) if row[3] else None)


def tickets(desk: Desk, session: dt.date) -> dict[str, int]:
    """Those in force: shares by symbol, sales below zero."""
    with psycopg.connect(desk.dsn) as conn:
        sheet = given(conn, "E2", session) or ()
    return {t.instrument.symbol: t.quantity * (1 if t.side is Side.BUY else -1) for t in sheet}


def held(desk: Desk, book: str = "E2") -> dict[str, int]:
    query = "SELECT symbol, quantity FROM live.positions WHERE book = %s"
    return dict(desk.query(query, book))


def paper(desk: Desk, session: dt.date) -> dict[str, int]:
    query = "SELECT security_id, quantity FROM live.paper_positions WHERE session = %s"
    return {f"S{i}": quantity for i, quantity in desk.query(query, session)}


def started(desk: Desk) -> None:
    """The trader has paid in a crore."""
    paid = moment(MON, "18:00")
    assert alarms(desk.dsn, paid, desk.kite, "money", "E2", "10000000", "start") == (0, [])


def test_a_week_of_evenings(desk: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    """Acceptance (build plan P4-03). The book is built in two evenings; one evening nobody
    starts the job; then a new week begins."""
    started(desk)
    code, [first] = evening(desk, MON)
    assert (code, first.severity) == (0, "P3")
    assert first.title == "Tue 22 Dec: 20 trades on paper, 20 tickets for E2"
    kind, nav, volatility, report = plan(desk, "E2", TUE)
    assert (kind, nav) == ("build", 1e7)
    bought = tickets(desk, TUE)
    assert {p.symbol: p.target for p in report.positions} == bought
    assert f"1. BUY {report.sheet.tickets[0].quantity}" in first.body
    assert "level" not in first.body
    # the paper book has as much money and the same signal, so its first plan is the same
    assert plan(desk, "E2-paper-1", TUE)[3] == report
    assert evening(desk, MON, "22:00") == (0, [])
    assert "nothing to do: 2026-12-22 has its targets" in capsys.readouterr().out

    trading_day(desk, TUE)
    desk.data(TUE)
    code, [second] = evening(desk, TUE)
    assert code == 0
    assert "Orders of the day before: 20 of 20 filled." in second.body
    assert held(desk) == paper(desk, TUE) == bought
    kind, nav, _, _ = plan(desk, "E2", WED)
    assert kind == "risk"  # this week has had its full plan
    # the alarms of the day used the forecast of its plan
    query = "SELECT nav, volatility FROM live.nav_daily WHERE session = %s"
    assert desk.query(query, TUE) == [(nav, volatility)]
    # the paper book also pays half the spread and the impact, 3 rupees in a thousand here
    assert 0 < nav - plan(desk, "E2-paper-1", WED)[1] < 0.004 * nav

    trading_day(desk, WED)
    desk.data(WED)  # and nobody starts the job
    assert tickets(desk, THU) == {}
    trading_day(desk, THU)
    desk.data(THU)
    code, [third] = evening(desk, XMAS, "10:00")  # the exchange is closed
    assert (code, third.severity) == (0, "P3")
    assert third.title.startswith("Mon 28 Dec: ")
    assert "Orders" not in third.body  # none for Thursday
    query = "SELECT session FROM live.paper_nav_daily ORDER BY session"
    assert [day for (day,) in desk.query(query)] == [MON, TUE, WED, THU]
    for book in ("E2", "E2-paper-1"):
        kind, nav, _, report = plan(desk, book, NEXT_MON)
        assert kind == "rebalance"
        assert 0.94 < sum(position.goal for position in report.positions) <= 1
        assert not any(level.action == "block" for level in report.limits)
        assert nav == pytest.approx(1e7, rel=0.02)
    everything = {position.symbol: position.held for position in report.positions if position.held}
    assert everything == paper(desk, THU)
    assert verify_all(desk) == []

    # what the trader sees of it
    now, config = moment(XMAS, "10:05"), desk.home / "config"
    terminal = Terminal(desk.dsn, desk.kite, now, config_dir=config)
    for book in ("E2", "E2-paper-1"):
        page = terminal.open(f"/{book}/TGT")
        assert "The plan of the week, made Fri 25 Dec 10:00 for a value of" in page.text
        assert "is that of the difference between the book and the index" in page.text
        report = plan(desk, book, NEXT_MON)[3]
        lines = {row[0]: row for row in page.rows if len(row) == 8 and row[0][1:].isdigit()}
        assert lines.keys() == {position.symbol for position in report.positions}
        change = {p.symbol: p.target - p.held for p in report.positions if p.target != p.held}
        assert {name: row[-1] for name, row in lines.items() if row[-1]} == {
            name: f"{'BUY' if more > 0 else 'SELL'} {grouped(abs(more))}, open"
            for name, more in change.items()
        }
        page = terminal.open(f"/{book}/HLTH")
        assert page.row("Data of the day")[1:3] == ["good", "Thu 24 Dec, release 4"]
        assert page.row("Targets")[1:3] == ["good", "for Mon 28 Dec, Fri 25 Dec 10:00"]
    scores = terminal.open("/E2/SIG").rows
    expected = [float(row[3].rstrip("%")) for row in scores[1:]]
    assert len(expected) == NAMES
    assert expected == sorted(expected, reverse=True)


def test_what_a_decision_goes_by(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each book as it is after the close. One of its shares did not trade on Tuesday, and the
    trader had it from elsewhere."""
    started(desk)
    assert evening(desk, MON)[0] == 0
    bought = {int(symbol[1:]): quantity for symbol, quantity in tickets(desk, TUE).items()}
    trading_day(desk, TUE)
    quiet = min(bought)
    desk.data(TUE, without=[quiet])

    given, asked, usual = list[e2.Account](), list[object](), e2.decide

    def watched(view: PortalView, config: e2.Settings, held: Collection[int]) -> e2.Outlook:
        query = """
            SELECT count(*) FROM pg_stat_activity
             WHERE datname = current_database() AND state LIKE 'idle in transaction%%'
        """
        asked.append((desk.query(query), {*held}))  # nothing waits for the long part
        return prepare(view, config, held)

    def decide(outlook: e2.Outlook, account: e2.Account, config: e2.Settings) -> e2.Decision:
        given.append(account)
        return usual(outlook, account, config)

    monkeypatch.setattr(e2, "prepare", watched)
    monkeypatch.setattr(e2, "decide", decide)
    code, [alert] = evening(desk, TUE)
    assert code == 0
    assert asked == [([(0,)], bought.keys())]
    assert "Orders of the day before: 19 of 20 filled." in alert.body
    assert f"S{quiet} waits: no trade today" in alert.body
    exposure = plan(desk, "E2", TUE)[3].exposure
    values = dict(desk.query("SELECT session, nav FROM live.paper_nav_daily"))
    assert values.keys() == {MON, TUE}
    filled = {number: quantity for number, quantity in bought.items() if number != quiet}
    [(nav,)] = desk.query("SELECT nav FROM live.nav_daily WHERE session = %s", TUE)
    assert given == [
        e2.Account(filled, values[TUE], values, exposure, TUE),
        e2.Account(bought, nav, {TUE: pytest.approx(nav / 1e7)}, exposure, TUE),
    ]


def verify_all(desk: Desk) -> list[object]:
    with psycopg.connect(desk.dsn) as conn:
        return [one for log in LOGS for one in verify_chain(conn, log).breaks]


def test_what_goes_on_record_for_each_share(desk: Desk, market: Market) -> None:
    started(desk)
    assert evening(desk, MON)[0] == 0
    query = """
        SELECT security_id, symbol, signal_name, value, target_weight, feature_refs, payload,
               as_of, data_snapshot_id, run_id
          FROM live.signal_log ORDER BY security_id
    """
    rows = desk.query(query)
    assert [row[0] for row in rows] == [*market.ids]
    outlook = OUTLOOKS[MON]
    signals, factors = outlook.signals, list(outlook.signals.factors)
    runs = desk.query("SELECT DISTINCT run_id FROM live.plans")
    for j, (_, symbol, name, value, weight, refs, payload, when, name_of, run) in enumerate(rows):
        assert (symbol, name, weight) == (f"S{market.ids[j]}", "score", None)
        assert value == pytest.approx(signals.score[-1, j], rel=1e-5)
        assert refs == factors
        assert payload["factors"] == pytest.approx(
            [signals.factors[one][-1, j] for one in factors], rel=1e-5
        )
        assert payload["expected"].keys() == {"5", "21", "63"}
        assert payload["expected"]["21"] == pytest.approx(
            signals.calibrated.expected[21][-1, j], rel=1e-5
        )
        assert payload["top"] == pytest.approx(signals.calibrated.top[-1, j], rel=1e-5)
        assert payload["bottom"] == pytest.approx(signals.calibrated.bottom[-1, j], rel=1e-5)
        assert (when, name_of) == (moment(MON, "20:45"), desk.release().snapshot_id)
        assert [(run,)] == runs


# ------------------------------------------------------------------------------- the time


def changed(monkeypatch: pytest.MonkeyPatch, **fields: Any) -> None:
    """The evenings from now on, with something different in them."""
    usual = e2.prepare
    monkeypatch.setattr(e2, "prepare", lambda *given: replace(usual(*given), **fields))


def test_too_early(desk: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    with psycopg.connect(desk.dsn) as other:
        assert alone(other, "bt.release")  # the evening job at work is no reason to wait
        for day, time, session in ((MON, "18:59", MON), (TUE, "09:00", TUE), (TUE, "18:59", TUE)):
            assert evening(desk, day, time) == (job.WAIT, [])
            said = f"too early: the data of {session} counts from 19:00"
            assert said in capsys.readouterr().out
    with psycopg.connect(desk.dsn) as other:
        assert alone(other, "bt.signals")
        assert evening(desk, MON) == (job.WAIT, [])
        assert "another run is at work" in capsys.readouterr().out
    assert desk.query("SELECT * FROM live.plans") == []


def test_until_nine_the_plan_of_the_day_can_still_be_made(desk: Desk) -> None:
    started(desk)
    code, [alert] = evening(desk, TUE, "08:59")
    assert (code, alert.title) == (0, "Tue 22 Dec: 20 trades on paper, 20 tickets for E2")


# ---------------------------------------------------------------- a book without a plan


def problems(desk: Desk, session: dt.date) -> dict[str, str]:
    query = "SELECT book, problem FROM live.plans WHERE session = %s AND problem IS NOT NULL"
    return dict(desk.query(query, session))


AGAIN = "Once it is settled, before 09:00 of the day: python -m bt.jobs.signals"


def test_without_the_data_of_the_day(desk: Desk) -> None:
    """The evening job has stopped, or never ran: no targets from old data."""
    started(desk)
    assert evening(desk, MON)[0] == 0
    trading_day(desk, TUE)
    code, [alert] = evening(desk, TUE)
    assert (code, alert.severity) == (1, "P1")
    assert alert.title == "Wed 23 Dec: no new targets for E2-paper-1, E2"
    why = "the data of 2026-12-22 is not in: python -m bt.jobs.evening"
    end = "It gets no tickets; its last targets are those for Tue 22 Dec."
    assert alert.body.splitlines() == [f"E2-paper-1: {why}. {end}", f"E2: {why}. {end}", AGAIN]
    assert problems(desk, WED) == {"E2-paper-1": why, "E2": why}
    query = "SELECT book FROM live.plans WHERE paper AND problem IS NOT NULL"
    assert desk.query(query) == [("E2-paper-1",)]
    assert tickets(desk, WED) == {}
    desk.data(TUE)
    assert evening(desk, TUE, "21:30")[0] == 0
    assert tickets(desk, WED)


def test_without_any_data(desk: Desk) -> None:
    shutil.rmtree(desk.lake)
    code, [alert] = evening(desk, MON)
    assert (code, alert.severity) == (1, "P1")
    assert "the data of 2026-12-21 is not in" in alert.body
    assert "last targets" not in alert.body
    assert desk.query("SELECT DISTINCT data_snapshot_id FROM live.plans") == [("none",)]


def test_a_history_that_is_too_short_is_no_alarm(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is one when there have been targets before."""

    def young(*_: object) -> e2.Outlook:
        raise e2.NoSignal("no weights yet")

    started(desk)
    with monkeypatch.context() as patch:
        patch.setattr(e2, "prepare", young)
        code, [alert] = evening(desk, MON)
        assert (code, alert.severity) == (1, "P3")
        assert alert.body.splitlines()[0] == "E2-paper-1: no weights yet."
        assert evening(desk, MON, "21:00")[0] == 1
    assert evening(desk, MON, "21:30")[0] == 0
    trading_day(desk, TUE)
    desk.data(TUE)
    monkeypatch.setattr(e2, "prepare", young)
    code, [alert] = evening(desk, TUE)
    assert (code, alert.severity) == (1, "P1")


def adopted(desk: Desk, symbol: str, side: Side) -> None:
    with psycopg.connect(at(desk.dsn, moment(MON, "18:10"))) as conn:
        one = Trade(symbol, side, 10, D(100), moment(MON, "15:00"))
        adopt(conn, "E2", [one], "from the phone")


@pytest.mark.parametrize(
    ("what", "why"),
    [
        ("no money", "E2 has no money on record"),
        ("book mode", "book_mode in config/risk.yaml is neutral: the alarms would judge E2"),
        ("unknown share", "E2 has what E2 cannot hold: NEWCO"),
        ("short", "E2 has what E2 cannot hold: S101"),
        ("not compared", "not compared with the broker since the last trade"),
        ("K5", "K5: no power"),
    ],
)
def test_a_problem_of_the_broker_book_is_none_of_the_paper_book(
    desk: Desk, what: str, why: str
) -> None:
    if what != "no money":
        started(desk)
    if what == "book mode":
        shutil.copy(CONFIG_DIR / "risk.yaml", desk.home / "config" / "risk.yaml")
    elif what == "K5":
        assert alarms(desk.dsn, moment(MON, "18:10"), desk.kite, "stop", "E2", "no power")[0] == 0
    elif what != "no money":
        symbol = "NEWCO" if what == "unknown share" else "S101"
        adopted(desk, symbol, Side.SELL if what == "short" else Side.BUY)
    code, (good, bad) = evening(desk, MON)
    assert (code, good.severity, good.title) == (1, "P3", "Tue 22 Dec: 20 trades on paper")
    assert (bad.severity, bad.title) == ("P1", "Tue 22 Dec: no new targets for E2")
    assert bad.body.startswith(f"E2: {why}")
    assert why in problems(desk, TUE)["E2"]
    assert tickets(desk, TUE) == {}


def test_a_problem_of_all_does_not_hide_that_of_one(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    started(desk)
    adopted(desk, "NEWCO", Side.BUY)
    monkeypatch.setattr(e2, "prepare", lambda *_: 1 / 0)
    assert evening(desk, MON)[0] == 1
    assert problems(desk, TUE) == {
        "E2-paper-1": "ZeroDivisionError, see the log",
        "E2": "E2 has what E2 cannot hold: NEWCO",
    }


def test_tickets_without_a_result_hold_back_the_next_ones(desk: Desk) -> None:
    started(desk)
    assert evening(desk, MON)[0] == 0
    desk.data(TUE)
    code, (good, bad) = evening(desk, TUE)
    assert code == 1
    assert "Orders of the day before: 20 of 20 filled." in good.body
    why = "tickets of Tue 22 Dec without a result: 20"
    end = "It gets no tickets; its last targets are those for Tue 22 Dec."
    assert bad.body.splitlines() == [f"E2: {why}. {end}", AGAIN]


def test_the_value_of_the_day_has_to_be_on_record(desk: Desk) -> None:
    started(desk)
    assert evening(desk, MON)[0] == 0
    [(number, quantity)] = desk.query("SELECT ticket_id, quantity FROM live.tickets WHERE rank = 1")
    with psycopg.connect(at(desk.dsn, moment(TUE, "16:00"))) as conn:
        for (other,) in desk.query("SELECT ticket_id FROM live.tickets WHERE rank > 1"):
            override(conn, other, "not today")
        log_fill(conn, number, quantity, D(22000), dt.time(12))
        by_hand(conn, "E2", "the same")
    desk.data(TUE)
    code, (_, bad) = evening(desk, TUE)
    assert code == 1
    assert "E2: the value of E2 on 2026-12-22 is not on record." in bad.body


def test_a_book_that_an_alarm_has_stopped_only_sells(desk: Desk) -> None:
    started(desk)
    assert evening(desk, MON)[0] == 0
    trading_day(desk, TUE)
    desk.data(TUE)
    with psycopg.connect(at(desk.dsn, moment(TUE, "16:30"))) as conn:
        record(conn, "E2", [Alarm("K2", "day", "2% lost", "reduce")], (), told=True, goal=None)
    code, [alert] = evening(desk, TUE)
    assert code == 0
    assert "for E2" in alert.title
    left = tickets(desk, WED)
    assert left
    assert all(quantity < 0 for quantity in left.values())


def test_a_price_that_nobody_explains_stops_the_paper_book(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    started(desk)
    assert evening(desk, MON)[0] == 0
    trading_day(desk, TUE)
    desk.data(TUE)
    has, has_not = sorted(tickets(desk, TUE))[0], "S131"
    assert has_not not in tickets(desk, TUE)
    numbers = {int(symbol[1:]) for symbol in (has, has_not)}
    with monkeypatch.context() as patch:
        changed(patch, unexplained=frozenset(numbers))
        code, (good, bad) = evening(desk, TUE)
    assert code == 1
    assert "for E2" in good.title
    assert bad.title == "Wed 23 Dec: no new targets for E2-paper-1"
    assert f"changed the price of {has} and nobody has said why" in bad.body
    assert "python -m bt.jobs.corporate_actions" in bad.body
    assert paper(desk, TUE) == {}
    code, [alert] = evening(desk, TUE, "22:00")  # somebody has
    assert (code, "on paper" in alert.title, "E2" in alert.title) == (0, True, False)
    assert len(paper(desk, TUE)) == 20


def test_an_error_leaves_nothing_behind(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    """The books do not hang on each other, and a book has all of its plan or none."""
    started(desk)
    usual = job.made

    def broken(tonight: job.Tonight, account: e2.Account, decision: e2.Decision) -> plans.Made:
        if account.nav == 1e7 and not account.growth:
            raise KeyError("S101")
        return usual(tonight, account, decision)

    with monkeypatch.context() as patch:
        patch.setattr(job, "made", broken)
        code, (good, bad) = evening(desk, MON)
    assert (code, good.title) == (1, "Tue 22 Dec: 20 trades on paper")
    assert bad.body.startswith("E2: KeyError, see the log.")
    assert tickets(desk, TUE) == {}
    code, [alert] = evening(desk, MON, "21:30")
    assert (code, alert.title) == (0, "Tue 22 Dec: 20 tickets for E2")


def test_a_message_that_does_not_go_out_is_sent_with_the_next_start(desk: Desk) -> None:
    """The plans are on record by then, so without that nobody would hear of the tickets."""
    started(desk)
    desk.deaf = True
    _, [first] = evening(desk, MON)
    late = replace(first, body=f"{first.body}\nFrom Mon 21 Dec 20:45, when it could not be sent.")
    assert evening(desk, MON, "20:55") == (0, [late])
    desk.deaf = False
    trading_day(desk, TUE)
    desk.data(TUE)
    code, sent = evening(desk, TUE)
    assert (code, sent[0], len(sent)) == (0, late, 2)
    assert sent[1].title.startswith("Wed 23 Dec: ")
    assert evening(desk, TUE, "22:00") == (0, [])


# ------------------------------------------------------------------- the check in the morning


def sheets(desk: Desk, session: dt.date) -> list[int]:
    query = "SELECT number FROM live.ticket_sheets WHERE session = %s ORDER BY number"
    return [number for (number,) in desk.query(query, session)]


def test_the_tickets_are_made_again_from_a_later_release(
    desk: Desk, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    started(desk)
    assert evening(desk, MON)[0] == 0
    before = tickets(desk, TUE)
    assert evening(desk, TUE, "08:20") == (0, [])
    assert "nothing to do" in capsys.readouterr().out

    desk.data(MON)  # the same once more
    code, [alert] = evening(desk, TUE, "08:25")
    assert (code, alert.severity) == (0, "P3")
    assert alert.title == "Tue 22 Dec: the tickets for E2 stay as they are"
    assert (sheets(desk, TUE), tickets(desk, TUE)) == ([1], before)
    query = "SELECT count(*) FROM live.plans WHERE session = %s GROUP BY book ORDER BY book"
    assert desk.query(query, TUE) == [(2,), (1,)]  # a paper book keeps its first decision

    desk.data(MON)
    with monkeypatch.context() as patch:
        patch.setattr(e2, "decide", lambda *_: 1 / 0)
        code, [alert] = evening(desk, TUE, "08:30")
    assert (code, alert.severity) == (1, "P1")
    assert "ZeroDivisionError, see the log. What was planned before stays in force." in alert.body
    assert tickets(desk, TUE) == before
    # the scores are on record all the same
    assert desk.query("SELECT count(DISTINCT run_id) FROM live.signal_log") == [(3,)]

    first = OUTLOOKS[MON].shares[int(min(before)[1:])]
    shares = {**OUTLOOKS[MON].shares, int(min(before)[1:]): replace(first, reduce_only="ASM 2")}
    changed(monkeypatch, shares=shares)
    code, [alert] = evening(desk, TUE, "08:35")
    assert (code, alert.severity) == (0, "P2"), alert.body
    assert "tickets for E2, not those of before" in alert.title
    assert sheets(desk, TUE) == [1, 2]
    assert min(before) not in tickets(desk, TUE)


# ------------------------------------------------------------------------ what a run reads


def test_the_reference_data_is_that_of_the_release(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen, members, rules = dict[str, Any](), desk.market.members, Rules.load(CONFIG_DIR)
    monkeypatch.setattr(DataPortal, "from_release", lambda *_, **given: seen.update(given))
    with psycopg.connect(desk.dsn) as conn:
        master, index, actions = (
            store(conn) for store in (SecurityMaster, IndexMembershipStore, CorporateActionStore)
        )

        def tell(security_id: int, attr: Attr, value: str) -> None:
            told = moment(MON, "12:00")
            master.set_attr(security_id, attr, value, valid_from=TUE, published_at=told)

        sector, future, member, small = (
            master.create_security(asset_class="EQUITY") for _ in range(4)
        )
        tell(sector, Attr.SECTOR, "Chemicals")
        tell(future, Attr.FO_ELIGIBLE, "1")
        tell(small, Attr.NSE_SYMBOL, "SMALL")  # nothing that makes it a share to choose from
        index.replace("NIFTY500", [*members, replace(members[0], security_id=member)])
        actions.insert(record_of(101, CaType.DEMERGER, TUE, "pending_review"))
        conn.commit()
        release = desk.data(MON)
        # What is learned later is not in it.
        tell(101, Attr.SECTOR, "Realty")
        tell(master.create_security(asset_class="EQUITY"), Attr.SECTOR, "Realty")
        index.replace("NIFTY500", [])
        actions.insert(record_of(102, CaType.DEMERGER, TUE, "pending_review"))
        conn.commit()
        open_portal(conn, desk.lake, rules, release, 300, held=[999])
        with pytest.raises(ReleaseError, match="holds no session"):
            open_portal(conn, desk.lake, rules, replace(release, files=()), 300)
    assert seen["security_ids"] == {*desk.market.ids, sector, future, member, 999}
    assert "Realty" not in {fact.value for fact in seen["facts"]}
    assert len(seen["memberships"]["NIFTY500"]) == len(members) + 1
    assert [event.security_id for event in seen["events"]] == [101]
    assert seen["start"] == desk.market.calendar.shift(MON, -299)


def test_a_symbol_that_passes_to_another_share(desk: Desk) -> None:
    """Tomorrow S101 is the name of share 102. What the book holds is still share 101."""
    with psycopg.connect(at(desk.dsn, moment(MON, "18:00"))) as conn:
        master, day = (
            SecurityMaster(conn),
            {"valid_from": TUE, "published_at": moment(MON, "12:00")},
        )
        master.set_attr(101, Attr.NSE_SYMBOL, "NEWNAME", **day)
        master.set_attr(102, Attr.NSE_SYMBOL, "S101", **day)
    adopted(desk, "S101", Side.BUY)
    release = desk.data(MON)
    with psycopg.connect(desk.dsn) as conn:  # learned later, so it is not in the release
        SecurityMaster(conn).set_attr(
            101, Attr.NSE_SYMBOL, "ANOTHER", valid_from=MON, published_at=moment(MON, "12:00")
        )
        risk = load_config(CONFIG_DIR).risk
        assert job.Broker(conn, "E2", risk, release, (MON, TUE)).holds() == {101: 10}


def test_it_needs_a_database() -> None:
    with pytest.raises(ConfigError, match="BT_POSTGRES_DSN is not set"):
        job.main([], Settings(_env_file=None, postgres_dsn=None))


def test_a_factor_that_has_lost_its_power_is_told_once(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The month that settles it is known on Tuesday, when there are no targets. So the message of
    Wednesday has it."""
    ends = [dt.date(2025 + i // 12, i % 12 + 1, 15) for i in range(17)]
    known = [*(end + dt.timedelta(days=30) for end in ends[:-1]), TUE]
    fading = ICHistory(("NMS",), tuple(ends), tuple(known), np.full((17, 1), -0.01))
    steady = replace(fading, factors=("the score",), ic=-fading.ic)
    made = e2.prepare

    def prepare(view: PortalView, config: e2.Settings, held: Collection[int]) -> e2.Outlook:
        outlook = made(view, config, held)
        assert {len(each.factors) for each in outlook.signals.history[21]} == {1, 9}
        history = {21: (fading.as_of(view.session), steady.as_of(view.session))}
        return replace(outlook, signals=replace(outlook.signals, history=history))

    monkeypatch.setattr(e2, "prepare", prepare)

    def told(day: dt.date) -> str:
        """The last line on the plans."""
        _, sent = evening(desk, day)
        return next((a.body.splitlines()[-1] for a in sent if "on paper" in a.title), "nothing")

    assert "review" not in told(MON) != "nothing"
    assert told(TUE) == "nothing"
    desk.data(TUE)
    desk.data(WED)
    line = "NMS needs a review: its mean IC of a year is below zero for 6 months, now -0.010"
    assert told(WED) == line
    desk.data(THU)
    assert "review" not in told(THU) != "nothing"
