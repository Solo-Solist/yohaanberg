"""The evening run (P4-03): a made-up NSE, session after session, into a database and a lake
of their own. Every test looks at what a reader finds afterwards."""

from __future__ import annotations

import datetime as dt
import re
import shutil
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from decimal import Decimal as D
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

import psycopg
import pytest

from bt.common.errors import ConfigError
from bt.common.settings import Settings
from bt.common.timeutil import IST, FixedClock, SystemClock
from bt.data.master.identifiers import Attr, IdentifierIndex
from bt.data.master.index_membership import members_on
from bt.data.master.index_membership_store import IndexMembershipStore
from bt.data.master.security_master import SecurityMaster
from bt.data.parsers.common import read_csv_payload
from bt.data.quality.store import RevisionLog
from bt.data.store.release import LakeReader, ReleaseError, latest_release, list_releases
from bt.jobs import check_files, corporate_actions, evening
from bt.live.notifier import Alert, Outcome, Severity
from tests.conftest import CONFIG_DIR
from tests.integration.test_core_stack import _dsn
from tests.integration.test_signal_log import new_database
from tests.unit.data.bhavcopy_fixtures import (
    Truth,
    delivered_qty,
    make_isin,
    udiff_csv,
    zipped,
)
from tests.unit.data.exchange_fixtures import LEVELS, Exchange, isin, trade
from tests.unit.data.fo_fixtures import future, option
from tests.unit.data.nse_fixtures import Action, Share, index_closes_csv, members_csv

pytestmark = pytest.mark.integration
MON, TUE, WED, THU, FRI = (dt.date(2026, 6, day) for day in range(1, 6))
NAMES = [f"SHARE{letter}" for letter in "ABCDEFGHIJ"]
MEMBERS = NAMES[:8]
AFTERWARDS = dt.datetime(2026, 6, 2, 21, 30, tzinfo=IST)
EXPIRY = dt.date(2026, 7, 28)


@pytest.fixture(scope="module")
def template() -> Iterator[str]:
    """A migrated database that every test copies."""
    with new_database() as dsn:
        yield dsn.rsplit("/", 1)[1]


@pytest.fixture
def dsn(template: str) -> Iterator[str]:
    name = f"bt_test_{uuid4().hex[:12]}"
    with psycopg.connect(_dsn(), autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name} TEMPLATE {template}")
        try:
            yield f"{_dsn().rsplit('/', 1)[0]}/{name}"
        finally:
            admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@dataclass
class Desk:
    """The machine the job runs on, and the exchange it asks."""

    settings: Settings
    nse: Exchange = field(default_factory=Exchange)
    sent: list[Alert] = field(default_factory=list)
    pauses: list[float] = field(default_factory=list)
    meanwhile: dict[int, Callable[[], object]] = field(default_factory=dict)  # by their number
    deaf: bool = False  # Telegram does not answer

    def pause(self, seconds: float) -> None:
        self.pauses.append(seconds)
        self.meanwhile.pop(len(self.pauses), lambda: None)()

    def note(self, alert: Alert, _: Settings) -> Outcome:
        self.sent.append(alert)
        return Outcome.FAILED if self.deaf else Outcome.SENT

    def run(self, day: dt.date, *argv: str, at: str = "20:45") -> int:
        now = dt.datetime.combine(day, dt.time.fromisoformat(at), IST)
        return evening.main(
            list(argv),
            self.settings,
            self.note,
            FixedClock(now),
            self.nse.client,
            self.pause,
        )

    def publish(
        self, day: dt.date, following: dt.date, shares: list[Truth] | None = None, **more: Any
    ) -> None:
        self.nse.publish(day, following, shares or market(day), **{"members": MEMBERS, **more})

    @property
    def last(self) -> Alert:
        return self.sent[-1]

    def rows(self, dataset: str, release: int | None = None) -> list[dict[str, Any]]:
        ids = list_releases(self.settings.lake_root)
        reader = LakeReader(self.settings.lake_root)
        table = reader.load(dataset, release or ids[-1], sort_by=("trade_date",))
        return table.to_pylist()

    def closes(self, symbol: str, release: int | None = None) -> dict[dt.date, D]:
        rows = self.rows("eq_eod", release)
        return {r["trade_date"]: r["close"] for r in rows if r["symbol"] == symbol}

    def query(self, sql: str, *values: Any) -> list[tuple[Any, ...]]:
        with psycopg.connect(str(self.settings.postgres_dsn)) as conn:
            return conn.execute(sql, values).fetchall()

    def held(self, attr: Attr, day: dt.date) -> dict[str, str]:
        """The values of ``attr`` on ``day``, by symbol."""
        with psycopg.connect(str(self.settings.postgres_dsn)) as conn:
            rows = SecurityMaster(conn).rows_as_of([attr, Attr.NSE_SYMBOL])
        index = IdentifierIndex(rows)
        return {
            index.value_of(row.security_id, Attr.NSE_SYMBOL, day) or "?": row.value
            for row in rows
            if row.attr == attr and row.period.contains(day)
        }

    def members(self, day: dt.date) -> set[str]:
        with psycopg.connect(str(self.settings.postgres_dsn)) as conn:
            index = IdentifierIndex(SecurityMaster(conn).rows_as_of([Attr.NSE_SYMBOL]))
            history = IndexMembershipStore(conn).intervals("NIFTY500")
        names = (
            index.value_of(m.security_id, Attr.NSE_SYMBOL, day) for m in members_on(history, day)
        )
        return {name or "?" for name in names}

    def checks(self, check_id: str) -> list[tuple[Any, ...]]:
        return self.query(
            "SELECT severity, n_fail, note, release_id FROM ops.dq_result WHERE check_id = %s "
            "ORDER BY result_id",
            check_id,
        )


@pytest.fixture(autouse=True)
def disk(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[float]]:
    """The gigabytes that are free before each session of a history; the last number stays."""
    free = [100.0]

    def usage(_: Path) -> SimpleNamespace:
        return SimpleNamespace(total=600e9, free=1e9 * (free.pop(0) if free[1:] else free[0]))

    monkeypatch.setattr(shutil, "disk_usage", usage)
    return free


@pytest.fixture
def desk(dsn: str, tmp_path: Path) -> Desk:
    config = tmp_path / "config"
    shutil.copytree(CONFIG_DIR, config)
    indices = config / "indices.yaml"
    indices.write_text(indices.read_text().replace("NIFTY500: 500", f"NIFTY500: {len(MEMBERS)}"))
    return Desk(
        Settings(
            postgres_dsn=dsn,
            lake_root=tmp_path / "lake",
            raw_root=tmp_path / "raw",
            config_dir=config,
            _env_file=None,
        )
    )


def without(index: str) -> dict[str, float]:
    """NSE's file of the indices without one of them."""
    return {name: level for name, level in LEVELS.items() if name != index}


def bare(day: dt.date, rows: list[Truth]) -> str:
    """The prices of a day without ISINs, as NSE's first files may be."""
    return re.sub(r",IN[A-Z0-9]{10},", ",,", udiff_csv(day, rows))


def market(day: dt.date, but: Mapping[str, Truth | None] | None = None) -> list[Truth]:
    """Ten shares; each closes at 100 on the Monday and one rupee higher every day."""
    price = 100 + (day - MON).days
    rows: dict[str, Truth | None] = {n: trade(n, str(price), str(price - 1)) for n in NAMES}
    rows |= but or {}
    return [row for row in rows.values() if row is not None]


@pytest.fixture
def started(desk: Desk) -> Desk:
    """Monday is in."""
    desk.publish(MON, TUE)
    assert desk.run(MON, "--from", str(MON)) == 0
    return desk


# ---------------------------------------------------------------- before the very first one


@pytest.fixture
def look(desk: Desk, capsys: pytest.CaptureFixture[str]) -> Callable[..., tuple[int, list[str]]]:
    """The check of the files in the morning after ``day``: its exit status and its lines."""

    def run(day: dt.date, *argv: str) -> tuple[int, list[str]]:
        now = FixedClock(dt.datetime.combine(day + dt.timedelta(days=1), dt.time(8, 45), IST))
        capsys.readouterr()
        code = check_files.main(argv, desk.settings, now, desk.nse.client)
        return code, capsys.readouterr().out.splitlines()

    return run


def test_the_files_are_looked_at_before_the_history_is_filled(
    desk: Desk, look: Callable[..., tuple[int, list[str]]]
) -> None:
    """And they are fetched only once."""
    desk.publish(TUE, WED, banned=["SHARED"])
    assert look(TUE) == (0, [
        "2026-06-02  10 files",
        "",
        "Lines that were read              days    fewest      most",
        "NSE_CM_UDIFF                         1        10        10",
        "NSE_CM_UDIFF ISIN                    1        10        10",
        "NSE_PR_BUNDLE index levels           1         4         4",
        "NSE_PR_BUNDLE corporate actions      1         1         1",
        "NSE_PR_BUNDLE market values          1        10        10",
        "NSE_PR_BUNDLE band hits              1         1         1",
        "NSE_INDEX_CLOSE                      1         4         4",
        "NSE_SEC_BHAVDATA                     1        10        10",
        "NSE_FO_UDIFF                         1         3         3",
        "NSE_PRICE_BANDS                      1        10        10",
        "NSE_SURVEILLANCE                     1        10        10",
        "NSE_FO_BAN                           1         1         1",
        "NSE_MEMBERS_500                      1         8         8",
        "NSE_MEMBERS_ALL                      1         8         8",
        "INDIAVIX                             1         1         1",
        "NIFTY50                              1         1         1",
        "NIFTY500                             1         1         1",
        "",
        "All is as it was expected.",
    ])  # fmt: skip
    desk.nse.asked.clear()
    assert desk.run(TUE, "--from", str(TUE)) == 0
    assert desk.nse.asked == []
    # Monday's files are not there, and three of Wednesday's are not as they should be
    desk.publish(WED, THU)
    bad = udiff_csv(WED, market(WED)).replace("102.00", "many", 1)
    desk.nse.put("NSE_CM_UDIFF", WED, zipped("cm.csv", bad))
    desk.nse.put("NSE_INDEX_CLOSE", WED, "Index;Close")
    desk.nse.drop("NSE_PR_BUNDLE", WED)
    code, said = look(WED, "--from", str(MON))
    assert code == 1
    assert [line[:58] for line in said if line.startswith(("20", "  "))] == [
        "2026-06-01  0 files",
        "  NSE_CM_UDIFF: no file for 2026-06-01",
        "2026-06-02  8 files",
        "2026-06-03  9 files",
        "  NSE_PR_BUNDLE: no file for 2026-06-03",
        "  NSE_INDEX_CLOSE: cannot be read: missing columns ['Index",
        "  NSE_CM_UDIFF: 1 of 10 lines cannot be read, the first: B",
    ]
    assert "NSE_CM_UDIFF                         2         9        10" in said
    assert said[-2:] == [
        "NSE_CM_UDIFF: not until 2026-06-01, but on 2026-06-02. There is no session without it.",
        "4 problems",
    ]
    # as many as were asked for, with the first and the last of the time
    _, said = look(WED, "--from", "2026-05-04", "--number", "3")
    days = [line.split()[0] for line in said if line.startswith("20")]
    assert days == ["2026-05-04", "2026-05-19", "2026-06-03"]
    with pytest.raises(SystemExit):
        look(WED, "--from", str(THU))
    # In the evening some files of the day are still to come.
    evening_of = FixedClock(dt.datetime.combine(WED, dt.time(23, 0), IST))
    assert check_files.main([], desk.settings, evening_of, desk.nse.client) == 0


def test_the_history_does_without_a_file_that_begins_later(
    desk: Desk, look: Callable[..., tuple[int, list[str]]]
) -> None:
    lists = {"bands": {"SHAREA": "5"}, "stages": {"SHAREA": {"gsm": 1}}}  # not those of Tuesday
    desk.publish(MON, TUE, levels=without("India VIX"), **lists)
    desk.publish(TUE, WED)
    desk.nse.drop("NSE_SEC_BHAVDATA", MON)
    desk.nse.put("NSE_PR_BUNDLE", MON, zipped("other.csv", ""))
    desk.nse.put("NSE_CM_UDIFF", MON, zipped("cm.csv", bare(MON, market(MON))))
    code, said = look(TUE, "--from", str(MON))
    assert code == 0
    when = "not until 2026-06-01, but on 2026-06-02. The history goes without it."
    parts = ("index levels", "corporate actions", "market values", "band hits")
    assert said[-8:] == [
        f"NSE_SEC_BHAVDATA: {when}",
        *(f"NSE_PR_BUNDLE {part}: {when}" for part in parts),
        f"NSE_CM_UDIFF ISIN: {when}",
        f"INDIAVIX: {when}",
        "All else is as it was expected.",
    ]
    desk.nse.status = {"/": 503}  # now nobody knows whether there is a file
    code, said = look(TUE, "--from", str(MON))
    assert (code, said[-1]) == (1, "1 problems")  # the deliveries: the rest is stored
    desk.nse.status = {}  # a file with parts that is gone after the first days
    desk.publish(WED, THU)
    desk.nse.drop("NSE_PR_BUNDLE", WED)
    code, said = look(WED, "--from", str(TUE))
    assert (code, said[-1]) == (1, "1 problems")
    desk.publish(THU, FRI)  # and one that is there after them
    code, said = look(THU, "--from", str(WED))
    later = "not until 2026-06-03, but on 2026-06-04. The history goes without it."
    assert (code, said[-2]) == (0, f"NSE_PR_BUNDLE: {later}")


def test_a_file_that_never_comes_and_a_bad_line_on_the_first_day_are_problems(
    desk: Desk, look: Callable[..., tuple[int, list[str]]]
) -> None:
    for day, following in ((MON, TUE), (TUE, WED)):
        desk.publish(day, following)
        desk.nse.drop("NSE_FO_UDIFF", day)
    delivered = desk.nse.drop("NSE_SEC_BHAVDATA", MON)
    desk.nse.put("NSE_SEC_BHAVDATA", MON, delivered.replace(b", 1000, ", b", many, ", 1))
    code, said = look(TUE, "--from", str(MON))
    assert (code, said[-2:]) == (1, ["", "3 problems"])


def test_an_index_by_another_name_is_a_problem(
    desk: Desk, look: Callable[..., tuple[int, list[str]]]
) -> None:
    desk.publish(MON, TUE, levels={"Nifty 50": 24000.0, "India Vix Index": 14.5})
    desk.publish(TUE, WED, levels=without("India VIX"))
    code, said = look(TUE, "--from", str(MON))
    assert code == 1
    why = "in no file by a name of config/indices.yaml"
    assert [line for line in said if line.startswith("  ")] == [
        f"  INDIAVIX: {why}",
        f"  NIFTY500: {why}",
        f"  INDIAVIX: {why}",
    ]
    assert "NIFTY50                              2         1         1" in said
    assert said[-2:] == [
        "NIFTY500: not until 2026-06-01, but on 2026-06-02. There is no session without it.",
        "3 problems",
    ]


# ------------------------------------------------------------------------ a normal evening


def test_an_evening_brings_the_files_of_the_session_into_a_release(desk: Desk) -> None:
    bond = trade("SHAREA", "101", series="N1", isin=isin("SHAREA", "07"))
    fund = trade("GOLDFUND", "55", isin=make_isin("INF204KB14I"))
    desk.publish(
        MON, TUE,
        [*market(MON), bond, fund],
        sizes=[Share(name, "EQ", D(100)) for name in NAMES],
        hits=[("SHAREB", "EQ", "H"), ("SHAREC", "EQ", "L"), ("NOWHERE", "EQ", "H")],
        bands={"SHAREA": "No Band", "SHAREB": "5"},
        stages={"SHAREC": {"gsm": 1, "esm": 2}, "SHARED": {"asm_long": 4, "asm_short": 1}},
        banned=["SHARED"],
        industry={"SHAREA": "Chemicals"},
    )  # fmt: skip
    address = desk.nse.sources.url_for("NSE_PRICE_BANDS", MON)[1]
    desk.nse.modified[address] = "Mon, 01 Jun 2026 12:45:00 GMT"
    # NSE writes some files again, years later.
    address = desk.nse.sources.url_for("NSE_SURVEILLANCE", MON)[1]
    desk.nse.modified[address] = "Tue, 02 Jun 2026 03:30:00 GMT"
    assert desk.run(MON, "--from", str(MON)) == 0
    eq = {(r["symbol"], r["series"]): r for r in desk.rows("eq_eod")}
    assert len(eq) == 12
    truth = market(MON)[0]
    assert eq["SHAREA", "EQ"]["deliv_qty"] == delivered_qty(truth)
    assert eq["SHAREA", "EQ"]["ingested_at"] == dt.datetime(2026, 6, 1, 20, 45, tzinfo=IST)
    # The exchange did not say when: at the hour when files are there.
    assert eq["SHAREA", "EQ"]["published_at"] == dt.datetime(2026, 6, 1, 19, 0, tzinfo=IST)
    assert sorted(r["exch_token"] for r in eq.values()) == list(range(1, 13))
    assert desk.query(
        "SELECT source FROM raw.source_document WHERE doc_id = %s",
        eq["SHAREA", "EQ"]["source_doc_id"],
    ) == [("NSE_CM_UDIFF",)]
    assert {r["index_code"]: r["close"] for r in desk.rows("index_eod")} == {
        "NIFTY50": 24000, "NIFTY500": 22000, "INDIAVIX": 14.5
    }  # fmt: skip
    ids = {symbol: r["security_id"] for (symbol, series), r in eq.items() if series == "EQ"}
    sizes = {r["security_id"]: r for r in desk.rows("eq_size")}
    assert sizes.keys() == {sid for name, sid in ids.items() if name in NAMES}
    assert sizes[ids["SHAREA"]]["mcap_inr"] == 100 * 100_000_000
    hits = {
        name: (sizes[ids[name]]["upper_band_hit"], sizes[ids[name]]["lower_band_hit"])
        for name in NAMES
    }
    assert hits["SHAREA"] == (False, False)
    assert (hits["SHAREB"], hits["SHAREC"]) == ((True, False), (False, True))
    assert len(desk.rows("fo_eod")) == 3
    # The reference data: from the session on, or for the next one.
    assert desk.held(Attr.NAME, MON)["SHAREB"] == "SHAREB Limited"
    assert desk.held(Attr.FACE_VALUE, MON)["SHAREB"] == "10"
    assert desk.held(Attr.FO_ELIGIBLE, MON) == {"SHAREA": "1", "SHAREB": "1"}
    sectors = desk.held(Attr.SECTOR, MON)
    assert sectors.keys() == set(MEMBERS)
    assert (sectors["SHAREA"], sectors["SHAREB"]) == ("Chemicals", "Banks")
    assert desk.members(MON) == set(MEMBERS)
    bands = desk.held(Attr.PRICE_BAND, TUE)
    assert (bands["SHAREA"], bands["SHAREB"], bands["SHAREC"]) == ("NONE", "0.05", "0.2")
    assert desk.held(Attr.SURV_GSM, TUE) == {"SHAREC": "1"}
    assert desk.held(Attr.SURV_ESM, TUE) == {"SHAREC": "2"}
    assert desk.held(Attr.SURV_ASM_LT, TUE) == {"SHARED": "4"}
    assert desk.held(Attr.SURV_ASM_ST, TUE) == {"SHARED": "1"}
    assert desk.held(Attr.LISTING_STATUS, TUE)["SHAREA"] == "A"
    assert desk.held(Attr.FO_BAN, TUE) == {"SHARED": "1"}
    for attr in (Attr.PRICE_BAND, Attr.SURV_GSM, Attr.LISTING_STATUS, Attr.FO_BAN):
        assert desk.held(attr, MON) == {}
    # A fact is known since its file was there, or since the hour when files are there.
    assert desk.query(
        "SELECT DISTINCT attr = 'PRICE_BAND', published_at FROM ref.security_attr ORDER BY 1"
    ) == [
        (False, dt.datetime(2026, 6, 1, 19, 0, tzinfo=IST)),
        (True, dt.datetime(2026, 6, 1, 18, 15, tzinfo=IST)),
    ]
    # The message, and the release in the database.
    assert desk.last.severity is Severity.P3
    assert desk.last.title == f"{MON}: the data is in"
    assert desk.last.body.splitlines() == [
        "12 rows of shares and bonds, 10 market values, 3 futures and options, 3 index levels."
        " Release 1.",
        "New shares: SHAREA EQ, SHAREB EQ, SHAREC EQ, SHARED EQ, SHAREE EQ, SHAREF EQ, SHAREG EQ,"
        " SHAREH EQ and 2 more",
    ]
    assert desk.query("SELECT release_id, parent_id, kind, notes FROM ops.release") == [
        (1, None, "daily", f"NSE {MON}")
    ]
    checks = desk.query("SELECT DISTINCT check_id, release_id FROM ops.dq_result ORDER BY 1")
    assert {release for _, release in checks} == {1}
    assert {rule for rule, _ in checks} == {
        *(f"Q{n:02d}" for n in range(1, 17)), "Q18", "Q20", "Q22", "Q23", "Q24", "Q25"
    }  # fmt: skip
    assert desk.checks("Q22") == [("BLOCK", 0, "no earlier session", 1)]


def test_the_next_evening_adds_its_session(started: Desk) -> None:
    started.publish(TUE, WED, members=[*MEMBERS[:7], "SHAREJ"], banned=["NOBODY", "SHAREA"])
    assert started.run(TUE) == 0
    assert started.closes("SHAREA") == {MON: 100, TUE: 101}
    assert {r["trade_date"] for r in started.rows("eq_size")} == {MON, TUE}
    assert started.query("SELECT release_id, parent_id FROM ops.release ORDER BY 1") == [
        (1, None), (2, 1)
    ]  # fmt: skip
    assert started.checks("Q05")[-1] == ("WARN", 0, None, 2)
    # Who left the index and who came is dated.
    assert started.members(MON) == set(MEMBERS)
    assert started.members(TUE) == {*MEMBERS[:7], "SHAREJ"}
    assert started.held(Attr.FO_BAN, WED) == {"SHAREA": "1"}
    assert started.held(Attr.FO_BAN, TUE) == {}
    assert started.last.body.splitlines() == [
        "10 rows of shares and bonds, 10 market values, 3 futures and options, 3 index levels."
        " Release 2."
    ]


def test_a_reader_of_a_release_sees_the_reference_data_of_that_evening(
    started: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The clock of this machine does not matter, that of the database dates both.
    monkeypatch.setattr(SystemClock, "now", lambda _: dt.datetime(2026, 1, 1, tzinfo=IST))
    started.publish(TUE, WED, bands={"SHAREA": "5"})
    assert started.run(TUE) == 0
    for release, value in ((1, "0.2"), (2, "0.05")):
        found = started.query(
            "SELECT value FROM ref.security_attr a JOIN ops.release r ON r.release_id = %s "
            "WHERE attr = 'PRICE_BAND' AND security_id = 1 AND a.sys_period @> r.created_at "
            "AND valid_period @> %s::date",
            release,
            WED,
        )
        assert found == [(value,)]


# --------------------------------------------------------------------------- when it is due


def test_nothing_is_asked_before_the_bhavcopy_is_due(started: Desk) -> None:
    started.nse.asked.clear()
    assert started.run(TUE, at="17:44") == 0
    assert started.run(MON) == 0
    assert (started.nse.asked, len(started.sent)) == ([], 1)


def test_a_late_bhavcopy_is_waited_for(started: Desk) -> None:
    started.nse.asked.clear()
    assert started.run(TUE, at="17:45") == evening.WAIT
    assert len(started.nse.asked) == 1
    assert len(started.sent) == 1
    started.publish(TUE, WED)
    assert started.run(TUE, at="18:05") == 0
    assert started.closes("SHAREA")[TUE] == 101


@pytest.mark.parametrize(
    ("source", "over", "severity"),
    [
        ("NSE_PR_BUNDLE", "19:30", Severity.P2),
        ("NSE_PRICE_BANDS", "19:15", Severity.P3),
        ("NSE_SURVEILLANCE", "19:15", Severity.P3),
    ],
)
def test_a_late_file_is_waited_for_until_its_deadline(
    started: Desk, source: str, over: str, severity: Severity
) -> None:
    started.publish(TUE, WED)
    content = started.nse.drop(source, TUE)
    assert started.run(TUE, at=f"{over[:3]}{int(over[3:]) - 1}") == evening.WAIT
    assert len(list_releases(started.settings.lake_root)) == 1
    assert len(started.sent) == 1
    # Without it from the deadline on, and with it when it comes after all.
    assert started.run(TUE, at=over) == 0
    assert started.checks("Q20")[-1][:2] == ("WARN", 1)
    assert started.last.severity is severity
    gaps = ", with gaps" if severity is Severity.P2 else ""
    assert started.last.title == f"{TUE}: the data is in{gaps}"
    assert f"Without {source}: no file for {TUE}" in started.last.body
    assert {r["close"] for r in started.rows("index_eod")} == {24000, 22000, 14.5}
    started.nse.put(source, TUE, content)
    assert started.run(TUE, "--again", at="22:00") == 0
    assert {r["trade_date"] for r in started.rows("eq_size")} == {MON, TUE}
    assert started.checks("Q20")[-1][1] == 0


@pytest.mark.parametrize(
    ("sources", "why"),
    [
        (["NSE_CM_UDIFF"], "NSE_CM_UDIFF: {}"),
        (
            ["NSE_PR_BUNDLE", "NSE_INDEX_CLOSE"],
            "no levels of the indices: NSE_PR_BUNDLE: {}; NSE_INDEX_CLOSE: {}",
        ),
    ],
)
def test_there_is_no_session_without_prices_and_index_levels(
    started: Desk, sources: list[str], why: str
) -> None:
    started.publish(TUE, WED)
    for source in sources:
        started.nse.drop(source, TUE)
    started.nse.asked.clear()
    assert started.run(TUE, at="20:29") == evening.WAIT
    assert not any("sec_bhavdata" in path for path in started.nse.asked)  # nor any other
    assert started.run(TUE, at="20:30") == 1
    assert started.last.severity is Severity.P1
    assert started.last.title == f"{TUE}: the data is not in"
    assert started.last.body.startswith(why.replace("{}", f"no file for {TUE}") + "\n")
    assert "Was 2026-06-02 a trading day?" in started.last.body
    assert len(list_releases(started.settings.lake_root)) == 1
    assert started.held(Attr.PRICE_BAND, WED)["SHAREA"] == "0.2"  # from Monday
    assert started.query("SELECT max(last_trade_date) FROM ref.security") == [(MON,)]


def test_a_file_is_downloaded_once(started: Desk) -> None:
    started.publish(TUE, WED)
    bands = started.nse.drop("NSE_PRICE_BANDS", TUE)
    started.nse.asked.clear()
    assert started.run(TUE, at="18:05") == evening.WAIT
    started.nse.put("NSE_PRICE_BANDS", TUE, bands)
    assert started.run(TUE, at="18:15") == 0
    assert sum("BhavCopy_NSE_CM" in path for path in started.nse.asked) == 1
    assert sum("sec_list" in path for path in started.nse.asked) == 2


def test_an_exchange_that_fails_is_asked_again_later(started: Desk) -> None:
    started.publish(TUE, WED)
    url = started.nse.sources.url_for
    started.nse.status = {url("NSE_CM_UDIFF", TUE)[1]: 503}
    assert started.run(TUE, at="18:05") == evening.WAIT
    started.nse.status = {url("NSE_MEMBERS_500", WED)[1]: 503}
    assert started.run(TUE, at="18:15") == 0
    assert "Without NSE_MEMBERS_500: " in started.last.body
    assert started.closes("SHAREA")[TUE] == 101


def test_again_when_a_session_is_due_takes_only_that_one(started: Desk) -> None:
    started.publish(TUE, WED)
    assert started.run(TUE, "--again") == 0
    assert started.query("SELECT notes FROM ops.release ORDER BY release_id") == [
        (f"NSE {MON}",), (f"NSE {TUE}",)
    ]  # fmt: skip


def test_the_file_of_the_day_before_counts_as_none(started: Desk) -> None:
    started.publish(TUE, WED)
    url = started.nse.sources.url_for("NSE_CM_UDIFF", MON)[1]
    started.nse.put("NSE_CM_UDIFF", TUE, started.nse.files[url])
    assert started.run(TUE) == 1
    assert started.last.body.startswith("NSE_CM_UDIFF: same bytes as 2026-06-01\n")


def test_a_list_of_members_without_a_change_is_as_good_as_a_new_one(started: Desk) -> None:
    started.publish(TUE, WED)
    assert started.run(TUE) == 0
    assert started.checks("Q16")[-1] == ("BLOCK", 0, None, 2)
    assert started.checks("Q20")[-1][1] == 0


def test_missed_sessions_are_taken_in_order(started: Desk) -> None:
    for day, following in ((TUE, WED), (WED, THU), (THU, FRI)):
        started.publish(day, following)
    started.nse.drop("NSE_SEC_BHAVDATA", WED)
    started.nse.asked.clear()
    assert started.run(THU, at="18:05") == 0
    assert started.closes("SHAREA") == {MON: 100, TUE: 101, WED: 102, THU: 103}
    assert started.query("SELECT notes FROM ops.release ORDER BY release_id") == [
        (f"NSE {day}",) for day in (MON, TUE, WED, THU)
    ]
    # The lists of members say nothing about the past.
    assert sum("nifty500list" in path for path in started.nse.asked) == 1
    assert len(started.sent) == 2
    assert started.last.severity is Severity.P2
    assert started.last.title == f"{THU}: the data is in, with gaps (3 sessions from {TUE})"
    assert f"{WED}: Without NSE_SEC_BHAVDATA: no file for {WED}" in started.last.body


def test_a_session_that_is_not_there_stops_the_ones_after_it(started: Desk) -> None:
    started.publish(TUE, WED)
    started.publish(THU, FRI)
    assert started.run(THU) == 1
    assert started.closes("SHAREA") == {MON: 100, TUE: 101}
    assert [a.title for a in started.sent[1:]] == [
        f"{WED}: the data is not in", f"{TUE}: the data is in"
    ]  # fmt: skip


# ----------------------------------------------------------------------- lists for tomorrow


def test_the_list_of_today_is_used_when_the_one_of_tomorrow_is_not_there(started: Desk) -> None:
    started.publish(TUE, WED, bands={"SHAREA": "5"})
    # Monday evening's list was for Tuesday, with 20% for every share.
    url = started.nse.sources.url_for("NSE_PRICE_BANDS", MON)[1]
    started.nse.put("NSE_PRICE_BANDS", TUE, started.nse.files[url])
    started.nse.drop("NSE_SURVEILLANCE", TUE)
    assert started.run(TUE) == 0
    assert started.held(Attr.PRICE_BAND, WED)["SHAREA"] == "0.2"
    assert started.held(Attr.LISTING_STATUS, WED)["SHAREA"] == "A"
    assert started.last.severity is Severity.P3
    assert f"Without NSE_SURVEILLANCE: no file for {TUE}" in started.last.body
    assert "NSE_PRICE_BANDS" not in started.last.body


# --------------------------------------------------------------------- what does not add up


def off(day: dt.date) -> list[Truth]:
    """A session whose previous closes are not the closes of the day before."""
    return [replace(t, prev_close=t.prev_close + 1) for t in market(day)]


def test_a_failed_check_stops_the_evening(started: Desk) -> None:
    fresh = trade("FRESH", "50")
    started.publish(TUE, WED, [*off(TUE), fresh], members=[*MEMBERS[:7], "FRESH"])
    assert started.run(TUE) == 1
    assert started.last.severity is Severity.P1
    assert started.last.body.splitlines() == [
        "Q22 most previous closes are not the last closes: a session is missing, 1 of 1 (eq_eod)",
        "  differ 10, compared 10",
        "There are no new signals and tickets until this session is in.",
        "1. Compare the rows with the file and with Kite.",
        "2. python -m bt.jobs.evening --again downloads the files once more: they may be "
        "corrected by now.",
        "3. When the data is right as it is: the same with --accept Q22 --because \"REASON\"",
    ]  # fmt: skip
    # Nothing of the session is kept but the results of the checks.
    assert len(list_releases(started.settings.lake_root)) == 1
    assert not list((started.settings.lake_root / "canonical").rglob("part-2-*"))
    assert started.query("SELECT count(*) FROM ref.security") == [(10,)]
    assert started.members(TUE) == set(MEMBERS)
    assert started.checks("Q22")[-1] == ("BLOCK", 1, None, None)
    assert started.checks("Q05")[-1] == ("WARN", 10, None, None)


def test_data_that_is_right_after_all_is_accepted_with_a_reason(started: Desk) -> None:
    started.publish(TUE, WED, off(TUE))
    started.publish(WED, THU, off(WED))
    assert started.run(TUE) == 1
    reason = ("--accept", "Q22", "--accept", "Q23", "--because", "checked with Kite")
    assert started.run(WED, *reason) == 1
    # Only the first session of the run was let through.
    assert started.closes("SHAREA") == {MON: 100, TUE: 101}
    note = "accepted by hand: checked with Kite"
    assert started.checks("Q22")[1:] == [
        ("BLOCK", 1, None, None), ("WARN", 1, note, 2), ("BLOCK", 1, None, None)
    ]  # fmt: skip
    assert "Q22 most previous closes" in started.last.body
    # A check that passes needs nobody to accept it.
    assert started.checks("Q23")[-2] == ("BLOCK", 0, None, 2)


def test_what_was_accepted_holds_until_the_check_finds_something_else(started: Desk) -> None:
    accept = ("--again", "--accept", "Q22", "--because", "checked with Kite")
    started.publish(TUE, WED, off(TUE))
    assert started.run(TUE) == 1
    assert started.run(TUE, *accept) == 0
    sent, note = len(started.sent), "accepted by hand: checked with Kite"
    assert started.run(WED, "--again", at="08:10") == 0  # the schedule, in the morning
    assert len(started.sent) == sent
    assert started.checks("Q22")[-2:] == [("WARN", 1, note, 2), ("WARN", 1, note, 3)]
    # A new reason takes the place of the one on record.
    assert started.run(WED, *accept[:-1], "NSE says so", at="08:15") == 0
    assert started.checks("Q22")[-1] == ("WARN", 1, "accepted by hand: NSE says so", 4)
    # The file has changed, and still something is wrong with it.
    started.publish(TUE, WED, [*market(TUE)[:1], *off(TUE)[1:], trade("SHAREK", "10")])
    started.publish(WED, THU, off(WED))
    assert started.run(WED, "--again", at="08:20") == 1
    assert started.last.severity is Severity.P2
    assert started.last.title == f"{TUE}: the new files are not in"
    assert "Q22 most previous closes" in started.last.body
    assert "What is there of this session stays as it is." in started.last.body
    assert started.closes("SHAREA")[TUE] == 101
    assert started.closes("SHAREK") == {}
    # Another day is another matter.
    assert started.run(WED) == 1
    assert started.last.title == f"{WED}: the data is not in"


def test_a_bad_file_of_derivatives_keeps_only_itself_out(started: Desk) -> None:
    expired = replace(future("NIFTY", MON, 75, token=9), oi_change=0)
    started.publish(TUE, WED, futures=[expired])
    assert started.run(TUE) == 0
    assert started.last.severity is Severity.P2
    assert "Without NSE_FO_UDIFF: not taken: blocked by data-quality checks: Q10" in (
        started.last.body
    )
    assert {r["trade_date"] for r in started.rows("fo_eod")} == {MON}
    assert started.query("SELECT count(*) FROM ref.fo_contract") == [(3,)]
    assert started.held(Attr.FO_ELIGIBLE, TUE) == {"SHAREA": "1", "SHAREB": "1"}
    assert started.closes("SHAREA")[TUE] == 101


def test_open_interest_and_who_has_futures(started: Desk) -> None:
    kept, moved = (
        replace(future(name, EXPIRY, 100, token=token, price="100"), underlying=D(100), oi_change=n)
        for name, token, n in (("SHAREA", 2, 0), ("SHAREB", 3, 100))
    )
    only_options = option("SHAREC", EXPIRY, "100", "CE", 100, token=9, price="25")
    futures = [kept, moved, replace(only_options, underlying=D(100))]
    started.publish(TUE, WED, futures=futures)
    assert started.run(TUE) == 0
    assert "Q11 open interest that does not follow from the day before, 1 of 2 (fo_eod)" in (
        started.last.body
    )
    assert started.held(Attr.FO_ELIGIBLE, TUE) == {"SHAREA": "1", "SHAREB": "1"}
    ids = {r["underlying_security_id"] for r in started.rows("fo_eod") if r["trade_date"] == TUE}
    assert ids == {1, 2, 3}


def test_a_row_that_belongs_to_nobody_is_not_published(started: Desk) -> None:
    number = isin("WRONG")
    wrong = trade("WRONG", "7", isin=number[:-1] + str((int(number[-1]) + 1) % 10))
    started.publish(TUE, WED, [*market(TUE), wrong, trade("ZERO", "8")])
    address = started.nse.sources.url_for("NSE_CM_UDIFF", TUE)[1]
    text = read_csv_payload(started.nse.files[address])
    started.nse.put("NSE_CM_UDIFF", TUE, zipped("cm.csv", text.replace(",8.00,", ",eight,")))
    assert started.run(TUE) == 1
    lines = started.last.body.splitlines()
    assert lines[0].startswith("Q08 rows of an unknown security, 2 of 12 (eq_eod): WRONG")
    assert lines[1] == "  symbol WRONG, series EQ, problem ISIN_UNKNOWN"
    assert lines[2].startswith("  line 13, problem BAD_NUMBER, detail ")
    assert started.run(TUE, "--accept", "Q08", "--because", "not ours") == 0
    assert len([r for r in started.rows("eq_eod") if r["trade_date"] == TUE]) == 10


def test_far_fewer_rows_than_usual_are_a_warning(started: Desk) -> None:
    dq = started.settings.config_dir / "dq.yaml"
    dq.write_text(dq.read_text().replace("min_history_sessions: 5", "min_history_sessions: 1"))
    gone: dict[str, Truth | None] = dict.fromkeys(NAMES[7:])
    started.publish(TUE, WED, market(TUE, gone), sizes=[Share(n, "EQ", D(101)) for n in NAMES[:6]])
    assert started.run(TUE) == 0
    assert "Q03 many more or fewer rows than usual, 1 of 1 (eq_eod)" in started.last.body
    assert "Q24 market values that are missing or wrong, 1 of 7 (eq_size): SHAREG" in (
        started.last.body
    )


def test_a_share_that_does_not_trade_for_a_day(started: Desk) -> None:
    started.publish(TUE, WED, market(TUE, {"SHAREA": None}))
    started.publish(WED, THU, market(WED, {"SHAREA": trade("SHAREA", "103", "99")}))
    assert started.run(WED) == 0
    for attr in (Attr.NAME, Attr.FACE_VALUE, Attr.ISIN):
        assert "SHAREA" in started.held(attr, TUE)
    # Its last close is the one of Monday, which was 100.
    assert "Q05 previous closes that are not the last closes, 1 of 10 (eq_eod): SHAREA" in (
        started.last.body
    )


def test_members_are_found_by_isin_or_symbol_and_sectors_in_both_lists(started: Desk) -> None:
    started.publish(TUE, WED)
    listed = [(name, "Banks", isin(name)) for name in MEMBERS[2:]]
    renamed = ("TOMORROW", "Banks", isin("SHAREA"))
    renumbered = ("SHAREB", "Banks", isin("SHAREB", serial="02"))
    stand_in = ("DUMMYCO", "Banks", isin("DUMMYCO"))
    started.nse.put("NSE_MEMBERS_500", TUE, members_csv([*listed, renamed, renumbered, stand_in]))
    larger = [(name, "Metals", isin(name)) for name in NAMES]
    started.nse.put("NSE_MEMBERS_ALL", TUE, members_csv(larger))
    assert started.run(TUE) == 0
    assert started.members(TUE) == set(MEMBERS)
    assert started.checks("Q16")[-1] == ("BLOCK", 0, "not known: DUMMYCO", 2)
    sectors = started.held(Attr.SECTOR, TUE)
    assert sectors == {name: "Banks" if name in MEMBERS else "Metals" for name in NAMES}


def test_an_index_with_a_wrong_number_of_members_stays_as_it_was(started: Desk) -> None:
    started.publish(TUE, WED, members=[*MEMBERS[:7], "SHAREJ", "UNHEARD"])
    assert started.run(TUE) == 0  # eight that are known, and one that is not
    assert started.members(TUE) == {*MEMBERS[:7], "SHAREJ"}
    assert started.checks("Q16")[-1] == ("BLOCK", 0, "not known: UNHEARD", 2)
    listed = MEMBERS[:6]
    started.publish(WED, THU, members=[*listed, "UNHEARD", "SHAREJ", "DUMMYCO"])
    assert started.run(WED) == 0
    assert started.last.severity is Severity.P2
    assert "Without NSE_MEMBERS_500: not taken" in started.last.body
    assert started.query(
        "SELECT sample_json->0->'members', sample_json->0->'dummies' FROM ops.dq_result "
        "WHERE check_id = 'Q16' AND n_fail > 0"
    ) == [(7, 1)]
    assert started.members(WED) == {*MEMBERS[:7], "SHAREJ"}
    assert started.run(WED, "--again", "--accept", "Q16", "--because", "a demerger") == 0
    assert started.members(WED) == {*listed, "SHAREJ"}
    assert started.members(TUE) == {*MEMBERS[:7], "SHAREJ"}


def test_a_file_that_nobody_can_read_counts_as_missing(started: Desk) -> None:
    started.publish(TUE, WED)
    started.nse.put("NSE_PRICE_BANDS", TUE, "Symbol,Limit\nSHAREA,20\n")
    bundle = Exchange()
    bundle.publish(TUE, WED, market(TUE), hits=[])
    started.nse.put("NSE_PR_BUNDLE", TUE, bundle.drop("NSE_PR_BUNDLE", TUE))
    assert started.run(TUE) == 0
    assert "Without NSE_PRICE_BANDS: cannot be read: " in started.last.body
    # The sizes in the bundle are fine; who hit the band is not known.
    assert "Without NSE_PR_BUNDLE band hits: cannot be read: " in started.last.body
    tuesday = [r for r in started.rows("eq_size") if r["trade_date"] == TUE]
    assert len(tuesday) == 10
    assert {r["upper_band_hit"] for r in tuesday} == {None}
    assert started.held(Attr.PRICE_BAND, WED)["SHAREA"] == "0.2"


def test_lines_that_cannot_be_read_are_reported(started: Desk) -> None:
    started.publish(TUE, WED)
    levels = started.nse.drop("NSE_INDEX_CLOSE", TUE).decode()
    started.nse.put("NSE_INDEX_CLOSE", TUE, levels + "Nifty Odd,02-06-2026,x,x,x,x,x,x,x,x,x,x,x\n")
    assert started.run(TUE) == 0
    assert "Q25 lines that cannot be read, 1 of 5 (NSE_INDEX_CLOSE)" in started.last.body


def test_an_index_without_a_level_stops_the_evening(started: Desk) -> None:
    started.publish(TUE, WED, levels=without("Nifty 50"))
    assert started.run(TUE) == 1
    assert "Q23 indices without a level, 1 of 3 (index_eod): NIFTY50" in started.last.body
    assert "  index_code NIFTY50" in started.last.body


@pytest.mark.parametrize("levels", [{}, {"India VIX": 0.0}])
def test_an_evening_goes_without_an_index_that_it_can_spare(
    started: Desk, levels: dict[str, float]
) -> None:
    started.publish(TUE, WED, levels=without("India VIX") | levels)
    assert started.run(TUE) == 0
    assert "Q23 indices without a level, 1 of 3 (index_eod): INDIAVIX" in started.last.body
    codes = [(row["trade_date"], row["index_code"]) for row in started.rows("index_eod")]
    assert [code for day, code in codes if day == TUE] == ["NIFTY50", "NIFTY500"]


# ------------------------------------------------------------------ what comes at night


def nightly(desk: Desk, day: dt.date) -> tuple[int, int, int]:
    """How many rows of ``day`` have what only the files of the night say."""

    def count(dataset: str, column: str) -> int:
        rows = [row for row in desk.rows(dataset) if row["trade_date"] == day]
        return sum(row[column] is not None for row in rows)

    return count("eq_eod", "deliv_qty"), count("index_eod", "price_earnings"), count("fo_eod", "oi")


def test_an_evening_goes_without_what_comes_at_night(started: Desk) -> None:
    started.publish(TUE, WED, banned=["SHAREA"])
    night = started.nse.hold(TUE, WED)
    assert started.run(TUE, at="18:50") == 0
    assert started.last.title == f"{TUE}: the data is in"
    assert started.last.body.splitlines() == [
        "10 rows of shares and bonds, 10 market values, 3 index levels. Release 2."
    ]
    assert started.checks("Q20")[-1][1] == 0
    assert nightly(started, TUE) == (0, 0, 0)
    assert started.held(Attr.FO_BAN, WED) == {}
    closes = {r["index_code"]: r["close"] for r in started.rows("index_eod")}
    assert closes == {"NIFTY50": 24000, "NIFTY500": 22000, "INDIAVIX": 14.5}
    # They are there in the next morning, or one of them is not.
    started.nse.files.update(night)
    late = started.nse.drop("NSE_SEC_BHAVDATA", TUE)
    rounded = index_closes_csv(TUE, {**LEVELS, "India VIX": 14.51})
    started.nse.put("NSE_INDEX_CLOSE", TUE, rounded)
    assert started.run(WED, "--again", at="08:44") == evening.WAIT
    assert started.run(WED, "--again", at="08:45") == 0
    assert nightly(started, TUE) == (0, 2, 3)
    assert closes == {r["index_code"]: r["close"] for r in started.rows("index_eod")}
    assert started.held(Attr.FO_BAN, WED) == {"SHAREA": "1"}
    assert started.last.title == f"{TUE}: the data is in, with gaps"
    assert started.last.body.splitlines()[1:] == [f"Without NSE_SEC_BHAVDATA: no file for {TUE}"]
    # What fills a gap is no correction, and nobody has to know.
    started.nse.put("NSE_SEC_BHAVDATA", TUE, late)
    assert started.run(WED, "--again", at="08:50") == 0
    assert nightly(started, TUE) == (10, 2, 3)
    assert len(started.sent) == 3
    assert started.query("SELECT count(*) FROM ops.revision_log") == [(0,)]


@pytest.mark.parametrize("gone", ["NSE_PR_BUNDLE", "NSE_INDEX_CLOSE"])
def test_either_file_has_the_levels_of_the_indices(started: Desk, gone: str) -> None:
    started.publish(TUE, WED, levels={**LEVELS, "Nifty 50 Arbitrage": 2500.0})
    started.nse.drop(gone, TUE)
    assert started.run(TUE, at="20:45") == 0
    rows = {r["index_code"]: r for r in started.rows("index_eod") if r["trade_date"] == TUE}
    assert {code: row["close"] for code, row in rows.items()} == {
        "NIFTY50": 24000, "NIFTY500": 22000, "INDIAVIX": 14.5
    }  # fmt: skip
    assert rows["NIFTY50"]["open"] == pytest.approx(23976)
    assert (rows["NIFTY50"]["price_earnings"] is None) == (gone == "NSE_INDEX_CLOSE")


def test_the_next_evening_gets_what_came_at_night(started: Desk) -> None:
    """The computer was off in the morning."""
    started.publish(TUE, WED)
    night = started.nse.hold(TUE, WED)
    assert started.run(TUE, at="18:50") == 0
    started.nse.files.update(night)
    started.nse.asked.clear()
    assert started.run(WED, at="17:50") == evening.WAIT
    assert len(started.nse.asked) == 1  # there is time until the new session is there
    started.publish(WED, THU, market(WED, {"SHAREB": trade("SHAREB", "60", "101")}))
    started.nse.hold(WED, THU)
    assert started.run(WED, at="18:50") == 0
    assert (nightly(started, TUE), nightly(started, WED)) == ((10, 2, 3), (0, 0, 0))
    assert started.query("SELECT notes FROM ops.release ORDER BY release_id") == [
        (f"NSE {day}",) for day in (MON, TUE, TUE, WED)
    ]
    assert len(started.sent) == 3
    assert started.last.title == f"{WED}: the data is in"
    assert started.last.body.splitlines() == [
        "10 rows of shares and bonds, 10 market values, 3 index levels. Release 4.",
        "Q06 jumps without a corporate action, 1 of 10 (eq_eod): SHAREB",
    ]


def test_a_file_that_never_comes_is_looked_for_once_a_run(started: Desk) -> None:
    started.publish(TUE, WED)
    started.nse.hold(TUE, WED)
    assert started.run(TUE, at="18:50") == 0
    started.publish(WED, THU)
    started.publish(THU, FRI)
    started.nse.asked.clear()
    assert started.run(THU) == 0
    assert started.query("SELECT notes FROM ops.release ORDER BY release_id") == [
        (f"NSE {day}",) for day in (MON, TUE, TUE, WED, THU)
    ]
    assert sum(f"full_{TUE:%d%m%Y}" in path for path in started.nse.asked) == 1


def test_the_list_of_today_says_nothing_about_the_session_before(started: Desk) -> None:
    started.publish(TUE, WED)
    started.nse.hold(TUE, WED)
    started.nse.drop("NSE_MEMBERS_500", TUE)
    assert started.run(TUE, at="20:45") == 0
    changed = [*MEMBERS[1:], "SHAREI"]
    started.publish(WED, THU, members=changed)
    assert started.run(WED) == 0
    assert (started.members(TUE), started.members(WED)) == (set(MEMBERS), set(changed))


def test_the_new_session_goes_on_when_the_one_before_cannot_be_taken_again(
    started: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    started.publish(TUE, WED)
    night = started.nse.hold(TUE, WED)
    assert started.run(TUE, at="18:50") == 0
    started.nse.files.update(night)
    started.publish(WED, THU)
    fetch = evening.evening.fetch

    def broken(*args: Any, **more: Any) -> Any:
        if TUE in args:
            raise OSError(5, "Input/output error")
        return fetch(*args, **more)

    monkeypatch.setattr("bt.data.evening.fetch", broken)
    assert started.run(WED) == 0
    assert (nightly(started, TUE), nightly(started, WED)) == ((0, 0, 0), (10, 2, 3))
    assert started.last.title == f"{WED}: the data is in"


# ------------------------------------------------------------------------- corrected files


def test_a_corrected_file_is_taken_again(started: Desk) -> None:
    ghost = trade("GHOST", "10")
    started.publish(TUE, WED, [*market(TUE, {"SHAREA": trade("SHAREA", "105", "100")}), ghost])
    assert started.run(TUE) == 0
    started.publish(TUE, WED)
    assert started.run(TUE) == 0  # nothing is due, so nobody looks
    assert started.closes("SHAREA")[TUE] == 105
    assert started.run(TUE, "--again") == 0
    assert started.last.body.splitlines()[1] == (
        "New or corrected: 2 rows of shares and bonds, 2 market values, 1 futures and options"
    )
    assert started.closes("SHAREA") == {MON: 100, TUE: 101}
    assert started.closes("GHOST") == {}
    assert started.closes("SHAREB")[MON] == 100
    assert (started.closes("SHAREA", 2)[TUE], started.closes("GHOST", 2)[TUE]) == (105, 10)
    with psycopg.connect(str(started.settings.postgres_dsn)) as conn:
        log = {
            (dataset, key.get("symbol")): columns
            for dataset, key, columns in RevisionLog(conn).for_release(3)
        }
    assert "close" in log["eq_eod", "SHAREA"]
    assert ("eq_eod", "SHAREB") not in log
    assert started.query("SELECT row_key->>'symbol' FROM ops.revision_log WHERE note IS NOT NULL"
                         " AND dataset = 'eq_eod'") == [("GHOST",)]  # fmt: skip


def test_what_cannot_be_downloaded_again_stays_as_it_was(started: Desk) -> None:
    started.publish(MON, TUE, market(MON, {"SHAREA": trade("SHAREA", "101", "99")}))
    assert started.run(MON, "--again") == 0
    assert started.closes("SHAREA") == {MON: 101}
    before = {d: started.rows(d) for d in ("eq_eod", "eq_size", "fo_eod", "index_eod")}
    asked = len(started.nse.asked)
    url = started.nse.sources.url_for
    for source in ("NSE_CM_UDIFF", "NSE_FO_UDIFF", "NSE_PR_BUNDLE"):
        started.nse.status[url(source, MON)[1]] = 503
    started.nse.drop("NSE_INDEX_CLOSE", MON)
    assert started.run(MON, "--again") == 0
    assert (len(started.nse.asked) > asked, len(started.sent)) == (True, 2)
    assert {d: started.rows(d) for d in before} == before


def test_the_same_files_once_more_change_nothing(started: Desk) -> None:
    before = {d: started.rows(d) for d in ("eq_eod", "eq_size", "fo_eod", "index_eod")}
    counts = "SELECT count(*) FROM ref.security_attr"
    attrs = started.query(counts)
    assert started.run(MON, "--again") == 0
    assert len(started.sent) == 1  # nobody has to know
    assert {d: started.rows(d) for d in before} == before
    assert started.query(counts) == attrs
    release = latest_release(started.settings.lake_root)
    assert release is not None
    assert (release.release_id, {f.path.split("part-")[1][0] for f in release.files}) == (2, {"1"})
    assert started.query("SELECT count(*) FROM ops.revision_log") == [(0,)]


# ----------------------------------------------------------------------- shares that change


def test_a_split_with_a_new_isin_goes_on_as_the_same_share(started: Desk) -> None:
    new = isin("SHAREA", serial="02")
    after = trade("SHAREA", "20.2", "100", "20", isin=new)  # NSE leaves the previous close
    actions = [
        Action("SHAREA", "FV SPLT FRM RS 10 TO RS 2", TUE),
        Action("SHAREB", "INTDIV-RS 5 PER SHARE", THU),
    ]
    sizes = [Share(n, "EQ", D(101)) for n in NAMES[1:]]
    sizes.append(Share("SHAREA", "EQ", D("20.2"), 500_000_000, "2"))
    started.publish(TUE, WED, market(TUE, {"SHAREA": after}), sizes=sizes, actions=actions)
    assert started.run(TUE) == 0
    rows = [r for r in started.rows("eq_eod") if r["symbol"] == "SHAREA"]
    assert len({r["security_id"] for r in rows}) == 1
    assert started.held(Attr.ISIN, TUE)["SHAREA"] == new
    assert started.held(Attr.FACE_VALUE, TUE)["SHAREA"] == "2"
    # Neither a wrong previous close nor a jump: the split explains that.
    assert [started.checks(rule)[-1][1] for rule in ("Q05", "Q06", "Q22", "Q24")] == [0] * 4
    found = started.query(
        "SELECT ca_type, ex_date, price_factor, factor_status FROM ref.corporate_action "
        "WHERE upper(sys_period) IS NULL ORDER BY ex_date"
    )
    assert found[0] == ("SPLIT", TUE, D("0.2"), "verified")
    assert (found[1][1], found[1][3]) == (THU, "auto")
    assert "New ISIN, a split or a consolidation: SHAREA" in started.last.body


def test_the_history_can_begin_before_the_prices_have_isins(desk: Desk) -> None:
    bond = trade("SHAREA", "101", series="N1", isin=isin("SHAREA", "07"))
    block = trade("SHAREB", "99", series="BL")
    for day, following in ((MON, TUE), (TUE, WED), (WED, THU)):
        rows = [*market(day), bond, block]
        desk.publish(day, following, rows)
        if day < WED:
            desk.nse.put("NSE_CM_UDIFF", day, zipped("cm.csv", bare(day, rows)))
    assert desk.run(WED, "--from", str(MON)) == 0
    assert desk.last.title == f"{WED}: the data is in (3 sessions from {MON})"
    (news,) = desk.last.body.splitlines()[1:]  # and nothing on Wednesday
    assert news.startswith(f"{MON}: New shares: SHAREA EQ, SHAREB EQ")
    # The bonds and the block deals are in from the day on which somebody can tell them apart.
    found: dict[dt.date, dict[tuple[str, str], int]] = {}
    for row in desk.rows("eq_eod"):
        found.setdefault(row["trade_date"], {})[row["symbol"], row["series"]] = row["security_id"]
    shares = {(name, "EQ") for name in NAMES}
    assert found[MON].keys() == found[TUE].keys() == shares
    assert found[WED].keys() == shares | {("SHAREA", "N1"), ("SHAREB", "BL")}
    assert {key: found[WED][key] for key in shares} == found[MON] == found[TUE]
    assert len(set(found[WED].values())) == 11
    assert desk.held(Attr.ISIN, TUE) == {}
    assert desk.held(Attr.ISIN, WED)["SHAREB"] == isin("SHAREB")


def test_what_is_announced_for_tomorrow_is_known_tonight(started: Desk) -> None:
    actions = [
        Action("SHAREA", "BONUS 1:1", MON),
        Action("SHAREA", "FV SPLT FRM RS 10 TO RS 2", WED, ["N1", "BE", "EQ"]),
        Action("SHAREB", "DEMERGER", FRI),
        Action("SHAREC", "SCHEME OF ARRANGEMENT", dt.date(2026, 7, 20)),
        Action("ODDONE", "BONUS 1:1", WED),
        Action("LATER", "BONUS 1:1", FRI),
        Action("BONDCO", "BONUS 1:1", WED, ["N1"]),
        Action("SHARED", "BONUS 1:1", None),
    ]
    started.publish(TUE, WED, actions=actions)
    assert started.run(TUE) == 0
    found = started.query(
        "SELECT security_id, ca_type FROM ref.corporate_action WHERE ex_date = %s", WED
    )
    assert found == [(1, "SPLIT")]
    assert started.last.body.splitlines()[1:] == [
        "Corporate actions of unknown shares: ODDONE BONUS 1:1 2026-06-03",
        "Corporate actions to decide on: SHAREB DEMERGER 2026-06-05 (no. 3)",
    ]
    # NSE takes the split back. That the old bonus is gone from its file means nothing.
    started.publish(TUE, WED, market(TUE, {"SHAREJ": None}), actions=actions[2:])
    assert started.run(TUE, "--again") == 0
    withdrawn = "Withdrawn by NSE, still on record: SHAREA SPLIT 2026-06-03 (no. 2)"
    assert withdrawn in started.last.body.splitlines()


def test_a_dividend_gets_its_factor_from_the_last_close_with_it(started: Desk) -> None:
    started.publish(TUE, WED)
    # NSE lists it a day late.
    started.publish(WED, THU, actions=[Action("SHAREA", "AGM/DIV-RS 5 PER SHARE", TUE)])
    assert started.run(TUE) == 0
    assert started.run(WED) == 0
    assert started.query(
        "SELECT price_factor, factor_status FROM ref.corporate_action WHERE upper_inf(sys_period)"
    ) == [(D("0.95"), "auto")]


def test_dividends_of_one_day_are_added_up(started: Desk) -> None:
    """NSE names each once for every series, and some in percent of the face value."""
    actions = [
        Action("SHAREA", "DIV-RS 2 PER SHARE", WED, ["BE", "EQ"]),
        Action("SHAREA", "DIV-RS 3 PER SHARE", WED, ["BE", "EQ"]),
        Action("SHAREB", "DIVIDEND 35%", WED),
    ]
    started.publish(TUE, WED, actions=actions)
    assert started.run(TUE) == 0
    query = "SELECT cash_per_share FROM ref.corporate_action WHERE ex_date = %s ORDER BY 1"
    assert started.query(query, WED) == [(D("3.5"),), (D(5),)]


@pytest.mark.parametrize(("rupees", "told"), [(38, False), (1, True)])
def test_a_jump_is_explained_by_a_dividend_of_its_size(
    started: Desk, rupees: int, told: bool
) -> None:
    fallen = trade("SHAREA", "62", "100", "62")
    dividend = Action("SHAREA", f"SPL DIV-RS {rupees} PER SHARE", TUE)
    started.publish(TUE, WED, market(TUE, {"SHAREA": fallen}), actions=[dividend])
    assert started.run(TUE) == 0
    assert ("Q06 jumps without a corporate action" in started.last.body) == told


def test_a_rights_issue_of_the_early_years_gets_its_terms_later(desk: Desk) -> None:
    """NSE names the premium on the face value, and the face value in its files since 2023."""
    early = {"sizes": [], "actions": [Action("SHAREA", "RIGHTS 1:4@PRM RS 40/-", TUE)]}
    days = [MON + dt.timedelta(days=n) for n in (0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 14, 15)]
    others = [trade(name, "100") for name in NAMES[1:]]
    # Four shares at 100 and a new one at 50 for five at 90.
    prices = {MON: ("100",), TUE: ("92", "100", "90")}
    for day, following in pairwise(days[:-1]):
        share = trade("SHAREA", *prices.get(day, ("92",)))
        desk.publish(day, following, [share, *others], **early)
    assert desk.run(days[-3], "--from", str(MON)) == 0
    assert "to decide on: SHAREA RIGHTS 2026-06-02 (no. 1)" in "".join(a.body for a in desk.sent)
    query = (
        "SELECT ca_id, rights_price, price_factor, factor_status, published_at "
        "FROM ref.corporate_action WHERE ca_type = 'RIGHTS' ORDER BY lower(sys_period)"
    )
    *_, waits = desk.query(query)
    assert waits[:4] == (1, None, None, "pending_review")
    _, day, following = days[-3:]  # so late that no evening looks at the ex-date again
    split = trade("SHAREA", "18.4", "92", "18.4")
    sizes = [Share(name, "EQ", D(100)) for name in NAMES[1:]]
    sizes.append(Share("SHAREA", "EQ", D("18.4"), 500_000_000, "2"))
    actions = [Action("SHAREA", "FV SPLT FRM RS 10 TO RS 2", day)]
    desk.publish(day, following, [split, *others], sizes=sizes, actions=actions)
    assert desk.run(day) == 0
    *_, settled = desk.query(query)
    assert settled == (1, D(50), D("0.9"), "verified", waits[4])
    assert "to decide on" not in desk.last.body


def test_a_rights_issue_that_the_prices_contradict_waits_for_a_person(started: Desk) -> None:
    started.publish(TUE, WED, actions=[Action("SHAREA", "RIGHTS 1:4 @ RS 50", TUE)])
    started.publish(WED, THU)
    versions = "SELECT factor_status, note FROM ref.corporate_action ORDER BY lower(sys_period)"
    assert started.run(TUE) == 0
    before = started.query(versions)
    assert before[-1][0] == "pending_review"
    assert started.run(WED) == 0
    assert started.query(versions) == before
    assert "to decide on: SHAREA RIGHTS" in started.last.body


def test_a_share_with_a_new_symbol_keeps_its_history(started: Desk) -> None:
    renamed = trade("SHAREZ", "101", "100", isin=isin("SHAREA"))
    members = ["SHAREZ", *MEMBERS[1:]]
    started.publish(TUE, WED, market(TUE, {"SHAREA": renamed}), members=members)
    assert started.run(TUE) == 0
    ids = {r["security_id"] for r in started.rows("eq_eod") if r["symbol"] in ("SHAREA", "SHAREZ")}
    assert len(ids) == 1
    assert started.members(TUE) == set(members)
    assert "Renamed: SHAREZ (SHAREA > SHAREZ)" in started.last.body
    assert "New shares" not in started.last.body


# ---------------------------------------------------------------------- decisions by hand


def decide(desk: Desk, *argv: str) -> int:
    return corporate_actions.main(list(argv), desk.settings, FixedClock(AFTERWARDS))


def test_a_person_decides_on_a_demerger(started: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    assert decide(started) == 0
    assert capsys.readouterr().out.endswith("nothing to decide\n")
    actions = [
        Action("SHAREA", "DEMERGER", TUE), Action("SHAREB", "SCHEME OF ARRANGEMENT", THU)
    ]  # fmt: skip
    split_off = trade("SHAREA", "81", "100", "80")  # it opened a fifth lower
    started.publish(TUE, WED, market(TUE, {"SHAREA": split_off}), actions=actions)
    assert started.run(TUE) == 0
    assert "Corporate actions to decide on: SHAREA DEMERGER 2026-06-02 (no. 1)" in (
        started.last.body
    )
    capsys.readouterr()
    assert decide(started) == 0
    assert capsys.readouterr().out.splitlines() == [
        "2  SHAREB  OTHER  ex 2026-06-04",
        "    SCHEME OF ARRANGEMENT (terms set by an analyst)",
        "1  SHAREA  DEMERGER  ex 2026-06-02",
        "    DEMERGER (terms set by an analyst)",
        "    close 100.0000 on 2026-06-01, first price of the ex-date 80.0000: factor 0.800000",
    ]
    assert decide(started, "factor", "1", "0.8", "their notice") == 0
    assert decide(started, "ignore", "2", "nothing changes") == 0
    assert "recorded, in release 4" in capsys.readouterr().out
    assert decide(started) == 0
    assert "nothing to decide" in capsys.readouterr().out
    decided = started.query(
        "SELECT ca_id, price_factor, share_factor, factor_status, note "
        "FROM ref.corporate_action WHERE upper_inf(sys_period) ORDER BY ca_id"
    )
    assert [row[:4] for row in decided] == [
        (1, D("0.8"), D(1), "manual_override"), (2, None, None, "rejected")
    ]  # fmt: skip
    assert "their notice" in decided[0][4]
    active = "SELECT ca_type, reject FROM ref.corporate_action_override WHERE active ORDER BY 1"
    assert started.query(active) == [("DEMERGER", False), ("OTHER", True)]
    # Each decision is in a release of its own, with the same files.
    first, second = (LakeReader(started.settings.lake_root).release(n) for n in (2, 4))
    assert (second.kind, second.parent_id, second.files) == ("adhoc", 3, first.files)
    assert second.notes == "corporate action 2: nothing changes"
    # The feed of the next evening does not ask again.
    after = market(WED, {"SHAREA": trade("SHAREA", "82", "81")})
    started.publish(WED, THU, after, actions=actions)
    assert started.run(WED) == 0
    assert "to decide on" not in started.last.body
    assert started.closes("SHAREA") == {MON: 100, TUE: 81, WED: 82}


def test_several_decisions_by_the_first_price_of_the_ex_date(
    started: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    opened = {"SHAREA": "80", "SHAREB": "90", "SHAREC": "70"}
    actions = [Action(name, "DEMERGER", TUE) for name in opened]
    fallen = {name: trade(name, "85", "100", first) for name, first in opened.items()}
    started.publish(
        TUE, WED, market(TUE, fallen), actions=[*actions, Action("SHARED", "DEMERGER", THU)]
    )
    assert started.run(TUE) == 0
    capsys.readouterr()
    for command, problem in (
        (("factor", "1", "4", "open"), "no. 4 has no price on its ex-date"),
        (("ignore", "1", "9"), "no current version of corporate action 9"),
    ):
        assert decide(started, *command, "a mistake") == 1
        assert f"not recorded: {problem}" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        decide(started, "add", "SHAREE", str(TUE), "SPLIT", "open", "that needs a number")
    assert "open is for the numbers of the list" in capsys.readouterr().err
    query = (
        "SELECT ca_id, price_factor, share_factor, factor_status FROM ref.corporate_action "
        "WHERE upper_inf(sys_period) ORDER BY ca_id"
    )
    assert started.query(query) == [(n, None, None, "pending_review") for n in (1, 2, 3, 4)]
    assert decide(started, "factor", "1", "3", "open", "by the first price") == 0
    assert decide(started, "ignore", "2", "4", "no change") == 0
    assert started.query(query) == [
        (1, D("0.8"), D(1), "manual_override"),
        (2, None, None, "rejected"),
        (3, D("0.7"), D(1), "manual_override"),
        (4, None, None, "rejected"),
    ]
    assert started.query("SELECT notes FROM ops.release WHERE kind = 'adhoc' ORDER BY 1") == [
        ("corporate action 1, 3: by the first price",), ("corporate action 2, 4: no change",)
    ]  # fmt: skip


def test_decisions_are_recorded_together_or_not_at_all(
    started: Desk, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    actions = [Action(name, "DEMERGER", WED) for name in ("SHAREA", "SHAREB")]
    started.publish(TUE, WED, actions=actions)
    assert started.run(TUE) == 0

    def broken(*_: Any) -> Any:
        raise ReleaseError("the last release cannot be read")

    monkeypatch.setattr("bt.data.evening.new_release", broken)
    assert decide(started, "ignore", "1", "2", "no change") == 1
    assert "not recorded: the last release cannot be read" in capsys.readouterr().err
    query = "SELECT factor_status FROM ref.corporate_action WHERE upper_inf(sys_period)"
    assert started.query(query) == [("pending_review",)] * 2
    assert started.query("SELECT count(*) FROM ref.corporate_action_override") == [(0,)]


def test_an_action_that_was_ignored_explains_no_jump(started: Desk) -> None:
    actions = [Action("SHAREA", "DEMERGER", WED)]
    started.publish(TUE, WED, actions=actions)
    assert started.run(TUE) == 0
    assert decide(started, "ignore", "1", "called off") == 0
    fallen = market(WED, {"SHAREA": trade("SHAREA", "60", "101")})
    started.publish(WED, THU, fallen, actions=actions)
    assert started.run(WED) == 0
    assert "Q06 jumps without a corporate action, 1 of 10 (eq_eod): SHAREA" in started.last.body


def test_an_action_that_no_feed_has(started: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    split = trade("SHAREA", "20.2", "100", "20")
    started.publish(TUE, WED, market(TUE, {"SHAREA": split}))
    assert started.run(TUE) == 0
    assert "Q06 jumps without a corporate action, 1 of 10 (eq_eod): SHAREA" in started.last.body
    assert decide(started, "add", "SHAREA", str(TUE), "SPLIT", "0.2", "their notice") == 0
    assert "recorded, in release 3" in capsys.readouterr().out
    query = (
        "SELECT s.value, c.ca_type, c.ex_date, c.price_factor, c.share_factor, c.factor_status "
        "FROM ref.corporate_action AS c JOIN ref.security_attr AS s USING (security_id) "
        "WHERE s.attr = 'NSE_SYMBOL' AND upper_inf(c.sys_period)"
    )
    assert started.query(query) == [
        ("SHAREA", "SPLIT", TUE, D("0.2"), D(5), "manual_override"),
    ]
    capsys.readouterr()
    for symbol, kind, problem in (
        ("SHAREA", "SPLIT", "it is there already: no. 1"),
        ("NOBODY", "SPLIT", "no share was called NOBODY on 2026-06-02"),
    ):
        assert decide(started, "add", symbol, str(TUE), kind, "0.2", "again") == 1
        assert f"not recorded: {problem}" in capsys.readouterr().err
    # Two things can happen on one day.
    assert decide(started, "add", "SHAREA", str(TUE), "DEMERGER", "0.9", "also") == 0
    with pytest.raises(SystemExit):
        decide(started, "add", "SHAREA", str(TUE), "DIVIDEND", "0.9", "feeds have those")
    assert len(started.query(query)) == 2
    # A share goes by the name that it had on that day.
    with psycopg.connect(str(started.settings.postgres_dsn)) as conn:
        query = "SELECT security_id FROM ref.security_attr WHERE value = 'SHAREB'"
        [(number,)] = conn.execute(query).fetchall()
        new = {"valid_from": WED, "published_at": AFTERWARDS}
        SecurityMaster(conn).set_attr(number, Attr.NSE_SYMBOL, "LATER", **new)
    for symbol, day, code in (("LATER", TUE, 1), ("SHAREB", TUE, 0), ("LATER", WED, 0)):
        assert decide(started, "add", symbol, str(day), "BONUS", "0.5", "their notice") == code


def test_a_decision_that_cannot_be(started: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    assert decide(started, "ignore", "7", "no such action") == 1
    assert "not recorded: no current version of corporate action 7" in capsys.readouterr().err
    for factor in ("0", "-1", "51", "half", "nan"):
        with pytest.raises(SystemExit):
            decide(started, "factor", "1", factor, "why not")
    with psycopg.connect(str(started.settings.postgres_dsn)) as other:
        other.execute("SELECT pg_advisory_lock(hashtext('bt.release'))")
        assert decide(started, "ignore", "7", "at the same time") == 1
    assert "the evening run is at work" in capsys.readouterr().err
    assert len(list_releases(started.settings.lake_root)) == 1


@pytest.mark.parametrize(
    ("subject", "factor", "shares"), [("BONUS", "0.5", "2"), ("CAPITAL REDUCTION", "10", "0.1")]
)
def test_more_shares_for_the_same_company(
    started: Desk, subject: str, factor: str, shares: str
) -> None:
    started.publish(TUE, WED, actions=[Action("SHAREA", subject, THU)])
    assert started.run(TUE) == 0
    assert decide(started, "factor", "1", factor, "by hand") == 0
    assert started.query(
        "SELECT price_factor, share_factor FROM ref.corporate_action WHERE upper_inf(sys_period)"
    ) == [(D(factor), D(shares))]


# ------------------------------------------------------------------------- when it breaks


def test_a_break_in_the_last_step_leaves_nothing_behind(
    started: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    started.publish(TUE, WED)
    rename = Path.rename
    known: list[tuple[Any, ...]] = []

    def broken(path: Path, target: Path) -> Path:
        if path.name.endswith(".json.tmp"):
            known.extend(started.query("SELECT max(release_id) FROM ops.release"))
            raise OSError(28, "No space left on device")
        return rename(path, target)

    monkeypatch.setattr(Path, "rename", broken)
    assert started.run(TUE) == 1
    assert started.last.body.startswith("OSError, see the log\n")
    assert started.closes("SHAREA") == {MON: 100}
    assert known == [(2,)]  # the database knows a release before any reader does
    monkeypatch.undo()
    assert started.run(TUE) == 0
    assert started.closes("SHAREA") == {MON: 100, TUE: 101}
    release = latest_release(started.settings.lake_root)
    assert release is not None
    assert (release.release_id, release.parent_id) == (3, 1)
    assert LakeReader(started.settings.lake_root).verify(3) == len(release.files)
    twice = "SELECT 1 FROM ref.security_attr GROUP BY security_id, attr, valid_period, sys_period"
    assert started.query(f"{twice} HAVING count(*) > 1") == []


def test_after_a_machine_was_lost(started: Desk) -> None:
    """The database comes back as it was in the last second, the files as they were a minute
    earlier (ADR 0070): here the run came in between."""
    folders = (started.settings.lake_root, started.settings.raw_root)
    for folder in folders:
        shutil.copytree(folder, folder.with_suffix(".old"))
    started.publish(TUE, WED)
    assert started.run(TUE) == 0
    for folder in folders:
        shutil.rmtree(folder)
        folder.with_suffix(".old").rename(folder)
    assert started.run(TUE) == 0
    started.publish(WED, THU)
    assert started.run(WED) == 0
    assert started.closes("SHAREA") == {MON: 100, TUE: 101, WED: 102}
    release = latest_release(started.settings.lake_root)
    assert release is not None
    assert (release.release_id, release.parent_id) == (4, 3)
    assert LakeReader(started.settings.lake_root).verify(4) == len(release.files)


def test_an_unexpected_error_keeps_nothing_but_the_files(
    started: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    started.publish(TUE, WED, [*market(TUE), trade("FRESH", "50")])

    def broken(*_: object, **__: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("bt.data.evening.publish", broken)
    assert started.run(TUE) == 1
    assert started.last.severity is Severity.P1
    assert started.query("SELECT count(*) FROM ref.security") == [(10,)]
    assert started.query("SELECT count(*) FROM ops.dq_result WHERE release_id <> 1") == [(0,)]
    monkeypatch.undo()
    started.nse.asked.clear()
    assert started.run(TUE) == 0
    assert not [path for path in started.nse.asked if "BhavCopy" in path]


def test_the_history_waits_for_an_exchange_that_does_not_answer(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    """Nobody starts that run again, and a session that was taken without a file stays so."""
    for day, following in ((MON, TUE), (TUE, WED)):
        desk.publish(day, following)
    delivery, bundle = (
        desk.nse.sources.url_for(name, MON)[1] for name in ("NSE_SEC_BHAVDATA", "NSE_PR_BUNDLE")
    )
    desk.nse.status = {delivery: 503, bundle: 503}
    desk.meanwhile = {2: lambda: desk.nse.status.pop(delivery), 3: desk.nse.status.clear}
    assert desk.run(TUE, "--from", str(MON)) == 0
    assert desk.pauses == [600] * 3
    said = capsys.readouterr().out
    assert "2026-06-01: no answer for NSE_PR_BUNDLE, NSE_SEC_BHAVDATA\n" in said
    assert "Without" not in desk.last.body
    assert all(row["deliv_qty"] for row in desk.rows("eq_eod"))
    # In the evening the schedule comes back by itself
    desk.publish(WED, THU)
    desk.nse.status = {desk.nse.sources.url_for("NSE_PR_BUNDLE", WED)[1]: 503}
    assert desk.run(WED, at="18:05") == evening.WAIT
    assert len(desk.pauses) == 3


def test_the_history_waits_two_hours_at_most(desk: Desk) -> None:
    for day, following in ((MON, TUE), (TUE, WED), (WED, THU)):
        desk.publish(day, following)
    url = desk.nse.sources.url_for
    never = [("NSE_SEC_BHAVDATA", MON), ("NSE_SEC_BHAVDATA", TUE), ("NSE_CM_UDIFF", WED)]
    desk.nse.status = {url(*one)[1]: 503 for one in never}
    assert desk.run(WED, "--from", str(MON), at="23:30") == 1
    assert len(desk.pauses) == 12
    stopped, taken = desk.sent
    assert (stopped.title, taken.title) == (
        "2026-06-03: the data is not in",
        "2026-06-02: the data is in, with gaps (2 sessions from 2026-06-01)",
    )
    assert "2026-06-01: Without NSE_SEC_BHAVDATA: " in taken.body
    # The same command goes on with the rest, whatever the reason for the stop was
    desk.nse.status.clear()
    assert desk.run(WED, "--from", str(MON)) == 0
    assert list(desk.closes("SHAREA")) == [MON, TUE, WED]


def test_the_history_stops_before_the_disk_is_full(desk: Desk, disk: list[float]) -> None:
    """Of the disk of the lake as of that of the raw files; both are asked before each session."""
    for day, following in ((MON, TUE), (TUE, WED), (WED, THU)):
        desk.publish(day, following)
    disk[:] = [30, 30, 30, 29.9, 30]
    assert desk.run(WED, "--from", str(MON)) == 1
    stopped, taken = desk.sent
    assert (stopped.severity, stopped.title) == (
        Severity.P2, "The history stopped before 2026-06-02: the disk is filling up",
    )  # fmt: skip
    assert stopped.body.splitlines() == [
        f"29.9 GB (5%) free for {desk.settings.raw_root}.",
        "1. Make room, or move the data to another disk (docs/first-run.md).",
        "2. python -m bt.jobs.evening --from 2026-06-01 goes on where it stopped.",
    ]
    assert taken.title == "2026-06-01: the data is in"
    disk[:] = [29.9]
    assert desk.run(WED, "--from", str(MON)) == 1
    assert desk.last.title == "The history stopped before 2026-06-02: the disk is filling up"
    # an evening takes little, and there is Prometheus to tell of it
    assert desk.run(WED) == 0
    assert list(desk.closes("SHAREA")) == [MON, TUE, WED]


def test_a_message_that_does_not_go_out_is_sent_with_the_next_start(started: Desk) -> None:
    """The next start finds nothing to do, so it would be silent."""
    started.publish(TUE, WED)
    started.nse.drop("NSE_PR_BUNDLE", TUE)
    started.deaf = True
    assert started.run(TUE) == 0
    first = started.last
    assert (first.severity, first.title) == ("P2", "2026-06-02: the data is in, with gaps")
    assert first.source == "evening"
    assert started.run(TUE, at="20:55") == 0
    started.deaf = False
    assert started.run(TUE, at="21:05") == 0
    late = "\nFrom Tue 02 Jun 20:45, when it could not be sent."
    assert started.sent[-2:] == [replace(first, body=first.body + late)] * 2
    count = len(started.sent)
    assert started.run(TUE, at="21:15") == 0
    assert len(started.sent) == count


def test_a_long_history_is_told_in_sum(desk: Desk) -> None:
    days = [MON + dt.timedelta(days=n) for n in (0, 1, 2, 3, 4, 7, 8)]
    for n, (day, following) in enumerate(pairwise(days)):
        desk.publish(day, following, [trade(name, str(100 + n), str(99 + n)) for name in NAMES])
    for day in [*days[:3], days[-2]]:  # the last one is still to come
        desk.nse.drop("NSE_SEC_BHAVDATA", day)
    desk.nse.drop("NSE_PR_BUNDLE", days[-2])
    levels = desk.nse.drop("NSE_INDEX_CLOSE", TUE).decode()
    desk.nse.put("NSE_INDEX_CLOSE", TUE, levels + "Nifty Odd,02-06-2026,x,x,x,x,x,x,x,x,x,x,x\n")
    assert desk.run(days[-2], "--from", str(MON)) == 0
    assert desk.last.title == f"{days[-2]}: the data is in, with gaps (6 sessions from {MON})"
    assert desk.last.body.splitlines()[1:] == [
        f"Without NSE_PR_BUNDLE: no file for {days[-2]}",
        f"Q25 lines that cannot be read: 1 of the sessions before, the last {TUE}",
        f"Without NSE_SEC_BHAVDATA: 3 of the sessions before, the last {WED}",
    ]


def test_the_very_first_session_is_tried_again_as_the_message_says(desk: Desk) -> None:
    twice = replace(market(MON)[1], isin=isin("SHAREA"))
    desk.publish(MON, TUE, market(MON, {"SHAREB": twice}))
    assert desk.run(MON, "--from", str(MON)) == 1
    [_, command] = desk.last.body.split("2. ")
    assert command.startswith(f"python -m bt.jobs.evening --from {MON} --again downloads the files")
    desk.publish(MON, TUE)  # the exchange has corrected it
    assert desk.run(MON, "--from", str(MON), "--again") == 0
    assert len(desk.closes("SHAREB")) == 1


def test_only_one_run_at_a_time(started: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    started.publish(TUE, WED)
    with psycopg.connect(str(started.settings.postgres_dsn)) as other:
        other.execute("SELECT pg_advisory_lock(hashtext('bt.release'))")
        assert started.run(TUE) == evening.WAIT
    assert "another run is at work" in capsys.readouterr().out
    assert started.run(TUE) == 0


def test_the_first_session_is_named_once_and_a_check_needs_a_reason(desk: Desk) -> None:
    with pytest.raises(ConfigError, match="--from"):
        desk.run(MON)
    desk.publish(MON, TUE)
    desk.publish(TUE, WED)
    assert desk.run(MON, "--from", "2026-05-30") == 0  # a Saturday: the Monday after
    for other in ("2026-05-29", str(TUE)):  # the Friday before
        with pytest.raises(ConfigError, match="the history begins with 2026-06-01"):
            desk.run(TUE, "--from", other)
    assert desk.run(TUE, "--from", "2026-05-30") == 0  # the same command again
    assert list(desk.closes("SHAREA")) == [MON, TUE]
    for argv in (["--accept", "Q22"], ["--because", "x"], ["--accept", "Q22", "--because", " "]):
        with pytest.raises(SystemExit):
            desk.run(TUE, *argv)
