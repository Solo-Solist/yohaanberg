from __future__ import annotations

import datetime as dt
import random
from pathlib import Path

import httpx2 as httpx
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.settings import Settings
from bt.data.connectors.config import load_sources
from bt.data.connectors.http import HttpxTransport, PoliteClient
from bt.data.store.raw import LocalBackend, LocalCatalog, RawStore
from bt.jobs import check_cm_bhavcopy as job
from tests.conftest import CONFIG_DIR
from tests.unit.data.bhavcopy_fixtures import legacy_csv, synthetic_day, udiff_csv, zipped

CONFIG = load_sources(CONFIG_DIR)


def archive(request: httpx.Request) -> httpx.Response:
    """A stand-in for the static archive, serving synthetic files by URL."""
    name = request.url.path.rsplit("/", 1)[-1]
    if name.startswith("cm"):  # cm05JUL2024bhav.csv.zip
        day = dt.datetime.strptime(name[2:11], "%d%b%Y").date()  # noqa: DTZ007
        if day == dt.date(2024, 7, 3):
            return httpx.Response(404)
        truths = synthetic_day(seed=day.toordinal(), count=25)
        return httpx.Response(200, content=zipped(name[:-4], legacy_csv(day, truths)))
    day = dt.datetime.strptime(name.split("_")[6], "%Y%m%d").date()  # noqa: DTZ007
    truths = synthetic_day(seed=day.toordinal(), count=25)
    if day == dt.date(2024, 7, 2):
        truths = truths[:-1]  # UDiFF file misses one row that day
    if day == dt.date(2024, 7, 4):
        return httpx.Response(200, content=zipped(name[:-4], "not,a,bhavcopy\n1,2,3\n"))
    return httpx.Response(200, content=zipped(name[:-4], udiff_csv(day, truths)))


def client() -> PoliteClient:
    return PoliteClient(
        CONFIG,
        transport_factory=lambda n, c: HttpxTransport(httpx.MockTransport(archive)),
        monotonic=lambda: 0.0,
        sleep=lambda s: None,
        rng=random.Random(1),
    )


def store(tmp_path: Path) -> RawStore:
    return RawStore(LocalBackend(tmp_path), LocalCatalog(tmp_path))


def test_sample_sessions_is_reproducible(nse: TradingCalendar) -> None:
    start, end = dt.date(2010, 1, 4), dt.date(2024, 7, 5)
    a = job.sample_sessions(nse, start, end, 20, seed=7)
    assert a == job.sample_sessions(nse, start, end, 20, seed=7)
    assert a != job.sample_sessions(nse, start, end, 20, seed=8)
    assert len(a) == 20
    assert a == sorted(a)
    assert all(nse.is_regular_session(day) for day in a)
    week = job.sample_sessions(nse, dt.date(2024, 7, 1), dt.date(2024, 7, 5), 20, seed=7)
    assert len(week) == 5  # fewer sessions than asked for: all of them


def test_routed_run_reconciles_each_day(tmp_path: Path) -> None:
    days = [dt.date(2024, 7, 5), dt.date(2024, 7, 8)]
    checks = job.run(client(), store(tmp_path), CONFIG, days, overlap=False)
    assert [(c.source, c.ok, c.source_rows, c.rows) for c in checks] == [
        ("NSE_CM_LEGACY", True, 25, 25),
        ("NSE_CM_UDIFF", True, 25, 25),
    ]
    assert all(c.sha256 and len(c.sha256) == 64 for c in checks)


def test_overlap_run_compares_formats_and_reports_failures(tmp_path: Path) -> None:
    days = [dt.date(2024, 7, d) for d in (1, 2, 3, 4)]
    checks = job.run(client(), store(tmp_path), CONFIG, days, overlap=True)
    by = {(c.trade_date, c.source): c for c in checks}

    assert by[("2024-07-01", "LEGACY_VS_UDIFF")].ok
    assert "match_rate=1.000000" in by[("2024-07-01", "LEGACY_VS_UDIFF")].detail
    missing = by[("2024-07-02", "LEGACY_VS_UDIFF")]
    assert not missing.ok
    assert "only_legacy=1" in missing.detail
    assert by[("2024-07-03", "NSE_CM_LEGACY")].detail == "fetch NOT_FOUND: 404"
    assert ("2024-07-03", "LEGACY_VS_UDIFF") not in by
    assert by[("2024-07-04", "NSE_CM_UDIFF")].detail.startswith("BhavcopyFormatError")


def test_main_exit_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, raw_root=tmp_path, config_dir=CONFIG_DIR)  # type: ignore[call-arg]
    monkeypatch.setattr(job, "PoliteClient", lambda config: client())
    good = ["--from", "2024-07-05", "--to", "2024-07-09", "--days", "3"]
    assert job.main(good, settings) == 0
    assert job.main(["--from", "2024-07-01", "--to", "2024-07-02", "--overlap"], settings) == 1
    assert job.main(["--from", "2024-07-06", "--to", "2024-07-07"], settings) == 1  # weekend
