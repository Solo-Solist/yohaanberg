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
from tests.unit.data.bhavcopy_fixtures import (
    Truth,
    bse_legacy_csv,
    bse_udiff_csv,
    delivery_csv,
    legacy_csv,
    synthetic_day,
    udiff_csv,
    zipped,
)

CONFIG = load_sources(CONFIG_DIR)


def _day(day: dt.date) -> list[Truth]:
    return synthetic_day(seed=day.toordinal(), count=25)


def archive(request: httpx.Request) -> httpx.Response:
    """A stand-in for the static archive, serving synthetic files by URL."""
    name = request.url.path.rsplit("/", 1)[-1]
    if name.startswith("sec_bhavdata_full_"):
        day = dt.datetime.strptime(name[18:26], "%d%m%Y").date()  # noqa: DTZ007
        if day == dt.date(2024, 7, 10):  # holiday request answered with the previous file
            day = dt.date(2024, 7, 9)
        truths = _day(day)
        return httpx.Response(200, content=delivery_csv(day, truths).encode())
    if name.startswith("cm"):  # cm05JUL2024bhav.csv.zip
        day = dt.datetime.strptime(name[2:11], "%d%b%Y").date()  # noqa: DTZ007
        if day == dt.date(2024, 7, 3):
            return httpx.Response(404)
        truths = _day(day)
        return httpx.Response(200, content=zipped(name[:-4], legacy_csv(day, truths)))
    if name.startswith("EQ_ISINCODE_"):  # EQ_ISINCODE_050724.zip
        day = dt.datetime.strptime(name[12:18], "%d%m%y").date()  # noqa: DTZ007
        if day >= dt.date(2024, 7, 8):  # retired: BSE answers with its home page
            return httpx.Response(200, content=b"<!DOCTYPE html><html></html>")
        return httpx.Response(200, content=zipped(name[:-4], bse_legacy_csv(day, _day(day))))
    day = dt.datetime.strptime(name.split("_")[6], "%Y%m%d").date()  # noqa: DTZ007
    truths = _day(day)
    if name.startswith("BhavCopy_BSE_CM"):  # a plain CSV, not a zip
        if day < dt.date(2024, 7, 4):
            return httpx.Response(404)
        return httpx.Response(200, content=bse_udiff_csv(day, truths).encode())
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


def test_delivery_run_checks_units_and_catches_a_stale_copy(tmp_path: Path) -> None:
    days = [dt.date(2024, 7, 8), dt.date(2024, 7, 9), dt.date(2024, 7, 10)]
    checks = job.run(client(), store(tmp_path), CONFIG, days, delivery=True)
    by = {(c.trade_date, c.source): c for c in checks}

    assert by[("2024-07-08", "NSE_SEC_BHAVDATA")].ok
    assert "with_delivery=" in by[("2024-07-08", "NSE_SEC_BHAVDATA")].detail
    compared = by[("2024-07-08", "BHAVCOPY_VS_DELIVERY")]
    assert compared.ok
    assert "match_rate=1.000000" in compared.detail
    # 2024-07-10: the archive served 2024-07-09's file again.
    stale = by[("2024-07-10", "NSE_SEC_BHAVDATA")]
    assert not stale.ok
    assert stale.detail == "fetch STALE_COPY: same bytes as 2024-07-09"
    assert ("2024-07-10", "BHAVCOPY_VS_DELIVERY") not in by


def test_bse_routed_run_reads_both_formats(tmp_path: Path) -> None:
    days = [dt.date(2024, 7, 5), dt.date(2024, 7, 8)]
    checks = job.run(client(), store(tmp_path), CONFIG, days, exchange="BSE")
    assert [(c.source, c.ok, c.source_rows, c.rows) for c in checks] == [
        ("BSE_CM_LEGACY", True, 25, 25),
        ("BSE_CM_UDIFF", True, 25, 25),
    ]


def test_bse_overlap_shows_where_each_format_exists(tmp_path: Path) -> None:
    days = [dt.date(2024, 7, d) for d in (3, 4, 5, 8)]
    checks = job.run(client(), store(tmp_path), CONFIG, days, overlap=True, exchange="BSE")
    by = {(c.trade_date, c.source): c for c in checks}
    assert by[("2024-07-03", "BSE_CM_LEGACY")].ok
    assert by[("2024-07-03", "BSE_CM_UDIFF")].detail == "fetch NOT_FOUND: 404"
    assert by[("2024-07-04", "LEGACY_VS_UDIFF")].ok  # both exist and agree
    assert by[("2024-07-05", "LEGACY_VS_UDIFF")].ok
    # After the switch the legacy name returns a web page, which is refused, not parsed.
    assert by[("2024-07-08", "BSE_CM_LEGACY")].detail.startswith("fetch REJECTED")
    assert by[("2024-07-08", "BSE_CM_UDIFF")].ok


def test_bse_has_no_delivery_mode(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="NSE files"):
        job.run(client(), store(tmp_path), CONFIG, [], delivery=True, exchange="BSE")
