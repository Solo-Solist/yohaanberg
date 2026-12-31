"""P1-07: the real-file acceptance job for F&O bhavcopy, against a mock archive."""

from __future__ import annotations

import datetime as dt
import random
from dataclasses import replace
from pathlib import Path

import httpx2 as httpx
import pytest

from bt.common.settings import Settings
from bt.data.connectors.config import load_sources
from bt.data.connectors.http import HttpxTransport, PoliteClient
from bt.data.store.raw import LocalBackend, LocalCatalog, RawStore
from bt.jobs import check_fo_bhavcopy as job
from tests.conftest import CONFIG_DIR
from tests.unit.data.bhavcopy_fixtures import zipped
from tests.unit.data.fo_fixtures import (
    FIRST_NEW_SESSION,
    REVISION_DAY,
    FoTruth,
    fo_legacy_csv,
    fo_udiff_csv,
    future,
    nifty_day,
    option,
)

CONFIG = load_sources(CONFIG_DIR)
JULY = dt.date(2024, 7, 25)
WRONG_UNIT_DAY = dt.date(2024, 7, 9)
NEW_CODE_DAY = dt.date(2024, 7, 10)
MISSING_DAY = dt.date(2024, 7, 11)
GARBLED_DAY = dt.date(2024, 7, 12)
MIXED_LOT_DAY = dt.date(2024, 7, 15)


def _july(day: dt.date) -> list[FoTruth]:
    return [
        future("NIFTY", JULY, 25, token=day.day),
        option("NIFTY", JULY, "24000", "CE", 25, token=day.day + 1),
    ]


def archive(request: httpx.Request) -> httpx.Response:
    name = request.url.path.rsplit("/", 1)[-1]
    if name.startswith("fo"):  # fo05JUL2024bhav.csv.zip
        day = dt.datetime.strptime(name[2:11], "%d%b%Y").date()  # noqa: DTZ007
        return httpx.Response(200, content=zipped(name[:-4], fo_legacy_csv(day, _july(day))))
    day = dt.datetime.strptime(name.split("_")[6], "%Y%m%d").date()  # noqa: DTZ007
    if day == MISSING_DAY:
        return httpx.Response(404)
    if day == GARBLED_DAY:
        return httpx.Response(200, content=zipped(name[:-4], "not,a,bhavcopy\n1,2,3\n"))
    if day == MIXED_LOT_DAY:
        truths = _july(day)
        truths[1] = replace(truths[1], lot=50)
        return httpx.Response(200, content=zipped(name[:-4], fo_udiff_csv(day, truths)))
    if day in (FIRST_NEW_SESSION, REVISION_DAY):
        text = fo_udiff_csv(day, nifty_day(day))
    elif day == WRONG_UNIT_DAY:
        lot = _july(day)[0].lot  # the volume of the futures in shares
        truths = [replace(t, contracts=t.contracts * lot) for t in _july(day)]
        text = fo_udiff_csv(day, truths)
    elif day == NEW_CODE_DAY:
        text = fo_udiff_csv(day, _july(day)).replace(",IDO,", ",IDQ,")
    else:
        text = fo_udiff_csv(day, _july(day))
    return httpx.Response(200, content=zipped(name[:-4], text))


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


def test_routed_run_reads_both_formats(tmp_path: Path) -> None:
    days = [dt.date(2024, 7, 5), dt.date(2024, 7, 8)]
    checks = job.run(client(), store(tmp_path), CONFIG, days)
    assert [(c.source, c.ok, c.rows) for c in checks] == [
        ("NSE_FO_LEGACY", True, 2),
        ("NSE_FO_UDIFF", True, 2),
    ]
    assert "codes={'FUTIDX': 1, 'OPTIDX': 1}" in checks[0].detail
    assert "NIFTY_lots={}" in checks[0].detail  # legacy files carry no lot size
    assert "codes={'IDF': 1, 'IDO': 1}" in checks[1].detail
    assert "NIFTY_lots={'2024-07-25': 25}" in checks[1].detail


def test_lot_sizes_per_expiry_are_reported_for_the_revision(tmp_path: Path) -> None:
    checks = job.run(client(), store(tmp_path), CONFIG, [FIRST_NEW_SESSION])
    assert checks[0].ok
    assert "'2025-01-30': 25, '2025-02-27': 75, '2025-03-27': 25" in checks[0].detail


def test_wrong_volume_unit_and_unmapped_code_fail_the_day(tmp_path: Path) -> None:
    checks = job.run(client(), store(tmp_path), CONFIG, [WRONG_UNIT_DAY, NEW_CODE_DAY])
    assert [c.ok for c in checks] == [False, False]
    assert "a unit has changed" in checks[0].detail
    assert "unmapped instrument code on 1 rows" in checks[1].detail
    assert "'IDQ': 1" in checks[1].detail


def test_main_exit_status(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, raw_root=tmp_path, config_dir=CONFIG_DIR)  # type: ignore[call-arg]
    monkeypatch.setattr(job, "PoliteClient", lambda config: client())
    assert job.main(["--from", "2024-07-04", "--to", "2024-07-08", "--all"], settings) == 0
    assert job.main(["--from", "2024-07-08", "--to", "2024-07-10", "--all"], settings) == 1
    assert job.main(["--from", "2024-07-06", "--to", "2024-07-07"], settings) == 1  # weekend


def test_missing_garbled_and_inconsistent_files_fail_the_day(tmp_path: Path) -> None:
    days = [MISSING_DAY, GARBLED_DAY, MIXED_LOT_DAY]
    checks = job.run(client(), store(tmp_path), CONFIG, days)
    assert [c.ok for c in checks] == [False, False, False]
    assert checks[0].detail == "fetch NOT_FOUND: 404"
    assert checks[1].detail.startswith("BhavcopyFormatError")
    assert "several lot sizes per expiry" in checks[2].detail
