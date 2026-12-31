"""When a disk has little room left (P4-16)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest

from bt.common.disk import ENOUGH, GB, SHARE, Room
from tests.conftest import REPO


@pytest.mark.parametrize(
    ("free", "total", "low"),
    [
        (24.9, 100, True),
        (25, 100, False),  # a quarter of a small disk
        (29.9, 600, True),
        (30, 600, False),  # and what is enough on a large one
        (3, 10, False),
    ],
)
def test_little_room_is_a_small_share_and_few_gigabytes(
    free: float, total: float, low: bool
) -> None:
    assert Room(round(free * GB), round(total * GB)).low is low


def test_the_room_for_a_folder_that_is_not_there_yet(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    disks = {tmp_path: SimpleNamespace(free=71_260_000_000, total=588_000_000_000)}
    monkeypatch.setattr(shutil, "disk_usage", disks.__getitem__)
    assert str(Room.of(tmp_path / "lake" / "new")) == "71.3 GB (12%) free"


def test_prometheus_goes_by_the_same_limits() -> None:
    rules = (REPO / "docker" / "prometheus" / "rules.yml").read_text()
    [limits] = re.findall(r"_free_bytes < (\S+) and bt_disk_free_ratio < (\S+)\) unless", rules)
    assert [float(limit) for limit in limits] == [ENOUGH, SHARE]
