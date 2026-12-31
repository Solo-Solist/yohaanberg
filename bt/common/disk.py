"""Room on a disk that the program writes to."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Self

GB = 1_000_000_000
SHARE = 0.25  # of a disk that should be free (spec 11 s4.1)
ENOUGH = 30 * GB  # of a large disk less than that share will do


@dataclass(frozen=True)
class Room:
    free: int
    total: int

    @classmethod
    def of(cls, folder: Path) -> Self:
        """On the disk that ``folder`` is on, or will be."""
        there = next(path for path in (folder, *folder.parents) if path.exists())
        disk = shutil.disk_usage(there)
        return cls(disk.free, disk.total)

    @property
    def share(self) -> float:
        return self.free / self.total

    @property
    def low(self) -> bool:
        """The rule BtDiskLow of docker/prometheus/rules.yml says the same."""
        return self.share < SHARE and self.free < ENOUGH

    def __str__(self) -> str:
        return f"{self.free / GB:.1f} GB ({self.share:.0%}) free"
