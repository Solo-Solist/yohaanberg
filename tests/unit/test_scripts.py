"""The scripts that a person starts by hand, with stand-ins for what they start themselves."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from tests.conftest import REPO


@pytest.mark.parametrize("allowed", [True, False])
def test_the_computer_stays_awake_as_long_as_a_job_runs(tmp_path: Path, allowed: bool) -> None:
    """Where that is not allowed, or not known, the job runs without."""
    awake = 'shift 3; AWAKE=awake exec "$@"' if allowed else "exit 1"
    docker = "echo \"${AWAKE:-asleep} $*\"; echo 'a\\nb'; exit 3"
    stands_for = {"docker": docker, "systemd-inhibit": awake}
    for name, does in stands_for.items():
        (tmp_path / name).write_text(f"#!/bin/bash\n{does}\n")
        (tmp_path / name).chmod(0o755)
    done = subprocess.run(
        [REPO / "scripts" / "job", "evening", "--from", "2011-04-01"],
        env={**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True,
        text=True,
        check=False,
    )
    command = "compose --progress quiet --profile core run --rm --no-deps schedule python -m"
    state = "awake" if allowed else "asleep"
    assert (done.returncode, done.stderr) == (3, "")
    assert done.stdout.splitlines() == [
        f"{state} {command} bt.jobs.evening --from 2011-04-01", "a", "b",
    ]  # fmt: skip
