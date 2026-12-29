"""The parity rule and the replay (P4-04). The ledger itself: tests/integration/test_paper.py."""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pytest

import bt
from bt.live.paper import PaperError, Parity, _parity

DAY = dt.date(2026, 1, 1)


def days(*distances: float) -> Parity:
    return Parity({DAY + dt.timedelta(n): d for n, d in enumerate(distances)})


def test_the_parity_rule_of_the_spec() -> None:
    assert days(*[0.005] * 19, 0.02).passed  # 95% of the days within 0.5%, none above 2%
    assert not days(*[0.005] * 18, 0.0051, 0.02).passed
    assert not days(*[0.0] * 99, 0.0201).passed
    assert days(0.0, 0.01).usual == 0.5
    with pytest.raises(PaperError, match="no session"):
        days()


def test_the_distance_counts_every_name_of_both_books() -> None:
    ours = {DAY: {1: 0.5, 2: 0.25}, DAY + dt.timedelta(1): {1: 0.5}}
    theirs = {DAY: {2: 0.5, 3: 0.125}, DAY + dt.timedelta(2): {1: 0.25}}
    parity = _parity(ours, theirs)
    assert list(parity.distance.values()) == [0.5 + 0.25 + 0.125, 0.5, 0.25]


def test_only_the_paper_ledger_replays_without_a_trial() -> None:
    """``EventEngine.replay`` is not on record, so nothing else may use it."""
    root = Path(bt.__file__).parent
    users = [p.name for p in root.rglob("*.py") if re.search(r"\.replay\(", p.read_text())]
    assert users == ["paper.py"]
