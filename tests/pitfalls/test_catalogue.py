"""The pitfall catalogue is held to the tests (ticket P2-09).

Tests of the suite carry ``@pytest.mark.pitfall("P3")``; with ``catches=True`` the test
shows a deliberately broken fixture being caught, with ``tripwire=True`` it only shows
that the pitfall cannot occur yet because the data is not there. The catalogue may call
a pitfall enforced only if both kinds of evidence exist, and may not have tests for one
it calls waiting. The marks are read from the source, so the check holds whichever part
of the tests is run.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

import pytest

from bt.eval.pitfalls import PITFALLS, Pitfall

TESTS = Path(__file__).resolve().parents[1]
IDS = [f"P{n}" for n in range(1, 28)]
ENFORCED = ["P1", "P2", "P3", "P4", "P5", "P11", "P12", "P16", "P17", "P18", "P19", "P21"]
ENFORCED += ["P23", "P25", "P27"]
PARTIAL = ["P6", "P9", "P10", "P13", "P14", "P15", "P24", "P26"]
WAITING = ["P7", "P8", "P20", "P22"]


def marks() -> dict[str, dict[str, list[str]]]:
    """Pitfall id -> kind (guard, catches, tripwire) -> tests, from the test sources."""
    found: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for path in sorted(TESTS.rglob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.FunctionDef):
                continue
            for decorator in node.decorator_list:
                if not (
                    isinstance(decorator, ast.Call)
                    and ast.unparse(decorator.func) == "pytest.mark.pitfall"
                ):
                    continue
                (first,) = decorator.args
                assert isinstance(first, ast.Constant)
                flags = {k.arg: ast.literal_eval(k.value) for k in decorator.keywords}
                assert set(flags) <= {"catches", "tripwire"}, (path.name, node.name)
                kind = (
                    "tripwire"
                    if flags.get("tripwire")
                    else "catches"
                    if flags.get("catches")
                    else "guard"
                )
                found[first.value][kind].append(f"{path.relative_to(TESTS)}::{node.name}")
    return found


MARKS = marks()


def test_the_catalogue_is_the_27_pitfalls_of_the_spec() -> None:
    assert list(PITFALLS) == IDS
    assert all(pitfall.id == key for key, pitfall in PITFALLS.items())
    by_status = {
        status: [p.id for p in PITFALLS.values() if p.status == status]
        for status in ("enforced", "partial", "waiting")
    }
    # Written out, so that a change of status is a change someone reads in review.
    assert by_status == {"enforced": ENFORCED, "partial": PARTIAL, "waiting": WAITING}


def test_no_test_is_marked_with_an_unknown_pitfall() -> None:
    assert set(MARKS) <= set(IDS)


@pytest.mark.parametrize("pitfall_id", ENFORCED)
def test_an_enforced_pitfall_has_a_test_with_a_broken_fixture(pitfall_id: str) -> None:
    assert MARKS[pitfall_id]["catches"], f"{pitfall_id} has no test that catches a broken fixture"
    assert not PITFALLS[pitfall_id].waiting_for


@pytest.mark.parametrize("pitfall_id", PARTIAL)
def test_a_partial_pitfall_has_a_test_and_says_what_is_missing(pitfall_id: str) -> None:
    assert MARKS[pitfall_id]["guard"] or MARKS[pitfall_id]["catches"]
    assert PITFALLS[pitfall_id].waiting_for


@pytest.mark.parametrize("pitfall_id", WAITING)
def test_a_waiting_pitfall_claims_no_test(pitfall_id: str) -> None:
    assert not MARKS[pitfall_id]["guard"]
    assert not MARKS[pitfall_id]["catches"]
    assert PITFALLS[pitfall_id].waiting_for


def test_a_status_must_agree_with_what_it_waits_for() -> None:
    with pytest.raises(ValueError, match="an enforced pitfall waits for nothing"):
        Pitfall("P99", "x", "enforced", "guard", waiting_for="data")
    with pytest.raises(ValueError, match="any other says for what"):
        Pitfall("P99", "x", "partial", "guard")
