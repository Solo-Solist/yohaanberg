"""A session's checks in one call, the gate before publishing, and the rule inventory."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from bt.data.quality.result import (
    FOUND,
    SAMPLE_ROWS,
    CheckResult,
    DqBlocked,
    DqReport,
    Severity,
    result,
)
from bt.data.quality.runner import check_eq_session, check_fo_session
from tests.conftest import REPO
from tests.unit.quality.dq_fixtures import (
    CONFIG,
    DAY,
    D,
    clean_day,
    clean_fo_day,
    clean_fo_previous,
    clean_previous,
    eq_row,
    eq_table,
    fo_row,
    fo_table,
)

HISTORY = [4] * 20


def eq_report(*extra: dict, **options: object) -> DqReport:
    values: dict[str, object] = {"ca_security_ids": set(), "row_count_history": HISTORY}
    values.update(options)
    return check_eq_session(
        eq_table([*clean_day(), *extra]),
        eq_table(clean_previous()),
        DAY,
        CONFIG,
        **values,  # type: ignore[arg-type]
    )


def test_a_clean_equity_session_passes_the_gate() -> None:
    report = eq_report(attached=4)
    assert [r.check_id for r in report] == [
        "Q01", "Q02", "Q03", "Q05", "Q06", "Q07", "Q08", "Q09",
    ]  # fmt: skip
    assert report.failed_ids == []
    assert report.not_judged == []
    report.gate()
    # without the attach counts, Q08 is left out, never assumed clean
    assert "Q08" not in [r.check_id for r in eq_report()]


def test_a_blocking_row_stops_the_publish_and_a_warning_does_not() -> None:
    blocked = eq_report(eq_row(DAY, 9, "61.00", low=D("0")), row_count_history=[5] * 20)
    assert blocked.failed_ids == ["Q01"]
    with pytest.raises(DqBlocked, match=r"Q01 eq_eod \(1\)") as caught:
        blocked.gate()
    assert [r.check_id for r in caught.value.blocking] == ["Q01"]

    warned = eq_report(eq_row(DAY, 4, "10.00"))  # one more security, nothing wrong with it
    assert warned.failed_ids == ["Q03"]  # 5 rows against a median of 4
    assert [r.check_id for r in warned.warnings] == ["Q03"]
    assert warned.summary() == ["WARN Q03 eq_eod 2024-03-06: 1 of 1"]
    both = eq_report(
        eq_row(DAY, 9, "61.00", low=D("0")), eq_row(DAY, 3, "51.00", exchange="BSE", series="A")
    )
    assert both.summary() == [
        "BLOCK Q01 eq_eod 2024-03-06: 1 of 6",
        "WARN Q03 eq_eod 2024-03-06: 1 of 1",
    ]
    warned.gate()


def test_a_known_corporate_action_silences_the_price_rules() -> None:
    bonus = eq_row(DAY, 2, "99.00", "100.00")
    rows = [r for r in clean_day() if r["security_id"] != 2]
    table, previous = eq_table([*rows, bonus]), eq_table(clean_previous())
    unknown = check_eq_session(
        table, previous, DAY, CONFIG, ca_security_ids=set(), row_count_history=HISTORY
    )
    assert unknown.failed_ids == ["Q05", "Q06"]
    known = check_eq_session(
        table, previous, DAY, CONFIG, ca_security_ids={2}, row_count_history=HISTORY
    )
    assert known.failed_ids == []


def test_an_fo_session_report() -> None:
    clean = check_fo_session(fo_table(clean_fo_day()), fo_table(clean_fo_previous()), DAY, CONFIG)
    assert [r.check_id for r in clean] == ["Q10", "Q11", "Q12", "Q13"]
    assert clean.failed_ids == []
    clean.gate()
    expired = fo_row(
        9,
        "FUTSTK",
        "10.00",
        underlying="OLDCO",
        expiry=DAY.replace(day=1),
        underlying_price="10.00",
    )
    bad = check_fo_session(
        fo_table([*clean_fo_day(), expired]), fo_table(clean_fo_previous()), DAY, CONFIG
    )
    assert bad.failed_ids == ["Q10"]
    with pytest.raises(DqBlocked):
        bad.gate()


def test_report_lookups_and_result_rules() -> None:
    report = eq_report(attached=4)
    assert report.get("Q07").n_checked == 2
    with pytest.raises(KeyError, match="0 results for Q99"):
        report.get("Q99")
    report.extend([CheckResult("Q03", "eq_eod", DAY, Severity.WARN, 0, 0, note="again")])
    with pytest.raises(KeyError, match="2 results for Q03"):
        report.get("Q03")
    assert [r.note for r in report.not_judged] == ["again"]
    with pytest.raises(ValueError, match="negative"):
        CheckResult("Q01", "eq_eod", DAY, Severity.WARN, -1, 0)
    many = result("Q01", "eq_eod", DAY, Severity.INFO, [{"i": i} for i in range(50)], 50)
    assert (many.n_fail, len(many.sample)) == (50, SAMPLE_ROWS)
    assert (many.failed, many.blocks) == (True, False)


def test_every_rule_has_a_check_a_text_and_a_test_that_trips_it() -> None:
    """Q01 to Q21 (spec 02 s8) and our own Q22 to Q25 (ADR 0066)."""
    code = "\n".join(p.read_text() for p in (REPO / "bt" / "data" / "quality").glob("*.py"))
    tests = "\n".join(
        p.read_text()
        for p in [
            *Path(__file__).parent.glob("test_*.py"),
            REPO / "tests" / "integration" / "test_dq_store.py",
        ]
    )
    wanted = {f"Q{n:02d}" for n in range(1, 26)}
    assert FOUND.keys() == wanted
    produced = set(re.findall(r'result\(\s*"(Q\d\d)"', code)) | set(
        re.findall(r'CheckResult\(\s*"(Q\d\d)"', code)
    )
    assert produced == wanted
    tested = set(re.findall(r"def test_(q\d\d)_", tests))
    assert {t.upper() for t in tested} == wanted
