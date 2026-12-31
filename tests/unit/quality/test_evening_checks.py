"""Q22 to Q25, the checks of the evening run that the spec does not have (P4-03)."""

from __future__ import annotations

from decimal import Decimal as D
from pathlib import Path

import pytest

from bt.common.errors import ConfigError
from bt.data.parsers.common import QuarantinedRow, Reason
from bt.data.parsers.nse_daily import SizeRow
from bt.data.quality import evening_checks as q
from bt.data.quality.config import load_dq
from bt.data.quality.result import CheckResult, Severity
from tests.conftest import CONFIG_DIR
from tests.unit.quality.dq_fixtures import CONFIG, DAY


def q05(differ: int, compared: int) -> CheckResult:
    return CheckResult("Q05", "eq_eod", DAY, Severity.WARN, differ, compared)


@pytest.mark.parametrize(("differ", "failed"), [(0, 0), (100, 0), (101, 1), (1000, 1)])
def test_q22_a_session_is_missing_when_most_previous_closes_differ(
    differ: int, failed: int
) -> None:
    found = q.q22_sequence(q05(differ, 1000), CONFIG.eq_eod)
    assert (found.check_id, found.business_date, found.severity) == ("Q22", DAY, Severity.BLOCK)
    assert (found.n_fail, found.n_checked, found.note) == (failed, 1, None)
    assert list(found.sample) == [{"differ": differ, "compared": 1000}] * failed


def test_q22_says_nothing_about_the_first_session() -> None:
    found = q.q22_sequence(q05(0, 0), CONFIG.eq_eod)
    assert (found.failed, found.judged, found.note) == (False, False, "no earlier session")


@pytest.mark.parametrize(
    ("needed", "severity"), [("AB", Severity.BLOCK), ("AC", Severity.BLOCK), ("A", Severity.WARN)]
)
def test_q23_an_index_without_a_level(needed: str, severity: Severity) -> None:
    found = q.q23_index_levels({"A", "X"}, ("A", "B", "C"), needed, DAY)
    assert (found.n_fail, found.n_checked, found.severity) == (2, 3, severity)
    assert list(found.sample) == [{"index_code": "B"}, {"index_code": "C"}]


def test_q23_all_are_there() -> None:
    found = q.q23_index_levels({"A", "X"}, ("A",), "A", DAY)
    assert (found.failed, found.severity) == (False, Severity.BLOCK)


def size(mcap: str) -> SizeRow:
    return SizeRow(DAY, "X", "EQ", "X Limited", D(10), 1000, D("50"), D(mcap), 2)


def test_q24_market_values_that_are_missing_or_do_not_add_up() -> None:
    sizes = {1: size("50000"), 2: size("50500"), 3: size("50501"), 4: size("49499"), 9: size("1")}
    shares = {1: "ONE", 2: "TWO", 3: "THREE", 4: "FOUR", 5: "FIVE"}
    found = q.q24_sizes(sizes, shares, DAY, CONFIG.eq_size)
    assert (found.n_fail, found.n_checked, found.severity) == (3, 5, Severity.WARN)
    assert [(row["symbol"], row["problem"]) for row in found.sample] == [
        ("THREE", "market cap is not shares times close"),
        ("FOUR", "market cap is not shares times close"),
        ("FIVE", "not in the file"),
    ]


def test_q25_lines_that_nobody_can_read() -> None:
    bad = [QuarantinedRow(7, Reason.BAD_NUMBER, "Band=x", ("A", "x"))]
    found = q.q25_lines("NSE_PRICE_BANDS", bad, 2000, DAY)
    assert (found.dataset, found.n_fail, found.n_checked) == ("NSE_PRICE_BANDS", 1, 2000)
    assert found.severity is Severity.WARN
    assert found.sample[0] == {"line": 7, "reason": "BAD_NUMBER", "detail": "Band=x"}


@pytest.mark.parametrize(
    "change",
    [("sequence_fraction: 0.10", "sequence_fraction: 1.5"), ("tolerance: 0.01 ", "tolerance: -1 ")],
)
def test_the_limits_are_shares(tmp_path: Path, change: tuple[str, str]) -> None:
    text = (CONFIG_DIR / "dq.yaml").read_text()
    assert text.count(change[0]) == 1
    (tmp_path / "dq.yaml").write_text(text.replace(*change))
    with pytest.raises(ConfigError, match=r"dq.yaml"):
        load_dq(tmp_path)
