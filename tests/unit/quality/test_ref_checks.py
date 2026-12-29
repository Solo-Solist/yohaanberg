"""Q14 to Q17 and Q19 (Q18 needs Postgres: tests/integration/test_dq_store.py)."""

from __future__ import annotations

import datetime as dt

import pyarrow as pa
import pytest

from bt.common.timeutil import UTC
from bt.data.adjust.factor_fill import CheckReport
from bt.data.corpactions.store import StoredCa
from bt.data.corpactions.subject import CaType
from bt.data.master.index_membership import CountBreak, Residual
from bt.data.quality import ref_checks as q
from bt.data.quality.result import Severity
from tests.unit.adjust.adjust_fixtures import D, event, record
from tests.unit.quality.dq_fixtures import CONFIG, DAY

EX = dt.date(2024, 3, 6)
NOW = dt.datetime(2024, 3, 6, 14, 0, tzinfo=UTC)


def stored(ca_id: int, **fields: object) -> StoredCa:
    return StoredCa(ca_id, 1, record(ca_id, CaType.BONUS, EX, **fields), NOW, None)  # type: ignore[arg-type]


def test_q14_a_factor_the_prices_do_not_confirm() -> None:
    good, bad = stored(1, price_factor=D("0.5")), stored(2, price_factor=D("0.25"))
    clean = q.q14_factors_confirmed(CheckReport(confirmed=[good], unchanged=3), DAY)
    assert (clean.failed, clean.n_checked, clean.note) == (False, 4, None)
    report = CheckReport(confirmed=[good], failed=[bad], unchecked=[(stored(3), "no price")])
    result = q.q14_factors_confirmed(report, DAY)
    assert (result.n_fail, result.n_checked, result.severity) == (1, 2, Severity.WARN)
    assert result.sample[0] == {
        "ca_id": 2,
        "security_id": 2,
        "ca_type": "BONUS",
        "ex_date": EX,
        "price_factor": D("0.25"),
    }
    assert result.note == "1 actions without prices to check"


@pytest.mark.parametrize(
    ("ca_type", "factor", "problem"),
    [
        (CaType.SPLIT, "0", "outside the allowed range"),
        (CaType.SPLIT, "-0.5", "outside the allowed range"),
        (CaType.CONSOLIDATION, "50.01", "outside the allowed range"),
        (CaType.SPLIT, "2", "a split or bonus cannot raise the price"),
        (CaType.BONUS, "1", "a split or bonus cannot raise the price"),
    ],
)
def test_q15_a_factor_that_cannot_be_right(ca_type: CaType, factor: str, problem: str) -> None:
    fine = [
        event(1, CaType.SPLIT, EX, r="0.1", m="10"),
        event(2, CaType.BONUS, EX, r="0.5", m="2"),
        event(3, CaType.CONSOLIDATION, EX, r="10", m="0.1"),
        event(4, CaType.CONSOLIDATION, EX, r="50", m="0.02"),
        event(5, CaType.DIVIDEND, EX, r="0.98", cash="2"),
        event(6, CaType.DIVIDEND, EX, cash="2"),  # no factor yet: not judged
    ]
    assert not q.q15_factor_range(fine, DAY, CONFIG).failed
    result = q.q15_factor_range([*fine, event(9, ca_type, EX, r=factor)], DAY, CONFIG)
    assert (result.n_fail, result.n_checked, result.blocks) == (1, 6, True)
    assert (result.sample[0]["security_id"], result.sample[0]["problem"]) == (9, problem)


def test_q16_a_session_without_the_target_number_of_members() -> None:
    assert not q.q16_member_count("NIFTY50", [], 250, DAY).failed
    result = q.q16_member_count("NIFTY50", [CountBreak(dt.date(2024, 3, 1), 49, 0)], 250, DAY)
    assert (result.n_fail, result.n_checked, result.blocks) == (1, 250, True)
    assert result.sample[0] == {
        "index_code": "NIFTY50",
        "date": dt.date(2024, 3, 1),
        "members": 49,
        "dummies": 0,
    }
    assert result.dataset == "index_membership"


def test_q17_a_day_the_members_do_not_replicate_the_index() -> None:
    residuals = [
        Residual(dt.date(2024, 3, 4), 0.0100, 0.0101),  # 1 bp
        Residual(dt.date(2024, 3, 5), 0.0100, 0.0130),  # 30 bps
        Residual(dt.date(2024, 3, 6), None, 0.0050, missing=(7,)),  # cannot be computed
    ]
    result = q.q17_replication("NIFTY50", residuals, DAY, 25)
    assert (result.n_fail, result.n_checked, result.severity) == (2, 3, Severity.WARN)
    assert [r["date"] for r in result.sample] == [dt.date(2024, 3, 5), dt.date(2024, 3, 6)]
    assert result.sample[0]["bps"] == pytest.approx(-30)
    assert result.sample[1]["missing"] == [7]
    assert not q.q17_replication("NIFTY50", residuals[:1], DAY, 25).failed


def balances(rows: list[tuple[str, float | None, float | None, float | None]]) -> pa.Table:
    return pa.table(
        {
            "filing": [r[0] for r in rows],
            "total_assets": pa.array([r[1] for r in rows], pa.float64()),
            "total_equity": pa.array([r[2] for r in rows], pa.float64()),
            "total_liabilities": pa.array([r[3] for r in rows], pa.float64()),
        }
    )


def test_q19_a_balance_sheet_that_does_not_balance() -> None:
    clean = balances([("A-2024Q4", 1000.0, 400.0, 600.0), ("B-2024Q4", 1000.0, 400.0, 596.0)])
    assert not q.q19_balance_identity(clean, DAY, CONFIG).failed  # 0.4% off is tolerated
    table = balances(
        [
            ("A-2024Q4", 1000.0, 400.0, 600.0),
            ("C-2024Q4", 1000.0, 400.0, 590.0),  # 1% off
            ("D-2024Q4", 1000.0, None, 600.0),
        ]
    )
    result = q.q19_balance_identity(table, DAY, CONFIG)
    assert (result.n_fail, result.n_checked, result.severity) == (1, 2, Severity.WARN)
    assert (result.sample[0]["filing"], result.sample[0]["difference"]) == ("C-2024Q4", 10.0)
    assert result.note == "1 filings with a missing total"
    with pytest.raises(ValueError, match="lacks the columns"):
        q.q19_balance_identity(table.drop_columns(["total_equity"]), DAY, CONFIG)
