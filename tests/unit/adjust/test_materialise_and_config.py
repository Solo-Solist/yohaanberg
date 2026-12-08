from __future__ import annotations

import datetime as dt
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from bt.common.errors import ConfigError
from bt.common.hashing import sha256_file
from bt.data.adjust.config import load_adjustment
from bt.data.adjust.engine import EQ_ADJUSTED_SCHEMA, Mode
from bt.data.adjust.materialise import (
    DerivedFile,
    adjusted_path,
    materialise,
    total_return_path,
)
from bt.data.adjust.returns import TOTAL_RETURN_SCHEMA
from bt.data.corpactions.subject import CaType
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import CONFIG, D, closes, end_of_day, eod, event, row

START, EX = dt.date(2024, 3, 4), dt.date(2024, 3, 5)


def test_release_files_are_written_once_under_the_derived_layout(tmp_path: Path) -> None:
    table = eod([*closes(7, START, ["1000.00", "505.00"]), row(START, 7, "999.00", series="BL")])
    events = [
        event(7, CaType.BONUS, EX, r="0.5", m="2"),
        event(7, CaType.DIVIDEND, EX, r="0.99", cash="10"),
    ]

    def run(root: Path) -> list[DerivedFile]:
        return materialise(
            root,
            "r42",
            table,
            events,
            as_of=EX,
            knowledge_ts=end_of_day(EX),
            price_series=CONFIG.price_series,
            sessions={"NSE": [START, EX]},
        )

    files = run(tmp_path)
    assert [(f.dataset, f.rows) for f in files] == [
        ("eq_adjusted", 3),
        ("eq_adjusted", 3),
        ("total_return", 2),  # the block-deal row is not part of the price history
    ]
    split_only = tmp_path / "derived/eq_adjusted/as_of=20240305/release=r42/split_only.parquet"
    assert adjusted_path(tmp_path, EX, "r42", Mode.SPLIT_ONLY) == split_only
    assert total_return_path(tmp_path, "r42") == (
        tmp_path / "derived/total_return/release=r42/total_return.parquet"
    )
    assert [f.path for f in files] == [
        split_only,
        adjusted_path(tmp_path, EX, "r42", Mode.SPLIT_DIV),
        total_return_path(tmp_path, "r42"),
    ]
    assert all(f.sha256 == sha256_file(f.path) for f in files)

    adjusted = pq.read_table(split_only)
    assert adjusted.schema.equals(EQ_ADJUSTED_SCHEMA)
    assert adjusted.schema.metadata[b"mode"] == b"SPLIT_ONLY"
    assert adjusted.column("close").to_pylist()[0] == 500.0
    fully = pq.read_table(adjusted_path(tmp_path, EX, "r42", Mode.SPLIT_DIV))
    assert fully.column("close").to_pylist()[0] == pytest.approx(495.0)
    returns = pq.read_table(total_return_path(tmp_path, "r42"))
    assert returns.schema.equals(TOTAL_RETURN_SCHEMA)
    assert returns.column("ret").to_pylist() == [None, pytest.approx((505 * 2 + 10) / 1000 - 1)]
    assert returns.column("stale_days").to_pylist() == [0, 0]

    # Same inputs, another lake: the same bytes.
    other = tmp_path / "other"
    assert [f.sha256 for f in run(other)] == [f.sha256 for f in files]
    with pytest.raises(FileExistsError, match="never rewritten"):
        run(tmp_path)


def test_real_config_file_loads() -> None:
    assert CONFIG.exchange_check.types == (CaType.SPLIT, CaType.CONSOLIDATION, CaType.BONUS)
    assert (CONFIG.exchange_check.tolerance, CONFIG.exchange_check.tick) == (D("0.001"), D("0.05"))
    assert CONFIG.cum_close.max_age_days == 10
    assert CONFIG.price_series == {"NSE": ("EQ", "BE", "BZ", "SM", "ST", "SZ")}
    assert CONFIG.exchange_priority == ("NSE", "BSE")


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        (
            "types: [SPLIT, CONSOLIDATION, BONUS]",
            "types: [SPLIT, STOCK_SPLIT]",
            "exchange_check.types",
        ),
        (
            "relative_tolerance: 0.001",
            "relative_tolerance: 0.5",
            "exchange_check.relative_tolerance",
        ),
        ("tick_inr: 0.05", "tick_inr: 0", "exchange_check.tick_inr"),
        ("max_age_days: 10", "max_age_days: 0", "cum_close.max_age_days"),
        ("exchange_priority: [NSE, BSE]", "exchange_priority: []", "exchange_priority"),
        ("exchange_priority: [NSE, BSE]", "exchange_priorty: [NSE]", "exchange_priorty"),
    ],
)
def test_bad_config_fails_with_the_field(tmp_path: Path, old: str, new: str, field: str) -> None:
    text = (CONFIG_DIR / "adjustment.yaml").read_text()
    assert old in text
    (tmp_path / "adjustment.yaml").write_text(text.replace(old, new))
    with pytest.raises(ConfigError, match=f"adjustment.yaml: {field}"):
        load_adjustment(tmp_path)
