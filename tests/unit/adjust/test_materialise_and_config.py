from __future__ import annotations

import datetime as dt
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from bt.common.errors import ConfigError
from bt.common.hashing import sha256_file
from bt.data.adjust.config import load_adjustment
from bt.data.adjust.delisting import Delisting, TerminalKind, terminal_events
from bt.data.adjust.engine import EQ_ADJUSTED_SCHEMA, Mode
from bt.data.adjust.materialise import (
    DerivedFile,
    adjusted_path,
    materialise,
    total_return_path,
)
from bt.data.adjust.prices import PriceBook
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
        ("eq_adjusted_split_only", 3),
        ("eq_adjusted_split_div", 3),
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


def test_release_returns_carry_the_delisting_value(tmp_path: Path) -> None:
    table = eod(closes(7, START, ["100.00", "90.00"]))
    book = PriceBook.from_table(table)
    record = Delisting(
        security_id=7,
        kind=TerminalKind.COMP_DELIST,
        effective_date=EX + dt.timedelta(days=30),
        published_at=end_of_day(EX),
        entered_by="analyst",
    )
    report = terminal_events([record], book, CONFIG, data_end=dt.date(2026, 12, 4))
    files = materialise(
        tmp_path,
        "r43",
        table,
        [],
        as_of=EX,
        knowledge_ts=end_of_day(EX),
        terminal=report.events,
        modes=(),
    )
    (only,) = files
    returns = pq.read_table(only.path)
    assert returns.column("delist_return").to_pylist() == [None, -0.55]
    assert returns.column("delist_floor_return").to_pylist() == [None, -1.0]
    assert returns.column("delist_method").to_pylist() == [None, "REPLACEMENT"]


def test_real_config_file_loads() -> None:
    check = CONFIG.exchange_check
    assert check.types == (CaType.SPLIT, CaType.CONSOLIDATION, CaType.BONUS, CaType.RIGHTS)
    assert (check.tolerance, check.tick) == (D("0.001"), D("0.05"))
    assert (check.open_band, check.open_margin, check.unknown_dividend) == (0.21, 0.08, 0.10)
    assert CONFIG.cum_close.max_age_days == 10
    assert CONFIG.price_series == {"NSE": ("EQ", "BE", "BZ", "SM", "ST", "SZ")}
    assert CONFIG.exchange_priority == ("NSE", "BSE")
    assert CONFIG.delisting.decimal("replacement_return") == D("-0.55")
    assert CONFIG.delisting.sensitivity_return == -1.0
    assert CONFIG.delisting.merger_unvalued_return == 0.0


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        (
            "types: [SPLIT, CONSOLIDATION, BONUS, RIGHTS]",
            "types: [SPLIT, STOCK_SPLIT]",
            "exchange_check.types",
        ),
        (
            "relative_tolerance: 0.001",
            "relative_tolerance: 0.5",
            "exchange_check.relative_tolerance",
        ),
        ("tick_inr: 0.05", "tick_inr: 0", "exchange_check.tick_inr"),
        ("open_band: 0.21", "open_band: 0.1", "exchange_check.open_band"),
        ("open_margin: 0.08", "open_margin: 0.3", "exchange_check.open_margin"),
        ("unknown_dividend: 0.10", "unknown_dividend: 0", "exchange_check.unknown_dividend"),
        ("max_age_days: 10", "max_age_days: 0", "cum_close.max_age_days"),
        ("exchange_priority: [NSE, BSE]", "exchange_priority: []", "exchange_priority"),
        ("exchange_priority: [NSE, BSE]", "exchange_priorty: [NSE]", "exchange_priorty"),
        ("replacement_return: -0.55", "replacement_return: 0.55", "delisting.replacement_return"),
        ("replacement_return: -0.55", "replacement_return: -1.5", "delisting.replacement_return"),
        ("presumed_after_days: 180", "presumed_after_days: -1", "delisting.presumed_after_days"),
    ],
)
def test_bad_config_fails_with_the_field(tmp_path: Path, old: str, new: str, field: str) -> None:
    text = (CONFIG_DIR / "adjustment.yaml").read_text()
    assert old in text
    (tmp_path / "adjustment.yaml").write_text(text.replace(old, new))
    with pytest.raises(ConfigError, match=f"adjustment.yaml: {field}"):
        load_adjustment(tmp_path)
