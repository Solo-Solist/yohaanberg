"""The engine's price panel (P2-04): pivoting bars, trade blocks, and liquidity inputs
that use earlier sessions only."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import numpy as np
import pyarrow as pa
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.rules import MarketRules
from bt.common.rules.models import TickKind
from bt.costs.model import CostModel
from bt.data.corpactions.subject import CaType
from bt.eval.prices import (
    BAR_FIELDS,
    PriceSet,
    forward_fill,
    previous_month_last,
    price_set_from_bars,
    rolling_before,
    tick_sizes,
)
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.portal.portal_fixtures import at, make_portal
from tests.unit.quality.dq_fixtures import eq_row

NAN = float("nan")
FIELDS = [name for name in BAR_FIELDS if name != "vwap"]


@pytest.fixture(scope="module")
def rules() -> MarketRules:
    return MarketRules.from_config(CONFIG_DIR)


@pytest.fixture(scope="module")
def model(rules: MarketRules) -> CostModel:
    return CostModel.from_config(CONFIG_DIR, rules)


def test_forward_fill_takes_the_last_earlier_value() -> None:
    values = np.array([[NAN, 1.0], [2.0, NAN], [NAN, NAN], [4.0, 5.0]])
    filled = forward_fill(values)
    assert np.isnan(filled[0, 0])
    assert filled[1:, 0].tolist() == [2.0, 2.0, 4.0]
    assert filled[:, 1].tolist() == [1.0, 1.0, 1.0, 5.0]


def test_rolling_statistics_use_only_earlier_sessions() -> None:
    values = np.array([[1.0], [2.0], [3.0], [4.0], [NAN], [6.0]])
    mean = rolling_before(values, 3, np.nanmean, 2)[:, 0]
    assert np.isnan(mean[:2]).all()  # none, then one earlier value
    assert mean[2:].tolist() == [1.5, 2.0, 3.0, 3.5]
    for i in range(len(values)):
        poisoned = values.copy()
        poisoned[i:] = 1e9
        again = rolling_before(poisoned, 3, np.nanmean, 2)[:, 0]
        np.testing.assert_array_equal(again[: i + 1], mean[: i + 1])
    with pytest.raises(ValueError, match="need window >= 1"):
        rolling_before(values, 3, np.nanmean, 4)


def test_rolling_statistics_in_blocks_equal_the_plain_loop() -> None:
    rng = np.random.default_rng(0)
    values = rng.normal(size=(700, 3))  # more sessions than one block
    values[rng.random(values.shape) < 0.1] = NAN
    got = rolling_before(values, 20, np.nanstd, 10, ddof=1)
    for i in (0, 9, 10, 255, 256, 257, 699):
        for j in range(3):
            window = values[max(i - 20, 0) : i, j]
            window = window[np.isfinite(window)]
            if len(window) < 10:
                assert np.isnan(got[i, j])
            else:
                assert got[i, j] == pytest.approx(np.std(window, ddof=1))


def test_previous_month_last_value() -> None:
    days = [dt.date(2024, 5, 30), dt.date(2024, 5, 31), dt.date(2024, 6, 3), dt.date(2024, 7, 1)]
    values = np.array([[10.0, 1.0], [11.0, NAN], [12.0, 3.0], [13.0, 4.0]])
    got = previous_month_last(values, days)
    assert np.isnan(got[:2]).all()
    assert got[2].tolist() == [11.0, 1.0]  # May's last value; a missing one is carried
    assert got[3].tolist() == [12.0, 3.0]


def test_tick_sizes_follow_the_dated_regimes(rules: MarketRules) -> None:
    days = [
        dt.date(2024, 5, 31),
        dt.date(2024, 6, 7),
        dt.date(2024, 6, 10),
        dt.date(2025, 3, 28),
        dt.date(2025, 4, 15),
    ]
    raw_close = np.tile([100.0, 600.0, 3000.0], (len(days), 1))
    ticks = tick_sizes(rules, days, raw_close, TickKind.CASH)
    assert ticks.tolist() == [
        [0.05, 0.05, 0.05],
        [0.05, 0.05, 0.05],
        [0.01, 0.05, 0.05],  # 2024-06-10: one paisa below Rs 250
        [0.01, 0.05, 0.05],
        [0.01, 0.05, 0.10],  # 2025-04-15: price slabs
    ]
    for i, day in enumerate(days[2:], start=2):
        for j, price in enumerate(("100", "600", "3000")):
            exact = rules.tick_size(TickKind.CASH, day, Decimal(price)).value
            assert ticks[i, j] == float(exact)


# ------------------------------------------------------------------ building from bars


def market(nse: TradingCalendar, sessions: int = 40) -> tuple[list[dt.date], list[dict[str, Any]]]:
    days = nse.sessions_in_range(dt.date(2024, 1, 1), dt.date(2024, 12, 31))[:sessions]
    rng = np.random.default_rng(1)
    rows: list[dict[str, Any]] = []
    for security_id, level in ((1, 180.0), (2, 1500.0)):
        previous = None
        for n, day in enumerate(days):
            level *= float(np.exp(rng.normal(0, 0.015)))
            if security_id == 2 and n == 25:
                level /= 2  # bonus 1:1
            close = f"{level:.2f}"
            rows.append(eq_row(day, security_id, close, previous, volume=10_000 + 100 * n))
            previous = close
    return days, rows


def bars_of(nse: TradingCalendar, days: list[dt.date], rows: list[dict[str, Any]]) -> pa.Table:
    bonus = event(2, CaType.BONUS, days[25], r="0.5", m="2")
    portal = make_portal(nse, rows, corporate_actions=[bonus], members={})
    return portal.at(at(days[-1])).bars([1, 2, 3], FIELDS, len(days))


def test_bars_become_a_panel_with_blocks(nse: TradingCalendar) -> None:
    days, rows = market(nse)
    rows = [r for r in rows if not (r["security_id"] == 1 and r["trade_date"] == days[5])]
    for row in rows:
        if row["security_id"] == 1:
            if row["trade_date"] == days[10]:  # locked up: one price, above the previous close
                row.update(open=row["close"], high=row["close"], low=row["close"])
                row["prev_close"] = row["close"] - 5
            if row["trade_date"] == days[11]:  # locked down
                row.update(open=row["close"], high=row["close"], low=row["close"])
                row["prev_close"] = row["close"] + 5
            if row["trade_date"] == days[12]:
                row["volume"] = 0
    prices = price_set_from_bars(bars_of(nse, days, rows), days)
    assert prices.ids == (1, 2)
    assert prices.shape == (40, 2)
    assert np.isnan(prices.close[5, 0])
    assert not prices.can_buy[5, 0]
    assert not prices.can_sell[5, 0]
    assert (prices.can_buy[10, 0], prices.can_sell[10, 0]) == (False, True)
    assert (prices.can_buy[11, 0], prices.can_sell[11, 0]) == (True, False)
    assert (prices.can_buy[12, 0], prices.can_sell[12, 0]) == (False, False)
    assert prices.can_buy[:, 1].all()
    assert prices.can_sell[:, 1].all()
    assert prices.open is not None
    assert prices.vwap is None
    assert not prices.has_cost_inputs
    assert "one-price sessions" in prices.notes[0]
    # Adjusted closes: no halving on the bonus date.
    assert abs(prices.close[25, 1] / prices.close[24, 1] - 1) < 0.06
    with pytest.raises(ValueError, match="no 'vwap' prices"):
        prices.execution_prices("vwap")


def test_liquidity_inputs_by_hand_and_known_before_the_session(
    nse: TradingCalendar, model: CostModel, rules: MarketRules
) -> None:
    days, rows = market(nse)
    prices = price_set_from_bars(bars_of(nse, days, rows), days, cost_model=model, rules=rules)
    assert prices.has_cost_inputs
    assert prices.adv_inr is not None
    assert prices.sigma is not None
    assert prices.half_spread is not None
    raw = {(r["security_id"], r["trade_date"]): r for r in rows}
    # Session 30 of security 2: the 20 sessions before it straddle the bonus on session 25.
    values = [float(raw[2, d]["close"]) * raw[2, d]["volume"] for d in days[10:30]]
    assert prices.adv_inr[30, 1] == pytest.approx(float(np.median(values)))
    closes = prices.close[9:30, 1]
    assert prices.sigma[30, 1] == pytest.approx(float(np.std(np.diff(np.log(closes)), ddof=1)))
    assert 0.005 < prices.sigma[30, 1] < 0.03  # the bonus is not a 50% move
    assert np.isnan(prices.adv_inr[:10]).all()  # fewer than ten earlier sessions
    assert np.isfinite(prices.adv_inr[10:]).all()
    # Half a tick of Rs 0.01 on a stock below Rs 250 is the floor.
    floor = 0.5 * 0.01 / float(raw[1, days[29]]["close"])
    assert (prices.half_spread[12:, 0] >= floor * 0.9).all()
    assert prices.half_spread[30, 0] >= floor
    assert prices.y is not None
    assert prices.y.tolist() == [1.0, 1.0]

    changed = [dict(r) for r in rows]
    for row in changed:
        if row["trade_date"] == days[30]:
            row.update(close=row["close"] * 3, high=row["high"] * 3, volume=row["volume"] * 50)
    again = price_set_from_bars(bars_of(nse, days, changed), days, cost_model=model, rules=rules)
    assert again.adv_inr is not None
    assert again.sigma is not None
    assert again.half_spread is not None
    for before, after in (
        (prices.adv_inr, again.adv_inr),
        (prices.sigma, again.sigma),
        (prices.half_spread, again.half_spread),
    ):
        np.testing.assert_array_equal(before[:31], after[:31])
        assert not np.array_equal(before[31:], after[31:], equal_nan=True)


def test_buckets_and_delisting_returns_are_placed(
    nse: TradingCalendar, model: CostModel, rules: MarketRules
) -> None:
    days, rows = market(nse)
    prices = price_set_from_bars(
        bars_of(nse, days, rows),
        days,
        cost_model=model,
        rules=rules,
        buckets={1: "NIFTY100"},
        terminal_returns={2: (days[39], -0.55), 77: (days[3], -1.0)},
    )
    assert prices.y is not None
    assert prices.y.tolist() == [0.8, 1.0]
    assert prices.terminal_return is not None
    assert prices.terminal_return[39, 1] == -0.55
    assert np.isnan(prices.terminal_return).sum() == 40 * 2 - 1


def test_bad_inputs_are_refused(nse: TradingCalendar, model: CostModel) -> None:
    days, rows = market(nse, sessions=30)
    bars = bars_of(nse, days, rows)
    with pytest.raises(ValueError, match=r"bars lack the fields \['cpf'\]"):
        price_set_from_bars(bars.drop_columns(["cpf"]), days)
    with pytest.raises(ValueError, match="more than one row for a security and date"):
        price_set_from_bars(pa.concat_tables([bars, bars.slice(0, 1)]), days)
    with pytest.raises(ValueError, match="pass rules with cost_model"):
        price_set_from_bars(bars, days, cost_model=model)
    ok = np.ones((2, 1), dtype=bool)
    close = np.ones((2, 1))
    with pytest.raises(ValueError, match="strictly ascending"):
        PriceSet((days[1], days[0]), (1,), close, ok, ok)
    with pytest.raises(ValueError, match="unique"):
        PriceSet(
            tuple(days[:2]), (1, 1), np.ones((2, 2)), np.ones((2, 2), bool), np.ones((2, 2), bool)
        )
    with pytest.raises(ValueError, match="open has shape"):
        PriceSet(tuple(days[:2]), (1,), close, ok, ok, open=np.ones((3, 1)))
    with pytest.raises(ValueError, match="y has shape"):
        PriceSet(tuple(days[:2]), (1,), close, ok, ok, y=np.ones(2))
    with pytest.raises(ValueError, match="at least one session"):
        PriceSet((), (1,), np.ones((0, 1)), np.ones((0, 1), bool), np.ones((0, 1), bool))
