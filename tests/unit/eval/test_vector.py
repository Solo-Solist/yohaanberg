"""Vectorised engine (P2-04): execution lag, return arithmetic by hand, costs, blocked
trades, delisting, and buy-and-hold parity through corporate actions."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.rules import Segment, Side
from bt.costs.model import CostModel
from bt.data.adjust.prices import PriceBook
from bt.data.adjust.returns import total_returns
from bt.data.corpactions.subject import CaType
from bt.eval.prices import BAR_FIELDS, PriceSet, price_set_from_bars
from bt.eval.vector import BacktestError, VectorCosts, Weights, vector_backtest
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import CONFIG as ADJUSTMENT
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.portal.portal_fixtures import at, make_portal
from tests.unit.quality.dq_fixtures import eq_row, eq_table

NAN = float("nan")
H = "H-TEST-0001"
DAYS = tuple(dt.date(2026, 4, d) for d in (6, 7, 8, 9, 10, 13, 15, 16))  # NSE sessions


@pytest.fixture(scope="module")
def model() -> CostModel:
    return CostModel.from_config(CONFIG_DIR)


def panel(close: Any, **more: Any) -> PriceSet:
    """A price set from nested lists; rows are sessions. Everything traded can trade."""
    closes = np.array(close, dtype=np.float64)
    arrays = {k: np.array(v, dtype=np.float64) for k, v in more.items() if k not in ("ids", "y")}
    for name in ("can_buy", "can_sell"):
        arrays[name] = arrays[name].astype(bool) if name in arrays else np.isfinite(closes)
    if "y" in more:
        arrays["y"] = np.array(more["y"], dtype=np.float64)
    ids = more.get("ids", tuple(range(1, closes.shape[1] + 1)))
    return PriceSet(sessions=DAYS[: len(closes)], ids=tuple(ids), close=closes, **arrays)


def weights(rows: dict[int, list[float]], ids: tuple[int, ...] | None = None) -> Weights:
    """``rows`` maps a session number to the weights decided at its close."""
    width = len(next(iter(rows.values())))
    return Weights(
        decided_on=tuple(DAYS[i] for i in rows),
        ids=ids or tuple(range(1, width + 1)),
        values=np.array(list(rows.values()), dtype=np.float64),
    )


# ------------------------------------------------------------------ arithmetic by hand

CLOSE = [[100.0], [110.0], [121.0], [121.0]]
OPEN = [[100.0], [105.0], [110.0], [121.0]]


def test_half_the_book_bought_at_the_next_open_by_hand() -> None:
    """Decide 50% at the close of day 0; buy at the open of day 1 (105); sell all at the
    open of day 3.

    Day 1: 0.5 bought at 105 is worth 0.5 x 110 / 105 = 0.5238095 at the close;
    NAV = 0.5 + 0.5238095 = 1.0238095.
    Day 2: the position grows by 121 / 110 to 0.5761905; NAV = 1.0761905.
    Day 3: sold at 121, the previous close: NAV unchanged.
    """
    result = vector_backtest(
        weights({0: [0.5], 2: [0.0]}), panel(CLOSE, open=OPEN), hypothesis_id=H, exec_px="open"
    )
    assert result.nav == pytest.approx([1.0, 1.0238095238, 1.0761904762, 1.0761904762])
    assert result.returns_net == pytest.approx([0.0, 0.0238095238, 0.0511627907, 0.0])
    assert result.returns_gross == pytest.approx(result.returns_net)
    assert result.weights[:, 0] == pytest.approx([0.0, 0.5116279070, 0.5353982301, 0.0])
    assert result.turnover == pytest.approx([0.0, 0.5, 0.0, 0.5353982301])
    assert result.diagnostics["trades"] == 2
    assert not result.promotable
    assert result.diagnostics["not_promotable"] == ["no costs"]


def test_execution_at_the_close_earns_nothing_on_the_execution_day() -> None:
    result = vector_backtest(
        weights({0: [1.0]}), panel(CLOSE, open=OPEN), hypothesis_id=H, exec_px="close"
    )
    assert result.returns_net == pytest.approx([0.0, 0.0, 0.1, 0.0])


def test_positions_drift_between_decisions_and_daily_decisions_rebalance() -> None:
    close = [[100.0, 100.0], [100.0, 100.0], [200.0, 100.0], [200.0, 100.0], [200.0, 50.0]]
    once = vector_backtest(weights({0: [0.5, 0.5]}), panel(close), hypothesis_id=H, exec_px="close")
    assert once.weights[2] == pytest.approx([2 / 3, 1 / 3])  # drifted, not traded
    assert once.returns_net == pytest.approx([0.0, 0.0, 0.5, 0.0, -1 / 6])
    assert once.turnover.sum() == pytest.approx(1.0)
    daily = vector_backtest(
        weights({i: [0.5, 0.5] for i in range(4)}), panel(close), hypothesis_id=H, exec_px="close"
    )
    assert daily.weights[2] == pytest.approx([0.5, 0.5])  # traded back at the close of day 2
    assert daily.returns_net == pytest.approx([0.0, 0.0, 0.5, 0.0, -0.25])
    assert daily.turnover[2] == pytest.approx(1 / 3)  # a sixth sold and a sixth bought


def test_a_zero_signal_holds_cash(model: CostModel) -> None:
    """Spec 08 A2: no trades, no costs, NAV moves only by the cash return."""
    prices = liquid(panel(CLOSE, open=OPEN))
    costs = VectorCosts(model, capital_inr=1e7)
    flat = vector_backtest(
        weights({0: [0.0], 1: [0.0]}), prices, hypothesis_id=H, exec_px="open", costs=costs
    )
    assert (flat.returns_net == 0).all()
    assert (flat.nav == 1).all()
    assert flat.diagnostics["trades"] == 0
    assert flat.cost_explicit.sum() == 0
    assert flat.cost_implicit.sum() == 0
    paid = vector_backtest(
        weights({0: [0.0]}),
        prices,
        hypothesis_id=H,
        exec_px="open",
        costs=costs,
        cash_return=np.array([0.0, 0.0002, 0.0002, 0.0002]),
    )
    assert paid.returns_net == pytest.approx([0.0, 0.0002, 0.0002, 0.0002])


def test_a_short_position_loses_when_the_price_rises(model: CostModel) -> None:
    close = [[100.0], [100.0], [110.0]]
    free = vector_backtest(weights({0: [-0.5]}), panel(close), hypothesis_id=H, exec_px="close")
    assert free.returns_net == pytest.approx([0.0, 0.0, -0.05])
    assert free.weights[2, 0] == pytest.approx(-0.55 / 0.95)
    with pytest.raises(BacktestError, match="negative weights need a short_segment"):
        vector_backtest(
            weights({0: [-0.5]}),
            liquid(panel(close)),
            hypothesis_id=H,
            exec_px="close",
            costs=VectorCosts(model, capital_inr=1e7),
        )


# ------------------------------------------------------------------ execution lag (P3)


def random_market(seed: int, sessions: int = 8, names: int = 5) -> tuple[PriceSet, np.ndarray]:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, (sessions, names)), axis=0))
    open_ = close * np.exp(rng.normal(0, 0.005, close.shape))
    raw = rng.random((sessions, names))
    return panel(close, open=open_, vwap=(open_ + close) / 2), raw / raw.sum(axis=1)[:, None]


@pytest.mark.parametrize("exec_px", ["open", "vwap", "close"])
@pytest.mark.parametrize("delay", [1, 2])
@pytest.mark.pitfall("P3")
def test_a_decision_changes_nothing_before_its_execution_session(exec_px: str, delay: int) -> None:
    prices, w = random_market(1)
    base = Weights(DAYS, prices.ids, w)
    for k in range(len(DAYS) - delay):
        changed = w.copy()
        changed[k] = np.roll(changed[k], 1)
        a = vector_backtest(base, prices, hypothesis_id=H, exec_px=exec_px, delay_days=delay)  # type: ignore[arg-type]
        b = vector_backtest(
            Weights(DAYS, prices.ids, changed),
            prices,
            hypothesis_id=H,
            exec_px=exec_px,  # type: ignore[arg-type]
            delay_days=delay,
        )
        first = k + delay
        assert a.returns_net[:first].tobytes() == b.returns_net[:first].tobytes()
        assert a.weights[:first].tobytes() == b.weights[:first].tobytes()
        if exec_px == "close":  # traded at the close: the first different return is a day later
            assert a.returns_net[first] == b.returns_net[first]
            assert not np.array_equal(a.weights[first], b.weights[first])
        else:
            assert a.returns_net[first] != b.returns_net[first]


def test_later_prices_change_nothing_earlier() -> None:
    prices, w = random_market(2)
    base = vector_backtest(Weights(DAYS, prices.ids, w), prices, hypothesis_id=H, exec_px="open")
    for cut in range(1, len(DAYS)):
        noise = np.random.default_rng(cut).random(prices.close.shape) * 500
        later = np.arange(len(DAYS))[:, None] >= cut
        poisoned = replace(
            prices,
            close=np.where(later, noise, prices.close),
            open=np.where(later, noise * 1.01, prices.open),
        )
        run = vector_backtest(
            Weights(DAYS, prices.ids, w), poisoned, hypothesis_id=H, exec_px="open"
        )
        assert run.returns_net[:cut].tobytes() == base.returns_net[:cut].tobytes()


@pytest.mark.pitfall("P3", catches=True)
def test_same_bar_execution_is_only_a_labelled_diagnostic() -> None:
    prices = panel(CLOSE, open=OPEN)
    with pytest.raises(BacktestError, match="allowed only as a labelled diagnostic"):
        vector_backtest(weights({0: [1.0]}), prices, hypothesis_id=H, exec_px="close", delay_days=0)
    with pytest.raises(BacktestError, match="only the close can be the execution price"):
        vector_backtest(
            weights({0: [1.0]}),
            prices,
            hypothesis_id=H,
            exec_px="open",
            delay_days=0,
            diagnostic=True,
        )
    same = vector_backtest(
        weights({0: [1.0]}), prices, hypothesis_id=H, exec_px="close", delay_days=0, diagnostic=True
    )
    assert same.returns_net == pytest.approx([0.0, 0.1, 0.1, 0.0])
    assert same.diagnostics["style"] == "CLOSE_SAME_DIAGNOSTIC"
    assert same.diagnostics["not_promotable"] == ["no costs", "same-bar execution"]
    assert not same.promotable


def test_a_decision_too_late_to_execute_is_dropped_and_counted() -> None:
    result = vector_backtest(
        weights({0: [0.5], 3: [1.0]}), panel(CLOSE), hypothesis_id=H, exec_px="close"
    )
    assert result.diagnostics["decisions"] == 2
    assert result.diagnostics["decisions_dropped"] == 1
    assert result.weights[3, 0] == pytest.approx(result.weights[2, 0])


# ------------------------------------------------------------------ blocked trades


@pytest.mark.pitfall("P11")
def test_a_name_that_cannot_be_bought_keeps_its_position_and_the_gap_is_reported() -> None:
    """Pitfall P11: locked at the upper band on the execution day, the buy does not fill."""
    close = [[100.0, 50.0], [120.0, 50.0], [144.0, 50.0]]
    locked = panel(close, can_buy=[[1, 1], [0, 1], [1, 1]])
    result = vector_backtest(weights({0: [0.6, 0.4]}), locked, hypothesis_id=H, exec_px="close")
    assert result.weights[1] == pytest.approx([0.0, 0.4])
    assert result.unfilled == pytest.approx([0.0, 0.6, 0.0])
    assert result.returns_net == pytest.approx([0.0, 0.0, 0.0])
    assert result.diagnostics["blocked"] == 1
    assert result.diagnostics["trades"] == 1


def test_a_name_that_cannot_be_sold_stays_in_the_book() -> None:
    close = [[100.0], [100.0], [90.0], [81.0]]
    stuck = panel(close, can_sell=[[1], [1], [0], [1]])
    result = vector_backtest(weights({0: [1.0], 1: [0.0]}), stuck, hypothesis_id=H, exec_px="close")
    assert result.weights[:, 0] == pytest.approx([0.0, 1.0, 1.0, 1.0])
    assert result.returns_net == pytest.approx([0.0, 0.0, -0.1, -0.1])
    assert result.unfilled[2] == pytest.approx(1.0)


@pytest.mark.pitfall("P10")
def test_a_session_without_a_bar_trades_nothing_and_marks_the_position_stale() -> None:
    close = [[100.0, 10.0], [100.0, 10.0], [NAN, 10.0], [NAN, 10.0], [130.0, 10.0]]
    prices = panel(close)
    result = vector_backtest(
        weights({0: [1.0, 0.0], 1: [0.0, 1.0]}), prices, hypothesis_id=H, exec_px="close"
    )
    assert result.returns_net == pytest.approx([0.0, 0.0, 0.0, 0.0, 0.3])
    assert result.weights[2] == pytest.approx([1.0, 0.0])  # the switch could not be done
    assert result.diagnostics["blocked"] == 1  # the sale
    assert result.diagnostics["cash_limited"] == 1  # so the purchase it would have paid shrank
    assert result.unfilled[2] == pytest.approx(2.0)
    assert (result.weights.sum(axis=1) <= 1 + 1e-12).all()
    assert result.diagnostics["stale_position_days"] == 2


def test_a_blocked_sale_cuts_purchases_pro_rata_instead_of_borrowing() -> None:
    """Sell A (40%) to buy B and C; A cannot be sold. The 40% that was to come from A is
    taken out of the two purchases in proportion: B gets 0.3 - 0.4 x 0.3 / 0.5 = 0.06 and
    C gets 0.2 - 0.4 x 0.2 / 0.5 = 0.04, both paid from the 10% of cash."""
    flat = [[10.0, 10.0, 10.0]] * 4
    prices = panel(flat, can_sell=[[1, 1, 1], [1, 1, 1], [0, 1, 1], [1, 1, 1]])
    result = vector_backtest(
        weights({0: [0.4, 0.3, 0.2], 1: [0.0, 0.6, 0.4]}), prices, hypothesis_id=H, exec_px="close"
    )
    assert result.weights[1] == pytest.approx([0.4, 0.3, 0.2])
    assert result.weights[2] == pytest.approx([0.4, 0.36, 0.24])
    assert result.unfilled[2] == pytest.approx(0.4 + 0.24 + 0.16)
    assert result.diagnostics["cash_limited"] == 1


def test_execution_needs_the_price_it_was_asked_to_use() -> None:
    with pytest.raises(ValueError, match="no 'vwap' prices"):
        vector_backtest(weights({0: [1.0]}), panel(CLOSE, open=OPEN), hypothesis_id=H)
    empty = panel(CLOSE, vwap=[[NAN]] * 4)
    result = vector_backtest(weights({0: [1.0]}), empty, hypothesis_id=H)
    assert result.diagnostics["blocked"] == 1
    assert result.diagnostics["trades"] == 0


# ------------------------------------------------------------------ delisting (P5)


@pytest.mark.pitfall("P5")
def test_a_holding_is_turned_into_cash_at_its_delisting_return() -> None:
    close = [[100.0, 10.0], [100.0, 10.0], [80.0, 10.0], [NAN, 10.0], [NAN, 11.0]]
    terminal = [[NAN, NAN], [NAN, NAN], [-0.55, NAN], [NAN, NAN], [NAN, NAN]]
    prices = panel(close, terminal_return=terminal)
    result = vector_backtest(weights({0: [0.5, 0.5]}), prices, hypothesis_id=H, exec_px="close")
    # Day 2: 0.5 falls to 0.4, then pays 45% of that: 0.18 in cash. NAV = 0.5 + 0.18.
    assert result.nav == pytest.approx([1.0, 1.0, 0.68, 0.68, 0.73])
    assert result.weights[2] == pytest.approx([0.0, 0.5 / 0.68])
    assert result.diagnostics["terminal_events"] == 1
    assert result.diagnostics["stale_position_days"] == 0
    silent = vector_backtest(
        weights({0: [0.5, 0.5]}), panel(close), hypothesis_id=H, exec_px="close"
    )
    assert silent.diagnostics["stale_position_days"] == 2  # without the record it is flagged


# ------------------------------------------------------------------ costs


def liquid(
    prices: PriceSet, adv: float = 5e8, sigma: float = 0.02, half: float = 0.001
) -> PriceSet:
    shape = prices.close.shape
    return replace(
        prices,
        adv_inr=np.full(shape, adv),
        sigma=np.full(shape, sigma),
        half_spread=np.full(shape, half),
        y=np.ones(shape[1]),
    )


def test_costs_of_a_purchase_and_a_sale_by_hand(model: CostModel) -> None:
    """Rs 1 crore book, 50% bought on 2026-04-07 and sold on 2026-04-09, at the close.

    Purchase of Rs 50,00,000: explicit cost from the cost model's contract note;
    implicit = 0.5 x (0.001 + 1.0 x 0.02 x sqrt(50,00,000 / 50,00,00,000)) = 0.5 x 0.003.
    """
    close = [[100.0], [100.0], [100.0], [100.0]]
    prices = liquid(panel(close))
    costs = VectorCosts(model, capital_inr=1e7)
    result = vector_backtest(
        weights({0: [0.5], 2: [0.0]}), prices, hypothesis_id=H, exec_px="close", costs=costs
    )
    bought = model.explicit(DAYS[1], "NSE", Segment.EQ_DELIVERY, Side.BUY, Decimal(5_000_000))
    assert result.cost_explicit[1] == pytest.approx(float(bought.total) / 1e7, rel=1e-12)
    assert result.cost_implicit[1] == pytest.approx(0.5 * 0.003, rel=1e-12)
    nav1 = 1 - float(bought.total) / 1e7 - 0.0015
    assert result.nav[1] == pytest.approx(nav1, rel=1e-12)
    assert result.returns_gross[1] == pytest.approx(0.0, abs=1e-15)
    # The sale: the position is still 0.5 (flat price) but NAV is lower.
    sold = model.explicit(DAYS[3], "NSE", Segment.EQ_DELIVERY, Side.SELL, Decimal(5_000_000))
    assert sold.dp_charges > 0
    assert result.cost_explicit[3] * nav1 == pytest.approx(float(sold.total) / 1e7, rel=1e-9)
    assert result.cost_implicit[3] * nav1 == pytest.approx(0.0015, rel=1e-12)
    assert result.nav[3] == pytest.approx(nav1 - float(sold.total) / 1e7 - 0.0015, rel=1e-12)
    assert result.promotable
    assert result.diagnostics["max_participation"] == pytest.approx(0.01)
    assert result.diagnostics["trades_over_participation_flag"] == 0
    assert (result.returns_net <= result.returns_gross).all()


def test_the_cost_multiplier_scales_every_cost(model: CostModel) -> None:
    prices = liquid(panel([[100.0], [100.0], [100.0]]))
    runs = [
        vector_backtest(
            weights({0: [0.5]}),
            prices,
            hypothesis_id=H,
            exec_px="close",
            costs=VectorCosts(model, capital_inr=1e7, multiplier=m),
        )
        for m in (1.0, 2.0, 0.0)
    ]
    assert runs[1].cost_explicit[1] == pytest.approx(2 * runs[0].cost_explicit[1])
    assert runs[1].cost_implicit[1] == pytest.approx(2 * runs[0].cost_implicit[1])
    assert runs[2].nav[-1] == 1.0


def test_an_opening_auction_fill_costs_a_quarter_more_than_a_vwap_fill(model: CostModel) -> None:
    flat = [[100.0], [100.0], [100.0]]
    prices = liquid(panel(flat, open=flat, vwap=flat))
    costs = VectorCosts(model, capital_inr=1e7)
    run = {
        px: vector_backtest(weights({0: [0.5]}), prices, hypothesis_id=H, exec_px=px, costs=costs)  # type: ignore[arg-type]
        for px in ("open", "vwap")
    }
    assert run["open"].cost_implicit[1] == pytest.approx(1.25 * run["vwap"].cost_implicit[1])
    assert run["open"].cost_explicit[1] == run["vwap"].cost_explicit[1]


def test_a_small_book_pays_relatively_more_and_a_large_one_moves_the_price(
    model: CostModel,
) -> None:
    prices = liquid(panel([[100.0], [100.0], [100.0], [100.0]]))
    w = weights({0: [1.0], 1: [0.0]})

    def drag(capital: float) -> tuple[float, float, Any]:
        r = vector_backtest(
            w,
            prices,
            hypothesis_id=H,
            exec_px="close",
            costs=VectorCosts(model, capital_inr=capital),
        )
        return float(r.cost_explicit.sum()), float(r.cost_implicit.sum()), r.diagnostics

    small, medium, large = drag(2e4), drag(1e7), drag(1e9)
    assert small[0] > medium[0]  # the depository charge is fixed in rupees
    assert large[1] > 3 * medium[1]  # impact grows with size
    assert large[2]["max_participation"] == pytest.approx(2.0, rel=0.05)
    assert large[2]["trades_over_participation_flag"] == 2


@pytest.mark.pitfall("P16")
def test_a_trade_that_cannot_be_costed_is_not_done(model: CostModel) -> None:
    """Pitfall P16: no fill without a cost. A newly listed name has no liquidity history."""
    close = [[100.0, 100.0], [100.0, 100.0], [110.0, 110.0]]
    prices = liquid(panel(close))
    assert prices.adv_inr is not None
    adv = prices.adv_inr.copy()
    adv[1, 0] = NAN
    result = vector_backtest(
        weights({0: [0.5, 0.5]}),
        replace(prices, adv_inr=adv),
        hypothesis_id=H,
        exec_px="close",
        costs=VectorCosts(model, capital_inr=1e7),
    )
    assert result.weights[1, 0] == 0.0
    assert result.diagnostics["uncosted"] == 1
    assert result.unfilled[1] == pytest.approx(0.5)
    with pytest.raises(BacktestError, match="the price set has no adv_inr"):
        vector_backtest(
            weights({0: [0.5, 0.5]}),
            panel(close),
            hypothesis_id=H,
            exec_px="close",
            costs=VectorCosts(model, capital_inr=1e7),
        )


def test_short_legs_are_costed_in_their_own_segment(model: CostModel) -> None:
    prices = liquid(panel([[100.0, 100.0], [100.0, 100.0], [100.0, 100.0]]))
    costs = VectorCosts(model, capital_inr=1e7, short_segment=Segment.FUT)
    result = vector_backtest(
        weights({0: [0.5, -0.5]}), prices, hypothesis_id=H, exec_px="close", costs=costs
    )
    long_leg = model.explicit(DAYS[1], "NSE", Segment.EQ_DELIVERY, Side.BUY, Decimal(5_000_000))
    short_leg = model.explicit(DAYS[1], "NSE", Segment.FUT, Side.SELL, Decimal(5_000_000))
    expected = float(long_leg.total + short_leg.total) / 1e7
    assert result.cost_explicit[1] == pytest.approx(expected, rel=1e-12)
    assert result.weights[1].sum() == pytest.approx(0.0, abs=1e-3)


# ------------------------------------------------------------------ refusals and identity


def test_bad_runs_are_refused(model: CostModel) -> None:
    prices = panel(CLOSE, open=OPEN)
    with pytest.raises(BacktestError, match="needs a hypothesis_id"):
        vector_backtest(weights({0: [0.5]}), prices, hypothesis_id=" ", exec_px="open")
    with pytest.raises(BacktestError, match=r"above max_gross = 1\.0"):
        vector_backtest(weights({0: [1.2]}), prices, hypothesis_id=H, exec_px="open")
    assert vector_backtest(
        weights({0: [1.2]}), prices, hypothesis_id=H, exec_px="open", max_gross=1.5
    ).weights[1, 0] == pytest.approx(1.2 * 110 / 105 / (1 + 1.2 * 5 / 105))
    with pytest.raises(ValueError, match="does not hold: \\[9\\]"):
        vector_backtest(weights({0: [0.5]}, ids=(9,)), prices, hypothesis_id=H, exec_px="open")
    with pytest.raises(ValueError, match="not sessions of the price set"):
        vector_backtest(
            Weights((dt.date(2026, 4, 11),), (1,), np.array([[0.5]])),
            prices,
            hypothesis_id=H,
            exec_px="open",
        )
    with pytest.raises(ValueError, match="delay_days must not be negative"):
        vector_backtest(weights({0: [0.5]}), prices, hypothesis_id=H, exec_px="open", delay_days=-1)
    with pytest.raises(ValueError, match="exec_px must be one of"):
        vector_backtest(weights({0: [0.5]}), prices, hypothesis_id=H, exec_px="last")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cash_return has shape"):
        vector_backtest(
            weights({0: [0.5]}), prices, hypothesis_id=H, exec_px="open", cash_return=np.zeros(2)
        )
    with pytest.raises(ValueError, match="weights must be finite"):
        weights({0: [NAN]})
    with pytest.raises(ValueError, match="weights have shape"):
        Weights(DAYS[:2], (1,), np.zeros((1, 1)))
    with pytest.raises(ValueError, match="strictly ascending"):
        Weights((DAYS[1], DAYS[0]), (1,), np.zeros((2, 1)))
    with pytest.raises(ValueError, match="unique"):
        Weights(DAYS[:1], (1, 1), np.zeros((1, 2)))
    with pytest.raises(ValueError, match="capital_inr must be positive"):
        VectorCosts(model, capital_inr=0)
    with pytest.raises(ValueError, match="multiplier must not be negative"):
        VectorCosts(model, capital_inr=1e7, multiplier=-1)


def test_a_book_that_loses_everything_stops_the_run() -> None:
    close = [[100.0], [100.0], [250.0]]
    with pytest.raises(BacktestError, match="NAV is not positive on 2026-04-08"):
        vector_backtest(weights({0: [-1.0]}), panel(close), hypothesis_id=H, exec_px="close")


def test_the_same_run_has_the_same_hash_and_any_change_another(model: CostModel) -> None:
    """Spec 08 A1."""
    prices, w = random_market(4)
    prices = liquid(prices)
    base = Weights(DAYS, prices.ids, w)
    costs = VectorCosts(model, capital_inr=1e7)

    def run(**changes: Any) -> str:
        options: dict[str, Any] = {"hypothesis_id": H, "exec_px": "open", "costs": costs}
        options.update(changes)
        return vector_backtest(base, prices, **options).result_hash

    assert run() == run()
    assert len(run()) == 64
    others = [
        run(hypothesis_id="H-TEST-0002"),
        run(exec_px="close"),
        run(delay_days=2),
        run(costs=VectorCosts(model, capital_inr=2e7)),
        run(costs=None),
        run(data_snapshot_id="release-00000002:abc"),
    ]
    assert len({run(), *others}) == 7


def test_the_daily_table_has_one_row_per_session() -> None:
    result = vector_backtest(
        weights({0: [0.5]}), panel(CLOSE, open=OPEN), hypothesis_id=H, exec_px="open"
    )
    table = result.to_table()
    assert table.schema.names == [
        "trade_date",
        "return_net",
        "return_gross",
        "nav",
        "turnover",
        "cost_explicit",
        "cost_implicit",
        "unfilled",
    ]
    assert table.column("trade_date").to_pylist() == list(DAYS[:4])
    assert table.column("nav").to_pylist() == pytest.approx(result.nav.tolist())


# ------------------------------------------------------------------ parity (P9, P26)


@pytest.mark.pitfall("P9")
def test_buy_and_hold_through_a_split_a_bonus_and_a_dividend_matches_the_returns_engine(
    nse: TradingCalendar,
) -> None:
    """The vectorised engine holds adjusted prices; the P1 returns engine holds raw prices
    and applies each corporate action as an event with the dividend as cash. Daily
    returns must agree within 1 bp and the total within 10 bps (spec 08 P9, P26, A3)."""
    rng = np.random.default_rng(9)
    sessions = nse.sessions_in_range(dt.date(2023, 1, 2), dt.date(2024, 12, 31))
    split, bonus, dividend = sessions[120], sessions[260], sessions[380]
    level, rows, previous = 2400.0, [], None
    cum_close = Decimal(0)
    for day in sessions:
        level *= float(np.exp(rng.normal(0.0003, 0.012)))
        if day == split:
            level /= 5
        if day == bonus:
            level /= 2
        if day == dividend:
            cum_close = Decimal(previous)
            level -= 3.0
        close = f"{level:.2f}"
        rows.append(eq_row(day, 1, close, previous, volume=100_000))
        previous = close
    events = [
        event(1, CaType.SPLIT, split, r="0.2", m="5"),
        event(1, CaType.BONUS, bonus, r="0.5", m="2"),
        event(1, CaType.DIVIDEND, dividend, r=(cum_close - 3) / cum_close, cash="3.00"),
    ]
    portal = make_portal(nse, rows, corporate_actions=events, members={})
    fields = [name for name in BAR_FIELDS if name != "vwap"]
    bars = portal.at(at(sessions[-1])).bars([1], fields, len(sessions))
    prices = price_set_from_bars(bars, sessions)
    result = vector_backtest(
        Weights((sessions[0],), (1,), np.array([[1.0]])), prices, hypothesis_id=H, exec_px="close"
    )
    book = PriceBook.from_table(eq_table(rows), series=ADJUSTMENT.price_series)
    reference = [row.ret for row in total_returns(book, events).rows]
    assert reference[0] is None
    ours, theirs = result.returns_net[2:], np.array(reference[2:], dtype=np.float64)
    assert np.abs(ours - theirs).max() < 1e-4
    for day in (split, bonus):
        i = sessions.index(day)
        assert result.returns_net[i] == pytest.approx(reference[i], abs=1e-12)
        assert abs(result.returns_net[i]) < 0.05  # not the -80% or -50% of the raw price
    total_ours = float(np.prod(1 + ours))
    total_theirs = float(np.prod(1 + theirs))
    assert abs(total_ours / total_theirs - 1) < 1e-3
    assert result.diagnostics["stale_position_days"] == 0
