"""Fill rules of the event engine (P2-05; spec 08 s3.5; pitfalls P3, P10, P11, P16)."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from typing import Any

import pytest

from bt.common.rules import Segment, Side
from bt.costs.model import CostModel
from bt.eval.event.fills import Bar, FillError, FillModel, Liquidity, Order
from tests.conftest import CONFIG_DIR

D = Decimal
DECIDED, NEXT, LATER = dt.date(2026, 4, 6), dt.date(2026, 4, 7), dt.date(2026, 4, 8)
LIQUID = Liquidity(adv_inr=5e8, sigma=0.02, half_spread=0.001)


@pytest.fixture(scope="module")
def cost_model() -> CostModel:
    return CostModel.from_config(CONFIG_DIR)


@pytest.fixture(scope="module")
def model(cost_model: CostModel) -> FillModel:
    return FillModel(cost_model)


def order(side: Side = Side.BUY, quantity: int = 1000, **more: Any) -> Order:
    values: dict[str, Any] = {
        "order_id": "20260406-00001",
        "security_id": 7,
        "side": side,
        "quantity": quantity,
        "style": "VWAP_NEXT",
        "decided_on": DECIDED,
        "eligible_from": NEXT,
    }
    values.update(more)
    return Order(**values)


def bar(**more: Any) -> Bar:
    values: dict[str, Any] = {
        "open": D("498.00"),
        "high": D("510.00"),
        "low": D("495.00"),
        "close": D("505.00"),
        "prev_close": D("500.00"),
        "volume": 1_000_000,
        "vwap": D("502.00"),
    }
    values.update(more)
    return Bar(**values)


def test_a_vwap_order_fills_at_vwap_plus_spread_and_impact_by_hand(
    model: FillModel, cost_model: CostModel
) -> None:
    """1,000 shares at a VWAP of 502: Rs 5,02,000 against Rs 50 crore a day.

    Slip = 0.001 + 1.0 x 0.02 x sqrt(502000 / 5e8) = 0.001 + 0.02 x 0.0316860 = 0.00163372.
    Price = 502 x 1.00163372 = 502.8201..., rounded up to 502.83.
    """
    outcome = model.fill(order(), NEXT, bar(), LIQUID)
    assert (outcome.reason, outcome.remaining) == ("FILLED", 0)
    fill = outcome.fill
    assert fill is not None
    assert (fill.quantity, fill.reference_price, fill.price) == (1000, D("502.00"), D("502.83"))
    assert fill.impact_bps == pytest.approx(16.3372, abs=1e-3)
    assert fill.phase == "CONTINUOUS"
    assert fill.value == D("502830.00")
    exact = cost_model.explicit(NEXT, "NSE", Segment.EQ_DELIVERY, Side.BUY, D("502830.00"))
    assert fill.costs == exact
    assert fill.costs.total > 0  # pitfall P16
    assert fill.impact_bps >= LIQUID.half_spread * 1e4


def test_a_sale_receives_less_and_pays_the_depository_charge_once(model: FillModel) -> None:
    sale = model.fill(order(Side.SELL), NEXT, bar(), LIQUID).fill
    assert sale is not None
    assert sale.price == D("501.17")  # 502 x (1 - 0.00163372) = 501.1798..., rounded down
    assert sale.costs.dp_charges == D("13.00")
    again = model.fill(order(Side.SELL), NEXT, bar(), LIQUID, dp_charged=True).fill
    assert again is not None
    assert again.costs.dp_charges == 0


@pytest.mark.parametrize(
    ("style", "reference", "phase", "multiplier"),
    [("OPEN_NEXT", "498.00", "AUCTION", 1.25), ("CLOSE_NEXT", "505.00", "CLOSE", 1.0)],
)
def test_open_and_close_orders_use_their_own_price(
    model: FillModel, style: str, reference: str, phase: str, multiplier: float
) -> None:
    fill = model.fill(order(style=style), NEXT, bar(), LIQUID).fill
    assert fill is not None
    assert (fill.reference_price, fill.phase) == (D(reference), phase)
    vwap = model.fill(order(), NEXT, bar(), LIQUID).fill
    assert vwap is not None
    assert fill.impact_bps == pytest.approx(vwap.impact_bps * multiplier, rel=0.01)


@pytest.mark.pitfall("P3", catches=True)
def test_an_order_never_fills_on_the_session_it_was_decided_on(model: FillModel) -> None:
    """Pitfall P3."""
    with pytest.raises(FillError, match="execution is on a later session"):
        order(eligible_from=DECIDED)
    with pytest.raises(FillError, match="not eligible before 2026-04-08"):
        model.fill(order(eligible_from=LATER), NEXT, bar(), LIQUID)
    assert model.fill(order(eligible_from=LATER), LATER, bar(), LIQUID).reason == "FILLED"


@pytest.mark.pitfall("P10", catches=True)
def test_no_fill_without_trades(model: FillModel) -> None:
    """Pitfall P10."""
    assert model.fill(order(), NEXT, None, LIQUID).reason == "NO_BAR"
    outcome = model.fill(order(), NEXT, bar(volume=0), LIQUID)
    assert (outcome.reason, outcome.fill, outcome.remaining) == ("ZERO_VOLUME", None, 1000)
    assert model.fill(order(), NEXT, bar(vwap=None), LIQUID).reason == "NO_PRICE"


@pytest.mark.pitfall("P11", catches=True)
def test_a_locked_price_fills_nothing_on_the_locked_side(model: FillModel) -> None:
    """Pitfall P11: high = low = close at the upper band, a buy gets nothing."""
    up = bar(open=D("550"), high=D("550"), low=D("550"), close=D("550"), vwap=D("550"))
    assert model.fill(order(Side.BUY), NEXT, up, LIQUID).reason == "LOCKED"
    assert model.fill(order(Side.SELL), NEXT, up, LIQUID).reason == "FILLED"
    down = bar(open=D("450"), high=D("450"), low=D("450"), close=D("450"), vwap=D("450"))
    assert model.fill(order(Side.SELL), NEXT, down, LIQUID).reason == "LOCKED"
    assert model.fill(order(Side.BUY), NEXT, down, LIQUID).reason == "FILLED"


def test_a_close_on_the_band_after_trading_fills_only_the_configured_fraction(
    model: FillModel, cost_model: CostModel
) -> None:
    band = (D("450.00"), D("550.00"))
    at_upper = bar(high=D("550"), close=D("550"), band=band)
    assert model.fill(order(Side.BUY), NEXT, at_upper, LIQUID).reason == "LOCKED"
    assert model.fill(order(Side.SELL), NEXT, at_upper, LIQUID).reason == "FILLED"
    lenient = FillModel(cost_model, lock_fill_fraction=0.25)
    outcome = lenient.fill(order(Side.BUY, 50_000), NEXT, at_upper, LIQUID)
    assert outcome.fill is not None
    assert (outcome.reason, outcome.fill.quantity) == ("PARTIAL", 12_500)  # 5% x 25% x volume
    inside = bar(band=band)
    assert model.fill(order(Side.BUY), NEXT, inside, LIQUID).reason == "FILLED"


@pytest.mark.pitfall("P27")
def test_the_fill_is_capped_by_participation_and_the_rest_remains(model: FillModel) -> None:
    outcome = model.fill(order(quantity=80_000), NEXT, bar(), LIQUID)
    assert outcome.fill is not None
    assert (outcome.reason, outcome.fill.quantity, outcome.remaining) == ("PARTIAL", 50_000, 30_000)
    wide = model.fill(order(quantity=80_000, max_participation=0.1), NEXT, bar(), LIQUID)
    assert wide.reason == "FILLED"
    thin = model.fill(order(), NEXT, bar(volume=10), LIQUID)
    assert (thin.reason, thin.remaining) == ("NO_CAPACITY", 1000)
    capped = model.fill(order(), NEXT, bar(), LIQUID, max_quantity=300)
    assert capped.fill is not None
    assert (capped.reason, capped.fill.quantity, capped.remaining) == ("PARTIAL", 300, 700)
    assert model.fill(order(), NEXT, bar(), LIQUID, max_quantity=0).reason == "NO_CAPACITY"


def test_a_limit_order_fills_at_its_limit_only_if_the_price_went_through(model: FillModel) -> None:
    def limit(side: Side, price: str) -> Order:
        return order(side, style="LIMIT", limit_price=D(price))

    bought = model.fill(limit(Side.BUY, "496.00"), NEXT, bar(), LIQUID)
    assert bought.fill is not None
    assert (bought.fill.price, bought.fill.impact_bps) == (D("496.00"), 0.0)
    assert model.fill(limit(Side.BUY, "495.00"), NEXT, bar(), LIQUID).reason == "LIMIT_NOT_REACHED"
    sold = model.fill(limit(Side.SELL, "509.00"), NEXT, bar(), LIQUID)
    assert sold.fill is not None
    assert sold.fill.price == D("509.00")
    assert model.fill(limit(Side.SELL, "510.00"), NEXT, bar(), LIQUID).reason == "LIMIT_NOT_REACHED"


@pytest.mark.pitfall("P16", catches=True)
def test_no_fill_without_a_liquidity_estimate(model: FillModel) -> None:
    """Pitfall P16: a fill that cannot be costed does not happen."""
    assert model.fill(order(), NEXT, bar(), None).reason == "NO_LIQUIDITY_ESTIMATE"
    unknown = Liquidity(adv_inr=float("nan"), sigma=0.02, half_spread=0.001)
    assert model.fill(order(), NEXT, bar(), unknown).reason == "NO_LIQUIDITY_ESTIMATE"


def test_the_cost_multiplier_scales_the_slip(cost_model: CostModel) -> None:
    double = FillModel(cost_model, cost_multiplier=2.0).fill(order(), NEXT, bar(), LIQUID).fill
    assert double is not None
    assert double.impact_bps == pytest.approx(2 * 16.3372, abs=1e-2)
    assert double.price == D("503.65")  # 502 x 1.00326744 = 503.6402..., rounded up


def test_bad_orders_and_models_are_refused(cost_model: CostModel) -> None:
    with pytest.raises(ValueError, match="positive quantity"):
        order(quantity=0)
    with pytest.raises(ValueError, match="cannot be filled by this engine"):
        order(style="CLOSE_SAME_DIAGNOSTIC")
    with pytest.raises(ValueError, match="only a LIMIT order, has a limit_price"):
        order(limit_price=D("500"))
    with pytest.raises(ValueError, match="only a LIMIT order, has a limit_price"):
        order(style="LIMIT")
    with pytest.raises(ValueError, match="max_participation"):
        order(max_participation=0.0)
    with pytest.raises(ValueError, match="lock_fill_fraction"):
        FillModel(cost_model, lock_fill_fraction=1.5)
    with pytest.raises(ValueError, match="cost_multiplier"):
        FillModel(cost_model, cost_multiplier=-1)
