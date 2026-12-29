"""P2-02 acceptance: charges by regime (pitfall P17) and contract notes costed by hand."""

from __future__ import annotations

import datetime as dt
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest
import yaml

from bt.common.config import load_yaml_model
from bt.common.errors import ConfigError, RuleNotCovered
from bt.common.rules import MarketRules, Segment, Side, Status
from bt.costs.config import CostsConfig
from bt.costs.model import CostBreakdown, CostModel, impact_fraction
from tests.conftest import CONFIG_DIR

D = dt.date
ONE_RUPEE = Decimal(1)


@pytest.fixture(scope="module")
def model() -> CostModel:
    return CostModel.from_config(CONFIG_DIR)


def amounts(cost: CostBreakdown) -> dict[str, Decimal]:
    names = (
        "brokerage",
        "stt",
        "exchange_txn",
        "ipft",
        "sebi_fee",
        "stamp_duty",
        "gst",
        "dp_charges",
    )
    return {name: getattr(cost, name) for name in names if getattr(cost, name) != 0}


# ----------------------------------------------------------------- P17: charges regime

P17 = [
    # day, STT on a futures sale of Rs 10,00,000, STT on an option sale of Rs 1,00,000 premium
    (D(2024, 9, 30), "125", "62.5"),  # 0.0125%, 0.0625%
    (D(2024, 10, 1), "200", "100"),  # 0.02%, 0.1%
    (D(2026, 3, 31), "200", "100"),
    (D(2026, 4, 1), "500", "150"),  # 0.05%, 0.15%
]


@pytest.mark.parametrize(("day", "futures_stt", "option_stt"), P17)
@pytest.mark.pitfall("P17")
def test_p17_stt_follows_the_regime_of_the_trade_date(
    model: CostModel, day: dt.date, futures_stt: str, option_stt: str
) -> None:
    futures = model.explicit(day, "NSE", Segment.FUT, Side.SELL, Decimal(1_000_000))
    option = model.explicit(day, "NSE", Segment.OPT, Side.SELL, Decimal(100_000))
    assert futures.stt == Decimal(futures_stt)
    assert option.stt == Decimal(option_stt)
    # Buyers pay no STT on futures or option trades in any regime.
    assert model.explicit(day, "NSE", Segment.FUT, Side.BUY, Decimal(1_000_000)).stt == 0
    assert model.explicit(day, "NSE", Segment.OPT, Side.BUY, Decimal(100_000)).stt == 0


# ------------------------------------------------------------- contract notes, by hand


def test_note_delivery_purchase_2026(model: CostModel) -> None:
    """Buy 100 shares at Rs 1,000 on NSE for delivery, 2026-12-01: value Rs 1,00,000.

    STT 0.1%                         100.00
    NSE charge Rs 3.0699 per lakh      3.0699
    investor-protection levy           0.0001
    SEBI fee Rs 10 per crore           0.10
    stamp duty 0.015% (buyer)         15.00
    GST 18% of 3.17                    0.5706
    brokerage (delivery)               0
                                     118.7406
    """
    cost = model.explicit(D(2026, 12, 1), "NSE", Segment.EQ_DELIVERY, Side.BUY, Decimal(100_000))
    assert amounts(cost) == {
        "stt": Decimal("100"),
        "exchange_txn": Decimal("3.0699"),
        "ipft": Decimal("0.0001"),
        "sebi_fee": Decimal("0.1"),
        "stamp_duty": Decimal("15"),
        "gst": Decimal("0.5706"),
    }
    assert abs(cost.total - Decimal("118.74")) < ONE_RUPEE


def test_note_delivery_sale_2026_carries_the_depository_charge(model: CostModel) -> None:
    """Sell the same 100 shares: no stamp duty, Rs 13 depository charge, GST on it too.

    STT 100.00 + NSE 3.0699 + levy 0.0001 + SEBI 0.10 + depository 13.00
    + GST 18% of (3.17 + 13.00) = 2.9106                                -> 119.0806
    """
    day = D(2026, 12, 1)
    cost = model.explicit(day, "NSE", Segment.EQ_DELIVERY, Side.SELL, Decimal(100_000))
    assert cost.dp_charges == Decimal("13")
    assert cost.gst == Decimal("2.9106")
    assert cost.stamp_duty == 0
    assert cost.total == Decimal("119.0806")
    # A second fill in the same scrip that day is not debited again.
    again = model.explicit(
        day, "NSE", Segment.EQ_DELIVERY, Side.SELL, Decimal(100_000), dp_debits=0
    )
    assert again.total == Decimal("119.0806") - Decimal("13") * Decimal("1.18")


def test_note_futures_sale_across_2024_10_01(model: CostModel) -> None:
    """Sell one Nifty futures lot of 25 at 25,000 (Rs 6,25,000) in one order.

    2024-10-01: STT 0.02% 125.00, NSE Rs 1.73 per lakh 10.8125, levy Rs 10 per crore
    0.625, SEBI 0.625, brokerage min(0.03% = 187.50, Rs 20) = 20.00,
    GST 18% of (20 + 10.8125 + 0.625 + 0.625) = 5.77125                 -> 162.83375
    2024-09-30: STT 0.0125% 78.125, NSE Rs 1.90 per lakh 11.875,
    GST 18% of (20 + 11.875 + 0.625 + 0.625) = 5.9625                   -> 117.2125
    """
    value = Decimal(625_000)
    after = model.explicit(D(2024, 10, 1), "NSE", Segment.FUT, Side.SELL, value)
    before = model.explicit(D(2024, 9, 30), "NSE", Segment.FUT, Side.SELL, value)
    assert after.brokerage == before.brokerage == Decimal("20")
    assert after.total == Decimal("162.83375")
    assert before.total == Decimal("117.2125")
    assert after.status is Status.SECONDARY  # brokerage and GST rows are not primary


def test_note_option_sale_across_2026_04_01(model: CostModel) -> None:
    """Sell one Nifty option lot of 65 at a premium of 150: premium Rs 9,750.

    2026-04-01: STT 0.15% 14.625, NSE Rs 35.5299 per lakh 3.46416525, levy 0.00000975,
    SEBI 0.00975, brokerage flat 20.00, GST 18% of 23.473925 = 4.2253065  -> 42.3242315
    2026-03-31: STT 0.1% 9.75, the rest unchanged                          -> 37.4492315
    """
    premium = Decimal(65 * 150)
    after = model.explicit(D(2026, 4, 1), "NSE", Segment.OPT, Side.SELL, premium)
    before = model.explicit(D(2026, 3, 31), "NSE", Segment.OPT, Side.SELL, premium)
    assert after.total == Decimal("42.3242315")
    assert before.total == Decimal("37.4492315")
    assert after.total - before.total == Decimal("4.875")  # the STT rise alone
    # The buyer pays stamp duty 0.003% instead of STT.
    buyer = model.explicit(D(2026, 4, 1), "NSE", Segment.OPT, Side.BUY, premium)
    assert buyer.stamp_duty == Decimal("0.2925")
    assert buyer.total == after.total - Decimal("14.625") + Decimal("0.2925")


def test_note_intraday_sale_in_two_orders(model: CostModel) -> None:
    """Sell Rs 5,00,000 of shares intraday in two orders, 2026-12-01.

    Brokerage: 0.03% would be 150; the cap is Rs 20 per order, so 40.
    STT 0.025% 125.00, NSE 15.3495, levy 0.0005, SEBI 0.50,
    GST 18% of (40 + 15.85) = 10.053                                      -> 190.903
    """
    day = D(2026, 12, 1)
    cost = model.explicit(day, "NSE", Segment.EQ_INTRADAY, Side.SELL, Decimal(500_000), orders=2)
    assert cost.brokerage == Decimal("40")
    assert cost.total == Decimal("190.903")
    one_order = model.explicit(day, "NSE", Segment.EQ_INTRADAY, Side.SELL, Decimal(500_000))
    assert one_order.brokerage == Decimal("20")
    small = model.explicit(day, "NSE", Segment.EQ_INTRADAY, Side.SELL, Decimal(10_000))
    assert small.brokerage == Decimal("3")  # below the cap: 0.03%
    assert small.dp_charges == 0  # nothing leaves the demat account


@pytest.mark.pitfall("P15")
def test_note_option_exercise_is_taxed_on_intrinsic_value(model: CostModel) -> None:
    """A long Nifty 24,000 call, lot 65, settles at 24,200 on 2026-04-07.

    Intrinsic value 200 x 65 = Rs 13,000; STT 0.15% = 19.50, paid by the holder.
    """
    settlement_value = Decimal(24_200 * 65)
    cost = model.explicit(
        D(2026, 4, 7),
        "NSE",
        Segment.OPT_EXERCISE,
        Side.BUY,
        settlement_value,
        intrinsic_value=Decimal(13_000),
    )
    assert amounts(cost) == {"stt": Decimal("19.5")}
    with pytest.raises(ValueError, match="charged on intrinsic value"):
        model.explicit(D(2026, 4, 7), "NSE", Segment.OPT_EXERCISE, Side.BUY, settlement_value)
    # Until 2019-08-31 the tax was on the whole settlement value: 0.125% of it.
    old = model.explicit(D(2019, 8, 29), "NSE", Segment.OPT_EXERCISE, Side.BUY, Decimal(700_000))
    assert old.stt == Decimal("875")
    assert old.status is Status.UNVERIFIED


def test_note_service_tax_before_gst(model: CostModel) -> None:
    """Futures purchase of Rs 10,00,000 on 2016-06-01: service tax 15%, state stamp stand-in.

    NSE Rs 1.90 per lakh 19.00, levy 0.001, SEBI Rs 15 per crore 1.50, stamp 0.002% 20.00,
    brokerage 20.00, service tax 15% of (20 + 19 + 0.001 + 1.5) = 6.07515  -> 66.57615
    """
    cost = model.explicit(D(2016, 6, 1), "NSE", Segment.FUT, Side.BUY, Decimal(1_000_000))
    assert cost.total == Decimal("66.57615")
    assert cost.status is Status.ASSUMPTION  # the stamp-duty stand-in is the weakest input


def test_physical_delivery_under_a_stock_future(model: CostModel) -> None:
    day = D(2026, 4, 28)
    seller = model.explicit(day, "NSE", Segment.DERIV_PHYSICAL, Side.SELL, Decimal(500_000))
    assert seller.stt == Decimal("500")  # 0.1%, like a delivery trade
    assert seller.brokerage == Decimal("1250")  # 0.25%
    assert seller.dp_charges == Decimal("13")
    buyer = model.explicit(day, "NSE", Segment.DERIV_PHYSICAL, Side.BUY, Decimal(500_000))
    assert (buyer.stamp_duty, buyer.dp_charges) == (Decimal("75"), Decimal(0))
    assert seller.status is Status.UNVERIFIED


# ------------------------------------------------------------------- properties, errors


@pytest.mark.pitfall("P16")
def test_p16_no_trade_is_free(model: CostModel) -> None:
    days = (D(2010, 1, 4), D(2017, 7, 3), D(2020, 7, 1), D(2023, 4, 3), D(2026, 12, 1))
    traded = (Segment.EQ_DELIVERY, Segment.EQ_INTRADAY, Segment.FUT, Segment.OPT)
    for day in days:
        for segment in traded:
            for side in Side:
                cost = model.explicit(day, "NSE", segment, side, Decimal(50_000))
                assert cost.total > 0
                assert cost.rule_ids
                statutory = cost.total - cost.brokerage - cost.dp_charges - cost.gst
                assert statutory > 0  # zero brokerage never means zero cost


def test_breakdowns_add_up(model: CostModel) -> None:
    day = D(2026, 12, 1)
    buy = model.explicit(day, "NSE", Segment.EQ_DELIVERY, Side.BUY, Decimal(100_000))
    sell = model.explicit(day, "NSE", Segment.FUT, Side.SELL, Decimal(625_000))
    both = buy + sell
    assert both.total == buy.total + sell.total
    assert both.stt == buy.stt + sell.stt
    assert set(both.rule_ids) == set(buy.rule_ids) | set(sell.rule_ids)
    assert len(both.rule_ids) == len(set(both.rule_ids))
    assert CostBreakdown().total == 0


def test_bad_inputs_are_refused(model: CostModel) -> None:
    day = D(2026, 12, 1)
    with pytest.raises(ValueError, match="value must be positive"):
        model.explicit(day, "NSE", Segment.FUT, Side.BUY, Decimal(0))
    with pytest.raises(ValueError, match="orders must be at least 1"):
        model.explicit(day, "NSE", Segment.FUT, Side.BUY, Decimal(1), orders=0)
    with pytest.raises(ValueError, match="dp_debits"):
        model.explicit(day, "NSE", Segment.EQ_DELIVERY, Side.SELL, Decimal(1), dp_debits=-1)
    # A venue and date nobody researched is an error, not a cheap trade.
    with pytest.raises(RuleNotCovered):
        model.explicit(D(2020, 1, 2), "BSE", Segment.EQ_DELIVERY, Side.BUY, Decimal(100_000))


def test_explicit_rate_matches_the_round_trips_in_the_spec(model: CostModel) -> None:
    """Spec 07 s2.1: delivery about 22.2 bps and futures about 5.6 bps per round trip."""
    day = D(2026, 12, 1)

    def round_trip_bps(segment: Segment) -> float:
        rate = sum(model.explicit_rate(day, "NSE", segment, side) for side in Side)
        return float(rate) * 1e4

    assert round_trip_bps(Segment.EQ_DELIVERY) == pytest.approx(22.2, abs=0.1)
    assert round_trip_bps(Segment.FUT) == pytest.approx(5.6, abs=0.1)
    # The rate agrees with the rupee amount when nothing is fixed per order or scrip.
    value = Decimal(100_000)
    buy = model.explicit(day, "NSE", Segment.EQ_DELIVERY, Side.BUY, value)
    assert model.explicit_rate(day, "NSE", Segment.EQ_DELIVERY, Side.BUY) * value == buy.total
    with pytest.raises(ValueError, match="intrinsic value"):
        model.explicit_rate(day, "NSE", Segment.OPT_EXERCISE, Side.BUY)


# ---------------------------------------------------------------------------- implicit


def test_square_root_impact_by_hand(model: CostModel) -> None:
    """4% of ADV, 2% daily volatility: sqrt(0.04) = 0.2.

    Other names: 1.0 x 0.02 x 0.2 = 40 bps. Nifty 100: 0.8 x 0.02 x 0.2 = 32 bps.
    """
    other = model.implicit(participation=0.04, sigma=0.02, half_spread=0.0005)
    assert other.impact == pytest.approx(0.0040)
    assert other.half_spread == 0.0005
    assert other.total == pytest.approx(0.0045)
    large = model.implicit(participation=0.04, sigma=0.02, half_spread=0.0005, bucket="NIFTY100")
    assert large.impact == pytest.approx(0.0032)
    unknown = model.implicit(participation=0.04, sigma=0.02, half_spread=0.0005, bucket="SME")
    assert unknown.impact == other.impact  # a bucket not listed uses OTHER


def test_open_auction_fills_cost_a_quarter_more(model: CostModel) -> None:
    kwargs = {"participation": 0.04, "sigma": 0.02, "half_spread": 0.0005}
    vwap = model.implicit(**kwargs)  # type: ignore[arg-type]
    auction = model.implicit(**kwargs, style="OPEN_NEXT")  # type: ignore[arg-type]
    assert auction.total == pytest.approx(1.25 * vwap.total)
    assert model.implicit(**kwargs, style="CLOSE_NEXT").total == vwap.total  # type: ignore[arg-type]


@pytest.mark.pitfall("P16")
def test_impact_is_never_below_the_half_spread(model: CostModel) -> None:
    tiny = model.implicit(participation=0.0, sigma=0.02, half_spread=0.0007)
    assert tiny.impact == 0
    assert tiny.total == 0.0007
    with pytest.raises(ValueError, match="half_spread"):
        model.implicit(participation=0.01, sigma=0.02, half_spread=-0.1)
    with pytest.raises(ValueError, match="negative"):
        model.implicit(participation=-0.01, sigma=0.02, half_spread=0.0)


def test_impact_fraction_works_on_arrays() -> None:
    out = impact_fraction([0.01, 0.04, 0.25], 0.02, [1.0, 0.8, 1.0], 1.5)
    np.testing.assert_allclose(out, [0.002, 0.0032, 0.01])
    alternative = impact_fraction(0.04, 0.02, 1.0, 1.6)
    assert float(alternative) == pytest.approx(0.02 * 0.04**0.6)


def test_half_spread_has_a_floor_of_half_a_tick(model: CostModel) -> None:
    # Rs 100 share, tick 0.01: half a tick is 0.5 bps.
    assert model.half_spread(0.0, price=100.0, tick=0.01) == pytest.approx(0.00005)
    assert model.half_spread(0.0030, price=100.0, tick=0.01) == pytest.approx(0.0015)
    # Rs 1,200 share, tick 0.10: half a tick is 0.42 bps.
    assert model.half_spread(0.00002, price=1200.0, tick=0.10) == pytest.approx(0.05 / 1200)
    with pytest.raises(ValueError, match="no usable spread estimate"):
        model.half_spread(float("nan"), price=100.0, tick=0.01)
    with pytest.raises(ValueError, match="positive"):
        model.half_spread(0.001, price=0.0, tick=0.01)


def test_trade_cost_puts_both_parts_in_rupees(model: CostModel) -> None:
    """Buy 2,000 shares at Rs 500 (Rs 10,00,000) for delivery; ADV 50,000 shares.

    Explicit: 10 x 118.7406 = 1,187.406. Implicit: half-spread 5 bps + impact
    1.0 x 0.02 x sqrt(0.04) = 40 bps -> 45 bps of 10,00,000 = 4,500.00.
    """
    cost = model.trade_cost(
        D(2026, 12, 1),
        "NSE",
        Segment.EQ_DELIVERY,
        Side.BUY,
        quantity=2_000,
        price=Decimal(500),
        adv_quantity=50_000,
        sigma=0.02,
        half_spread=0.0005,
    )
    assert cost.value == Decimal(1_000_000)
    assert cost.explicit.total == Decimal("1187.406")
    assert cost.implicit_inr == Decimal("4500.00")
    assert cost.total_inr == Decimal("5687.406")
    assert cost.total_bps == pytest.approx(56.87406)
    with pytest.raises(ValueError, match="quantity and adv_quantity"):
        model.trade_cost(
            D(2026, 12, 1),
            "NSE",
            Segment.EQ_DELIVERY,
            Side.BUY,
            quantity=0,
            price=Decimal(500),
            adv_quantity=50_000,
            sigma=0.02,
            half_spread=0.0005,
        )


# ------------------------------------------------------------------------------ config


def _costs() -> dict:  # type: ignore[type-arg]
    with (CONFIG_DIR / "costs" / "costs.yaml").open() as fh:
        data = yaml.safe_load(fh)
    assert isinstance(data, dict)
    return data


def _check(tmp_path: Path, data: dict) -> CostsConfig:  # type: ignore[type-arg]
    path = tmp_path / "costs.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    return load_yaml_model(path, CostsConfig)


def test_costs_config_is_checked(tmp_path: Path) -> None:
    assert _check(tmp_path, _costs()).impact.cost_exponent == 1.5

    broken = _costs()
    del broken["brokerage"]["segments"]["OPT"]
    with pytest.raises(ConfigError, match="no brokerage for"):
        _check(tmp_path, broken)

    broken = _costs()
    broken["brokerage"]["segments"]["OPT"]["rate"] = "0.0003"
    with pytest.raises(ConfigError, match="either rate or flat_per_order_inr"):
        _check(tmp_path, broken)

    broken = _costs()
    broken["brokerage"]["segments"]["OPT"]["cap_per_order_inr"] = "20"
    with pytest.raises(ConfigError, match="a flat fee has no cap"):
        _check(tmp_path, broken)

    broken = _costs()
    broken["impact"]["cost_exponent"] = 2.0
    with pytest.raises(ConfigError, match="cost_exponent must be one of"):
        _check(tmp_path, broken)

    broken = _costs()
    del broken["impact"]["y"]["OTHER"]
    with pytest.raises(ConfigError, match="OTHER bucket"):
        _check(tmp_path, broken)

    broken = _costs()
    del broken["impact"]["style_multiplier"]["LIMIT"]
    with pytest.raises(ConfigError, match="no style_multiplier for"):
        _check(tmp_path, broken)

    broken = _costs()
    broken["spread"]["min_pairs"] = 40
    with pytest.raises(ConfigError, match="min_pairs must not exceed"):
        _check(tmp_path, broken)

    broken = _costs()
    broken["dp_charge"]["source"] = "NOWHERE"
    with pytest.raises(ConfigError, match="dp_charge: source 'NOWHERE'"):
        _check(tmp_path, broken)

    broken = _costs()
    broken["dp_charge"]["per_scrip_per_day_inr"] = 13.0
    with pytest.raises(ConfigError, match="write the number as text"):
        _check(tmp_path, broken)


def test_the_model_uses_the_rules_it_is_given() -> None:
    rules = MarketRules.from_config(CONFIG_DIR)
    model = CostModel.from_config(CONFIG_DIR, rules)
    assert model.config.spread.estimator == "TWO_DAY"
    assert model.y("NIFTY100") == 0.8


# ------------------------------------------------------------------ array form


@pytest.mark.parametrize(
    "day", [D(2012, 6, 1), D(2018, 3, 1), D(2024, 9, 30), D(2024, 10, 1), D(2026, 4, 1)]
)
@pytest.mark.parametrize(
    "segment", [Segment.EQ_DELIVERY, Segment.EQ_INTRADAY, Segment.FUT, Segment.OPT]
)
@pytest.mark.parametrize("side", [Side.BUY, Side.SELL])
def test_explicit_terms_agree_with_the_exact_cost_of_one_order(
    model: CostModel, day: dt.date, segment: Segment, side: Side
) -> None:
    terms = model.explicit_terms(day, "NSE", segment, side)
    # Values on both sides of the brokerage cap (Rs 20 at 0.03% is Rs 66,666.67).
    values = ["137.50", "9999.95", "66666.00", "66667.00", "250000.00", "12345678.90"]
    exact = [float(model.explicit(day, "NSE", segment, side, Decimal(v)).total) for v in values]
    got = terms.cost([float(v) for v in values])
    assert got == pytest.approx(exact, rel=1e-12, abs=1e-9)


def test_explicit_terms_charge_nothing_where_nothing_trades(model: CostModel) -> None:
    terms = model.explicit_terms(D(2026, 4, 1), "NSE", Segment.EQ_DELIVERY, Side.SELL)
    assert terms.fixed == pytest.approx(13.0 * 1.18)
    assert terms.cost([0.0, 1000.0])[0] == 0.0
    assert terms.cost([0.0, 1000.0])[1] > terms.fixed
    buy = model.explicit_terms(D(2026, 4, 1), "NSE", Segment.EQ_DELIVERY, Side.BUY)
    assert buy.fixed == 0.0
    with pytest.raises(ValueError, match="must not be negative"):
        terms.cost([-1.0])
    with pytest.raises(ValueError, match="intrinsic value"):
        model.explicit_terms(D(2026, 4, 1), "NSE", Segment.OPT_EXERCISE, Side.BUY)
