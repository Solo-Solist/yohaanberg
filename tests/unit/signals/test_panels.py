"""From a portal view to the panels the signals and the risk model read (P4-03)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pytest

from bt.common.calendars import TradingCalendar
from bt.common.config import ConfigError, UniverseConfig, load_yaml_model
from bt.common.errors import DataNotAvailable
from bt.data.corpactions.subject import CaType
from bt.data.master.identifiers import Attr
from bt.data.master.index_membership import Interval
from bt.factors.price_volume import NO_SECTOR
from bt.signals.panels import (
    Panels,
    RiskFreeConfig,
    SectorsConfig,
    read_panels,
    tradable,
)
from tests.conftest import CONFIG_DIR
from tests.unit.adjust.adjust_fixtures import event
from tests.unit.signals.market_fixtures import CONFIG, LAST, Market, made_up

NAN = float("nan")
NAMES = 24
ROWS = 260


@pytest.fixture
def market(nse: TradingCalendar) -> Market:
    return made_up(nse, rows=ROWS, names=NAMES)


def read(market: Market, row: int = -1, held: tuple[int, ...] = ()) -> Panels:
    return read_panels(market.view(row), CONFIG, held)


# ------------------------------------------------------------------------------ config


def test_the_sectors_are_the_ones_of_nse() -> None:
    config = CONFIG.sectors
    assert (len(config.macro_sectors), len(config.names)) == (12, 22)
    assert config.names[:3] == ("Chemicals", "Construction Materials", "Metals & Mining")
    assert config.macro_of.tolist()[:6] == [0, 0, 0, 0, 1, 1]
    assert config.macro_of[-1] == 11
    # The lists of members write a sector without its commas.
    assert config.codes["oil gas & consumable fuels"] == config.names.index(
        "Oil, Gas & Consumable Fuels"
    )


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("macro_sectors: {A: [X], B: ['x']}\nfinancial: []\n", "a sector is listed twice"),
        ("macro_sectors: {A: [X]}\nfinancial: [Banks]\n", r"no such sector \['Banks'\]"),
        ("macro_sectors: {}\nfinancial: []\n", "macro_sectors"),
    ],
)
def test_a_bad_list_of_sectors_is_refused(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "sectors.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_yaml_model(path, SectorsConfig)


def test_the_rate_of_a_day_is_the_last_one_before_it(tmp_path: Path) -> None:
    path = tmp_path / "risk_free.yaml"
    path.write_text(
        "rates: [{start: 2024-01-03, percent: 6.3}, {start: 2024-02-01, percent: 5.04}]\n",
        encoding="utf-8",
    )
    config = load_yaml_model(path, RiskFreeConfig)
    days = [dt.date(2024, 1, 3), dt.date(2024, 1, 31), dt.date(2024, 2, 1), dt.date(2027, 1, 1)]
    assert config.per_session(days) == pytest.approx([0.00025, 0.00025, 0.0002, 0.0002])
    with pytest.raises(DataNotAvailable, match="no rate for 2024-01-02"):
        config.per_session([dt.date(2024, 1, 2), *days])
    path.write_text(
        "rates: [{start: 2024-01-03, percent: 6.3}, {start: 2024-01-03, percent: 5.0}]\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="in the order of their dates"):
        load_yaml_model(path, RiskFreeConfig)


def test_the_shipped_rates_reach_back_far_enough(nse: TradingCalendar) -> None:
    """The evening run asks for ten years (``history_sessions`` in E2.yaml)."""
    rates = CONFIG.risk_free.rates
    assert rates[0].start < nse.shift(LAST, -2520)
    assert all(3.0 < rate.percent < 7.5 for rate in rates)
    assert CONFIG.risk_free.per_session([LAST]) == pytest.approx([0.061077 / 252])


# ---------------------------------------------------------------------------- universe


def small(**changes: object) -> UniverseConfig:
    rules = {
        "traded_value_median_window_sessions": 3,
        "min_median_traded_value_inr": 100,
        "min_history_sessions": 4,
        "circuit_hit_lookback_sessions": 5,
        "max_circuit_hit_ratio": 0.4,
        **changes,
    }
    config = CONFIG.universe
    return config.model_copy(update={"tradable": config.tradable.model_copy(update=rules)})


def of_one(
    value: list[float],
    at_band: list[float],
    *,
    member: bool = True,
    excluded: list[bool] | None = None,
) -> list[bool]:
    rows = len(value)
    out = tradable(
        np.full((rows, 1), member),
        np.array(excluded or [False] * rows)[:, None],
        np.array(value)[:, None],
        np.array(at_band)[:, None],
        small(),
    )
    return [bool(x) for x in out[:, 0]]


def test_a_share_needs_a_history_of_trades_and_enough_turnover() -> None:
    assert of_one([100] * 6, [0] * 6) == [False] * 3 + [True] * 3
    assert of_one([99] * 6, [0] * 6) == [False] * 6
    # The median of three days: one weak day does not matter, two do.
    assert of_one([100] * 5 + [1, 100, 1, 1], [0] * 9) == [False] * 3 + [True] * 4 + [False] * 2
    # A day without a trade counts as nothing traded, and not as a day of history.
    assert of_one([200, 200, 0, 200, 200, 0, 0], [0, 0, NAN, 0, 0, NAN, NAN]) == (
        [False] * 4 + [True, True, False]
    )
    assert of_one([NAN, NAN, *[100] * 5], [NAN, NAN, *[0] * 5]) == [False] * 5 + [True] * 2
    assert of_one([100] * 6, [0] * 6, member=False) == [False] * 6
    assert of_one([100] * 6, [0] * 6, excluded=[False] * 4 + [True, False]) == (
        [False] * 3 + [True, False, True]
    )


def test_a_share_that_is_often_at_its_price_band_is_left_out() -> None:
    # Two of the last five trading days are the limit of 40%.
    hits = [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 0]
    assert of_one([100] * 11, hits) == [False] * 3 + [True] * 2 + [False] * 4 + [True] * 2
    # A share of the days with a trade: 1 of 4 when one of the five has none.
    assert of_one([100] * 6, [0, 0, 0, 0, 1, NAN])[-1]


def test_the_universe_of_the_market(market: Market) -> None:
    window = CONFIG.universe.tradable
    value = market.value
    value[:, 3] = window.min_median_traded_value_inr - 1.0
    value[:, 4] = window.min_median_traded_value_inr
    market.fact(5, Attr.SURV_ASM_LT, "1", 250, 255)
    market.fact(6, Attr.SURV_GSM, "0", 250)
    market.fact(7, Attr.SURV_ESM, "1", 250)
    panels = read(market)
    universe = panels.panel.universe
    assert not universe[: window.min_history_sessions - 1].any()
    # Member 1 has no future on it: only the lists of members, 30 sessions long, bring it in.
    first = np.flatnonzero(universe[:, 1])[0]
    assert first == window.min_history_sessions - 1 == 239
    assert not universe[:, 3].any()
    assert universe[-1, 4]
    # A stage counts from the evening before the session it starts on.
    assert np.flatnonzero(~universe[239:, 5]).tolist() == [10, 11, 12, 13, 14]
    assert np.flatnonzero(~universe[239:, 6]).tolist() == list(range(10, 21))
    assert universe[-1, 7]  # ESM keeps a share out of the risk model's estimate only
    assert panels.risk.excluded is not None
    assert panels.risk.excluded[-1].nonzero()[0].tolist() == [6, 7]
    assert panels.risk.excluded[:, 5].nonzero()[0].tolist() == [249, 250, 251, 252, 253]


def test_before_the_first_list_only_shares_with_a_future_are_in(nse: TradingCalendar) -> None:
    market = made_up(nse, rows=ROWS, names=NAMES, lists=10)
    market.members.append(Interval("NIFTY500", 999, market.days[-5], None, False, None, None, True))
    panels = read(market)
    assert panels.panel.ids == market.ids  # 999 is a dummy
    assert np.flatnonzero(panels.panel.universe[:, 1])[0] == ROWS - 10
    assert np.flatnonzero(panels.panel.universe[:, 0])[0] == 239
    assert not panels.fno[:, 1].any()
    assert panels.fno[:, 0].all()


def test_series_of_small_companies_are_no_trades(market: Market) -> None:
    market.series = np.full(market.close.shape, "EQ")
    market.series[:, 8] = "BE"
    market.series[-3:, 9] = "SM"
    panels = read(market)
    assert np.isfinite(panels.panel.close[:, 8]).all()
    assert np.isnan(panels.panel.close[-4:, 9]).tolist() == [False, True, True, True]


# --------------------------------------------------------------------- prices in doubt


def test_a_price_that_nobody_can_explain_takes_a_share_out_for_a_year(
    nse: TradingCalendar,
) -> None:
    """The exchange gives a share another previous close when something happened to it. Its
    returns from before are wrong as long as no corporate action says what."""
    market = made_up(nse, rows=540, names=NAMES)
    ids, days = market.ids, market.days
    for j in (2, 3, 4, 5):
        market.prev_close[270, j] = np.round(market.close[269, j] * 0.8, 2)
    market.prev_close[270, 6] = np.round(market.close[269, 6] * 0.96, 2)  # a large dividend
    market.events.append(event(ids[3], CaType.RIGHTS, days[270], r="0.8", m="1.1"))
    market.events.append(event(ids[4], CaType.DEMERGER, days[270], status="pending_review"))
    market.events.append(event(ids[5], CaType.DIVIDEND, days[271], r="0.8", cash="5"))
    market.events.append(event(ids[7], CaType.DEMERGER, days[400], status="pending_review"))
    before = nse.previous_session(days[0])  # prices from before are not read
    market.events.append(event(ids[10], CaType.DEMERGER, before, status="pending_review"))
    market.split(8, 300, 5)  # known, and the exchange says nothing else
    panels = read(market)
    assert panels.doubtful.any(axis=0).nonzero()[0].tolist() == [2, 4, 5, 7]
    assert panels.doubtful[:, 2].nonzero()[0].tolist() == list(range(270, 270 + 252))
    np.testing.assert_array_equal(panels.doubtful[:, 4], panels.doubtful[:, 2])
    np.testing.assert_array_equal(panels.doubtful[:, 5], panels.doubtful[:, 2])
    assert panels.doubtful[:, 7].nonzero()[0].tolist() == list(range(400, 540))
    assert panels.risk.excluded is not None
    for j in (2, 7):
        assert not (panels.panel.universe[:, j] & panels.doubtful[:, j]).any()
        assert panels.risk.excluded[panels.doubtful[:, j], j].all()
    assert panels.panel.universe[-1, [2, 3, 7]].tolist() == [True, True, False]
    # A gap in the trading does not hide it, and the evening before nothing is known.
    market.quiet(9, slice(300, 304))
    market.prev_close[304, 9] = np.round(market.close[299, 9] * 1.1, 2)
    assert read(market).doubtful[[303, 304], 9].tolist() == [False, True]
    assert not read(market, 269).doubtful.any()


# ------------------------------------------------------------------------------ panels


def test_prices_are_adjusted_and_the_raw_close_is_kept(market: Market) -> None:
    whole = market.close.copy()
    market.split(2, 200, 5)
    market.dividend(3, 100, "0.02")
    market.quiet(4, slice(50, 53))
    panels = read(market)
    panel = panels.panel
    assert panel.sessions == market.days
    assert read_panels(market.view(), CONFIG, sessions=99).panel.sessions == market.days[-99:]
    assert panel.next_session == dt.date(2026, 12, 30)
    assert panels.risk.raw_close == pytest.approx(market.close, nan_ok=True)
    assert panel.close[:, 2] == pytest.approx(whole[:, 2] / 5, rel=2e-4)
    assert panel.close[:100, 3] == pytest.approx(whole[:100, 3] * 0.98)
    assert panel.close[:, 5] == pytest.approx(whole[:, 5])
    assert np.isnan(panel.close[:, 4]).nonzero()[0].tolist() == [50, 51, 52]
    assert panel.traded_value[:, 2] == pytest.approx(market.value[:, 2], rel=1e-6)
    assert panel.traded_value[49:54, 4] == pytest.approx(
        [market.value[49, 4], 0, 0, 0, market.value[53, 4]]
    )
    assert panel.delivery_pct == pytest.approx(market.delivery, nan_ok=True)
    # The return over a gap spans it, and a split is no return.
    returns = panels.returns
    assert returns[53, 4] == pytest.approx(whole[53, 4] / whole[49, 4] - 1)
    assert returns[200, 2] == pytest.approx(whole[200, 2] / whole[199, 2] - 1, abs=2e-4)


def test_a_share_that_is_listed_later_starts_with_its_first_trade(market: Market) -> None:
    market.quiet(6, slice(0, 40))
    panel = read(market).panel
    assert np.isnan(panel.traded_value[:40, 6]).all()
    assert np.isfinite(panel.traded_value[40:, 6]).all()


def test_market_caps_come_from_the_number_of_shares(market: Market) -> None:
    before = market.close * 1.0
    first = ROWS - 30
    shares = market.shares[-1].copy()
    market.split(2, 200, 5)  # before the first file
    market.split(3, 250, 2)  # after it
    market.shares[240, 4] = np.nan  # a day without a row
    market.shares[245:, 5] *= 2  # new shares, at the price of the market
    market.quiet(6, slice(100, 108))
    mcap = read(market).panel.mcap
    assert mcap[:, 0] == pytest.approx(market.close[:, 0] * shares[0])
    assert mcap[:, 2] == pytest.approx(before[:, 2] * shares[2], rel=2e-4)
    assert mcap[:, 3] == pytest.approx(before[:, 3] * shares[3], rel=2e-4)
    assert mcap[240, 4] == pytest.approx(market.close[240, 4] * shares[4])
    assert mcap[244:246, 5] / market.close[244:246, 5] == pytest.approx([shares[5], 2 * shares[5]])
    assert mcap[first - 1, 5] == pytest.approx(market.close[first - 1, 5] * shares[5])
    # The last price is carried for five sessions, then there is none.
    assert mcap[100:105, 6] == pytest.approx([market.close[99, 6] * shares[6]] * 5)
    assert np.isnan(mcap[105:108, 6]).all()


def test_no_market_cap_without_a_number_of_shares(market: Market) -> None:
    market.shares[:, 7] = np.nan
    mcap = read(market).panel.mcap
    assert np.isnan(mcap[:, 7]).all()
    assert np.isfinite(mcap[:, 8]).all()


def test_sectors_by_number_and_the_first_one_holds_for_the_time_before(market: Market) -> None:
    names = CONFIG.sectors.names
    first = ROWS - 30
    market.facts = [f for f in market.facts if f.attr != Attr.SECTOR or f.security_id > 103]
    market.fact(0, Attr.SECTOR, "Media Entertainment & Publication", first, 240)
    market.fact(0, Attr.SECTOR, "realty", 240)
    market.fact(1, Attr.SECTOR, "Space Travel", first)
    market.fact(2, Attr.SECTOR, "Realty", first, 250)
    panels = read(market)
    sector = panels.panel.sector
    media, realty = names.index("Media, Entertainment & Publication"), names.index("Realty")
    assert sector[:, 0].tolist() == [media] * 240 + [realty] * 20
    assert (sector[:, 1] == NO_SECTOR).all()
    assert sector[:, 2].tolist() == [realty] * 250 + [NO_SECTOR] * 10
    assert (sector[:, 3] == names.index("Capital Goods")).all()
    assert panels.strange_sectors == ("Space Travel",)


def test_index_returns_are_simple(market: Market) -> None:
    panel = read(market).panel
    for ours, code in ((panel.market, "NIFTY500"), (panel.large_cap, "NIFTY50")):
        level = market.levels[code]
        assert np.isnan(ours[0])
        assert ours[1:] == pytest.approx(level[1:] / level[:-1] - 1, abs=1e-6)
    assert panel.risk_free[-1] == pytest.approx(0.061077 / 252)


@pytest.mark.parametrize("code", ["NIFTY500", "NIFTY50"])
def test_an_index_has_a_level_for_every_session(market: Market, code: str) -> None:
    market.levels[code][[7, 100]] = NAN
    with pytest.raises(DataNotAvailable, match=f"no level of {code} on {market.days[100]}"):
        read(market)


def test_a_day_at_the_band_is_told_by_nse_or_by_a_single_price(market: Market) -> None:
    def bands(row: int, j: int) -> None:
        market.high[row, j] = market.low[row, j] = market.close[row, j]

    for row in range(ROWS - 60, ROWS):  # 60 of 252 sessions are more than a fifth
        bands(row, 2)
        bands(row, 3)
        market.close[row, 3] = market.high[row, 3] = market.low[row, 3] = market.close[-61, 3]
    market.prev_close[1:, 3] = market.close[:-1, 3]
    assert read(market).panel.universe[-1, 2:5].tolist() == [False, True, True]

    # Where NSE says on which days the limit was reached, that counts.
    market.shares[:] = market.shares[-1]
    market.at_band = np.zeros(market.close.shape)
    market.at_band[-60:-30, 4] = 1
    market.at_band[-30:, 4] = -1
    assert read(market).panel.universe[-1, 2:5].tolist() == [True, True, False]


def test_what_the_book_holds_is_in_the_panels(market: Market) -> None:
    stranger = market.ids[-1]
    market.facts = [f for f in market.facts if f.security_id != stranger]
    assert stranger not in read(market).panel.ids
    panels = read(market, held=(stranger,))
    assert panels.panel.ids[-1] == stranger
    assert not panels.panel.universe[:, -1].any()
    assert (panels.panel.sector[:, -1] == NO_SECTOR).all()
    with pytest.raises(DataNotAvailable, match=r"no price of the securities \[7, 999\]"):
        read(market, held=(999, stranger, 7))


def test_what_is_missing_stops_the_evening(market: Market) -> None:
    with pytest.raises(DataNotAvailable, match="no two sessions with prices up to"):
        read(market, 0)
    market.close[-1] = NAN
    with pytest.raises(DataNotAvailable, match="no prices of 2026-12-29"):
        read(market)


def test_the_cross_section_of_a_day(market: Market) -> None:
    market.facts = [f for f in market.facts if f.attr != Attr.SECTOR or f.security_id != 102]
    panels = read(market)
    assert len(panels.sections) == ROWS
    last = panels.sections[-1]
    assert (last.day, last.ids) == (LAST, market.ids)
    assert last.sector[:5] == (
        "Financial Services", "", "Healthcare", "Capital Goods", "Financial Services",
    )  # fmt: skip
    assert last.macro_sector[:4] == ("Financial Services", "", "Healthcare", "Industrials")
    assert last.fin.nonzero()[0].tolist() == list(range(0, NAMES, 4))
    assert last.tradable.tolist() == panels.panel.universe[-1].tolist()
    assert last.log_mcap == pytest.approx(np.log(market.close[-1] * market.shares[-1]))
    returns, broad = panels.returns[-252:], panels.panel.market[-252:]
    by_hand = [np.polyfit(broad, returns[:, j], 1)[0] for j in range(NAMES)]
    assert last.beta == pytest.approx(by_hand)
    assert np.isnan(panels.sections[100].beta).all()


# ------------------------------------------------------------------------------ point in time


def test_a_day_reads_the_same_later_on(market: Market) -> None:
    """What was known on an evening is the same when it is read again weeks later, except
    for what the module says it fills back in."""
    market.split(2, 245, 5)
    market.dividend(3, 252, "0.02")
    market.fact(5, Attr.SURV_ASM_LT, "1", 242, 250)
    market.fact(5, Attr.SURV_ASM_ST, "1", 255)
    row = 247
    then, now = read(market, row), read(market)
    assert then.panel.sessions == market.days[: row + 1]
    assert then.panel.next_session == market.days[row + 1]
    assert then.returns == pytest.approx(now.returns[: row + 1], nan_ok=True)
    assert then.beta == pytest.approx(now.beta[: row + 1], nan_ok=True)
    for name in ("mcap", "traded_value", "delivery_pct", "sector", "universe"):
        early, late = getattr(then.panel, name), getattr(now.panel, name)[: row + 1]
        assert early == pytest.approx(late, nan_ok=True), name
    for name in ("market", "large_cap", "risk_free"):
        early, late = getattr(then.panel, name), getattr(now.panel, name)[: row + 1]
        assert early == pytest.approx(late, nan_ok=True), name
    assert then.risk.raw_close == pytest.approx(now.risk.raw_close[: row + 1])
    assert then.risk.excluded is not None
    assert now.risk.excluded is not None
    assert (then.risk.excluded == now.risk.excluded[: row + 1]).all()
    assert (then.fno == now.fno[: row + 1]).all()


def test_the_config_is_read_from_its_files() -> None:
    assert CONFIG.universe == load_yaml_model(CONFIG_DIR / "universe.yaml", UniverseConfig)
    assert CONFIG.factors.max_stale_sessions == 5
