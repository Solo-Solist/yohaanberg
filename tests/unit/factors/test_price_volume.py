"""Price and volume factors (P2-11): every factor of spec 04 s3.1 against its definition
written out naively, one name and one date at a time; the small pieces by hand; and
pitfall P1 (no value depends on a later row)."""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bt.common.errors import ConfigError
from bt.eval.pitfalls import audit_causal_features
from bt.factors.config import MomentumScoreConfig, PriceVolumeConfig, load_factors
from bt.factors.preprocess import CrossSection, preprocess_date
from bt.factors.price_volume import (
    NO_SECTOR,
    PRICE_VOLUME,
    Moments,
    PricePanel,
    carry_forward,
    compound_return,
    compute_price_volume,
    daily_returns,
    information_discreteness,
    lag,
    momentum_basket,
    momentum_score,
    overlap_share,
    own_sector_returns,
    residual_momentum_daily,
    residual_momentum_monthly,
    rolling_median_mad,
    same_month_seasonality,
    sector_mean,
)
from tests.conftest import CONFIG_DIR

NAN = float("nan")
FACTORS = load_factors(CONFIG_DIR)
CONFIG: PriceVolumeConfig = FACTORS.price_volume
ROWS, NAMES = 1800, 24
LATE, GAP, LONG_GAP, MOVER, NO_CODE = 3, 5, 7, 9, 23  # columns with something special
CHECKED = (ROWS - 1, 1500, 1310, 900, 420)  # rows compared with the naive definitions


def weekdays(count: int, start: dt.date = dt.date(2019, 1, 1)) -> tuple[dt.date, ...]:
    out, day = [], start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += dt.timedelta(days=1)
    return tuple(out)


def build_panel(rows: int = ROWS, names: int = NAMES, seed: int = 11) -> PricePanel:
    """Returns with a market and a sector component; four sectors of six names. One
    name lists late, one misses 3 sessions, one misses 12, one changes sector, one has
    no sector; a few names leave the universe for a while."""
    rng = np.random.default_rng(seed)
    days = weekdays(rows + 1)
    market = rng.normal(0.0004, 0.009, rows)
    sector = np.repeat(np.arange(names) * 4 // names, rows).reshape(names, rows).T.copy()
    sector_moves = rng.normal(0.0, 0.006, (rows, 4))
    beta = rng.uniform(0.5, 1.6, names)
    own = rng.normal(0.0002, 0.014, (rows, names)) * rng.uniform(0.6, 1.8, names)
    returns = beta * market[:, None] + np.take_along_axis(sector_moves, sector, axis=1) + own
    close = 100.0 * np.cumprod(1.0 + returns, axis=0)
    sector[700:, MOVER] = 3
    sector[:, NO_CODE] = NO_SECTOR
    close[:400, LATE] = NAN
    close[1000:1003, GAP] = NAN
    close[1200:1212, LONG_GAP] = NAN
    traded = np.exp(rng.normal(17.0, 0.5, (rows, names))) * rng.uniform(0.5, 3.0, names)
    traded[~np.isfinite(close)] = NAN
    delivery = np.clip(rng.normal(45.0, 12.0, (rows, names)), 1.0, 99.0)
    delivery[~np.isfinite(close)] = NAN
    shares = rng.uniform(1e7, 5e8, names)
    mcap = np.where(np.isfinite(close), close * shares, NAN)
    universe = np.isfinite(close)
    universe[300:650, 14] = False
    universe[:, 20] = False
    return PricePanel(
        sessions=days[:rows],
        ids=tuple(range(101, 101 + names)),
        close=close,
        traded_value=traded,
        delivery_pct=delivery,
        mcap=mcap,
        sector=sector.astype(np.int64),
        universe=universe,
        market=market,
        large_cap=market * 0.9 + rng.normal(0.0, 0.002, rows),
        risk_free=np.full(rows, 0.065 / 252),
        next_session=days[rows],
    )


@pytest.fixture(scope="module")
def panel() -> PricePanel:
    return build_panel()


@pytest.fixture(scope="module")
def computed(panel: PricePanel) -> dict[str, np.ndarray]:
    return compute_price_volume(panel, CONFIG)


# ------------------------------------------------------------- the naive definitions


class Naive:
    """The spec's formulas with loops and library calls, for one row and one name."""

    def __init__(self, panel: PricePanel, config: PriceVolumeConfig) -> None:
        self.p, self.c = panel, config
        rows, names = panel.close.shape
        self.price = np.full((rows, names), NAN)
        self.ret = np.full((rows, names), NAN)
        for i in range(names):
            last, age = NAN, 0
            for t in range(rows):
                before = last if age <= config.max_stale_sessions else NAN
                age += 1
                if math.isfinite(panel.close[t, i]):
                    self.ret[t, i] = panel.close[t, i] / before - 1.0
                    last, age = panel.close[t, i], 0
                self.price[t, i] = last if age <= config.max_stale_sessions else NAN
        self.ret[0] = NAN

    def need(self, window: int) -> int:
        return max(2, math.ceil(self.c.min_obs_share * window))

    def R(self, t: int, i: int, a: int, b: int) -> float:
        if t - a < 0:
            return NAN
        return float(self.price[t - b, i] / self.price[t - a, i] - 1.0)

    def window(self, values: np.ndarray, t: int, length: int, skip: int = 0) -> np.ndarray:
        return values[max(0, t - skip - length + 1) : t - skip + 1]

    def finite(self, values: np.ndarray, t: int, length: int, skip: int = 0) -> np.ndarray:
        cut = self.window(values, t, length, skip)
        return cut[np.isfinite(cut)]

    def peers(self, t: int, i: int, *, unknown_group: bool = False) -> list[int]:
        code = self.p.sector[t, i]
        if code == NO_SECTOR and not unknown_group:
            return []
        return [
            j
            for j in range(len(self.p.ids))
            if self.p.universe[t, j] and self.p.sector[t, j] == code
        ]

    def sector_return(self, t: int, i: int) -> float:
        """The other universe names of the sector, weighted by yesterday's market cap."""
        if t == 0:
            return NAN
        used = [
            j
            for j in self.peers(t, i)
            if j != i and math.isfinite(self.ret[t, j]) and math.isfinite(self.p.mcap[t - 1, j])
        ]
        if not used:
            return NAN
        weights = np.array([self.p.mcap[t - 1, j] for j in used])
        return float(weights @ np.array([self.ret[t, j] for j in used]) / weights.sum())

    def regression(self, t: int, i: int, length: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Rows of the window with return, market and sector return; the fit; the rows."""
        rows = [
            d
            for d in range(max(0, t - length + 1), t + 1)
            if math.isfinite(self.ret[d, i]) and math.isfinite(self.sector_return(d, i))
        ]
        y = np.array([self.ret[d, i] for d in rows])
        x = np.array([[1.0, self.p.market[d], self.sector_return(d, i)] for d in rows])
        if len(rows) < 4:
            return np.array(rows), np.full(3, NAN), np.full(len(rows), NAN)
        coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
        return np.array(rows), coefficients, y - x @ coefficients

    # one method per factor

    def MOM_12_1(self, t: int, i: int) -> float:
        return self.R(t, i, 252, 21)

    def MOM_6_1(self, t: int, i: int) -> float:
        return self.R(t, i, 126, 21)

    def ratio(self, t: int, i: int, k: int) -> float:
        logs = self.finite(np.log1p(self.ret[:, i]), t, 252)
        if len(logs) < self.need(252):
            return NAN
        return self.R(t, i, k, 0) / (logs.std(ddof=1) * math.sqrt(252))

    def NMS(self, t: int, i: int) -> float:
        names = range(len(self.p.ids))
        both = {
            j: (self.ratio(t, j, 126), self.ratio(t, j, 252))
            for j in names
            if self.p.universe[t, j]
        }
        both = {j: v for j, v in both.items() if all(map(math.isfinite, v))}
        if i not in both:
            return NAN
        z = 0.0
        for k in range(2):
            column = np.array([v[k] for v in both.values()])
            z += 0.5 * float(np.clip((both[i][k] - column.mean()) / column.std(), -3.0, 3.0))
        return 1.0 + z if z >= 0 else 1.0 / (1.0 - z)

    def RESMOM(self, t: int, i: int) -> float:
        rows, _, residuals = self.regression(t, i, 252)
        if len(rows) < self.need(252):
            return NAN
        early = residuals[rows <= t - 21]
        return float(early.sum() / early.std(ddof=1))

    def HIGH52(self, t: int, i: int) -> float:
        closes = self.finite(self.p.close[:, i], t, 252)
        if len(closes) < self.need(252):
            return NAN
        return float(self.price[t, i] / closes.max())

    def INDMOM(self, t: int, i: int) -> float:
        used = [
            j
            for j in self.peers(t, i)
            if j != i and math.isfinite(self.R(t, j, 126, 21)) and math.isfinite(self.p.mcap[t, j])
        ]
        if not used:
            return NAN
        weights = np.array([self.p.mcap[t, j] for j in used])
        return float(weights @ np.array([self.R(t, j, 126, 21) for j in used]) / weights.sum())

    def FIP(self, t: int, i: int) -> float:
        days = self.finite(self.ret[:, i], t, 231, 21)
        if len(days) < self.need(231):
            return NAN
        share = ((days < 0).sum() - (days > 0).sum()) / len(days)
        return float(-np.sign(self.R(t, i, 252, 21)) * share)

    def STR_1M(self, t: int, i: int) -> float:
        group = [self.R(t, j, 21, 0) for j in self.peers(t, i, unknown_group=True)]
        group = [v for v in group if math.isfinite(v)]
        if not group:
            return NAN
        return -(self.R(t, i, 21, 0) - float(np.mean(group)))

    def STR_1W(self, t: int, i: int) -> float:
        used = [
            j
            for j in self.peers(t, i)
            if math.isfinite(self.R(t, j, 5, 0)) and math.isfinite(self.p.mcap[t, j])
        ]
        if not used:
            return NAN
        weights = np.array([self.p.mcap[t, j] for j in used])
        group = float(weights @ np.array([self.R(t, j, 5, 0) for j in used]) / weights.sum())
        return -(self.R(t, i, 5, 0) - group)

    def VOL_252(self, t: int, i: int) -> float:
        days = self.finite(self.ret[:, i], t, 252)
        if len(days) < self.need(252):
            return NAN
        return float(days.std(ddof=1) * math.sqrt(252))

    def BETA_BAB(self, t: int, i: int) -> float:
        stock, market = np.log1p(self.ret[:, i]), np.log1p(self.p.market)
        own, wide = self.finite(stock, t, 252), self.finite(market, t, 252)
        if len(own) < 120 or len(wide) < 120:
            return NAN
        pairs = []
        for d in range(max(2, t - 1249), t + 1):
            three = stock[d - 2 : d + 1].sum()
            if math.isfinite(three):
                pairs.append((three, market[d - 2 : d + 1].sum()))
        if len(pairs) < 750:
            return NAN
        rho = float(np.corrcoef(np.array(pairs).T)[0, 1])
        return 0.6 * rho * float(own.std(ddof=1) / wide.std(ddof=1)) + 0.4

    def IVOL_63(self, t: int, i: int) -> float:
        rows, _, residuals = self.regression(t, i, 63)
        if len(rows) < self.need(63):
            return NAN
        return float(np.sqrt((residuals**2).sum() / (len(rows) - 3)))

    def MAX5(self, t: int, i: int) -> float:
        days = self.finite(self.ret[:, i], t, 21)
        if len(days) < self.need(21):
            return NAN
        return float(np.sort(days)[-5:].mean())

    def JALPHA_252(self, t: int, i: int) -> float:
        rows = [d for d in range(max(0, t - 251), t + 1) if math.isfinite(self.ret[d, i])]
        if len(rows) < self.need(252):
            return NAN
        y = np.array([self.ret[d, i] - self.p.risk_free[d] for d in rows])
        x = np.array([self.p.large_cap[d] - self.p.risk_free[d] for d in rows])
        slope = float(np.cov(x, y)[0, 1] / x.var(ddof=1))
        return float((y.mean() - slope * x.mean()) * 252)

    def AMIHUD(self, t: int, i: int) -> float:
        cost = np.abs(self.ret[:, i]) / (self.p.traded_value[:, i] / 1e7)
        days = self.finite(cost, t, 63)
        if len(days) < self.need(63):
            return NAN
        return float(np.log(days.mean()))

    def TURN_ABN(self, t: int, i: int) -> float:
        short = self.finite(self.p.traded_value[:, i], t, 21)
        long = self.finite(self.p.traded_value[:, i], t, 252)
        if len(short) < self.need(21) or len(long) < self.need(252):
            return NAN
        return float(np.log(short.mean() / long.mean()))

    def DELIV_ABN(self, t: int, i: int) -> float:
        recent = self.finite(self.p.delivery_pct[:, i], t, 5)
        year = self.finite(self.p.delivery_pct[:, i], t, 252)
        if len(recent) < self.need(5) or len(year) < self.need(252):
            return NAN
        median = float(np.median(year))
        return float((recent.mean() - median) / np.median(np.abs(year - median)))

    def DELIV_X_RET(self, t: int, i: int) -> float:
        return float(self.DELIV_ABN(t, i) * np.sign(self.R(t, i, 5, 0)))

    def SEAS_SM(self, t: int, i: int) -> float:
        days = self.p.sessions
        ahead = days[t + 1] if t + 1 < len(days) else self.p.next_session
        past = []
        for year in range(ahead.year - 10, ahead.year):
            inside = [
                d for d in range(t + 1) if (days[d].year, days[d].month) == (year, ahead.month)
            ]
            if not inside or inside[0] == 0:
                continue
            value = self.price[inside[-1], i] / self.price[inside[0] - 1, i] - 1.0
            if math.isfinite(value):
                past.append(value)
        return float(np.mean(past)) if len(past) >= 5 else NAN


@pytest.fixture(scope="module")
def naive(panel: PricePanel) -> Naive:
    return Naive(panel, CONFIG)


@pytest.mark.parametrize("name", sorted(PRICE_VOLUME))
def test_each_factor_equals_its_definition_written_out(
    name: str, panel: PricePanel, computed: dict[str, np.ndarray], naive: Naive
) -> None:
    """Five dates, every name. The definitions above use loops, ``np.std``,
    ``np.median``, ``np.corrcoef`` and ``np.linalg.lstsq``; the library uses rolling
    sums. Both must give a number in the same places and the same number."""
    values = 0
    for t in CHECKED:
        for i in range(NAMES):
            expected, got = getattr(naive, name)(t, i), float(computed[name][t, i])
            assert math.isfinite(expected) == math.isfinite(got), (name, t, i, expected, got)
            if math.isfinite(expected):
                assert got == pytest.approx(expected, rel=1e-7, abs=1e-9), (name, t, i)
                values += 1
    # the comparison is not mostly about NaN (seasonality needs five years of history)
    assert values > (40 if name == "SEAS_SM" else 0.6 * len(CHECKED) * NAMES)


def test_the_panel_exercises_the_missing_data_paths(
    panel: PricePanel, computed: dict[str, np.ndarray]
) -> None:
    returns, prices = daily_returns(panel.close, CONFIG.max_stale_sessions)
    assert np.isnan(returns[1000:1003, GAP]).all()  # no trade, no return
    assert returns[1003, GAP] == pytest.approx(panel.close[1003, GAP] / panel.close[999, GAP] - 1)
    assert np.isfinite(prices[1000:1003, GAP]).all()  # carried over a short gap
    assert np.isfinite(prices[1200:1205, LONG_GAP]).all()
    assert np.isnan(prices[1205:1212, LONG_GAP]).all()  # not carried beyond five sessions
    assert np.isnan(returns[1212, LONG_GAP])  # and no return measured across a long gap
    assert np.isfinite(returns[1213, LONG_GAP])
    assert np.isnan(computed["MOM_12_1"][400 + 251, LATE])
    assert np.isfinite(computed["MOM_12_1"][400 + 252, LATE])
    assert np.isnan(computed["BETA_BAB"][400 + 750, LATE])  # needs 750 3-day returns
    assert np.isfinite(computed["BETA_BAB"][400 + 753, LATE])
    assert np.isnan(computed["INDMOM"][-1, NO_CODE])  # no sector, no industry momentum
    assert np.isfinite(computed["STR_1M"][-1, NO_CODE])  # the unknown names form a group
    assert np.isnan(computed["NMS"][-1, 20])  # scored over the universe only
    assert np.isfinite(computed["MOM_12_1"][-1, 20])


# ------------------------------------------------------------------ the pieces, by hand


def test_lag_carry_forward_and_returns_by_hand() -> None:
    values = np.array([[1.0], [2.0], [NAN], [NAN], [NAN], [5.0]])
    assert np.isnan(lag(values, 2)[:2]).all()
    assert lag(values, 2)[2:4, 0].tolist() == [1.0, 2.0]
    assert np.isnan(lag(values, 2)[4:]).all()
    assert np.isnan(lag(values, 9)).all()
    assert (lag(values, 0)[[0, 1, 5]] == values[[0, 1, 5]]).all()
    with pytest.raises(ValueError, match="read the future"):
        lag(values, -1)
    carried = carry_forward(values, 2)[:, 0]
    assert carried[:4].tolist() == [1.0, 2.0, 2.0, 2.0]
    assert np.isnan(carried[4])  # three sessions old, the limit is two
    assert carried[5] == 5.0
    returns, prices = daily_returns(values, 3)
    assert returns[1, 0] == 1.0  # 1 to 2
    assert np.isnan(returns[2:5, 0]).all()
    assert returns[5, 0] == pytest.approx(1.5)  # 2 to 5 over the gap
    assert prices[4, 0] == 2.0
    strict, _ = daily_returns(values, 0)
    assert np.isnan(strict[5, 0])  # nothing carried: no return after a gap
    assert compound_return(np.array([[10.0], [11.0], [12.0], [15.0]]), 3, 1)[3, 0] == pytest.approx(
        0.2
    )
    with pytest.raises(ValueError, match=r"a > b >= 0"):
        compound_return(values, 1, 1)


def test_rolling_regression_recovers_planted_coefficients() -> None:
    rng = np.random.default_rng(3)
    x1, x2 = rng.normal(0, 1, (300, 1)), rng.normal(0, 1, (300, 2))
    y = 0.5 + 2.0 * x1 - 3.0 * x2
    y[40, 0] = NAN
    intercept, b1, b2 = Moments(y, x1, x2).fit(60, 50)
    assert np.isnan(intercept[48]).all()  # 49 rows
    assert intercept[-1] == pytest.approx([0.5, 0.5])
    assert b1[-1] == pytest.approx([2.0, 2.0])
    assert b2[-1] == pytest.approx([-3.0, -3.0])
    assert b1[80, 0] == pytest.approx(2.0)  # rows 21..80 without row 40: 59 rows
    assert np.isnan(Moments(y, x1, x2).fit(60, 60)[1][80, 0])  # 59 rows are not 60
    one = Moments(y[:, :1], x1)
    assert np.isfinite(one.fit(60, 50)[1][120, 0])
    flat = Moments(y[:, :1], np.ones((300, 1)))  # a constant regressor cannot be fitted
    assert np.isnan(flat.fit(60, 50)[1]).all()
    with pytest.raises(ValueError, match="one or two regressors"):
        Moments(y).fit(60, 50)


def test_sector_mean_by_hand() -> None:
    values = np.array([[1.0, 2.0, 6.0, 10.0, 20.0, NAN]])
    sector = np.array([[0, 0, 0, 1, NO_SECTOR, 1]])
    members = np.array([[True, True, True, True, True, True]])
    weights = np.array([[1.0, 1.0, 2.0, 5.0, 1.0, 1.0]])
    plain = sector_mean(values, sector, members)[0]
    assert plain[:4].tolist() == [3.0, 3.0, 3.0, 10.0]
    assert np.isnan(plain[4])  # unknown sector
    assert plain[5] == 10.0  # a name without a value still gets its sector's mean
    grouped = sector_mean(values, sector, members, unknown_is_a_group=True)[0]
    assert grouped[4] == 20.0
    weighted = sector_mean(values, sector, members, weights=weights)[0]
    assert weighted[0] == pytest.approx((1 + 2 + 12) / 4)
    others = sector_mean(values, sector, members, weights=weights, exclude_self=True)[0]
    assert others[0] == pytest.approx((2 + 12) / 3)
    assert others[2] == pytest.approx(1.5)
    assert np.isnan(others[3])  # alone in its sector: nobody else
    assert others[5] == 10.0
    outside = sector_mean(values, sector, np.array([[False, True, True, True, True, True]]))[0]
    assert outside[0] == 4.0  # not a member: measured against the members


def test_own_sector_return_uses_yesterdays_weights_and_leaves_the_name_out() -> None:
    returns = np.array([[0.0, 0.0, 0.0], [0.01, 0.02, 0.05]])
    mcap = np.array([[100.0, 300.0, 100.0], [1e9, 1e9, 1e9]])  # today's caps must not count
    sector = np.zeros((2, 3), dtype=np.int64)
    out = own_sector_returns(returns, mcap, sector, np.ones((2, 3), dtype=bool))
    assert np.isnan(out[0]).all()  # no market cap for the day before the first
    assert out[1].tolist() == pytest.approx(
        [(300 * 0.02 + 100 * 0.05) / 400, (100 * 0.01 + 100 * 0.05) / 200, (0.01 + 3 * 0.02) / 4]
    )


def test_momentum_score_by_hand() -> None:
    """Ratios 1, 2, 3 (mean 2, population sd 0.8165) give z = -1.2247, 0, 1.2247 on both
    windows; scores 1 / 2.2247, 1 and 2.2247. The fourth name is not eligible; the
    fifth is an outlier capped at z = 1."""
    config = CONFIG.momentum_score
    ratios = np.array([[1.0, 2.0, 3.0, 50.0]])
    eligible = np.array([[True, True, True, False]])
    score = momentum_score(ratios, ratios, eligible, config)[0]
    z = math.sqrt(1.5)
    assert score[:3].tolist() == pytest.approx([1 / (1 + z), 1.0, 1 + z])
    assert np.isnan(score[3])
    capped = replace_config(config, z_cap=1.0)
    assert momentum_score(ratios, ratios, eligible, capped)[0, 2] == pytest.approx(2.0)
    mixed = momentum_score(ratios, -ratios, np.ones((1, 4), dtype=bool), config)
    assert mixed[0].tolist() == pytest.approx([1.0, 1.0, 1.0, 1.0])  # opposite z cancel
    alone = momentum_score(ratios, ratios, np.array([[True, False, False, False]]), config)
    assert np.isnan(alone).all()  # one name has no cross-section


def replace_config(config: MomentumScoreConfig, **changes: float) -> MomentumScoreConfig:
    return MomentumScoreConfig.model_validate({**config.model_dump(), **changes})


def test_information_discreteness_has_the_sign_of_the_paper() -> None:
    """A winner that rises a little on 9 days of 10 has continuous information: a low
    (negative) measure. A winner made by one jump among small losses has a high one."""
    steady = np.tile(np.array([0.01] * 9 + [-0.005]), 30)[:, None]
    jumpy = np.tile(np.array([-0.001] * 9 + [0.12]), 30)[:, None]
    loser = -steady
    out = {}
    for label, series in (("steady", steady), ("jumpy", jumpy), ("loser", loser)):
        returns = np.vstack([[[NAN]], series])
        prices = np.cumprod(np.vstack([[[1.0]], 1.0 + series]), axis=0)
        out[label] = information_discreteness(returns, prices, window=100, skip=10, min_obs=50)[
            -1, 0
        ]
    assert out["steady"] == pytest.approx(0.1 - 0.9)
    assert out["jumpy"] == pytest.approx(0.9 - 0.1)
    assert out["loser"] == pytest.approx(-(0.9 - 0.1))  # a steady loser is continuous too
    assert PRICE_VOLUME["FIP"].spec.sign == 1  # the factor is minus the measure


def test_residual_momentum_daily_without_sector_returns() -> None:
    rng = np.random.default_rng(5)
    market = rng.normal(0, 0.01, 400)
    noise = rng.normal(0, 0.01, (400, 2))
    returns = 1.3 * market[:, None] + noise
    got = residual_momentum_daily(returns, market, None, window=100, skip=10, min_obs=80)
    design = np.column_stack([np.ones(100), market[300:]])
    for i in range(2):
        coefficients, *_ = np.linalg.lstsq(design, returns[300:, i], rcond=None)
        early = (returns[300:, i] - design @ coefficients)[:90]
        assert got[-1, i] == pytest.approx(early.sum() / early.std(ddof=1))
    assert np.isnan(got[78]).all()


def test_residual_momentum_monthly_matches_a_regression_by_hand() -> None:
    rng = np.random.default_rng(8)
    factors = rng.normal(0, 0.04, (60, 3))
    excess = factors @ rng.normal(0.5, 0.5, (3, 4)) + rng.normal(0, 0.05, (60, 4))
    excess[30, 3] = NAN
    got = residual_momentum_monthly(excess, factors)
    assert np.isnan(got[:35]).all()
    m = 59
    design = np.column_stack([np.ones(36), factors[m - 35 : m + 1]])
    coefficients, *_ = np.linalg.lstsq(design, excess[m - 35 : m + 1, 0], rcond=None)
    eps = excess[m - 35 : m + 1, 0] - design @ coefficients
    months = eps[24:35]  # the months 12 to 2 before the month after m
    assert len(months) == 11
    assert got[m, 0] == pytest.approx(months.sum() / months.std(ddof=1))
    assert np.isnan(got[m, 3])  # a month is missing in the window
    assert np.isfinite(got[35:, :3]).all()
    with pytest.raises(ValueError, match="one row per month"):
        residual_momentum_monthly(excess, factors[:10])
    with pytest.raises(ValueError, match="fit_months >= first > last"):
        residual_momentum_monthly(excess, factors, first=2, last=2)


def test_rolling_median_and_mad_by_hand() -> None:
    values = np.array([[1.0], [NAN], [3.0], [10.0], [4.0]])
    median, mad = rolling_median_mad(values, 4, 2)
    assert np.isnan(median[0, 0])  # one value
    assert median[2, 0] == 2.0  # 1, 3
    assert mad[2, 0] == 1.0
    assert median[3, 0] == 3.0  # 1, 3, 10
    assert mad[3, 0] == 2.0  # deviations 2, 0, 7
    assert median[4, 0] == 4.0  # 3, 10, 4
    assert mad[4, 0] == 1.0  # deviations 1, 6, 0


def test_seasonality_takes_the_month_of_the_next_session() -> None:
    """Month ends of six Januaries with returns of 1% to 6% of the December close; on
    the last session of December the factor is about January, the mean 3.5%; in
    mid-January it still is; with four Januaries behind there is none."""
    days, prices, level = [], [], 100.0
    january = iter([0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    for year in range(2015, 2021):
        for month in range(1, 13):
            if month == 1:
                level *= 1.0 + next(january)
            days += [dt.date(year, month, 14), dt.date(year, month, 27)]
            prices += [level * 0.97, level]  # the mid-month price must not matter
    days.append(dt.date(2021, 1, 14))
    prices.append(level)
    panel = np.array(prices)[:, None]
    out = same_month_seasonality(panel, days, dt.date(2021, 1, 27), CONFIG.seasonality)[:, 0]
    december_2020 = days.index(dt.date(2020, 12, 27))
    assert out[december_2020] == pytest.approx(np.mean([0.02, 0.03, 0.04, 0.05, 0.06]))
    assert out[-1] == pytest.approx(out[december_2020])  # mid-January 2021: still January
    assert out[december_2020 - 1] == pytest.approx(0.0)  # mid-December: about December
    assert np.isnan(out[days.index(dt.date(2019, 12, 27))])  # only four Januaries known
    mid_january_2020 = days.index(dt.date(2020, 1, 14))
    assert np.isnan(out[mid_january_2020])  # January 2020 itself is not a past January


def test_index_replication_helpers() -> None:
    scores = np.array([1.5, NAN, 2.5, 2.5, 0.4, 9.0])
    eligible = np.array([True, True, True, True, True, False])
    ids = (10, 11, 12, 13, 14, 15)
    assert momentum_basket(scores, ids, eligible, size=2) == (12, 13)
    assert momentum_basket(scores, ids, eligible, size=3) == (10, 12, 13)
    assert momentum_basket(scores, ids, eligible, size=9) == (10, 12, 13, 14)
    assert overlap_share((10, 12, 13), (12, 13, 14, 15)) == 0.5
    with pytest.raises(ValueError, match="actual basket is empty"):
        overlap_share((1,), ())


# ------------------------------------------------------------------- catalogue and config


def test_catalogue_matches_the_spec_table() -> None:
    signs = {name: definition.spec.sign for name, definition in PRICE_VOLUME.items()}
    assert {name for name, sign in signs.items() if sign == -1} == {
        "VOL_252",
        "BETA_BAB",
        "IVOL_63",
        "MAX5",
        "TURN_ABN",
    }
    ids = [definition.id for definition in PRICE_VOLUME.values()]
    assert ids == [f"F{n:02d}" for n in range(1, 18)] + ["F17x", "F18"]
    assert [n for n, d in PRICE_VOLUME.items() if not d.spec.sector_neutral] == ["INDMOM"]
    assert not any(d.spec.accounting for d in PRICE_VOLUME.values())
    # only what was read in its source may say so
    assert {n for n, d in PRICE_VOLUME.items() if d.checked == "VERIFIED"} == {"BETA_BAB", "FIP"}
    assert PRICE_VOLUME["NMS"].checked == "SECONDARY"


def test_config_is_the_papers_and_bad_values_fail(tmp_path: Path) -> None:
    beta = CONFIG.beta
    assert (beta.correlation_window_sessions, beta.correlation_min_obs) == (1250, 750)
    assert (beta.volatility_window_sessions, beta.volatility_min_obs) == (252, 120)
    assert (beta.overlap_sessions, beta.shrink_weight, beta.prior) == (3, 0.6, 1.0)
    assert CONFIG.min_obs(252) == 202
    assert CONFIG.min_obs(5) == 4
    text = (CONFIG_DIR / "factors.yaml").read_text()
    for old, new, message in (
        ("weights: [0.5, 0.5]", "weights: [0.5, 0.6]", "sum to 1"),
        ("correlation_min_obs: 750", "correlation_min_obs: 2000", "larger than the correlation"),
        ("volatility_min_obs: 120", "volatility_min_obs: 500", "larger than the volatility"),
        ("min_years: 5", "min_years: 11", "larger than years"),
    ):
        assert old in text
        (tmp_path / "factors.yaml").write_text(text.replace(old, new))
        with pytest.raises(ConfigError, match=message):
            load_factors(tmp_path)


def test_panel_refuses_inputs_that_do_not_line_up(panel: PricePanel) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        replace(panel, sessions=panel.sessions[:-1] + panel.sessions[-2:-1])
    with pytest.raises(ValueError, match="must follow the last session"):
        replace(panel, next_session=panel.sessions[-1])
    with pytest.raises(ValueError, match="mcap has shape"):
        replace(panel, mcap=panel.mcap[:, :3])
    with pytest.raises(ValueError, match="one value per session"):
        replace(panel, market=panel.market[:5])
    with pytest.raises(ValueError, match="must be positive"):
        replace(panel, close=np.where(np.isfinite(panel.close), -1.0, NAN))
    with pytest.raises(ValueError, match="sector codes"):
        replace(panel, sector=panel.sector - 5)
    with pytest.raises(ValueError, match="unique"):
        replace(panel, ids=(1,) * NAMES)
    with pytest.raises(ValueError, match="rows must be within"):
        panel.first(1)
    assert panel.first(ROWS) is panel
    cut = panel.first(10)
    assert (len(cut.sessions), cut.next_session) == (10, panel.sessions[10])


def test_factors_go_through_the_preprocessing_pipeline(
    panel: PricePanel, computed: dict[str, np.ndarray]
) -> None:
    """The last date of the panel through P2-10's pipeline: every factor comes out
    standardised over the names it has a value for."""
    section = CrossSection(
        day=panel.sessions[-1],
        ids=panel.ids,
        tradable=panel.universe[-1],
        sector=tuple("" if c == NO_SECTOR else f"S{c}" for c in panel.sector[-1]),
        macro_sector=tuple("M" for _ in panel.ids),
        log_mcap=np.log(panel.mcap[-1]),
        beta=computed["BETA_BAB"][-1],
        fin=np.zeros(NAMES, dtype=bool),
    )
    raw = {name: values[-1] for name, values in computed.items()}
    specs = [definition.spec for definition in PRICE_VOLUME.values()]
    result = preprocess_date(raw, specs, section, FACTORS.preprocess)
    assert set(result.factors) == set(PRICE_VOLUME)
    for name, processed in result.factors.items():
        assert processed.covered, name
        valid = ~processed.isna
        assert valid.sum() >= 20, name
        assert processed.z[valid].mean() == pytest.approx(0.0, abs=1e-9)
        assert processed.z[valid].std() == pytest.approx(1.0)


# ------------------------------------------------------------------------------ pitfall P1


@pytest.mark.pitfall("P1")
def test_p1_no_factor_value_changes_when_later_sessions_are_added(panel: PricePanel) -> None:
    def compute(rows: int) -> dict[str, np.ndarray]:
        return compute_price_volume(panel.first(rows), CONFIG)

    assert audit_causal_features(compute, ROWS, samples=6, shortest=300) == []


@pytest.mark.pitfall("P1", catches=True)
def test_p1_a_feature_that_reads_ahead_or_uses_the_whole_sample_is_found() -> None:
    rng = np.random.default_rng(2)
    close = 100.0 * np.cumprod(1.0 + rng.normal(0, 0.01, (200, 3)), axis=0)

    def tomorrow(rows: int) -> dict[str, np.ndarray]:
        cut = close[:rows]
        ahead = np.vstack([cut[1:], np.full((1, 3), NAN)])  # the next close, where there is one
        return {"honest": cut / cut[0], "ahead": ahead / cut - 1.0}

    def whole_sample(rows: int) -> dict[str, np.ndarray]:
        cut = close[:rows]
        return {"z": (cut - cut.mean(axis=0)) / cut.std(axis=0)}

    found = audit_causal_features(tomorrow, 200, samples=5)
    assert {v.subject for v in found} == {"ahead"}
    assert {v.pitfall for v in found} == {"P1"}
    assert len(found) == 5
    assert "changes when the rows from" in found[0].detail
    assert len(audit_causal_features(whole_sample, 200, samples=5)) == 5
    assert audit_causal_features(whole_sample, 200, samples=5, tolerance=10.0) == []
    with pytest.raises(ValueError, match="more rows than the shortest cut"):
        audit_causal_features(tomorrow, 2)
    with pytest.raises(ValueError, match="one row per input row"):
        audit_causal_features(lambda rows: {"short": close[: rows - 1]}, 200)
    with pytest.raises(ValueError, match="must not depend on the number of rows"):
        audit_causal_features(lambda rows: {f"f{min(rows, 199)}": close[:rows]}, 200)
