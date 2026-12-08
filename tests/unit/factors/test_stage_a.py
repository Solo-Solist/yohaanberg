"""Stage A, single-factor validation (P2-14): the statistics by hand and against
``bt.eval.metrics``, the live rule on a market with a planted signal, and the report."""

from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from bt.common.errors import ConfigError
from bt.eval import metrics
from bt.factors.config import StageAConfig, load_factors
from bt.factors.preprocess import CrossSection
from bt.factors.price_volume import NO_SECTOR, PRICE_VOLUME, compute_price_volume, daily_returns
from bt.factors.stage_a import (
    FactorHorizon,
    StageAInputs,
    StageAReport,
    decile_returns,
    factor_status,
    forward_returns,
    ic_stats,
    preprocessed_scores,
    rank_ic_series,
    render_html,
    size_terciles,
    stage_a,
)
from tests.conftest import CONFIG_DIR
from tests.unit.factors.test_price_volume import NO_CODE, build_panel

NAN = float("nan")
CONFIG: StageAConfig = load_factors(CONFIG_DIR).stage_a
ROWS, NAMES = 2400, 60
HORIZONS = (5, 21)


def weekdays(count: int, start: dt.date) -> tuple[dt.date, ...]:
    out, day = [], start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += dt.timedelta(days=1)
    return tuple(out)


SESSIONS = weekdays(ROWS, dt.date(2016, 1, 1))  # to early 2025
SPLIT = next(i for i, day in enumerate(SESSIONS) if day >= dt.date(2018, 1, 1))


def slow_signal(rng: np.random.Generator, rows: int, names: int) -> np.ndarray:
    """A cross-section that changes slowly: AR(1) with a half-life of about 70 sessions."""
    out = np.empty((rows, names))
    out[0] = rng.normal(size=names)
    for t in range(1, rows):
        out[t] = 0.99 * out[t - 1] + math.sqrt(1 - 0.99**2) * rng.normal(size=names)
    return out


@pytest.fixture(scope="module")
def world() -> StageAInputs:
    """Daily returns are driven by two hidden signals: ``steady`` all the time and
    ``early`` only before 2018. A name's return on day t depends on the signals of day
    t - 2, so the label of day t (close t+1 to close t+1+h) can be predicted on day t."""
    rng = np.random.default_rng(7)
    steady, early = slow_signal(rng, ROWS, NAMES), slow_signal(rng, ROWS, NAMES)
    drive = 0.0015 * steady
    drive[:SPLIT] += 0.0015 * early[:SPLIT]
    returns = rng.normal(0.0003, 0.012, (ROWS, NAMES))
    returns[2:] += drive[:-2]
    prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
    mcap = prices * rng.uniform(1e7, 1e9, NAMES)
    universe = np.ones((ROWS, NAMES), dtype=bool)
    universe[:, 0] = False  # one name is never tradable
    factors = {
        "STEADY": steady,
        "NOISE": rng.normal(size=(ROWS, NAMES)),
        "INVERTED": -steady,
        "FADED": early,
        "A<B": rng.normal(size=(ROWS, NAMES)),  # noise again, with a name to escape
    }
    factors["STEADY"] = factors["STEADY"].copy()
    factors["STEADY"][:, 1] = NAN  # a name the factor never covers
    return StageAInputs(
        sessions=SESSIONS,
        factors=factors,
        targets={h: forward_returns(prices, h) for h in HORIZONS},
        universe=universe,
        mcap=mcap,
        regime=tuple("bull" if (i // 250) % 2 == 0 else "bear" for i in range(ROWS)),
    )


@pytest.fixture(scope="module")
def report(world: StageAInputs) -> StageAReport:
    return stage_a(world, CONFIG, primary_horizon=21)


# ------------------------------------------------------------------ the pieces, by hand


def test_forward_return_skips_a_session() -> None:
    """The label of day 0 with h = 2 is the return from the close of day 1 to the close
    of day 3: today's close is not in it."""
    prices = np.array([[100.0], [110.0], [121.0], [132.0], [99.0]])
    label = forward_returns(prices, 2)[:, 0]
    assert label[0] == pytest.approx(132 / 110 - 1)
    assert label[1] == pytest.approx(99 / 121 - 1)
    assert np.isnan(label[2:]).all()  # the future is not there yet
    assert forward_returns(prices, 2, skip=0)[0, 0] == pytest.approx(0.21)
    assert np.isnan(forward_returns(prices, 4)).all()
    with pytest.raises(ValueError, match="at least 1 session"):
        forward_returns(prices, 0)


def test_rank_ic_series_equals_the_metric_row_by_row() -> None:
    rng = np.random.default_rng(1)
    scores = rng.normal(size=(40, 50)).round(1)  # rounded: ties
    target = 0.3 * scores + rng.normal(size=(40, 50))
    scores[rng.random((40, 50)) < 0.1] = NAN
    target[rng.random((40, 50)) < 0.1] = NAN
    members = rng.random((40, 50)) < 0.9
    members[5] = False
    members[6, 10:] = False
    got = rank_ic_series(scores, target, members, 30)
    for t in range(40):
        both = members[t] & np.isfinite(scores[t]) & np.isfinite(target[t])
        if both.sum() < 30:
            assert np.isnan(got[t])
        else:
            assert got[t] == pytest.approx(metrics.rank_ic(scores[t, both], target[t, both]))
    assert np.isnan(got[[5, 6]]).all()
    assert np.isfinite(got).sum() > 30
    constant = rank_ic_series(np.ones((2, 40)), target[:2, :40], np.ones((2, 40), dtype=bool), 3)
    assert np.isnan(constant).all()


def test_a_feature_that_is_the_label_has_an_ic_of_one(world: StageAInputs) -> None:
    """Spec 04 T5: the deliberately leaky feature. If this were not 1, the labels and
    the features would not be lined up."""
    target = world.targets[21]
    ic = rank_ic_series(target, target, world.universe, CONFIG.min_names)
    assert np.nanmin(ic) == pytest.approx(1.0)
    assert np.isnan(ic[-22:]).all()  # no label for the last h + 1 sessions
    assert np.isfinite(ic[:-22]).all()


def test_ic_statistics_by_formula() -> None:
    rng = np.random.default_rng(4)
    ic = rng.normal(0.03, 0.1, 500)
    ic[10:20] = NAN
    stats = ic_stats(ic, 21)
    x = ic[np.isfinite(ic)]
    assert stats.observations == 490
    assert stats.mean == pytest.approx(x.mean())
    assert stats.sd == pytest.approx(x.std(ddof=1))
    assert stats.icir == pytest.approx(x.mean() / x.std(ddof=1) * math.sqrt(252 / 21))
    assert stats.t_nw == pytest.approx(metrics.mean_t_stat(x, lags=21))
    every = x[::21]
    plain_t = every.mean() / (every.std(ddof=1) / math.sqrt(len(every)))
    assert stats.t_non_overlapping == pytest.approx(plain_t, rel=0.05)  # NW divides by T
    empty = ic_stats(np.full(50, NAN), 5)
    assert (empty.observations, math.isnan(empty.mean), math.isnan(empty.t_nw)) == (0, True, True)


def test_deciles_by_hand() -> None:
    """Twenty names, two per decile. The label equals the score, so decile d holds the
    scores 2d-1 and 2d (in percent). Market caps: name k has k, except the top name with
    1000. The 80th percentile of the caps is 16.2: in the top decile the weights are
    16.2 and 16.2, not 19 and 1000."""
    config = replace_config(min_names=10)
    scores = np.arange(1.0, 21.0)[None, :].repeat(3, axis=0)
    target = scores / 100.0
    mcap = np.arange(1.0, 21.0)[None, :].repeat(3, axis=0)
    mcap[:, 19] = 1000.0
    universe = np.ones((3, 20), dtype=bool)
    # on the third date the two top names swap places with two middle names
    scores[2, [18, 19, 8, 9]] = scores[2, [8, 9, 18, 19]]
    out = decile_returns(scores, target, universe, mcap, 2, config)
    assert out.equal[0].tolist() == pytest.approx([(4 * d + 3) / 200 for d in range(10)])
    assert out.equal[0].tolist() == pytest.approx(
        metrics.quantile_returns(scores[0], target[0], 10).tolist()
    )
    assert out.cap[0, 0] == pytest.approx((1 * 0.01 + 2 * 0.02) / 3)
    ceiling = np.percentile(mcap[0], 80.0)
    assert ceiling == pytest.approx(16.2)
    assert out.cap[0, 9] == pytest.approx((0.19 + 0.20) / 2)  # both cut to the ceiling
    assert out.cap[0, 8] == pytest.approx((16.2 * 0.17 + 16.2 * 0.18) / 32.4)
    assert out.cap[0, 7] == pytest.approx((15 * 0.15 + 16 * 0.16) / 31)
    # turnover over h = 2: date 2 against date 0; the top decile is replaced entirely,
    # the bottom decile not at all
    assert out.turnover_top == 1.0
    assert out.turnover_bottom == 0.0
    assert out.equal[2, 9] == pytest.approx((0.09 + 0.10) / 2)  # the swapped names' labels
    thin = decile_returns(scores, target, universe, np.full((3, 20), NAN), 2, config)
    assert np.isnan(thin.cap).all()  # no market caps: no cap-weighted deciles
    assert np.isfinite(thin.equal).all()
    few = decile_returns(scores[:, :9], target[:, :9], universe[:, :9], mcap[:, :9], 2, config)
    assert np.isnan(few.equal).all()
    assert math.isnan(few.turnover_top)


def replace_config(**changes: object) -> StageAConfig:
    return StageAConfig.model_validate({**CONFIG.model_dump(), **changes})


def test_size_terciles_by_hand() -> None:
    mcap = np.array([[5.0, 1.0, 9.0, NAN, 3.0, 7.0, 2.0, 8.0]])
    universe = np.array([[True, True, True, True, True, True, True, False]])
    small, mid, large = size_terciles(universe, mcap)
    assert np.flatnonzero(small[0]).tolist() == [1, 6]  # caps 1, 2
    assert np.flatnonzero(mid[0]).tolist() == [0, 4]  # 3, 5
    assert np.flatnonzero(large[0]).tolist() == [2, 5]  # 7, 9
    assert not (small | mid | large)[0, [3, 7]].any()  # no cap, or not in the universe


# ------------------------------------------------------------------- the planted market


def test_the_planted_signal_is_live_and_the_others_are_not(report: StageAReport) -> None:
    assert report.factors == ("STEADY", "NOISE", "INVERTED", "FADED", "A<B")
    assert report.horizons == HORIZONS
    assert report.status["STEADY"].status == "LIVE"
    assert report.status["STEADY"].reasons == ()
    assert {name: s.status for name, s in report.status.items() if name != "STEADY"} == {
        "NOISE": "CANDIDATE",
        "INVERTED": "CANDIDATE",
        "FADED": "CANDIDATE",
        "A<B": "CANDIDATE",
    }
    steady = report.results["STEADY", 21]
    assert steady.ic.mean > 0.05
    assert steady.ic.t_nw > 5
    assert steady.monotonicity > 0.9
    assert steady.spread_equal.mean > 0
    assert steady.spread_equal.annualised == pytest.approx(steady.spread_equal.mean * 12)
    assert steady.deciles_equal[-1] > steady.deciles_equal[0]
    assert steady.coverage == pytest.approx(58 / 59)  # one universe name has no value
    inverted = report.results["INVERTED", 21]
    assert inverted.ic.mean == pytest.approx(-report.results["STEADY", 21].ic.mean, rel=0.05)
    assert any("full-sample t" in r for r in report.status["INVERTED"].reasons)
    assert any("monotonicity" in r for r in report.status["INVERTED"].reasons)
    noise = report.results["NOISE", 21]
    assert abs(noise.ic.t_nw) < 3
    assert 0.85 < noise.turnover_top <= 1.0  # a new random decile every time
    assert steady.turnover_top < 0.6  # a slow signal keeps most of its top decile


def test_a_factor_that_stopped_working_in_2018_is_not_live(report: StageAReport) -> None:
    """Full-sample t alone would pass it; the rule on the IC since 2018 does not."""
    faded = report.results["FADED", 21]
    before, after = faded.sub_periods[1], faded.sub_periods[2]
    assert (before.label, after.label) == ("2013-17", "2018-22")
    assert before.mean_ic > 0.05
    assert before.t_nw > 3
    assert abs(after.mean_ic) < 0.02
    status = report.status["FADED"]
    assert status.status == "CANDIDATE"
    assert any(r.startswith("IC since 2018-01-01") for r in status.reasons)


def test_slices_and_decay(report: StageAReport, world: StageAInputs) -> None:
    steady = report.results["STEADY", 21]
    assert [s.label for s in steady.sub_periods] == ["2008-12", "2013-17", "2018-22", "2023-now"]
    assert steady.sub_periods[0].observations == 0  # the data starts in 2016
    assert math.isnan(steady.sub_periods[0].mean_ic)
    assert sum(s.observations for s in steady.sub_periods) == steady.ic.observations
    assert all(s.mean_ic > 0.03 for s in steady.sub_periods[1:])
    assert [s.label for s in steady.size] == ["small", "mid", "large"]
    assert all(s.mean_ic > 0.03 and s.observations > 2000 for s in steady.size)
    assert [s.label for s in steady.regimes] == ["bear", "bull"]
    assert sum(s.observations for s in steady.regimes) == steady.ic.observations
    # the IC of an older copy of the factor is lower, the older the lower
    assert list(steady.decay) == [0, 1, 5, 21, 63, 126]
    values = list(steady.decay.values())
    assert values[0] == pytest.approx(steady.ic.mean)
    assert values == sorted(values, reverse=True)
    assert steady.half_life in (63, 126)  # the signal's own half-life is about 70 sessions
    assert report.results["NOISE", 21].half_life in (None, 1, 5, 21, 63, 126)
    assert report.results["INVERTED", 21].half_life is None  # no positive IC to halve
    without = stage_a(replace(world, regime=None), CONFIG, primary_horizon=5)
    assert without.results["STEADY", 5].regimes == ()
    assert any("regime" in note for note in without.notes)
    assert without.primary_horizon == 5


def test_the_live_rule_cannot_be_met_by_a_wrong_sign_or_without_recent_data(
    report: StageAReport,
) -> None:
    steady = report.results["STEADY", 21]
    assert factor_status(steady, SESSIONS, CONFIG).status == "LIVE"
    old = weekdays(ROWS, dt.date(2006, 1, 2))  # the same ICs, dated 2006 to 2015
    assert old[-1] < dt.date(2018, 1, 1)
    before_2018 = factor_status(steady, old, CONFIG)
    assert before_2018.status == "CANDIDATE"  # nothing since 2018 to confirm it
    assert "over 0 dates" in before_2018.reasons[0]
    flipped: FactorHorizon = replace(report.results["INVERTED", 21], monotonicity=1.0)
    reasons = factor_status(flipped, SESSIONS, CONFIG).reasons
    assert len(reasons) == 1
    assert "full-sample t -" in reasons[0]  # significant, wrong way


# ------------------------------------------------------------------------------- report


def test_report_renders_every_factor_and_escapes_names(report: StageAReport) -> None:
    page = render_html(report)
    assert page.startswith("<!DOCTYPE html>")
    assert page.rstrip().endswith("</html>")
    for name in ("STEADY", "NOISE", "INVERTED", "FADED"):
        assert f"<h2>{name}</h2>" in page
    assert "<h2>A&lt;B</h2>" in page
    assert "A<B" not in page
    assert page.count("<h3>") == len(report.factors) * len(HORIZONS)
    for cell in ("<td>LIVE</td>", "<td>CANDIDATE</td>"):
        assert cell in page
    for heading in ("By regime", "By size tercile", "By sub-period"):
        assert heading in page
    assert "n/a" in page  # the empty 2008-12 slice
    assert "nan" not in page.lower().replace("financ", "")
    assert render_html(report) == page  # nothing in it depends on the clock


def test_report_serialises_without_nan(report: StageAReport) -> None:
    data = json.loads(report.to_json())
    assert data["primary_horizon"] == 21
    assert (data["first"], data["sessions"]) == (SESSIONS[0].isoformat(), ROWS)
    assert len(data["results"]) == len(report.factors) * len(HORIZONS)
    assert {s["factor"]: s["status"] for s in data["status"]}["STEADY"] == "LIVE"
    first = data["results"][0]
    assert "ic_series" not in first
    assert first["sub_periods"][0]["mean_ic"] is None  # NaN became null
    assert list(first["decay"]) == ["0", "1", "126", "21", "5", "63"]
    assert len(report.results["STEADY", 21].ic_series) == ROWS  # kept for Stage B


def test_report_renders_for_every_price_and_volume_factor() -> None:
    """From a price panel to the page: the factors of P2-11, the pipeline of P2-10, the
    report. The panel is random, so the report must not call anything live."""
    factors = load_factors(CONFIG_DIR)
    panel = build_panel(rows=1100, names=40, seed=3)
    raw = compute_price_volume(panel, factors.price_volume)
    start = 800  # the slowest factor (beta) needs 750 sessions
    days = panel.sessions[start:]
    beta = np.where(np.isfinite(raw["BETA_BAB"]), raw["BETA_BAB"], 1.0)
    sections = [
        CrossSection(
            day=day,
            ids=panel.ids,
            tradable=panel.universe[start + i],
            sector=tuple("" if c == NO_SECTOR else f"S{c}" for c in panel.sector[start + i]),
            macro_sector=tuple("M" for _ in panel.ids),
            log_mcap=np.log(panel.mcap[start + i]),
            beta=beta[start + i],
            fin=np.zeros(len(panel.ids), dtype=bool),
        )
        for i, day in enumerate(days)
    ]
    specs = {name: definition.spec for name, definition in PRICE_VOLUME.items()}
    scores = preprocessed_scores(
        {name: values[start:] for name, values in raw.items()}, specs, sections, factors.preprocess
    )
    _, prices = daily_returns(panel.close, factors.price_volume.max_stale_sessions)
    inputs = StageAInputs(
        sessions=days,
        factors=scores,
        targets={h: forward_returns(prices, h)[start:] for h in HORIZONS},
        universe=panel.universe[start:],
        mcap=panel.mcap[start:],
    )
    report = stage_a(inputs, CONFIG, primary_horizon=21)
    assert set(report.factors) == set(PRICE_VOLUME)
    assert len(report.results) == 19 * len(HORIZONS)
    assert {s.status for s in report.status.values()} == {"CANDIDATE"}
    # seasonality needs five years of prices and the panel has four: it has no value on
    # any date, and the report says so instead of failing
    empty = report.results["SEAS_SM", 21]
    assert (empty.ic.observations, empty.coverage) == (0, 0.0)
    assert len(report.status["SEAS_SM"].reasons) == 3
    for name in set(PRICE_VOLUME) - {"SEAS_SM"}:
        result = report.results[name, 21]
        assert result.ic.observations > 200, name
        assert result.coverage > 0.8, name
        assert all(map(math.isfinite, result.deciles_equal)), name
    page = render_html(report)
    for name in PRICE_VOLUME:
        assert f"<h2>{name}</h2>" in page
    json.loads(report.to_json())
    assert np.isnan(scores["INDMOM"][:, NO_CODE]).all()  # no sector: missing, not zero
    assert np.isfinite(scores["MOM_12_1"][:, NO_CODE]).all()


# ------------------------------------------------------------------------ config, inputs


def test_the_live_thresholds_cannot_be_lowered(tmp_path: Path) -> None:
    text = (CONFIG_DIR / "factors.yaml").read_text()
    for old, new, message in (
        ("min_t: 3.0", "min_t: 2.0", "stage_a.live.min_t"),
        ("min_recent_t: 1.5", "min_recent_t: 1.0", "stage_a.live.min_recent_t"),
        ("min_monotonicity: 0.7", "min_monotonicity: 0.5", "stage_a.live.min_monotonicity"),
        ("min_names: 30", "min_names: 5", "stage_a.min_names"),
        ("deciles: 10", "deciles: 40", "smaller than the number of deciles"),
        ("end: 2012-12-31", "end: 2001-12-31", "ends before it starts"),
    ):
        assert old in text
        (tmp_path / "factors.yaml").write_text(text.replace(old, new))
        with pytest.raises(ConfigError, match=message):
            load_factors(tmp_path)
    (tmp_path / "factors.yaml").write_text(text.replace("min_t: 3.0", "min_t: 3.5"))
    assert load_factors(tmp_path).stage_a.live.min_t == 3.5  # stricter is allowed


def test_inputs_must_line_up(world: StageAInputs) -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        replace(world, sessions=SESSIONS[:-1] + SESSIONS[-2:-1])
    with pytest.raises(ValueError, match="one row per session"):
        replace(world, universe=world.universe[:10])
    with pytest.raises(ValueError, match="mcap has shape"):
        replace(world, mcap=world.mcap[:, :5])
    with pytest.raises(ValueError, match="target 5 has shape"):
        replace(world, targets={5: world.targets[5][:, :5]})
    with pytest.raises(ValueError, match="at least one factor"):
        replace(world, factors={})
    with pytest.raises(ValueError, match="positive number of sessions"):
        replace(world, targets={0: world.targets[5]})
    with pytest.raises(ValueError, match="one label per session"):
        replace(world, regime=("bull",))
    with pytest.raises(ValueError, match="no target for the primary horizon"):
        stage_a(world, CONFIG, primary_horizon=63)
