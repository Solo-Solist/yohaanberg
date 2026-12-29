"""Factor preprocessing (P2-10): each step of spec 04 s2.4 by hand, the pipeline on a
planted cross-section, and pitfall P20 (no value depends on another date)."""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtri

from bt.common.errors import ConfigError
from bt.eval.pitfalls import audit_cross_sectional
from bt.factors.preprocess import (
    CrossSection,
    FactorSpec,
    FitRecord,
    LeakageError,
    PreprocessConfig,
    TimeSeriesScaler,
    check_fit,
    load_factors,
    merged_sectors,
    neutralise,
    preprocess_date,
    preprocess_factor,
    preprocess_panel,
    rank_gauss,
    standardise,
    winsorise,
)
from tests.conftest import CONFIG_DIR

NAN = float("nan")
DAY = dt.date(2026, 4, 6)
CONFIG: PreprocessConfig = load_factors(CONFIG_DIR).preprocess
PRICE = FactorSpec("mom", 1)


def section(n: int = 60, *, seed: int = 0, fin: int = 0, day: dt.date = DAY) -> CrossSection:
    """``n`` tradable names in sectors of ten (S0, S1, ...), two sectors to a
    macro-sector; the last ``fin`` names are financials."""
    rng = np.random.default_rng(seed)
    flags = np.zeros(n, dtype=bool)
    if fin:
        flags[-fin:] = True
    return CrossSection(
        day=day,
        ids=tuple(range(1, n + 1)),
        tradable=np.ones(n, dtype=bool),
        sector=tuple(f"S{i // 10}" for i in range(n)),
        macro_sector=tuple(f"M{i // 20}" for i in range(n)),
        log_mcap=rng.normal(10.0, 1.5, n),
        beta=rng.normal(1.0, 0.3, n),
        fin=flags,
    )


# ------------------------------------------------------------------ the steps, by hand


def test_winsorise_clips_at_five_robust_standard_deviations() -> None:
    """Median 3.5; absolute deviations 2.5, 1.5, 0.5, 0.5, 1.5, 96.5 have median 1.5;
    the reach is 5 x 1.4826 x 1.5 = 11.1195, so 100 becomes 14.6195."""
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 100.0, NAN])
    clipped, changed = winsorise(values)
    assert clipped[:5].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0]
    assert clipped[5] == pytest.approx(3.5 + 5 * 1.4826 * 1.5)
    assert np.isnan(clipped[6])
    assert changed == 1
    assert values[5] == 100.0  # the input is not modified
    loose, changed = winsorise(values, robust_z=100.0)
    assert (loose[5], changed) == (100.0, 0)


def test_winsorise_falls_back_to_percentiles_when_the_mad_is_zero() -> None:
    """Seven of nine values are 5: the MAD is 0 and nothing could be clipped by it.
    The 1st and 99th percentiles of the nine are 1.32 and 8.68 (linear interpolation)."""
    values = np.array([5.0] * 7 + [1.0, 9.0])
    clipped, changed = winsorise(values)
    assert clipped[7] == pytest.approx(1 + 0.08 * 4)
    assert clipped[8] == pytest.approx(9 - 0.08 * 4)
    assert changed == 2
    nothing, changed = winsorise(np.array([NAN, NAN]))
    assert np.isnan(nothing).all()
    assert changed == 0


def test_rank_gauss_by_hand() -> None:
    values = np.array([30.0, NAN, 10.0, 40.0, 20.0])
    expected = [ndtri(2.5 / 4), NAN, ndtri(0.5 / 4), ndtri(3.5 / 4), ndtri(1.5 / 4)]
    assert rank_gauss(values) == pytest.approx(expected, nan_ok=True)
    assert ndtri(0.5 / 4) == pytest.approx(-1.1503494)
    # Ties share the average rank: ranks 1, 2.5, 2.5, 4.
    tied = rank_gauss(np.array([1.0, 2.0, 2.0, 3.0]))
    assert tied == pytest.approx([ndtri(0.125), ndtri(0.5), ndtri(0.5), ndtri(0.875)])
    assert rank_gauss(np.array([7.0])).tolist() == [0.0]
    assert np.isnan(rank_gauss(np.array([NAN]))).all()


def test_standardise_gives_mean_zero_and_unit_spread() -> None:
    out = standardise(np.array([1.0, 2.0, 3.0, NAN, 6.0]))
    mean, spread = 3.0, np.sqrt((4 + 1 + 0 + 9) / 4)
    assert out == pytest.approx(
        [(1 - mean) / spread, (2 - mean) / spread, 0.0, NAN, (6 - mean) / spread], nan_ok=True
    )
    # Nothing to standardise: one value, or values that do not vary.
    assert np.isnan(standardise(np.array([4.0, NAN]))).all()
    assert np.isnan(standardise(np.array([4.0, 4.0, 4.0]))).all()


def test_a_small_sector_is_merged_into_its_macro_sector() -> None:
    sector = ["BANKS"] * 9 + ["PAPER"] * 3 + ["SUGAR"] * 2 + [""]
    macro = ["FIN"] * 9 + ["COMMODITIES"] * 5 + [""]
    labels, merged = merged_sectors(sector, macro, min_names=8)
    assert labels == ["BANKS"] * 9 + ["macro:COMMODITIES"] * 5 + ["macro:UNKNOWN"]
    assert merged == 3


def test_neutralise_takes_out_sector_size_and_beta() -> None:
    rng = np.random.default_rng(5)
    n = 80
    sectors = [f"S{i % 4}" for i in range(n)]
    effect = np.array([{"S0": 1.0, "S1": -0.5, "S2": 0.2, "S3": 0.0}[s] for s in sectors])
    log_mcap, beta = rng.normal(10, 1, n), rng.normal(1, 0.3, n)
    noise = rng.normal(0, 1, n)
    z = effect + 0.4 * log_mcap - 0.8 * beta + noise
    residual = neutralise(z, sectors=sectors, log_mcap=log_mcap, beta=beta)
    for name in ("S0", "S1", "S2", "S3"):
        members = [i for i, s in enumerate(sectors) if s == name]
        assert residual[members].mean() == pytest.approx(0.0, abs=1e-10)
    assert residual @ log_mcap == pytest.approx(0.0, abs=1e-8)
    assert residual @ beta == pytest.approx(0.0, abs=1e-8)
    assert np.corrcoef(residual, noise)[0, 1] > 0.95  # what is left is the idiosyncratic part

    # Without sector dummies (industry momentum) the sector effect stays in.
    kept = neutralise(z, sectors=None, log_mcap=log_mcap, beta=beta)
    in_s0 = [i for i, s in enumerate(sectors) if s == "S0"]
    assert kept.mean() == pytest.approx(0.0, abs=1e-10)
    assert kept[in_s0].mean() > 0.4
    assert kept @ beta == pytest.approx(0.0, abs=1e-8)


def test_neutralise_gives_nothing_where_it_cannot_be_estimated() -> None:
    z = np.array([0.5, -0.2, 0.1, 0.9, -1.0, 0.3])
    log_mcap = np.array([10.0, 11.0, NAN, 9.0, 12.0, 10.5])
    beta = np.array([1.0, 0.8, 1.2, 1.1, NAN, 0.9])
    out = neutralise(z, sectors=None, log_mcap=log_mcap, beta=beta)
    assert np.isnan(out[[2, 4]]).all()  # no market cap, no beta
    assert np.isfinite(out[[0, 1, 3, 5]]).all()
    # Three names and three coefficients: the fit is exact and the residual is nothing.
    few = neutralise(z[:3], sectors=None, log_mcap=np.array([10.0, 11.0, 9.0]), beta=beta[:3])
    assert np.isnan(few).all()
    assert np.isnan(neutralise(np.array([NAN]), sectors=None, log_mcap=z[:1], beta=z[:1])).all()


# ------------------------------------------------------------------ one factor, one date


def test_the_coverage_gate_closes_a_factor_below_70_percent() -> None:
    names = section(60)
    values = np.random.default_rng(1).normal(size=60)
    values[41:] = NAN  # 41 of 60 = 68.3%
    closed = preprocess_factor(values, PRICE, names, CONFIG)
    assert (closed.covered, closed.coverage) == (False, pytest.approx(41 / 60))
    assert closed.isna.all()
    assert (closed.z == 0).all()
    values[41] = 0.3  # 42 of 60 = 70%
    covered = preprocess_factor(values, PRICE, names, CONFIG)
    assert covered.covered
    assert covered.isna.sum() == 18
    # Names outside the tradable universe do not count, on either side of the ratio.
    fewer = replace(names, tradable=np.arange(60) < 50)
    assert preprocess_factor(values, PRICE, fewer, CONFIG).coverage == pytest.approx(42 / 50)
    nobody = replace(names, tradable=np.zeros(60, dtype=bool))
    assert preprocess_factor(values, PRICE, nobody, CONFIG).coverage == 0.0


def test_the_pipeline_on_a_planted_cross_section() -> None:
    """Raw value = a sector effect + size + beta + the part that should remain."""
    names = section(120, seed=3)
    rng = np.random.default_rng(4)
    own = rng.normal(size=120)
    sector_effect = np.repeat(rng.normal(0, 2, 12), 10)
    raw = sector_effect + 1.5 * names.log_mcap + 2.0 * names.beta + own
    done = preprocess_factor(raw, PRICE, names, CONFIG)
    assert done.covered
    assert not done.isna.any()
    assert done.z.mean() == pytest.approx(0.0, abs=1e-12)
    assert done.z.std() == pytest.approx(1.0)
    for k in range(12):
        assert done.z[k * 10 : (k + 1) * 10].mean() == pytest.approx(0.0, abs=1e-10)
    assert abs(np.corrcoef(done.z, names.log_mcap)[0, 1]) < 1e-10
    assert abs(np.corrcoef(done.z, names.beta)[0, 1]) < 1e-10
    assert np.corrcoef(done.z, own)[0, 1] > 0.6
    # The diagnostic version is standardised and still carries size.
    assert done.z_plain.std() == pytest.approx(1.0)
    assert np.corrcoef(done.z_plain, names.log_mcap)[0, 1] > 0.3
    assert done.notes == {
        "clipped": 0,
        "sectors_merged": 0,
        "groups_too_small": 0,
        "no_regressors": 0,
    }


def test_the_sign_turns_the_factor_over() -> None:
    names = section(60, seed=2)
    raw = np.random.default_rng(8).lognormal(size=60)
    up = preprocess_factor(raw, FactorSpec("vol", 1), names, CONFIG)
    down = preprocess_factor(raw, FactorSpec("vol", -1), names, CONFIG)
    assert down.z == pytest.approx(-up.z, abs=1e-12)
    assert down.z[np.argmax(raw)] < 0 < up.z[np.argmax(raw)]


def test_an_absurd_value_moves_nothing_else() -> None:
    names = section(60, seed=2)
    raw = np.random.default_rng(9).normal(size=60)
    top = int(np.argmax(raw))
    base = preprocess_factor(raw, PRICE, names, CONFIG)
    wild = raw.copy()
    wild[top] = 1e12
    shocked = preprocess_factor(wild, PRICE, names, CONFIG)
    assert shocked.notes["clipped"] == 1
    assert shocked.z.tobytes() == base.z.tobytes()  # it was the highest rank before and after


def test_missing_values_become_zero_with_a_flag() -> None:
    names = section(60, seed=6)
    names = replace(names, beta=np.where(np.arange(60) == 7, NAN, names.beta))
    raw = np.random.default_rng(10).normal(size=60)
    raw[[0, 1, 2]] = NAN
    done = preprocess_factor(raw, PRICE, names, CONFIG)
    assert np.flatnonzero(done.isna).tolist() == [0, 1, 2, 7]
    assert done.z[[0, 1, 2, 7]].tolist() == [0.0] * 4
    assert done.notes["no_regressors"] == 1  # security 8 has no beta
    assert np.isfinite(done.z_plain[7])  # it has a rank; only the regression leaves it out
    valid = ~done.isna
    assert done.z[valid].mean() == pytest.approx(0.0, abs=1e-12)
    assert done.z[valid].std() == pytest.approx(1.0)


def test_sectors_below_eight_names_share_a_dummy() -> None:
    """S0 and S1 keep four valid names each. Both fall below eight and take the dummy of
    their macro-sector M0: together they average zero, each on its own does not."""
    names = section(60, seed=6)
    raw = np.random.default_rng(12).normal(size=60)
    raw[4:10] = raw[14:20] = NAN
    done = preprocess_factor(raw, PRICE, names, CONFIG)
    assert done.notes["sectors_merged"] == 2
    both = [0, 1, 2, 3, 10, 11, 12, 13]
    assert done.z[both].mean() == pytest.approx(0.0, abs=1e-10)
    assert abs(done.z[:4].mean()) > 1e-3
    assert done.z[20:30].mean() == pytest.approx(0.0, abs=1e-10)


def test_industry_momentum_is_not_sector_neutralised() -> None:
    names = section(60, seed=6)
    raw = np.repeat(np.arange(6.0), 10) + np.random.default_rng(13).normal(0, 0.1, 60)
    neutral = preprocess_factor(raw, FactorSpec("mom", 1), names, CONFIG)
    industry = preprocess_factor(raw, FactorSpec("ind_mom", 1, sector_neutral=False), names, CONFIG)
    assert neutral.z[50:].mean() == pytest.approx(0.0, abs=1e-10)
    assert industry.z[50:].mean() > 1.0  # the best sector stays the best


# ------------------------------------------------------------------ FIN and non-FIN


def test_an_accounting_factor_is_transformed_inside_each_group() -> None:
    """Leverage of financials is several times that of other companies. Ranked together
    every financial is at the top; ranked inside its group each is compared with its
    peers."""
    names = section(100, seed=7, fin=30)
    rng = np.random.default_rng(14)
    raw = np.where(names.fin, rng.normal(10.0, 1.0, 100), rng.normal(1.0, 0.3, 100))
    together = preprocess_factor(raw, FactorSpec("lev", 1), names, CONFIG)
    apart = preprocess_factor(raw, FactorSpec("lev", 1, accounting=True), names, CONFIG)
    assert together.z_plain[names.fin].min() > together.z_plain[~names.fin].max()
    for group in (names.fin, ~names.fin):
        assert apart.z[group].mean() == pytest.approx(0.0, abs=1e-12)
        assert apart.z[group].std() == pytest.approx(1.0)
        assert apart.z_plain[group].mean() == pytest.approx(0.0, abs=1e-12)


def test_a_factor_not_defined_for_financials_is_missing_there() -> None:
    names = section(100, seed=7, fin=30)
    raw = np.random.default_rng(15).normal(size=100)  # values exist for FIN and are ignored
    raw[:10] = NAN
    gross_margin = FactorSpec("gpoa", 1, accounting=True, applies_to="NONFIN")
    done = preprocess_factor(raw, gross_margin, names, CONFIG)
    assert done.coverage == pytest.approx(60 / 70)  # of the non-financials only
    assert done.isna[names.fin].all()
    assert not done.isna[10:70].any()
    only_fin = preprocess_factor(raw, FactorSpec("nim", 1, True, "FIN"), names, CONFIG)
    assert only_fin.coverage == 1.0
    assert only_fin.isna[~names.fin].all()
    assert only_fin.z[names.fin].std() == pytest.approx(1.0)


def test_a_group_too_small_to_rank_is_left_missing() -> None:
    names = section(60, seed=7, fin=5)
    raw = np.random.default_rng(16).normal(size=60)
    done = preprocess_factor(raw, FactorSpec("roe", 1, accounting=True), names, CONFIG)
    assert done.notes["groups_too_small"] == 1
    assert done.isna[names.fin].all()
    assert not done.isna[~names.fin].any()
    # No financials at all: one group, nothing missing.
    alone = preprocess_factor(raw, FactorSpec("roe", 1, accounting=True), section(60), CONFIG)
    assert alone.notes["groups_too_small"] == 0
    assert not alone.isna.any()


# ------------------------------------------------------------------ all factors, one date


def test_a_stock_missing_too_many_factors_of_its_group_is_not_scored() -> None:
    names = section(100, seed=7, fin=30)
    names = replace(names, tradable=np.arange(100) != 99)
    rng = np.random.default_rng(17)
    specs = [
        FactorSpec("mom", 1),
        FactorSpec("vol", -1),
        FactorSpec("bp", 1, accounting=True),
        FactorSpec("gpoa", 1, accounting=True, applies_to="NONFIN"),
        FactorSpec("accruals", -1, accounting=True, applies_to="NONFIN"),
    ]
    raw = {spec.name: rng.normal(size=100) for spec in specs}
    raw["mom"][0] = NAN  # security 1 misses 1 of 5
    for name in ("mom", "vol", "bp"):
        raw[name][1] = NAN  # security 2 misses 3 of 5
    raw["bp"][75] = NAN  # a financial missing 1 of its 3
    raw["bp"][76] = raw["vol"][76] = NAN  # a financial missing 2 of its 3
    done = preprocess_date(raw, specs, names, CONFIG)
    assert list(done.factors) == ["mom", "vol", "bp", "gpoa", "accruals"]
    assert done.missing_share[[0, 1, 75, 76]].tolist() == pytest.approx([0.2, 0.6, 1 / 3, 2 / 3])
    assert done.missing_share[80] == 0.0  # the two non-FIN factors do not count against it
    assert np.isnan(done.missing_share[99])
    assert done.scored[[0, 75, 80]].all()
    assert not done.scored[[1, 76, 99]].any()
    assert done.matrix().shape == (100, 5)
    assert done.isna_matrix()[1].tolist() == [True, True, True, False, False]
    assert done.matrix()[1, :3].tolist() == [0.0, 0.0, 0.0]


def test_a_factor_closed_by_the_coverage_gate_counts_as_missing_for_everyone() -> None:
    names = section(60, seed=7)
    rng = np.random.default_rng(18)
    specs = [FactorSpec("a", 1), FactorSpec("b", 1), FactorSpec("c", 1)]
    raw = {name: rng.normal(size=60) for name in "abc"}
    raw["c"][:30] = NAN  # half covered: closed
    done = preprocess_date(raw, specs, names, CONFIG)
    assert not done.factors["c"].covered
    assert done.missing_share == pytest.approx(np.full(60, 1 / 3))
    assert done.scored.all()
    raw["b"][:30] = NAN  # a second one closed: two of three missing, nobody is scored
    assert not preprocess_date(raw, specs, names, CONFIG).scored.any()


def test_bad_inputs_are_refused() -> None:
    names = section(60)
    with pytest.raises(ValueError, match=r"values have shape \(3,\)"):
        preprocess_factor(np.zeros(3), PRICE, names, CONFIG)
    with pytest.raises(ValueError, match="factor names must be unique"):
        preprocess_date({"mom": np.zeros(60)}, [PRICE, PRICE], names, CONFIG)
    with pytest.raises(ValueError, match=r"no raw values for factors \['mom'\]"):
        preprocess_date({}, [PRICE], names, CONFIG)
    with pytest.raises(ValueError, match="sign must be"):
        FactorSpec("x", 0)
    with pytest.raises(ValueError, match="needs a name"):
        FactorSpec("", 1)
    with pytest.raises(ValueError, match="only an accounting factor"):
        FactorSpec("x", 1, applies_to="FIN")
    with pytest.raises(ValueError, match="ids must be unique"):
        replace(names, ids=(1,) * 60)
    with pytest.raises(ValueError, match="one entry per security"):
        replace(names, sector=("S0",))
    with pytest.raises(ValueError, match="beta has shape"):
        replace(names, beta=np.zeros(3))
    with pytest.raises(ValueError, match="one row per cross-section"):
        preprocess_panel(np.zeros((2, 60)), PRICE, [names], CONFIG)


# ------------------------------------------------------------------ P20, P24


def panel_and_sections(dates: int = 12, n: int = 60) -> tuple[np.ndarray, list[CrossSection]]:
    rng = np.random.default_rng(20)
    values = rng.normal(size=(dates, n)).cumsum(axis=0)  # levels drift from date to date
    values[rng.random(values.shape) < 0.05] = NAN
    start = dt.date(2026, 4, 6)
    sections = [section(n, seed=t, day=start + dt.timedelta(days=t)) for t in range(dates)]
    return values, sections


@pytest.mark.pitfall("P20")
@pytest.mark.pitfall("P24")
def test_p20_a_preprocessed_value_depends_on_its_own_date_only() -> None:
    values, sections = panel_and_sections()

    def pipeline(panel: np.ndarray) -> np.ndarray:
        return preprocess_panel(panel, PRICE, sections, CONFIG)[0]

    assert audit_cross_sectional(pipeline, values, samples=12) == []
    z, isna = preprocess_panel(values, PRICE, sections, CONFIG)
    assert z.shape == isna.shape == values.shape
    assert (isna == ~np.isfinite(values)).all()


@pytest.mark.pitfall("P20", catches=True)
@pytest.mark.pitfall("P24", catches=True)
def test_p20_scaling_or_winsorising_over_all_dates_at_once_is_found() -> None:
    values, _ = panel_and_sections()

    def pooled_z_score(panel: np.ndarray) -> np.ndarray:
        return (panel - np.nanmean(panel)) / np.nanstd(panel)

    def pooled_winsorise(panel: np.ndarray) -> np.ndarray:
        low, high = np.nanpercentile(panel, [1, 99])  # thresholds from the whole sample
        return np.clip(panel, low, high)

    def per_date_z_score(panel: np.ndarray) -> np.ndarray:
        mean = np.nanmean(panel, axis=1, keepdims=True)
        return (panel - mean) / np.nanstd(panel, axis=1, keepdims=True)

    assert len(audit_cross_sectional(pooled_z_score, values, samples=12)) == 12
    found = audit_cross_sectional(pooled_winsorise, values, samples=12)
    assert found
    assert {v.pitfall for v in found} == {"P20"}
    assert audit_cross_sectional(per_date_z_score, values, samples=12) == []
    with pytest.raises(ValueError, match="at least two dates"):
        audit_cross_sectional(per_date_z_score, values[:1])
    with pytest.raises(ValueError, match="keep the shape"):
        audit_cross_sectional(lambda panel: panel[:, :3], values)


@pytest.mark.pitfall("P20", catches=True)
def test_p20_a_scaler_fitted_past_the_training_data_is_refused() -> None:
    rng = np.random.default_rng(21)
    dates = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(100)]
    values = rng.normal(5.0, 2.0, size=(100, 3))
    train_end = dates[59]
    fitted = TimeSeriesScaler.fit(values[:60], dates[:60])
    assert fitted.record == FitRecord(dates[0], dates[59], 60)
    scaled = fitted.transform(values, train_end=train_end)
    assert np.median(scaled[:60], axis=0) == pytest.approx([0.0, 0.0, 0.0], abs=1e-12)
    assert scaled[:60].std(axis=0) == pytest.approx([1.0, 1.0, 1.0], abs=0.35)

    on_everything = TimeSeriesScaler.fit(values, dates)
    with pytest.raises(LeakageError, match="past the end of the training data on 2026-03-01"):
        on_everything.transform(values, train_end=train_end)
    with pytest.raises(LeakageError):
        check_fit(FitRecord(dates[0], dates[60], 61), train_end=train_end)
    check_fit(FitRecord(dates[0], dates[59], 60), train_end=train_end)

    with pytest.raises(ValueError, match="does not vary"):
        TimeSeriesScaler.fit(np.ones((5, 2)), dates[:5])
    with pytest.raises(ValueError, match="one row per date"):
        TimeSeriesScaler.fit(values[:5], dates[:4])
    with pytest.raises(ValueError, match="before fit_start"):
        FitRecord(dates[5], dates[4], 2)
    with pytest.raises(ValueError, match="at least one row"):
        FitRecord(dates[4], dates[5], 0)


def test_the_order_of_the_names_does_not_matter() -> None:
    names = section(60, seed=11)
    raw = np.random.default_rng(22).normal(size=60)
    order = np.random.default_rng(23).permutation(60)
    shuffled = CrossSection(
        day=names.day,
        ids=tuple(names.ids[i] for i in order),
        tradable=names.tradable[order],
        sector=tuple(names.sector[i] for i in order),
        macro_sector=tuple(names.macro_sector[i] for i in order),
        log_mcap=names.log_mcap[order],
        beta=names.beta[order],
        fin=names.fin[order],
    )
    base = preprocess_factor(raw, PRICE, names, CONFIG)
    moved = preprocess_factor(raw[order], PRICE, shuffled, CONFIG)
    assert moved.z == pytest.approx(base.z[order], abs=1e-10)


# ------------------------------------------------------------------ config


def test_the_shipped_config_holds_the_numbers_of_the_spec() -> None:
    assert CONFIG.model_dump() == {
        "min_coverage": 0.70,
        "robust_z": 5.0,
        "fallback_percentiles": (1.0, 99.0),
        "min_sector_names": 8,
        "max_missing_share": 0.40,
        "min_group_names": 20,
    }


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("min_coverage: 0.70", "min_coverage: 0", "preprocess.min_coverage"),
        ("[1.0, 99.0]", "[99.0, 1.0]", "two rising values"),
        ("max_missing_share: 0.40", "max_missing_share: 1.0", "preprocess.max_missing_share"),
        ("min_group_names: 20", "min_group_names: 20\n  extra: 1", "preprocess.extra"),
    ],
)
def test_a_bad_config_is_refused(tmp_path: Path, old: str, new: str, message: str) -> None:
    text = (CONFIG_DIR / "factors.yaml").read_text(encoding="utf-8")
    assert old in text
    (tmp_path / "factors.yaml").write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError, match=message):
        load_factors(tmp_path)
