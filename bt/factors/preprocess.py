"""Cross-sectional factor preprocessing (spec 04 s2.4; ticket P2-10).

One factor on one date goes through these steps, on the tradable names it applies to:

1. coverage gate: at least 70% of them have a value, else no factor that date;
2. winsorise at median +/- 5 x 1.4826 x MAD (1st/99th percentile where the MAD is 0);
3. sign, so that higher is more attractive;
4. rank-gauss: ``z = Phi^-1((rank - 0.5) / N)``;
5. neutralise: residual of an OLS on sector dummies, log free-float market cap and beta;
6. standardise to mean 0, sd 1;
7. missing values become 0 with an ``isna`` flag; a stock that misses more than 40% of
   the factors of its group is not scored;
8. accounting factors run steps 2 to 6 inside FIN and non-FIN separately.

Every function here sees one date. Nothing is estimated across dates, so a value on one
date cannot depend on any other date (pitfall P20); ``bt.eval.pitfalls.audit_cross_sectional``
checks that from the outside. Anything that *is* fitted through time (a scaler, a PCA)
must carry a ``FitRecord`` and pass ``check_fit`` against the end of its training data.
"""

from __future__ import annotations

import datetime as dt
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Literal, Self

import numpy as np
from numpy.typing import NDArray
from pydantic import Field, model_validator
from scipy.special import ndtri
from scipy.stats import rankdata

from bt.common.config import ConfigModel, Fraction, PositiveInt, load_yaml_model
from bt.common.errors import BTError

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Group = Literal["ALL", "NONFIN", "FIN"]
MAD_TO_SD = 1.4826
UNKNOWN = "UNKNOWN"


class LeakageError(BTError):
    """Something fitted through time saw data after the end of its training window."""


# ------------------------------------------------------------------------------ config


class PreprocessConfig(ConfigModel):
    min_coverage: Fraction
    robust_z: Annotated[float, Field(gt=0)]
    fallback_percentiles: tuple[float, float]
    min_sector_names: PositiveInt
    max_missing_share: Annotated[float, Field(ge=0, lt=1)]
    min_group_names: Annotated[int, Field(ge=3)]

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        low, high = self.fallback_percentiles
        if not 0 <= low < high <= 100:
            raise ValueError("fallback_percentiles must be two rising values within 0..100")
        return self


class FactorsConfig(ConfigModel):
    preprocess: PreprocessConfig


def load_factors(config_dir: Path) -> FactorsConfig:
    return load_yaml_model(config_dir / "factors.yaml", FactorsConfig)


# ------------------------------------------------------------------------------- inputs


@dataclass(frozen=True)
class CrossSection:
    """What is known about the names on one date. All arrays are aligned with ``ids``."""

    day: dt.date
    ids: tuple[int, ...]
    tradable: BoolArray  # the tradable alpha universe (spec 04 D1)
    sector: tuple[str, ...]  # the exchange's sector level; "" where unknown
    macro_sector: tuple[str, ...]  # the parent of the sector
    log_mcap: FloatArray  # log free-float market cap
    beta: FloatArray  # 252-session beta to the broad index
    fin: BoolArray  # banks, NBFCs, HFCs, insurers (spec 04 D10)

    def __post_init__(self) -> None:
        n = len(self.ids)
        if len(set(self.ids)) != n:
            raise ValueError("security ids must be unique")
        if len(self.sector) != n or len(self.macro_sector) != n:
            raise ValueError("sector and macro_sector need one entry per security")
        for name in ("tradable", "log_mcap", "beta", "fin"):
            if getattr(self, name).shape != (n,):
                raise ValueError(f"{name} has shape {getattr(self, name).shape}, expected {(n,)}")

    def group(self, which: Group) -> BoolArray:
        if which == "FIN":
            return self.fin.copy()
        if which == "NONFIN":
            return ~self.fin
        return np.ones(len(self.ids), dtype=bool)


@dataclass(frozen=True, slots=True)
class FactorSpec:
    name: str
    sign: int  # +1: a higher raw value is more attractive; -1: a lower one is
    accounting: bool = False  # transformed inside FIN and non-FIN separately
    applies_to: Group = "ALL"  # a factor not defined for a group is missing there
    sector_neutral: bool = True  # False for industry momentum (F06)

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("a factor needs a name")
        if self.sign not in (1, -1):
            raise ValueError(f"{self.name}: sign must be +1 or -1")
        if self.applies_to != "ALL" and not self.accounting:
            raise ValueError(f"{self.name}: only an accounting factor is limited to one group")


# -------------------------------------------------------------------------------- steps


def _valid(values: FloatArray) -> BoolArray:
    out: BoolArray = np.isfinite(values)
    return out


def winsorise(
    values: FloatArray,
    *,
    robust_z: float = 5.0,
    fallback_percentiles: tuple[float, float] = (1.0, 99.0),
) -> tuple[FloatArray, int]:
    """Step 2. Clip at ``median +/- robust_z x 1.4826 x MAD``; where the MAD is zero, at
    the fallback percentiles. Returns the clipped values and how many were changed."""
    out = values.astype(np.float64, copy=True)
    valid = _valid(out)
    if not valid.any():
        return out, 0
    data = out[valid]
    centre = float(np.median(data))
    mad = float(np.median(np.abs(data - centre)))
    if mad > 0:
        reach = robust_z * MAD_TO_SD * mad
        low, high = centre - reach, centre + reach
    else:
        low, high = (float(q) for q in np.percentile(data, fallback_percentiles))
    clipped = np.clip(data, low, high)
    out[valid] = clipped
    return out, int((clipped != data).sum())


def rank_gauss(values: FloatArray) -> FloatArray:
    """Step 4. ``Phi^-1((rank - 0.5) / N)`` over the valid values; ties share the
    average rank."""
    out = np.full(values.shape, np.nan)
    valid = _valid(values)
    count = int(valid.sum())
    if count:
        ranks = rankdata(values[valid], method="average")
        out[valid] = ndtri((ranks - 0.5) / count)
    return out


def standardise(values: FloatArray) -> FloatArray:
    """Step 6. Mean 0 and standard deviation 1 (population) across the valid values;
    values that do not vary carry no information and become missing."""
    out = np.full(values.shape, np.nan)
    valid = _valid(values)
    if valid.sum() < 2:
        return out
    data = values[valid]
    if np.ptp(data) == 0:
        return out
    spread = float(data.std())
    out[valid] = (data - data.mean()) / spread
    return out


def merged_sectors(
    sector: Sequence[str], macro_sector: Sequence[str], *, min_names: int
) -> tuple[list[str], int]:
    """Step 5's sector rule: a sector with fewer than ``min_names`` names takes the label
    of its macro-sector. Returns the labels and the number of sectors merged."""
    named = [s or UNKNOWN for s in sector]
    counts = Counter(named)
    small = {s for s, count in counts.items() if count < min_names}
    labels = [
        f"macro:{macro_sector[i] or UNKNOWN}" if s in small else s for i, s in enumerate(named)
    ]
    return labels, len(small)


def neutralise(
    z: FloatArray,
    *,
    sectors: Sequence[str] | None,
    log_mcap: FloatArray,
    beta: FloatArray,
) -> FloatArray:
    """Step 5. Residual of an OLS of ``z`` on sector dummies (an intercept when
    ``sectors`` is None), log market cap and beta. A name without one of the regressors
    gets no residual. Too few names to estimate the regression gives no residual at all.
    """
    out = np.full(z.shape, np.nan)
    rows = _valid(z) & _valid(log_mcap) & _valid(beta)
    count = int(rows.sum())
    if count == 0:
        return out
    if sectors is None:
        dummies = np.ones((count, 1))
    else:
        used = [sectors[int(i)] for i in np.flatnonzero(rows)]
        names = sorted(set(used))
        column = {name: j for j, name in enumerate(names)}
        dummies = np.zeros((count, len(names)))
        dummies[np.arange(count), [column[name] for name in used]] = 1.0
    design = np.column_stack([dummies, log_mcap[rows], beta[rows]])
    if count <= design.shape[1]:
        return out
    coefficients, *_ = np.linalg.lstsq(design, z[rows], rcond=None)
    out[rows] = z[rows] - design @ coefficients
    return out


# ------------------------------------------------------------------- one factor, one date


@dataclass(frozen=True)
class Processed:
    name: str
    z: FloatArray  # neutralised, mean 0, sd 1; 0 where missing
    isna: BoolArray  # the ``isna_<factor>`` flag
    z_plain: FloatArray  # steps 1-4 and 6 without the neutralisation; NaN where missing
    covered: bool  # False: the coverage gate closed the factor on this date
    coverage: float
    notes: dict[str, int] = field(default_factory=dict)


def preprocess_factor(
    values: FloatArray, spec: FactorSpec, section: CrossSection, config: PreprocessConfig
) -> Processed:
    """Steps 1 to 8 for one factor on one date."""
    n = len(section.ids)
    if values.shape != (n,):
        raise ValueError(f"{spec.name}: values have shape {values.shape}, expected {(n,)}")
    applies = section.tradable & section.group(spec.applies_to)
    valid = applies & _valid(values)
    coverage = float(valid.sum() / applies.sum()) if applies.any() else 0.0
    covered = coverage >= config.min_coverage
    out = np.full(n, np.nan)
    plain = np.full(n, np.nan)
    notes = {"clipped": 0, "sectors_merged": 0, "groups_too_small": 0, "no_regressors": 0}
    if covered:
        split = spec.accounting and spec.applies_to == "ALL"
        groups = [valid & ~section.fin, valid & section.fin] if split else [valid]
        for members in groups:
            index = np.flatnonzero(members)
            if len(index) == 0:
                continue
            if len(index) < config.min_group_names:
                notes["groups_too_small"] += 1
                continue
            clipped, changed = winsorise(
                values[index],
                robust_z=config.robust_z,
                fallback_percentiles=config.fallback_percentiles,
            )
            notes["clipped"] += changed
            ranked = rank_gauss(clipped * spec.sign)
            plain[index] = standardise(ranked)
            sectors = None
            if spec.sector_neutral:
                sectors, merged = merged_sectors(
                    [section.sector[i] for i in index],
                    [section.macro_sector[i] for i in index],
                    min_names=config.min_sector_names,
                )
                notes["sectors_merged"] += merged
            residual = neutralise(
                ranked,
                sectors=sectors,
                log_mcap=section.log_mcap[index],
                beta=section.beta[index],
            )
            notes["no_regressors"] += int((~_valid(residual)).sum())
            out[index] = standardise(residual)
    isna = ~_valid(out)
    return Processed(
        name=spec.name,
        z=np.where(isna, 0.0, out),
        isna=isna,
        z_plain=plain,
        covered=covered,
        coverage=coverage,
        notes=notes,
    )


# ----------------------------------------------------------------- all factors, one date


@dataclass(frozen=True)
class DateFactors:
    day: dt.date
    ids: tuple[int, ...]
    factors: dict[str, Processed]
    missing_share: FloatArray  # of the factors of the stock's group; NaN outside the universe
    scored: BoolArray  # tradable and missing no more than the allowed share

    def matrix(self) -> FloatArray:
        """``(names, factors)`` array of the preprocessed values, in factor order."""
        return np.column_stack([p.z for p in self.factors.values()])

    def isna_matrix(self) -> BoolArray:
        return np.column_stack([p.isna for p in self.factors.values()])


def preprocess_date(
    raw: Mapping[str, FloatArray],
    specs: Sequence[FactorSpec],
    section: CrossSection,
    config: PreprocessConfig,
) -> DateFactors:
    """Preprocess every factor of one date and decide which stocks can be scored
    (step 7: a stock missing more than ``max_missing_share`` of the factors of its group,
    FIN or non-FIN, is left out). A factor closed by the coverage gate counts as missing
    for every stock."""
    names = [spec.name for spec in specs]
    if len(set(names)) != len(names):
        raise ValueError("factor names must be unique")
    absent = [name for name in names if name not in raw]
    if absent:
        raise ValueError(f"no raw values for factors {absent}")
    factors = {
        spec.name: preprocess_factor(raw[spec.name], spec, section, config) for spec in specs
    }
    n = len(section.ids)
    missing = np.zeros(n)
    expected = np.zeros(n)
    for spec in specs:
        in_group = section.group(spec.applies_to)
        expected += in_group
        missing += in_group & factors[spec.name].isna
    share = np.full(n, np.nan)
    judged = section.tradable & (expected > 0)
    share[judged] = missing[judged] / expected[judged]
    scored = judged & (np.nan_to_num(share, nan=1.0) <= config.max_missing_share)
    return DateFactors(section.day, section.ids, factors, share, scored)


def preprocess_panel(
    values: FloatArray,
    spec: FactorSpec,
    sections: Sequence[CrossSection],
    config: PreprocessConfig,
) -> tuple[FloatArray, BoolArray]:
    """One factor over many dates: row ``t`` of ``values`` with ``sections[t]``. Returns
    the preprocessed values and the ``isna`` flags. Each row is processed on its own."""
    if values.ndim != 2 or len(values) != len(sections):
        raise ValueError("values need one row per cross-section")
    z = np.zeros(values.shape)
    isna = np.ones(values.shape, dtype=bool)
    for t, section in enumerate(sections):
        done = preprocess_factor(values[t], spec, section, config)
        z[t], isna[t] = done.z, done.isna
    return z, isna


# ------------------------------------------------------------------- fitted through time


@dataclass(frozen=True, slots=True)
class FitRecord:
    """The data a fitted object was estimated on."""

    fit_start: dt.date
    fit_end: dt.date
    rows: int

    def __post_init__(self) -> None:
        if self.fit_end < self.fit_start:
            raise ValueError("fit_end is before fit_start")
        if self.rows < 1:
            raise ValueError("a fit needs at least one row")


def check_fit(record: FitRecord, *, train_end: dt.date) -> None:
    """Pitfall P20: refuse an object fitted on data after the end of the training fold."""
    if record.fit_end > train_end:
        raise LeakageError(
            f"fitted on {record.fit_start}..{record.fit_end}, past the end of the training "
            f"data on {train_end}"
        )


class TimeSeriesScaler:
    """Median and MAD of each feature over a window of dates, for inputs that are scaled
    through time instead of across names. It records what it was fitted on."""

    def __init__(self, centre: FloatArray, scale: FloatArray, record: FitRecord) -> None:
        self.centre, self.scale, self.record = centre, scale, record

    @classmethod
    def fit(cls, values: FloatArray, dates: Sequence[dt.date]) -> TimeSeriesScaler:
        """``values``: one row per date, one column per feature; NaN is ignored."""
        if values.ndim != 2 or len(values) != len(dates) or not len(dates):
            raise ValueError("values need one row per date, and at least one date")
        centre = np.nanmedian(values, axis=0)
        scale = MAD_TO_SD * np.nanmedian(np.abs(values - centre), axis=0)
        if not (np.isfinite(scale) & (scale > 0)).all():
            raise ValueError("a feature does not vary over the fit window")
        return cls(centre, scale, FitRecord(min(dates), max(dates), len(dates)))

    def transform(self, values: FloatArray, *, train_end: dt.date) -> FloatArray:
        """Scale ``values``; ``train_end`` is the last date the caller may have learned
        from, and a scaler fitted past it is refused."""
        check_fit(self.record, train_end=train_end)
        out: FloatArray = (values - self.centre) / self.scale
        return out
