"""Stage A: single-factor validation (spec 04 s4.3; ticket P2-14).

For each factor and horizon, on the tradable universe:

- the daily Spearman rank IC between the preprocessed factor and the forward return:
  mean, sd, ICIR, Newey-West t-statistic with ``lags = h``;
- decile returns, equal- and cap-weighted (caps winsorised at the 80th percentile), the
  top-minus-bottom spread, decile turnover, and the IC decay at lags 1, 5, 21, 63, 126;
- the IC by sub-period, by size tercile and, when regime labels are given, by regime;
- the status: a factor is live if its full-sample t is at least 3.0, its IC since 2018
  has the same sign with t at least 1.5, and its decile monotonicity is at least 0.7.

The factor panels are the output of ``bt.factors.preprocess`` (sign applied, so a working
factor has a positive IC) with NaN where a name has no value. The target of row ``t`` is
the return from the close of ``t + 1`` to the close of ``t + 1 + h``; any panel aligned
that way can be passed. ``forward_returns`` builds the plain total-return label;
``bt.signals.targets`` builds the residual label of spec 04 s4.2 (pass its ``residual``).

The decile spreads are before costs and are not backtests: nothing here trades. The
t-statistics treat the dates on which an IC exists as consecutive.
"""

from __future__ import annotations

import datetime as dt
import html
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

from bt.eval import metrics
from bt.factors.config import PreprocessConfig, StageAConfig
from bt.factors.preprocess import CrossSection, FactorSpec, preprocess_panel
from bt.factors.price_volume import lag

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
Status = Literal["LIVE", "CANDIDATE"]
YEAR = 252
SIZE_LABELS = ("small", "mid", "large")
REPORT_PREFIX = "stage-a-"


# ------------------------------------------------------------------------------- inputs


def forward_returns(prices: FloatArray, horizon: int, *, skip: int = 1) -> FloatArray:
    """The label of row ``t``: the return from the close of ``t + skip`` to the close of
    ``t + skip + horizon``. It reads the future on purpose and is never a feature."""
    if horizon < 1 or skip < 0:
        raise ValueError("the horizon is at least 1 session and the skip is not negative")
    out = np.full(prices.shape, np.nan)
    rows = len(prices) - skip - horizon
    if rows > 0:
        out[:rows] = prices[skip + horizon :] / prices[skip : skip + rows] - 1.0
    return out


def preprocessed_scores(
    raw: Mapping[str, FloatArray],
    specs: Mapping[str, FactorSpec],
    sections: Sequence[CrossSection],
    config: PreprocessConfig,
) -> dict[str, FloatArray]:
    """Raw factor panels through the per-date pipeline of ``bt.factors.preprocess``,
    with NaN (not the pipeline's 0) where a name has no value, so that a missing value
    is not ranked as an average one."""
    out = {}
    for name, values in raw.items():
        z, isna = preprocess_panel(values, specs[name], sections, config)
        out[name] = np.where(isna, np.nan, z)
    return out


@dataclass(frozen=True)
class StageAInputs:
    """Panels are ``(sessions, names)``. ``factors`` holds preprocessed values with NaN
    where a name has none; ``targets`` maps a horizon to its label panel."""

    sessions: tuple[dt.date, ...]
    factors: Mapping[str, FloatArray]
    targets: Mapping[int, FloatArray]
    universe: BoolArray
    mcap: FloatArray
    regime: tuple[str, ...] | None = None  # one label per session; no model yet (P3-07)

    def __post_init__(self) -> None:
        rows = len(self.sessions)
        if rows < 2 or self.universe.ndim != 2 or len(self.universe) != rows:
            raise ValueError("the universe needs one row per session, and two sessions at least")
        if any(b <= a for a, b in zip(self.sessions, self.sessions[1:], strict=False)):
            raise ValueError("sessions must be strictly increasing")
        if not self.factors or not self.targets:
            raise ValueError("at least one factor and one target are needed")
        panels = {"mcap": self.mcap, **self.factors}
        panels.update({f"target {h}": panel for h, panel in self.targets.items()})
        for name, panel in panels.items():
            if panel.shape != self.universe.shape:
                raise ValueError(f"{name} has shape {panel.shape}, expected {self.universe.shape}")
        if any(h < 1 for h in self.targets):
            raise ValueError("a horizon is a positive number of sessions")
        if self.regime is not None and len(self.regime) != rows:
            raise ValueError("regime needs one label per session")


# ------------------------------------------------------------------------------ results


@dataclass(frozen=True, slots=True)
class ICStats:
    mean: float
    sd: float
    icir: float  # mean / sd x sqrt(252 / h)
    t_nw: float  # Newey-West, lags = h (the spec's statistic)
    t_non_overlapping: float  # plain t on every h-th date
    observations: int


@dataclass(frozen=True, slots=True)
class Slice:
    label: str
    mean_ic: float
    t_nw: float
    observations: int


@dataclass(frozen=True, slots=True)
class Spread:
    mean: float  # per h sessions
    annualised: float  # mean x 252 / h
    t_nw: float
    positive_share: float


@dataclass(frozen=True)
class FactorHorizon:
    factor: str
    horizon: int
    ic: ICStats
    coverage: float  # mean share of the universe with a value
    deciles_equal: tuple[float, ...]  # mean forward return per decile, lowest score first
    deciles_cap: tuple[float, ...]
    spread_equal: Spread
    spread_cap: Spread
    monotonicity: float
    turnover_top: float  # share of the top decile replaced over h sessions
    turnover_bottom: float
    decay: Mapping[int, float]  # mean IC of the factor as it was L sessions earlier
    half_life: int | None
    sub_periods: tuple[Slice, ...]
    size: tuple[Slice, ...]
    regimes: tuple[Slice, ...]
    ic_series: FloatArray = field(repr=False, compare=False)  # one per session, NaN where none


@dataclass(frozen=True, slots=True)
class FactorStatus:
    factor: str
    status: Status
    reasons: tuple[str, ...]  # why it is not live; empty for a live factor


@dataclass(frozen=True)
class StageAReport:
    first: dt.date
    last: dt.date
    sessions: int
    primary_horizon: int
    results: Mapping[tuple[str, int], FactorHorizon]
    status: Mapping[str, FactorStatus]
    notes: tuple[str, ...]

    @property
    def factors(self) -> tuple[str, ...]:
        return tuple(self.status)

    @property
    def horizons(self) -> tuple[int, ...]:
        return tuple(sorted({h for _, h in self.results}))

    def to_dict(self) -> dict[str, Any]:
        results = []
        for result in self.results.values():
            row = asdict(result)
            del row["ic_series"]
            row["decay"] = {str(k): v for k, v in result.decay.items()}
            results.append(row)
        plain: dict[str, Any] = _plain(
            {
                "first": self.first.isoformat(),
                "last": self.last.isoformat(),
                "sessions": self.sessions,
                "primary_horizon": self.primary_horizon,
                "status": [asdict(s) for s in self.status.values()],
                "results": results,
                "notes": list(self.notes),
            }
        )
        return plain

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)


def _plain(value: Any) -> Any:
    """JSON has no NaN: a statistic that could not be computed becomes null."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    return value


# -------------------------------------------------------------------------- statistics


def rank_ic_series(
    scores: FloatArray, target: FloatArray, members: BoolArray, min_names: int
) -> FloatArray:
    """Spearman correlation of each row's scores and targets over the members that have
    both. NaN where fewer than ``min_names`` do, or where one side is constant."""
    both = members & np.isfinite(scores) & np.isfinite(target)
    count = both.sum(axis=1)
    out = np.full(len(scores), np.nan)
    rows = np.flatnonzero(count >= max(min_names, 3))
    if not len(rows):
        return out
    used = both[rows]
    n = count[rows][:, None]
    centred = []
    for panel in (scores, target):
        ranked = rankdata(np.where(used, panel[rows], np.nan), axis=1, nan_policy="omit")
        ranked = np.where(used, ranked, 0.0)
        centred.append(np.where(used, ranked - ranked.sum(axis=1, keepdims=True) / n, 0.0))
    a, b = centred
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = (a * b).sum(axis=1) / np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    out[rows] = np.where(np.isfinite(ic), ic, np.nan)
    return out


def _t_nw(values: FloatArray, lags: int) -> float:
    x = values[np.isfinite(values)]
    if len(x) <= lags + 2 or np.ptp(x) == 0:
        return math.nan
    return metrics.mean_t_stat(x, lags=lags)


def ic_stats(ic: FloatArray, horizon: int) -> ICStats:
    x = ic[np.isfinite(ic)]
    if len(x) < 3 or np.ptp(x) == 0:
        return ICStats(math.nan, math.nan, math.nan, math.nan, math.nan, len(x))
    return ICStats(
        mean=float(x.mean()),
        sd=float(x.std(ddof=1)),
        icir=metrics.icir(x, periods=YEAR, horizon=horizon),
        t_nw=_t_nw(x, horizon),
        t_non_overlapping=_t_nw(x[::horizon], 0),
        observations=len(x),
    )


def _slice(label: str, ic: FloatArray, horizon: int) -> Slice:
    x = ic[np.isfinite(ic)]
    mean = float(x.mean()) if len(x) else math.nan
    return Slice(label, mean, _t_nw(x, horizon), len(x))


def _spread(values: FloatArray, horizon: int) -> Spread:
    x = values[np.isfinite(values)]
    if not len(x):
        return Spread(math.nan, math.nan, math.nan, math.nan)
    mean = float(x.mean())
    return Spread(mean, mean * YEAR / horizon, _t_nw(x, horizon), float((x > 0).mean()))


def size_terciles(universe: BoolArray, mcap: FloatArray) -> tuple[BoolArray, ...]:
    """Membership of the small, mid and large third of each row's universe by market
    cap (the first groups take the remainder). Names without a market cap are in none."""
    groups = tuple(np.zeros(universe.shape, dtype=bool) for _ in SIZE_LABELS)
    for t in range(len(universe)):
        names = np.flatnonzero(universe[t] & np.isfinite(mcap[t]))
        order = names[np.argsort(mcap[t, names], kind="mergesort")]
        for group, part in zip(groups, np.array_split(order, len(groups)), strict=True):
            group[t, part] = True
    return groups


@dataclass(frozen=True)
class _Deciles:
    equal: FloatArray  # (sessions, deciles)
    cap: FloatArray
    turnover_top: float
    turnover_bottom: float


def decile_returns(
    scores: FloatArray,
    target: FloatArray,
    universe: BoolArray,
    mcap: FloatArray,
    horizon: int,
    config: StageAConfig,
) -> _Deciles:
    """Per date: the names with a score and a target, sorted by score and cut into
    equal-count deciles (the first take the remainder). Cap weights are the market cap
    cut at the date's ``cap_weight_percentile``. Turnover compares a decile with the
    same decile ``horizon`` sessions earlier."""
    rows, buckets = len(scores), config.deciles
    equal = np.full((rows, buckets), np.nan)
    cap = np.full((rows, buckets), np.nan)
    both = universe & np.isfinite(scores) & np.isfinite(target)
    ends: dict[int, tuple[frozenset[int], frozenset[int]]] = {}
    for t in np.flatnonzero(both.sum(axis=1) >= max(config.min_names, buckets)):
        names = np.flatnonzero(both[t])
        order = names[np.argsort(scores[t, names], kind="mergesort")]
        sized = np.isfinite(mcap[t, order]) & (mcap[t, order] > 0)
        ceiling = (
            np.percentile(mcap[t, order][sized], config.cap_weight_percentile)
            if sized.any()
            else math.nan
        )
        parts = np.array_split(order, buckets)
        for d, part in enumerate(parts):
            equal[t, d] = target[t, part].mean()
            weights = np.where(
                np.isfinite(mcap[t, part]) & (mcap[t, part] > 0),
                np.minimum(mcap[t, part], ceiling),
                0.0,
            )
            if weights.sum() > 0:
                cap[t, d] = float(weights @ target[t, part] / weights.sum())
        ends[int(t)] = (frozenset(parts[0].tolist()), frozenset(parts[-1].tolist()))
    replaced: tuple[list[float], list[float]] = ([], [])
    for row, now in ends.items():
        before = ends.get(row - horizon)
        if before is not None:
            for side in (0, 1):
                replaced[side].append(1.0 - len(now[side] & before[side]) / len(now[side]))
    bottom, top = (float(np.mean(side)) if side else math.nan for side in replaced)
    return _Deciles(equal, cap, top, bottom)


def _column_means(values: FloatArray) -> tuple[float, ...]:
    seen = np.isfinite(values)
    count = seen.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        means = np.where(seen, values, 0.0).sum(axis=0) / count
    return tuple(float(m) if c else math.nan for m, c in zip(means, count, strict=True))


# ------------------------------------------------------------------------- one factor


def validate_factor(
    name: str,
    horizon: int,
    inputs: StageAInputs,
    config: StageAConfig,
    terciles: Sequence[BoolArray] | None = None,
) -> FactorHorizon:
    scores, target = inputs.factors[name], inputs.targets[horizon]
    universe = inputs.universe
    ic = rank_ic_series(scores, target, universe, config.min_names)

    members = universe.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = (universe & np.isfinite(scores)).sum(axis=1) / members
    coverage = float(share[members > 0].mean()) if (members > 0).any() else math.nan

    deciles = decile_returns(scores, target, universe, inputs.mcap, horizon, config)
    equal_means = _column_means(deciles.equal)

    decay = {0: ic_stats(ic, horizon).mean}
    for lag_sessions in config.decay_lags_sessions:
        earlier = rank_ic_series(lag(scores, lag_sessions), target, universe, config.min_names)
        finite = earlier[np.isfinite(earlier)]
        decay[lag_sessions] = float(finite.mean()) if len(finite) else math.nan
    known = {k: v for k, v in decay.items() if math.isfinite(v)}
    half_life = metrics.half_life(known) if known.get(0, 0.0) > 0 else None

    days = np.array(inputs.sessions)
    sub_periods = tuple(
        _slice(period.name, ic[(days >= period.start) & (days <= period.last)], horizon)
        for period in config.sub_periods
    )
    groups = size_terciles(universe, inputs.mcap) if terciles is None else terciles
    floor = max(5, config.min_names // len(SIZE_LABELS))
    size = tuple(
        _slice(label, rank_ic_series(scores, target, group, floor), horizon)
        for label, group in zip(SIZE_LABELS, groups, strict=True)
    )
    regimes: tuple[Slice, ...] = ()
    if inputs.regime is not None:
        labels = np.array(inputs.regime)
        regimes = tuple(
            _slice(label, ic[labels == label], horizon) for label in sorted(set(inputs.regime))
        )

    return FactorHorizon(
        factor=name,
        horizon=horizon,
        ic=ic_stats(ic, horizon),
        coverage=coverage,
        deciles_equal=equal_means,
        deciles_cap=_column_means(deciles.cap),
        spread_equal=_spread(deciles.equal[:, -1] - deciles.equal[:, 0], horizon),
        spread_cap=_spread(deciles.cap[:, -1] - deciles.cap[:, 0], horizon),
        monotonicity=(
            metrics.monotonicity(equal_means) if all(map(math.isfinite, equal_means)) else math.nan
        ),
        turnover_top=deciles.turnover_top,
        turnover_bottom=deciles.turnover_bottom,
        decay=decay,
        half_life=half_life,
        sub_periods=sub_periods,
        size=size,
        regimes=regimes,
        ic_series=ic,
    )


def factor_status(
    result: FactorHorizon, sessions: Sequence[dt.date], config: StageAConfig
) -> FactorStatus:
    """The live rule of spec 04 s4.3, on one horizon. The preprocessing has applied the
    factor's sign, so the full-sample t must be positive."""
    live = config.live
    reasons = []
    if not result.ic.t_nw >= live.min_t:
        reasons.append(f"full-sample t {_number(result.ic.t_nw, 2)} is below {live.min_t:g}")
    days = np.array(sessions)
    recent = _slice("recent", result.ic_series[days >= live.recent_from], result.horizon)
    same_sign = recent.mean_ic * result.ic.mean > 0
    if not (same_sign and abs(recent.t_nw) >= live.min_recent_t):
        reasons.append(
            f"IC since {live.recent_from.isoformat()}: mean {_number(recent.mean_ic, 4)}, "
            f"t {_number(recent.t_nw, 2)} over {recent.observations} dates; needs the sign of "
            f"the full sample and t of {live.min_recent_t:g}"
        )
    if not result.monotonicity >= live.min_monotonicity:
        reasons.append(
            f"decile monotonicity {_number(result.monotonicity, 2)} is below "
            f"{live.min_monotonicity:g}"
        )
    return FactorStatus(result.factor, "CANDIDATE" if reasons else "LIVE", tuple(reasons))


def stage_a(inputs: StageAInputs, config: StageAConfig, *, primary_horizon: int) -> StageAReport:
    """Every factor on every horizon, and the status of each factor on the primary one."""
    if primary_horizon not in inputs.targets:
        raise ValueError(f"no target for the primary horizon of {primary_horizon} sessions")
    terciles = size_terciles(inputs.universe, inputs.mcap)
    results = {
        (name, horizon): validate_factor(name, horizon, inputs, config, terciles)
        for name in inputs.factors
        for horizon in sorted(inputs.targets)
    }
    status = {
        name: factor_status(results[name, primary_horizon], inputs.sessions, config)
        for name in inputs.factors
    }
    notes = [
        "Decile spreads are before costs; nothing here is a backtest.",
        "t-statistics are Newey-West with lags equal to the horizon, as the spec asks; "
        "the plain t on every h-th date is shown next to it.",
    ]
    if inputs.regime is None:
        notes.append("No regime labels were given: the IC by regime is not reported.")
    return StageAReport(
        first=inputs.sessions[0],
        last=inputs.sessions[-1],
        sessions=len(inputs.sessions),
        primary_horizon=primary_horizon,
        results=results,
        status=status,
        notes=tuple(notes),
    )


# ------------------------------------------------------------------------------- render


def _number(value: float | None, digits: int) -> str:
    if value is None or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _percent(value: float, digits: int = 1) -> str:
    return "n/a" if not math.isfinite(value) else f"{100.0 * value:.{digits}f}%"


def _table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    cells = "".join(f"<th>{html.escape(h)}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>" for row in rows
    )
    return f"<table><thead><tr>{cells}</tr></thead><tbody>{body}</tbody></table>"


def _slices(title: str, slices: Sequence[Slice]) -> str:
    if not slices:
        return ""
    rows = [
        [s.label, _number(s.mean_ic, 4), _number(s.t_nw, 2), str(s.observations)] for s in slices
    ]
    return f"<h4>{html.escape(title)}</h4>" + _table(["", "mean IC", "t", "dates"], rows)


_STYLE = (
    "body{font-family:system-ui,sans-serif;margin:2rem;color:#1a1a1a}"
    "table{border-collapse:collapse;margin:.5rem 0 1.25rem}"
    "th,td{border:1px solid #c8c8c8;padding:.25rem .6rem;text-align:right;font-size:.85rem}"
    "th:first-child,td:first-child{text-align:left}"
    "h2{margin-top:2.5rem}h3{margin-top:1.5rem}"
)


def render_html(report: StageAReport, *, title: str = "Stage A: single-factor validation") -> str:
    """The report as one self-contained HTML page: a summary row per factor on the
    primary horizon, then every factor on every horizon."""
    h = report.primary_horizon
    summary = []
    for name, status in report.status.items():
        r = report.results[name, h]
        summary.append(
            [
                name,
                status.status,
                _number(r.ic.mean, 4),
                _number(r.ic.icir, 2),
                _number(r.ic.t_nw, 2),
                _number(r.ic.t_non_overlapping, 2),
                _number(r.monotonicity, 2),
                _percent(r.spread_equal.annualised),
                _percent(r.turnover_top),
                "n/a" if r.half_life is None else str(r.half_life),
                _percent(r.coverage),
                "; ".join(status.reasons),
            ]
        )
    parts = [
        f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{html.escape(title)}</title><style>{_STYLE}</style></head><body>",
        f"<h1>{html.escape(title)}</h1>",
        f"<p>{report.first.isoformat()} to {report.last.isoformat()}, {report.sessions} sessions, "
        f"{len(report.status)} factors. Status on the {h}-session horizon.</p>",
        "<ul>" + "".join(f"<li>{html.escape(note)}</li>" for note in report.notes) + "</ul>",
        _table(
            [
                "factor",
                "status",
                "mean IC",
                "ICIR",
                "t (NW)",
                "t (every h-th date)",
                "monotonicity",
                "spread p.a.",
                "top decile turnover",
                "half-life",
                "coverage",
                "not live because",
            ],
            summary,
        ),
    ]
    for name in report.status:
        parts.append(f"<h2>{html.escape(name)}</h2>")
        for horizon in report.horizons:
            r = report.results[name, horizon]
            parts.append(f"<h3>{horizon} sessions</h3>")
            parts.append(
                _table(
                    ["mean IC", "sd", "ICIR", "t (NW)", "t (every h-th date)", "dates"],
                    [
                        [
                            _number(r.ic.mean, 4),
                            _number(r.ic.sd, 4),
                            _number(r.ic.icir, 2),
                            _number(r.ic.t_nw, 2),
                            _number(r.ic.t_non_overlapping, 2),
                            str(r.ic.observations),
                        ]
                    ],
                )
            )
            deciles = [str(d) for d in range(1, len(r.deciles_equal) + 1)]
            parts.append("<h4>Mean forward return by decile (1 = lowest score)</h4>")
            parts.append(
                _table(
                    ["weights", *deciles, "10 - 1", "t", "share > 0"],
                    [
                        [
                            label,
                            *(_percent(v, 2) for v in means),
                            _percent(spread.mean, 2),
                            _number(spread.t_nw, 2),
                            _percent(spread.positive_share),
                        ]
                        for label, means, spread in (
                            ("equal", r.deciles_equal, r.spread_equal),
                            ("cap", r.deciles_cap, r.spread_cap),
                        )
                    ],
                )
            )
            parts.append("<h4>IC of the factor as it was L sessions earlier</h4>")
            parts.append(
                _table(
                    [f"L = {k}" for k in r.decay],
                    [[_number(v, 4) for v in r.decay.values()]],
                )
            )
            parts.append(_slices("By sub-period", r.sub_periods))
            parts.append(_slices("By size tercile", r.size))
            parts.append(_slices("By regime", r.regimes))
    parts.append("</body></html>")
    return "\n".join(parts)


def save_report(report: StageAReport, directory: Path) -> tuple[Path, Path]:
    """Write the report as ``stage-a-<last session>.json`` and ``.html`` and return both
    paths. A report for the same last session replaces the earlier one. The research UI
    reads the JSON."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = f"{REPORT_PREFIX}{report.last.isoformat()}"
    json_path, html_path = directory / f"{stem}.json", directory / f"{stem}.html"
    json_path.write_text(report.to_json() + "\n", encoding="utf-8")
    html_path.write_text(render_html(report) + "\n", encoding="utf-8")
    return json_path, html_path
