"""Single-period optimiser (spec 07 s3; ticket P3-10).

``optimise`` maximises alpha less risk, trading costs and the cost of holding futures,
under the limits of the day. Where they cannot all be met it loosens turnover, then
style, then sector net limits, and as a last step only takes risk off: positions then move
towards nothing, those of a long-only book towards the benchmark. Bans, position limits,
participation and capital are never loosened. ``to_lots`` turns the answer into
whole shares and lots that still keep the limits.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from dataclasses import dataclass, replace

import cvxpy as cp
import numpy as np

from bt.common.config import RiskConfig
from bt.common.errors import BTError
from bt.common.logging import get_logger
from bt.portfolio.config import OptimiserConfig
from bt.portfolio.problem import (
    BoolArray,
    Constraints,
    FloatArray,
    Holdings,
    Inputs,
    LegCosts,
    Relaxed,
    build_constraints,
)
from bt.risk.model import Snapshot

log = get_logger(__name__)

# The solvers see weights in percent of NAV and an objective in basis points: numbers
# near one, where their tolerances make sense.
_UNIT, _SCALE = 0.01, 1e4
_SCS_SETTINGS = {"eps_abs": 1e-6, "eps_rel": 1e-6, "max_iters": 20_000}
_INFEASIBLE = ("infeasible", "infeasible_inaccurate")


class OptimiserError(BTError):
    """No solver returned an answer, or not even the last step has one."""


@dataclass(frozen=True)
class Step:
    name: str
    outcome: str  # optimal or infeasible
    solver: str


@dataclass(frozen=True)
class Solution:
    book: Holdings
    steps: tuple[Step, ...]
    constraints: Constraints  # those the book was solved under
    reduce_only: bool

    @property
    def relaxed(self) -> bool:
        return len(self.steps) > 1


@dataclass(frozen=True)
class _Fixed:
    """Parts of the book that are given: futures after lot rounding, names left alone."""

    futures: FloatArray
    index: FloatArray
    cash_unchanged: BoolArray


def risk_loadings(risk: Snapshot) -> FloatArray:
    """``M`` with ``|M x|^2`` = the factor variance of ``x``."""
    values, vectors = np.linalg.eigh(risk.factor_covariance)
    root = vectors * np.sqrt(np.maximum(values, 0.0))
    return np.asarray(root.T @ risk.exposures.T, dtype=np.float64)


def _leg_cost(trade: cp.Expression, costs: LegCosts, exponent: float) -> cp.Expression:
    """``trade`` in units of ``_UNIT``."""
    linear = cp.sum(
        cp.multiply(costs.buy * _UNIT, cp.pos(trade))
        + cp.multiply(costs.sell * _UNIT, cp.neg(trade))
    )
    if not costs.impact.any():
        return linear
    bent = cp.power(cp.abs(trade), exponent, approx=False)  # the exact power cone
    return linear + cp.sum(cp.multiply(costs.impact * _UNIT**exponent, bent))


def _bounds(variable: cp.Expression, low: FloatArray, high: FloatArray) -> list[cp.Constraint]:
    """A value with no room is an equality: two inequalities around one point would leave
    an interior-point solver no interior."""
    pinned = high - low <= 1e-12
    out = [variable[pinned] == (low / _UNIT)[pinned]] if pinned.any() else []
    for bound, sign in ((low, -1), (high, 1)):
        rows = np.flatnonzero(np.isfinite(bound) & ~pinned)
        if len(rows):
            out.append(sign * variable[rows] <= sign * bound[rows] / _UNIT)
    return out


def _solve(
    inputs: Inputs,
    limits: Constraints,
    config: OptimiserConfig,
    *,
    reduce_only: bool = False,
    fixed: _Fixed | None = None,
) -> tuple[Holdings | None, str]:
    """``(book, solver)``; no book when the limits contradict each other."""
    held, costs = inputs.current, inputs.costs
    n, m = len(inputs.alpha), len(held.index)
    cash = cp.Variable(n)
    futures, index = (
        (cp.Variable(n), cp.Variable(m))
        if fixed is None
        else (cp.Constant(fixed.futures / _UNIT), cp.Constant(fixed.index / _UNIT))
    )
    x = cash + futures
    total = x + inputs.index_weights @ index
    active = total - limits.offset / _UNIT
    size = cp.abs(x)
    trade_cash, trade_futures = cash - held.cash / _UNIT, futures - held.futures / _UNIT
    traded = cp.abs(trade_cash) + cp.abs(trade_futures)
    still = limits.trade_max <= 0
    if fixed is not None:
        still = still | fixed.cash_unchanged
    # In units of _UNIT squared: volatility in percent, for weights in percent.
    deviation = cp.hstack(
        [
            (risk_loadings(inputs.risk) / _UNIT) @ active,
            cp.multiply(np.sqrt(inputs.risk.specific_variance) / _UNIT, active),
        ]
    )

    capital = cp.sum(cash) + inputs.margin @ cp.abs(futures) + inputs.index_margin @ cp.abs(index)
    if inputs.collateral is not None:
        capital = capital - inputs.collateral @ cash
    least, most = limits.cash_low, limits.cash_high
    if reduce_only:  # between where a position is and where it carries no risk
        least = np.maximum(least, np.minimum.reduce([held.cash, limits.offset, limits.name_high]))
        most = np.minimum(most, np.maximum(held.cash, limits.offset))
    rules = [
        *_bounds(cash, np.where(still, held.cash, least), np.where(still, held.cash, most)),
        *_bounds(x[~still], limits.name_low[~still], limits.name_high[~still]),
        traded[~still] <= (limits.trade_max / _UNIT)[~still],
        capital <= limits.capital / _UNIT,
    ]
    if fixed is None:
        low, high = limits.futures_low, limits.futures_high
        if reduce_only:
            low, high = np.minimum(held.futures, 0.0), np.maximum(held.futures, 0.0)
        rules += _bounds(
            futures, np.where(still, held.futures, low), np.where(still, held.futures, high)
        )
    if limits.index_gross is not None:
        rules += [index <= 0, cp.norm1(index) <= limits.index_gross / _UNIT]
    if not reduce_only:
        rules += [
            cp.abs(limits.net_rows @ total - limits.net_offset / _UNIT) <= limits.net_bound / _UNIT,
            cp.norm2(deviation) <= limits.daily_volatility / _UNIT**2,
            cp.sum(traded) <= limits.turnover / _UNIT,
        ]
        if len(limits.gross_bound):
            rules.append(
                limits.gross_rows @ size + limits.gross_on_index * cp.norm1(index)
                <= limits.gross_bound / _UNIT
            )
        if limits.top_ten is not None:
            rules.append(cp.sum_largest(size, min(10, n)) <= limits.top_ten / _UNIT)

    trading = (
        _leg_cost(trade_cash, costs.cash, costs.exponent)
        + _leg_cost(trade_futures, costs.futures, costs.exponent)
        + _leg_cost(index - held.index / _UNIT, costs.index, costs.exponent)
    )
    holding = costs.hold_futures @ cp.abs(futures) + costs.hold_index @ cp.abs(index)
    risk_weight = config.gamma_risk / max(inputs.exposure, 0.01)
    if reduce_only:
        risk_weight *= config.reduce_only_risk_multiple
    gain = 0.0 if reduce_only else (_SCALE * _UNIT * inputs.alpha) @ x
    objective = (
        gain
        - _SCALE * _UNIT**4 * risk_weight * cp.sum_squares(deviation)
        - _SCALE * config.gamma_trade * trading
        - _SCALE * _UNIT * config.gamma_hold * holding
    )
    problem = cp.Problem(cp.Maximize(objective), rules)

    failures = []
    for solver in config.solvers:
        settings = _SCS_SETTINGS if solver == "SCS" else {}
        try:
            with warnings.catch_warnings():  # an inaccurate answer is handled below
                warnings.simplefilter("ignore", UserWarning)
                problem.solve(solver=solver, **settings)
        except cp.SolverError as error:
            failures.append(f"{solver}: {error}")
            log.warning("optimiser_solver_failed", solver=solver, error=str(error))
            continue
        if problem.status in _INFEASIBLE:
            return None, solver
        if problem.status == "optimal":
            shares = np.maximum(cash.value, 0.0) * _UNIT
            if fixed is None:
                return Holdings(shares, futures.value * _UNIT, index.value * _UNIT), solver
            return Holdings(shares, fixed.futures, fixed.index), solver
        failures.append(f"{solver}: {problem.status}")
        log.warning("optimiser_solver_failed", solver=solver, error=problem.status)
    raise OptimiserError(f"no solver found an answer: {'; '.join(failures)}")


def _solve_again(
    inputs: Inputs,
    limits: Constraints,
    config: OptimiserConfig,
    *,
    reduce_only: bool,
    fixed: _Fixed | None = None,
) -> Holdings | None:
    """While rounding, a solver that gives up only means that this way is closed."""
    try:
        return _solve(inputs, limits, config, reduce_only=reduce_only, fixed=fixed)[0]
    except OptimiserError:
        return None


def _ladder(config: OptimiserConfig) -> Iterator[tuple[str, Relaxed, bool]]:
    r = config.relaxation
    yield "as_configured", Relaxed(), False
    yield "turnover", Relaxed(r.turnover), False
    yield "style", Relaxed(r.turnover, r.style), False
    yield "sector_net", Relaxed(r.turnover, r.style, r.sector_net), False
    yield "reduce_risk_only", Relaxed(r.turnover, r.style, r.sector_net), True


def optimise(inputs: Inputs, config: OptimiserConfig, risk: RiskConfig) -> Solution:
    """The book for the next session. Every step after the first is logged and in
    ``Solution.steps``. Raises when even taking risk off has no answer."""
    steps: list[Step] = []
    for name, relaxed, reduce_only in _ladder(config):
        limits = build_constraints(inputs, config, risk, relaxed)
        book, solver = _solve(inputs, limits, config, reduce_only=reduce_only)
        steps.append(Step(name, "infeasible" if book is None else "optimal", solver))
        if name != "as_configured":
            log.warning("optimiser_relaxed", step=name, outcome=steps[-1].outcome)
        if book is not None:
            return Solution(book, tuple(steps), limits, reduce_only)
    raise OptimiserError("not even taking risk off satisfies position, trade and capital limits")


def transfer_coefficient(alpha: FloatArray, risk: Snapshot, weights: FloatArray) -> float:
    """Correlation of the book with the one nobody constrains, ``Sigma^-1 alpha``
    (spec 07 s3.3 step 5)."""
    free = np.linalg.solve(risk.covariance(), alpha)
    if np.ptp(free) == 0 or np.ptp(weights) == 0:
        return float("nan")
    return float(np.corrcoef(free, weights)[0, 1])


# ------------------------------------------------------------------ whole shares and lots


@dataclass(frozen=True)
class LotSizes:
    """Value of one share and of one lot, as a fraction of NAV."""

    share: FloatArray
    lot: FloatArray  # zero where there is no future
    index_lot: FloatArray
    nav_inr: float


@dataclass(frozen=True)
class Rounded:
    book: Holdings
    violations: dict[str, float]  # empty: every limit the solution had still holds
    resolves: int  # times the whole book had to be solved again


def _search_lots(
    inputs: Inputs, limits: Constraints, target: Holdings, sizes: LotSizes, passes: int
) -> tuple[FloatArray, FloatArray]:
    """Lots close to the target in risk (spec 07 s3.6 step 2): each position starts at
    the nearer whole lot, then one at a time moves to the other if that lowers the
    variance of the difference. Leaving a position as it is stays an option, so there is
    always a lot count within the limits of the name."""
    held = inputs.current
    n = len(target.futures)
    trades = np.flatnonzero(np.abs(target.futures - held.futures) > 1e-12)
    k = len(held.index)
    loadings = np.vstack(
        [risk_loadings(inputs.risk), np.diag(np.sqrt(inputs.risk.specific_variance))]
    )
    columns = np.column_stack([loadings[:, trades], loadings @ inputs.index_weights])
    goal = np.concatenate([target.futures[trades], target.index])
    size = np.concatenate([sizes.lot[trades], sizes.index_lot])
    before = np.concatenate([held.futures[trades], held.index])
    options: list[FloatArray] = []
    for i, (want, one, now) in enumerate(zip(goal, size, before, strict=True)):
        found = {now}
        if one > 0:
            found |= {
                float(np.floor(want / one + 1e-9) * one),
                float(np.ceil(want / one - 1e-9) * one),
            }
        if i < len(trades):
            name = trades[i]
            others = target.cash[name]
            room = limits.trade_max[name]
            found = {
                f
                for f in found
                if f == now
                or (
                    limits.futures_low[name] - 1e-12 <= f <= limits.futures_high[name] + 1e-12
                    and limits.name_low[name] - 1e-12
                    <= others + f
                    <= limits.name_high[name] + 1e-12
                    and abs(f - now) <= room + 1e-12
                )
            }
        elif limits.index_gross is not None:
            found = {f for f in found if f <= 0 or f == now}
        options.append(np.array(sorted(found)))
    chosen = np.array([o[np.argmin(np.abs(o - w))] for o, w in zip(options, goal, strict=True)])
    if len(goal):
        gap = columns @ (chosen - goal)
        norms = (columns**2).sum(axis=0)
        for _ in range(passes):
            moved = False
            for i, option in enumerate(options):
                step = option - chosen[i]
                change = 2 * step * float(columns[:, i] @ gap) + step**2 * norms[i]
                best = int(np.argmin(change))
                if change[best] < -1e-18:
                    gap = gap + columns[:, i] * step[best]
                    chosen[i] = option[best]
                    moved = True
            if not moved:
                break
    futures = held.futures.copy()
    futures[trades] = chosen[: len(trades)]
    assert len(futures) == n
    return futures, chosen[len(trades) :] if k else held.index


def to_lots(
    solution: Solution, inputs: Inputs, sizes: LotSizes, config: OptimiserConfig
) -> Rounded:
    """Whole shares and lots (spec 07 s3.6). Futures are rounded first; where a limit is
    then broken, the shares are solved again around them. Where shares cannot make up for
    the lots, the whole book is solved again further from the limits, and rounded again.
    Trades in shares under the minimum size are dropped. What is still broken at the end
    is in ``violations``: such a book must not be sent."""
    rules, limits = config.rounding, _book_limits_apply(solution)
    smallest = max(rules.min_trade_inr / sizes.nav_inr, rules.min_trade_nav)
    target, best = solution.book, None
    margin = float(max(sizes.lot.max(initial=0.0), sizes.index_lot.max(initial=0.0))) / 4
    for attempt in range(rules.resolves + 1):
        if attempt:
            closer = _solve_again(
                inputs, limits.tightened(margin), config, reduce_only=solution.reduce_only
            )
            margin *= 2
            if closer is None:
                break
            target = closer
        futures, index = _search_lots(inputs, limits, target, sizes, rules.passes)
        found = _shares_around(target.cash, futures, index, inputs, limits, sizes, smallest, config,
                               solution.reduce_only)  # fmt: skip
        broken = limits.violations(inputs, found)
        if best is None or sum(broken.values()) < sum(best.violations.values()):
            best = Rounded(found, broken, attempt)
        if not broken:
            break
    assert best is not None
    if best.violations:
        log.warning("optimiser_rounding_broke_limits", limits=sorted(best.violations))
    return best


def _shares_around(
    cash: FloatArray,
    futures: FloatArray,
    index: FloatArray,
    inputs: Inputs,
    limits: Constraints,
    sizes: LotSizes,
    smallest: float,
    config: OptimiserConfig,
    reduce_only: bool,
) -> Holdings:
    """Whole shares beside the given futures: the target's own if they keep the limits,
    else solved again a few shares away from them."""
    whole, still = _whole_shares(cash, futures, inputs, limits, sizes.share, smallest)
    book = Holdings(whole, futures, index)
    if not limits.violations(inputs, book):
        return book
    tight = limits.tightened(2 * float(sizes.share.max()) + smallest)
    for unchanged in (still, np.zeros_like(still)):
        again = _solve_again(
            inputs, tight, config,
            reduce_only=reduce_only, fixed=_Fixed(futures, index, unchanged),
        )  # fmt: skip
        if again is None:
            continue
        whole, _ = _whole_shares(again.cash, futures, inputs, limits, sizes.share, smallest)
        book = Holdings(whole, futures, index)
        if not limits.violations(inputs, book):
            break
    return book


def _book_limits_apply(solution: Solution) -> Constraints:
    """Taking risk off is not held to the limits of the book as a whole."""
    limits = solution.constraints
    if not solution.reduce_only:
        return limits
    return replace(
        limits,
        net_bound=np.full_like(limits.net_bound, np.inf),
        gross_bound=np.full_like(limits.gross_bound, np.inf),
        top_ten=None,
        index_gross=None,
        daily_volatility=np.inf,
        turnover=np.inf,
    )


def _whole_shares(
    target: FloatArray,
    futures: FloatArray,
    inputs: Inputs,
    limits: Constraints,
    share: FloatArray,
    smallest: float,
) -> tuple[FloatArray, BoolArray]:
    """Trades in whole shares, rounded towards no trade, and which names do not trade. A
    name that would end outside its bounds trades one share more, and at least the smallest
    size where its volume allows that: a sale of one share is not worth a ticket."""
    held = inputs.current.cash
    trade = target - held
    whole = np.trunc(trade / share + np.sign(trade) * 1e-9) * share
    small = np.abs(whole) < smallest
    whole = np.where(small, 0.0, whole)
    out = np.where((target <= 1e-9) & (held > 0) & ~small, 0.0, held + whole)
    over = out + futures - limits.name_high
    under = limits.name_low - out - futures
    movable = limits.trade_max > 0
    least = np.minimum(smallest, limits.trade_max)
    for gap, sign in ((over, -1), (under, 1)):
        # Of a trade the other way that is made anyway, only as much as is needed.
        done = np.maximum(sign * (out - held), 0.0)
        size = np.maximum(gap, np.where(sign * (out - held) >= 0, least - done, 0.0))
        shares = np.ceil(size / share - 1e-9)
        out = np.where(movable & (gap > 1e-9), out + sign * shares * share, out)
    out = np.maximum(out, 0.0)
    return out, np.abs(out - held) < 1e-12
