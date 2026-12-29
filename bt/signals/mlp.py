"""Stage C, member C3: a small neural network, several seeds averaged (spec 04 s4.5;
ticket P3-04).

Three hidden layers (64, 32, 16), each linear, batch-norm, SiLU, dropout; one linear
output. A batch is one date, and the loss is minus the Pearson correlation of output and
label across the names of that date (or the mean squared error). Adam; an L1 penalty on
the first layer's weights; early stopping on the mean daily rank IC of the validation
window. The window and its purge are those of the tree members
(``bt.signals.members.training_window``).

The correlation loss leaves the scale of the output free, so each seed's predictions are
rank-gaussed within their date before the seeds are averaged.

Written on numpy: the network has a few thousand weights, and a deep-learning library
would be by far the largest dependency of the project (ADR 0048). The gradients are
checked against finite differences in the tests.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from bt.common.hashing import sha256_hex
from bt.factors.preprocess import FitRecord, LeakageError, rank_gauss
from bt.signals.config import MembersConfig, MLPConfig
from bt.signals.linear import Samples, mean_date_rank_ic
from bt.signals.members import Window, group_sizes, training_window

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]
IntArray = NDArray[np.int64]
Params = dict[str, FloatArray]

MLP = "mlp"
MIN_BATCH = 3  # names a date needs to be a batch: a correlation of two is always 1
_BN_EPS = 1e-5


# ------------------------------------------------------------------------------- network


def _silu(x: FloatArray) -> tuple[FloatArray, FloatArray]:
    """``x / (1 + exp(-x))`` and its derivative."""
    gate = 0.5 * (1.0 + np.tanh(0.5 * x))
    return x * gate, gate * (1.0 + x * (1.0 - gate))


class Network:
    """Weights and running batch-norm statistics of one network."""

    def __init__(self, inputs: int, config: MLPConfig, rng: np.random.Generator) -> None:
        self.config = config
        self.sizes = (inputs, *config.hidden)
        self.params: Params = {}
        self.running: Params = {}
        for k, (fan_in, fan_out) in enumerate(zip(self.sizes, self.sizes[1:], strict=False)):
            # He initialisation; no bias: batch-norm's shift takes its place
            self.params[f"w{k}"] = rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))
            self.params[f"scale{k}"] = np.ones(fan_out)
            self.params[f"shift{k}"] = np.zeros(fan_out)
            self.running[f"mean{k}"] = np.zeros(fan_out)
            self.running[f"var{k}"] = np.ones(fan_out)
        last = self.sizes[-1]
        self.params["w_out"] = rng.normal(0.0, np.sqrt(1.0 / last), last)
        self.params["b_out"] = np.zeros(1)

    @property
    def depth(self) -> int:
        return len(self.config.hidden)

    def predict(self, x: FloatArray) -> FloatArray:
        """Output with the running batch-norm statistics and no dropout: the value for a
        name does not depend on the other names passed with it."""
        h = x
        for k in range(self.depth):
            z = h @ self.params[f"w{k}"]
            z = (z - self.running[f"mean{k}"]) / np.sqrt(self.running[f"var{k}"] + _BN_EPS)
            h, _ = _silu(z * self.params[f"scale{k}"] + self.params[f"shift{k}"])
        return np.asarray(h @ self.params["w_out"] + self.params["b_out"], dtype=np.float64)

    def gradients(
        self, x: FloatArray, y: FloatArray, masks: Sequence[FloatArray]
    ) -> tuple[float, Params, Params]:
        """Loss of one batch, its gradient, and the batch statistics of each layer.
        ``masks`` are the dropout masks, already divided by the share kept."""
        n = len(x)
        inputs, normed, spreads, slopes = [], [], [], []
        stats: Params = {}
        h = x
        for k in range(self.depth):
            inputs.append(h)
            z = h @ self.params[f"w{k}"]
            mean, var = z.mean(axis=0), z.var(axis=0)
            stats[f"mean{k}"], stats[f"var{k}"] = mean, var
            spread = np.sqrt(var + _BN_EPS)
            unit = (z - mean) / spread
            h, slope = _silu(unit * self.params[f"scale{k}"] + self.params[f"shift{k}"])
            h = h * masks[k]
            normed.append(unit)
            spreads.append(spread)
            slopes.append(slope)
        out = h @ self.params["w_out"] + self.params["b_out"]
        loss, d_out = _loss(out, y, self.config.loss)

        grads: Params = {"w_out": h.T @ d_out, "b_out": np.array([d_out.sum()])}
        d_h = np.outer(d_out, self.params["w_out"])
        for k in reversed(range(self.depth)):
            d_affine = d_h * masks[k] * slopes[k]
            grads[f"scale{k}"] = (d_affine * normed[k]).sum(axis=0)
            grads[f"shift{k}"] = d_affine.sum(axis=0)
            d_unit = d_affine * self.params[f"scale{k}"]
            # through the batch mean and variance
            d_z = d_unit - d_unit.mean(axis=0) - normed[k] * (d_unit * normed[k]).sum(axis=0) / n
            d_z /= spreads[k]
            grads[f"w{k}"] = inputs[k].T @ d_z
            d_h = d_z @ self.params[f"w{k}"].T
        l1 = self.config.l1_first_layer
        loss += l1 * float(np.abs(self.params["w0"]).sum())
        grads["w0"] = grads["w0"] + l1 * np.sign(self.params["w0"])
        return loss, grads, stats

    def state(self) -> Params:
        return {k: v.copy() for k, v in (*self.params.items(), *self.running.items())}

    def restore(self, state: Params) -> None:
        for store in (self.params, self.running):
            for name in store:
                store[name] = state[name].copy()

    @property
    def digest(self) -> str:
        state = self.state()
        return sha256_hex(b"".join(name.encode() + state[name].tobytes() for name in sorted(state)))


def _loss(out: FloatArray, y: FloatArray, kind: str) -> tuple[float, FloatArray]:
    """Loss of a batch and its derivative with respect to the output."""
    if kind == "mse":
        gap = out - y
        return float((gap**2).mean()), 2.0 * gap / len(y)
    a, b = out - out.mean(), y - y.mean()
    norm_a, norm_b = float(np.sqrt(a @ a)), float(np.sqrt(b @ b))
    if norm_a < 1e-12:  # a flat output has no correlation, and no direction to improve it
        return 0.0, np.zeros(len(y))
    ic = float(a @ b) / (norm_a * norm_b)
    return -ic, -(b / (norm_a * norm_b) - ic * a / norm_a**2)


class _Adam:
    """Kingma and Ba (2015) with its default decay rates."""

    BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

    def __init__(self, params: Params, rate: float) -> None:
        self.rate, self.step_count = rate, 0
        self.first = {k: np.zeros_like(v) for k, v in params.items()}
        self.second = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Params, grads: Params) -> None:
        self.step_count += 1
        fix1 = 1.0 - self.BETA1**self.step_count
        fix2 = 1.0 - self.BETA2**self.step_count
        for name, grad in grads.items():
            self.first[name] = self.BETA1 * self.first[name] + (1 - self.BETA1) * grad
            self.second[name] = self.BETA2 * self.second[name] + (1 - self.BETA2) * grad**2
            move = (self.first[name] / fix1) / (np.sqrt(self.second[name] / fix2) + self.EPS)
            params[name] -= self.rate * move


# ------------------------------------------------------------------------------ training


@dataclass(frozen=True)
class Batches:
    """The training samples, one batch per date."""

    x: tuple[FloatArray, ...]
    y: tuple[FloatArray, ...]
    weight: FloatArray  # of each date, mean 1
    skipped: int  # dates with too few names or a flat label


def date_batches(samples: Samples, positions: IntArray) -> Batches:
    xs, ys, ws, skipped = [], [], [], 0
    for rows in _date_slices(samples.t0[positions]):
        index = positions[rows]
        y, weight = samples.y[index], samples.weight[index]
        if np.ptp(weight) > 0:
            raise ValueError("sample weights must be equal within a date: a batch is a date")
        if len(index) < MIN_BATCH or np.ptp(y) == 0:
            skipped += 1
            continue
        xs.append(samples.x[index])
        ys.append(y)
        ws.append(float(weight[0]))
    if not xs:
        raise ValueError("no training date has enough names")
    weights = np.array(ws)
    return Batches(tuple(xs), tuple(ys), weights / weights.mean(), skipped)


def _date_slices(dates: IntArray) -> Iterator[slice]:
    start = 0
    for size in group_sizes(dates):
        yield slice(start, start + int(size))
        start += int(size)


@dataclass(frozen=True)
class SeedFit:
    seed: int
    network: Network = field(repr=False, compare=False)
    epochs: int  # the epoch kept: the best one of the validation window
    validation_ic: float
    history: tuple[float, ...]  # validation rank IC after each epoch run


def fit_seed(samples: Samples, window: Window, config: MLPConfig, seed: int) -> SeedFit:
    """One network. The seed sets the starting weights, the order of the dates and the
    dropout masks."""
    rng = np.random.default_rng(seed)
    batches = date_batches(samples, window.train)
    valid = window.validation
    x_valid, y_valid, dates_valid = samples.x[valid], samples.y[valid], samples.t0[valid]
    net = Network(samples.x.shape[1], config, rng)
    adam = _Adam(net.params, config.learning_rate)
    kept = 1.0 - config.dropout
    best, best_epoch, best_state = -np.inf, 0, net.state()
    history: list[float] = []
    for epoch in range(1, config.max_epochs + 1):
        for i in rng.permutation(len(batches.x)):
            x, y = batches.x[i], batches.y[i]
            masks = [(rng.random((len(x), width)) < kept) / kept for width in config.hidden]
            _, grads, stats = net.gradients(x, y, masks)
            scale = batches.weight[i]
            adam.step(net.params, {name: scale * grad for name, grad in grads.items()})
            for name, value in stats.items():
                net.running[name] += config.batch_norm_momentum * (value - net.running[name])
        ic = mean_date_rank_ic(net.predict(x_valid), y_valid, dates_valid)
        history.append(ic)
        if ic > best:
            best, best_epoch, best_state = ic, epoch, net.state()
        elif epoch - best_epoch >= config.patience_epochs:
            break
    if best_epoch == 0:
        raise ValueError("no validation date could be ranked")
    net.restore(best_state)
    return SeedFit(seed, net, best_epoch, best, tuple(history))


@dataclass(frozen=True)
class MLPMember:
    """The networks of one refit; the member is the average of their seeds."""

    as_of: dt.date
    features: tuple[str, ...]
    seeds: tuple[SeedFit, ...]
    record: FitRecord

    def predict(self, x: FloatArray, dates: IntArray) -> FloatArray:
        """For stacked rows in date order: each seed's output rank-gaussed within its
        date, averaged over the seeds."""
        if x.ndim != 2 or x.shape[1] != len(self.features):
            raise ValueError(f"expected {len(self.features)} feature columns")
        slices = list(_date_slices(dates))
        total = np.zeros(len(x))
        for fit in self.seeds:
            raw = fit.network.predict(x)
            for rows in slices:
                total[rows] += rank_gauss(raw[rows])
        return total / len(self.seeds)

    def scores(self, scores: Mapping[str, FloatArray], scored: BoolArray) -> dict[str, FloatArray]:
        """The member's prediction for every scored name of every date, rank-gaussed per
        date (stage D, step 1). A missing score is 0. NaN where not scored."""
        rows, names = np.nonzero(scored)
        panel = np.full(scored.shape, np.nan)
        if len(rows):
            x = np.column_stack([np.nan_to_num(scores[f][rows, names]) for f in self.features])
            panel[rows, names] = self.predict(x, rows.astype(np.int64))
            for t in np.unique(rows):
                panel[t] = rank_gauss(panel[t])
        return {MLP: panel}

    @property
    def digest(self) -> str:
        return sha256_hex("".join(fit.network.digest for fit in self.seeds).encode())


def fit_mlp(samples: Samples, config: MembersConfig, *, as_of: dt.date) -> MLPMember:
    """C3 from the samples known on ``as_of``. Raises ``LeakageError`` for a sample whose
    label was complete later."""
    if samples.last_known > as_of:
        raise LeakageError(
            f"a training label was complete only on {samples.last_known}, after the refit "
            f"date {as_of}"
        )
    window = training_window(samples, config.window)
    first = config.mlp.first_seed
    fits = tuple(
        fit_seed(samples, window, config.mlp, seed)
        for seed in range(first, first + config.mlp.seeds)
    )
    record = FitRecord(samples.first, samples.last_known, len(samples.y))
    return MLPMember(as_of, samples.factors, fits, record)
