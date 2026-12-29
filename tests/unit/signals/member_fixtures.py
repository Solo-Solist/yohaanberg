"""The synthetic market and the shortened settings the ML member tests share."""

from __future__ import annotations

import datetime as dt
import math

import numpy as np

from bt.factors.preprocess import rank_gauss
from bt.signals.config import MembersConfig, load_members
from bt.signals.linear import Samples
from tests.conftest import CONFIG_DIR

SPEC: MembersConfig = load_members(CONFIG_DIR)
# The spec's window (7 years, 24 months) and tree settings need a market the tests do
# not have; the copies below go around the schema, which refuses a shorter window.
CONFIG = SPEC.model_copy(
    update={
        "window": SPEC.window.model_copy(
            update={"min_train_sessions": 400, "validation_sessions": 200}
        ),
        "gbdt": SPEC.gbdt.model_copy(
            update={
                "learning_rate": 0.1,
                "max_rounds": 150,
                "early_stopping_rounds": 20,
                "min_data_in_leaf": 100,
            }
        ),
    }
)
H, ROWS, NAMES, STEP = 21, 1100, 150, 5
FEATURES = ("A", "B", "C", "D", "E")
AS_OF_ROW = 900


def weekdays(count: int, start: dt.date = dt.date(2014, 1, 1)) -> tuple[dt.date, ...]:
    out, day = [], start
    while len(out) < count:
        if day.weekday() < 5:
            out.append(day)
        day += dt.timedelta(days=1)
    return tuple(out)


class Market:
    """Label = 0.2 A + 0.35 (B^2 - 1) / sqrt(2) + 0.3 C x D + noise: one linear term, a
    U shape and an interaction. E pays nothing."""

    def __init__(self) -> None:
        rng = np.random.default_rng(17)
        self.sessions = weekdays(ROWS)
        self.scores = {name: rng.standard_normal((ROWS, NAMES)) for name in FEATURES}
        s = self.scores
        raw = (
            0.2 * s["A"]
            + 0.35 * (s["B"] ** 2 - 1) / math.sqrt(2)
            + 0.3 * s["C"] * s["D"]
            + rng.standard_normal((ROWS, NAMES))
        )
        self.label = np.vstack([rank_gauss(row) for row in raw])
        self.scored = np.ones((ROWS, NAMES), dtype=bool)
        self.scored[:, 0] = False

    def samples(self, first: int, known_by: int) -> Samples:
        """Every STEP-th session from ``first`` whose label is complete at ``known_by``."""
        rows = [t for t in range(first, ROWS, STEP) if t + 1 + H <= known_by]
        names = np.flatnonzero(self.scored[0])
        t0 = np.repeat(np.array(rows, dtype=np.int64), len(names))
        x = np.column_stack(
            [np.concatenate([self.scores[f][t, names] for t in rows]) for f in FEATURES]
        )
        y = np.concatenate([self.label[t, names] for t in rows])
        return Samples(
            FEATURES,
            x,
            y,
            np.ones(len(y)),
            t0,
            t0 + 1 + H,
            self.sessions[rows[0]],
            self.sessions[rows[-1] + 1 + H],
        )
