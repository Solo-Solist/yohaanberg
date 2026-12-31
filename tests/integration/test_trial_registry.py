"""Trial registry against the MLflow server of the stack
(`docker compose --profile core --profile research up`, which `make up` starts).

The server keeps metadata in Postgres and serves artifacts from its volume; the client
here holds no database or storage credential.
"""

from __future__ import annotations

import datetime as dt
import os
import urllib.error
import urllib.request
import uuid

import numpy as np
import pytest

from bt.eval import registry as reg
from bt.eval.prices import PriceSet
from bt.eval.registry.mlflow_store import MlflowRegistry
from bt.eval.vector import BacktestError, Weights, vector_backtest
from tests.conftest import TEST_REGISTERED_ON, test_hypothesis

pytestmark = [pytest.mark.integration, pytest.mark.shared]

SERVER = f"http://127.0.0.1:{os.environ.get('BT_MLFLOW_PORT', '5000')}"
DAYS = tuple(dt.date(2026, 4, d) for d in (6, 7, 8, 9))


def prices() -> PriceSet:
    close = np.array([[100.0, 50.0], [101.0, 50.5], [102.0, 49.0], [103.0, 51.0]])
    tradable = np.ones(close.shape, dtype=bool)
    return PriceSet(
        sessions=DAYS, ids=(1, 2), close=close, can_buy=tradable, can_sell=tradable, open=close
    )


def test_engine_runs_land_on_the_server_and_come_back() -> None:
    tag = uuid.uuid4().hex[:8].upper()
    hid, family = f"H-IT{tag}-0001", f"it_{tag.lower()}"
    writer = MlflowRegistry(SERVER, researcher="integration")
    registered = writer.register(test_hypothesis(hid, family=family), TEST_REGISTERED_ON)
    assert writer.registration(hid) == registered

    def run(first: float) -> str:
        weights = Weights((DAYS[0],), (1, 2), np.array([[first, 1.0 - first]]))
        return vector_backtest(
            weights, prices(), hypothesis_id=hid, exec_px="open", registry=writer
        ).trial_id

    first, _, third = run(0.5), run(0.5), run(0.3)
    with pytest.raises(BacktestError, match="above max_gross"):
        vector_backtest(
            Weights((DAYS[0],), (1, 2), np.array([[0.9, 0.9]])),
            prices(),
            hypothesis_id=hid,
            exec_px="open",
            registry=writer,
        )

    reader = MlflowRegistry(SERVER, researcher="someone-else")
    runs = reader.trials(hid)
    assert [r.status for r in runs] == ["finished", "finished", "finished", "failed"]
    assert reader.n_raw(hid) == 2
    assert runs[0].researcher == "integration"
    # Artifacts go through the server: the client never sees a storage address.
    assert runs[0].returns_uri.startswith("mlflow-artifacts:/")
    matrix = reader.trial_matrix(hid)
    assert matrix.trial_ids == (first, third)
    assert matrix.returns.shape == (4, 2)
    assert matrix.sessions == DAYS

    opened = reader.open_vault(hid, by="integration", reason="integration test")
    assert writer.registration(hid).vault_opened_at == opened.vault_opened_at
    with pytest.raises(reg.VaultAlreadyOpen):
        writer.open_vault(hid, by="integration", reason="again")
    writer.note(hid, "Read the matrix in a test.")
    assert [n.text for n in reader.notes(hid)] == ["Read the matrix in a test."]


def _status(host: str) -> int:
    request = urllib.request.Request(f"{SERVER}/api/2.0/mlflow/experiments/search?max_results=1")
    request.add_header("Host", host)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return int(response.status)
    except urllib.error.HTTPError as error:
        return error.code


def test_the_server_answers_only_to_its_own_names() -> None:
    """The service name used inside the stack is accepted; a foreign Host header (a
    DNS-rebinding page in a researcher's browser) is refused."""
    assert _status("mlflow:5000") == 200
    assert _status("127.0.0.1:5000") == 200
    assert _status("evil.example") in (400, 403)
