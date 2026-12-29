"""Research UI (P2-16): the rows behind the pages, the chart specifications, and the
pages themselves run headless on a saved Stage A report."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from bt.common.settings import Settings, get_settings
from bt.common.timeutil import UTC
from bt.factors.config import load_factors
from bt.factors.stage_a import StageAInputs, StageAReport, forward_returns, save_report, stage_a
from bt.research_ui import __main__ as launcher
from bt.research_ui import charts, data
from tests.conftest import CONFIG_DIR
from tests.unit.factors.test_stage_a import ROWS, SESSIONS, slow_signal

APP = Path(data.__file__).with_name("app.py")
NAMES = 40


@pytest.fixture(scope="module")
def report() -> StageAReport:
    """One planted factor and one of noise, on two horizons; no regime labels."""
    import numpy as np

    rng = np.random.default_rng(21)
    rows = 900
    signal = slow_signal(rng, rows, NAMES)
    returns = rng.normal(0.0003, 0.012, (rows, NAMES))
    returns[2:] += 0.002 * signal[:-2]
    prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
    inputs = StageAInputs(
        sessions=SESSIONS[ROWS - rows :],  # late 2021 to early 2025
        factors={"PLANTED": signal, "NOISE <b>": rng.normal(size=(rows, NAMES))},
        targets={h: forward_returns(prices, h) for h in (5, 21)},
        universe=np.ones((rows, NAMES), dtype=bool),
        mcap=prices * rng.uniform(1e7, 1e9, NAMES),
    )
    return stage_a(inputs, load_factors(CONFIG_DIR).stage_a, primary_horizon=21)


@pytest.fixture
def runs(tmp_path: Path, report: StageAReport, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A runs directory with one saved report, and settings that point at it and at no
    database."""
    from bt.research_ui import app

    save_report(report, tmp_path / app.STAGE_A_DIR)
    settings = Settings(_env_file=None, env="test", runs_root=tmp_path)  # type: ignore[call-arg]
    monkeypatch.setattr(app, "get_settings", lambda: settings)
    return tmp_path


# ----------------------------------------------------------------------- saved reports


def test_a_saved_report_is_found_and_read_back(tmp_path: Path, report: StageAReport) -> None:
    json_path, html_path = save_report(report, tmp_path / "reports")
    assert json_path.name == f"stage-a-{report.last.isoformat()}.json"
    assert html_path.read_text().startswith("<!DOCTYPE html>")
    (tmp_path / "reports" / "stage-a-2020-01-31.json").write_text(json_path.read_text())
    (tmp_path / "reports" / "notes.json").write_text("{}")  # not a report: not listed
    found = data.list_reports(tmp_path / "reports")
    assert [p.name for p in found] == [json_path.name, "stage-a-2020-01-31.json"]  # newest first
    assert data.list_reports(tmp_path / "nowhere") == []
    loaded = data.load_report(json_path)
    assert data.horizons(loaded) == [5, 21]
    assert data.factor_names(loaded) == ["PLANTED", "NOISE <b>"]
    assert save_report(report, tmp_path / "reports")[0] == json_path  # same day: replaced
    assert len(data.list_reports(tmp_path / "reports")) == 2


def test_a_file_that_is_not_a_report_is_refused(tmp_path: Path) -> None:
    broken = tmp_path / "stage-a-2024-01-01.json"
    broken.write_text("{not json")
    with pytest.raises(data.ReportError, match="cannot be read as JSON"):
        data.load_report(broken)
    broken.write_text(json.dumps({"first": "2024-01-01"}))
    with pytest.raises(data.ReportError, match="not a Stage A report"):
        data.load_report(broken)
    with pytest.raises(data.ReportError, match="cannot be read"):
        data.load_report(tmp_path / "missing.json")


def test_rows_carry_the_numbers_of_the_report(report: StageAReport) -> None:
    loaded = json.loads(report.to_json())
    planted = report.results["PLANTED", 21]
    rows = data.summary_rows(loaded, 21)
    assert [row["factor"] for row in rows] == ["PLANTED", "NOISE <b>"]
    first = rows[0]
    assert first["status"] == report.status["PLANTED"].status
    assert first["mean IC"] == pytest.approx(planted.ic.mean)
    assert first["t (NW)"] == pytest.approx(planted.ic.t_nw)
    assert first["spread p.a. (%)"] == pytest.approx(100 * planted.spread_equal.annualised)
    assert first["coverage (%)"] == pytest.approx(100.0)
    assert first["dates"] == planted.ic.observations
    assert rows[1]["not live because"] == "; ".join(report.status["NOISE <b>"].reasons)
    assert data.summary_rows(loaded, 5)[0]["mean IC"] == pytest.approx(
        report.results["PLANTED", 5].ic.mean
    )
    result = data.factor_result(loaded, "PLANTED", 21)
    deciles = data.decile_rows(result, "equal")
    assert [row["decile"] for row in deciles] == list(range(1, 11))
    assert deciles[9]["mean forward return (%)"] == pytest.approx(100 * planted.deciles_equal[9])
    assert data.decile_rows(result, "cap")[0]["mean forward return (%)"] == pytest.approx(
        100 * planted.deciles_cap[0]
    )
    decay = data.decay_rows(result)
    assert [row["lag"] for row in decay] == [0, 1, 5, 21, 63, 126]  # by number, not by text
    assert decay[0]["mean IC"] == pytest.approx(planted.ic.mean)
    periods = data.slice_rows(result, "sub_periods")
    assert [row[""] for row in periods] == ["2008-12", "2013-17", "2018-22", "2023-now"]
    assert periods[0]["mean IC"] is None  # nothing in 2008-12: empty, not zero
    assert data.slice_rows(result, "regimes") == []
    with pytest.raises(data.ReportError, match="no result for PLANTED at 63"):
        data.factor_result(loaded, "PLANTED", 63)
    empty = {**result, "deciles_equal": [None] * 10}
    assert data.decile_rows(empty, "equal") == []


def test_a_rule_that_checked_nothing_is_not_a_pass() -> None:
    at = dt.datetime(2024, 3, 6, 14, 0, tzinfo=UTC)
    passed = data.DqRow("Q01", "eq_eod", "BLOCK", 0, 1800, None, at, 7)
    failed = data.DqRow("Q07", "eq_eod", "WARN", 3, 1800, "three rows", at, 7)
    unjudged = data.DqRow("Q13", "eq_eod", "WARN", 0, 0, "no history", at, None)
    assert [row.outcome for row in (passed, failed, unjudged)] == ["PASS", "FAIL", "NOT JUDGED"]
    assert failed.as_row() == {
        "rule": "Q07",
        "dataset": "eq_eod",
        "outcome": "FAIL",
        "severity": "WARN",
        "failed": 3,
        "checked": 1800,
        "note": "three rows",
        "run at (UTC)": "2024-03-06 14:00",
        "release": 7,
    }
    assert unjudged.as_row()["note"] == "no history"


# ------------------------------------------------------------------------------ charts


def test_charts_are_one_series_of_thin_rounded_bars_with_a_tooltip() -> None:
    rows = [{"decile": d, "mean forward return (%)": d - 5.5} for d in range(1, 11)]
    for theme in ("light", "dark"):
        spec = charts.decile_chart(rows, 21, theme).to_dict()  # type: ignore[arg-type]
        assert spec["mark"] == {
            "type": "bar",
            "color": charts.SERIES[theme],
            "width": 20,
            "cornerRadiusEnd": 4,
        }
        assert spec["encoding"]["x"]["type"] == "ordinal"
        assert spec["encoding"]["x"]["axis"]["grid"] is False
        assert spec["encoding"]["y"]["title"] == "Mean 21-session return (%)"
        assert len(spec["encoding"]["tooltip"]) == 2
        assert "color" not in spec["encoding"]  # one series: no legend, no colour scale
        assert next(iter(spec["datasets"].values())) == rows
    decay = charts.decay_chart([{"lag": 0, "mean IC": 0.04}, {"lag": 21, "mean IC": 0.01}])
    assert decay.to_dict()["encoding"]["y"]["axis"]["format"] == ".3f"
    assert charts.SERIES["light"] != charts.SERIES["dark"]  # stepped for each surface


# ------------------------------------------------------------------------------- pages


def _explorer() -> None:
    from bt.research_ui import app

    app.factor_explorer()


def _validation() -> None:
    from bt.research_ui import app

    app.data_validation()


def test_the_app_opens_on_the_factor_explorer(
    runs: Path, report: StageAReport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The script as Streamlit runs it. It reads its settings from the environment, as a
    started process does."""
    monkeypatch.setenv("BT_RUNS_ROOT", str(runs))
    monkeypatch.delenv("BT_POSTGRES_DSN", raising=False)
    get_settings.cache_clear()
    at = AppTest.from_file(str(APP), default_timeout=60).run()
    get_settings.cache_clear()
    assert not at.exception
    assert [title.value for title in at.title] == ["Factor explorer"]
    statuses = [s.status for s in report.status.values()]
    assert [metric.value for metric in at.metric] == [
        "2",
        str(statuses.count("LIVE")),
        str(statuses.count("CANDIDATE")),
        "900",
    ]
    assert {box.label for box in at.selectbox} == {"Report", "Horizon (sessions)", "Factor"}
    horizon = next(box for box in at.selectbox if box.label == "Horizon (sessions)")
    assert (horizon.options, horizon.value) == (["5", "21"], 21)
    assert [sub.value for sub in at.subheader] == ["All factors", "One factor"]


def test_the_explorer_follows_the_factor_and_horizon_chosen(runs: Path) -> None:
    at = AppTest.from_function(_explorer, default_timeout=60).run()
    assert not at.exception
    assert len(at.success) + len(at.warning) == 1
    factor = next(box for box in at.selectbox if box.label == "Factor")
    factor.select("NOISE <b>").run()
    assert not at.exception
    assert len(at.warning) == 1
    assert "NOISE <b> is a CANDIDATE" in at.warning[0].value
    assert "full-sample t" in at.warning[0].value
    next(box for box in at.selectbox if box.label == "Horizon (sessions)").select(5).run()
    assert not at.exception
    assert any("statistics below are for 5 sessions" in c.value for c in at.caption)
    at.radio[0].set_value("cap").run()
    assert not at.exception


def test_the_explorer_says_so_when_there_is_no_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bt.research_ui import app

    settings = Settings(_env_file=None, env="test", runs_root=tmp_path)  # type: ignore[call-arg]
    monkeypatch.setattr(app, "get_settings", lambda: settings)
    at = AppTest.from_function(_explorer, default_timeout=60).run()
    assert not at.exception
    assert "No Stage A report" in at.info[0].value
    (tmp_path / app.STAGE_A_DIR).mkdir()
    (tmp_path / app.STAGE_A_DIR / "stage-a-2024-01-01.json").write_text("[]")
    at = AppTest.from_function(_explorer, default_timeout=60).run()
    assert not at.exception
    assert "not a Stage A report" in at.error[0].value


def test_the_validation_page_without_a_database(runs: Path) -> None:
    at = AppTest.from_function(_validation, default_timeout=60).run()
    assert not at.exception
    assert [title.value for title in at.title] == ["Data validation"]
    assert "No database is configured" in at.info[0].value


def test_the_validation_page_does_not_show_a_connection_string_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bt.research_ui import app

    word = "hunter" + "2"  # a made-up password, put together here so no DSN is in the file
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        env="test",
        runs_root=tmp_path,
        postgres_dsn=f"postgresql://someone:{word}@127.0.0.1:1/none",
    )
    monkeypatch.setattr(app, "get_settings", lambda: settings)
    at = AppTest.from_function(_validation, default_timeout=60).run()
    assert not at.exception
    assert at.error[0].value == "The database cannot be read: OperationalError."
    assert word not in str(at.error[0].value)


class _FakeConnection:
    """Stands in for the database: the page's queries are replaced below."""

    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, statement: str) -> None:
        assert statement == "SET default_transaction_read_only = on"


def test_the_validation_page_leads_with_blocking_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bt.research_ui import app

    settings = Settings(  # type: ignore[call-arg]
        _env_file=None, env="test", runs_root=tmp_path, postgres_dsn="postgresql://u@h/d"
    )
    day = dt.date(2024, 3, 6)
    at_time = dt.datetime(2024, 3, 6, 14, 0, tzinfo=UTC)
    rows = [
        data.DqRow("Q02", "eq_eod", "BLOCK", 2, 1800, None, at_time, None),
        data.DqRow("Q07", "eq_eod", "WARN", 3, 1800, None, at_time, None),
        data.DqRow("Q13", "eq_eod", "WARN", 0, 0, "no history", at_time, None),
        data.DqRow("Q01", "eq_eod", "BLOCK", 0, 1800, None, at_time, None),
    ]
    overview = [
        {
            "business date": day,
            "rules run": 4,
            "blocking failures": 1,
            "warnings": 1,
            "not judged": 1,
        }
    ]
    monkeypatch.setattr(app, "get_settings", lambda: settings)
    monkeypatch.setattr(app.psycopg, "connect", lambda *args, **kwargs: _FakeConnection())
    monkeypatch.setattr(data, "dq_overview", lambda conn: overview)
    monkeypatch.setattr(data, "dq_latest", lambda conn, chosen: rows if chosen == day else [])
    at = AppTest.from_function(_validation, default_timeout=60).run()
    assert not at.exception
    assert [metric.value for metric in at.metric] == ["4", "1", "1", "1"]
    assert "1 blocking failure(s). The dataset is not published." in at.error[0].value
    assert [sub.value for sub in at.subheader] == ["Rules for 2024-03-06", "Recent business dates"]
    assert len(at.dataframe) == 2

    monkeypatch.setattr(data, "dq_latest", lambda conn, chosen: rows[1:])
    at = AppTest.from_function(_validation, default_timeout=60).run()
    assert "published with warnings" in at.warning[0].value
    monkeypatch.setattr(data, "dq_latest", lambda conn, chosen: rows[3:])
    at = AppTest.from_function(_validation, default_timeout=60).run()
    assert "no rule failed" in at.success[0].value
    monkeypatch.setattr(data, "dq_overview", lambda conn: [])
    at = AppTest.from_function(_validation, default_timeout=60).run()
    assert "No data-quality result has been stored yet" in at.info[0].value


# ----------------------------------------------------------------------------- launcher


def test_the_launcher_binds_to_loopback_and_sends_no_usage_statistics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(_env_file=None, env="test")  # type: ignore[call-arg]
    monkeypatch.setattr(launcher, "get_settings", lambda: settings)
    arguments = launcher.arguments()
    assert arguments[:3] == ["streamlit", "run", str(APP)]
    assert "--server.address=127.0.0.1" in arguments
    assert "--server.port=8501" in arguments
    assert "--browser.gatherUsageStats=false" in arguments
    assert "--server.headless=true" in arguments
    assert "--browser.serverAddress=127.0.0.1" in arguments
    everywhere = Settings(_env_file=None, env="test", research_ui_host="0.0.0.0")  # type: ignore[call-arg]
    monkeypatch.setattr(launcher, "get_settings", lambda: everywhere)
    # bound to every interface (in the container): the address is still named, so
    # Streamlit does not look the public address up on an outside service
    assert "--browser.serverAddress=localhost" in launcher.arguments()
    assert "--server.address=0.0.0.0" in launcher.arguments()
