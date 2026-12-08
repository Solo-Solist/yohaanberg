from __future__ import annotations

import json

import pytest

from bt.common.logging import REDACTED, configure_logging, get_logger


def test_json_lines_with_utc_timestamp_and_service(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True, service="unit")
    log = get_logger("bt.test")
    log.info("signal_run_done", run_id="r1", n=3)
    log.debug("hidden")
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["event"] == "signal_run_done"
    assert record["service"] == "unit"
    assert record["level"] == "info"
    assert record["logger"] == "bt.test"
    assert (record["run_id"], record["n"]) == ("r1", 3)
    assert record["ts"].endswith("Z")


def test_secrets_are_redacted(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=True)
    get_logger("bt.test").info(
        "connecting",
        telegram_bot_token="123:ABC",
        postgres_dsn="postgresql://u:p@h/db",
        API_KEY="k",
        password="p",
        host="db",
    )
    out = capsys.readouterr().out
    record = json.loads(out)
    for key in ("telegram_bot_token", "postgres_dsn", "API_KEY", "password"):
        assert record[key] == REDACTED
    assert record["host"] == "db"
    assert "123:ABC" not in out
    assert "u:p@h" not in out


def test_stdlib_loggers_share_the_pipeline(capsys: pytest.CaptureFixture[str]) -> None:
    import logging

    configure_logging(level="WARNING", json=True)
    logging.getLogger("thirdparty").warning("careful")
    record = json.loads(capsys.readouterr().out)
    assert (record["event"], record["level"], record["logger"]) == (
        "careful",
        "warning",
        "thirdparty",
    )


def test_console_renderer_and_exceptions(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging(level="INFO", json=False)
    try:
        raise RuntimeError("boom")
    except RuntimeError:
        get_logger("bt.test").exception("failed")
    out = capsys.readouterr().out
    assert "failed" in out
    assert "RuntimeError: boom" in out
