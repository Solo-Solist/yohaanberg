"""P4-12: who gets an answer from the terminal, and what it says when something is down."""

from __future__ import annotations

import re
from importlib import resources
from typing import Any

import pytest
from fastapi.testclient import TestClient

from bt.api.app import create_app
from bt.common.settings import Settings
from bt.terminal import app as terminal
from bt.terminal.app import create_terminal
from tests.unit.terminal.page import Page

HOME = "http://127.0.0.1:8000"
FILES = resources.files("bt.terminal")


def client(address: str = HOME, **settings: Any) -> TestClient:
    here = Settings(_env_file=None, _secrets_dir=None, env="test", **settings)
    return TestClient(
        create_terminal(here),
        base_url=address,
        client=("127.0.0.1", 50000),
        raise_server_exceptions=False,
    )


@pytest.mark.parametrize(
    ("address", "status"),
    [
        ("http://127.0.0.1:8000", 200),
        ("http://localhost", 200),
        ("http://10.8.0.1:8080", 200),
        ("http://[fd00::1]:8080", 200),
        ("http://terminal.internal", 200),
        ("http://evil.example", 421),
        ("http://127.0.0.1.evil.example", 421),
        ("http://terminal.internal.evil.example", 421),
    ],
)
def test_the_name_it_answers_to(address: str, status: int) -> None:
    """A web site can give its own name the address of this machine."""
    answer = client(address, terminal_host="terminal.internal").get("/new")
    assert answer.status_code == status
    if status == 421:
        assert "set BT_TERMINAL_HOST" in Page(answer.text).said[0]
    elif address != "http://terminal.internal":
        assert client(address).get("/new").status_code == 200


@pytest.mark.parametrize(
    ("origin", "status"),
    [
        (HOME, 503),  # taken, and there is no database
        (None, 403),
        ("null", 403),
        ("http://127.0.0.1", 403),
        ("http://evil.example", 403),
        ("http://127.0.0.1:8000.evil.example", 403),
    ],
)
def test_a_form_of_another_site_is_refused(origin: str | None, status: int) -> None:
    headers = {} if origin is None else {"origin": origin}
    for path in ("/new", "/E1/RISK/stop", "/E1/TKT/fill"):
        answer = client().post(path, data={"note": "x"}, headers=headers)
        assert answer.status_code == status
        if status == 403:
            assert Page(answer.text).said == ["This form was not sent from the terminal."]


def test_only_what_comes_from_here_runs_in_a_page() -> None:
    answer = client().get("/new")
    policy = answer.headers["content-security-policy"]
    assert "default-src 'none'" in policy
    assert "script-src 'self';" in policy
    assert "frame-ancestors 'none'" in policy
    assert "unsafe" not in policy
    assert answer.headers["cache-control"] == "no-store"
    # which the pages have to respect
    for file in (FILES / "templates").iterdir():
        html = file.read_text(encoding="utf-8")
        assert not re.search(r'\sstyle=|\son[a-z]+="|<style|<script(?! src="/static/)', html), file
        assert "|safe" not in html
        assert not re.search(r'(?:src|href|action)="(?!/|\{\{ here \}\}|#|\?)', html), file


def test_the_files_of_a_page_are_there() -> None:
    here = client()
    html = here.get("/new").text
    paths = re.findall(r'(?:href|src)="(/static/[^"]+)"', html)
    assert len(paths) == 3
    css = here.get("/static/terminal.css").text
    paths += re.findall(r'url\("([^"]+)"\)', css)
    assert "/static/anek-latin.woff2" in paths
    for path in paths:
        assert here.get(path).status_code == 200


def test_nothing_works_without_a_database() -> None:
    answer = client().get("/E1/TKT")
    assert (answer.status_code, Page(answer.text).said) == (503, ["BT_POSTGRES_DSN is not set."])
    dsn = "postgresql://bt:" + "hunter2" + "@127.0.0.1:1/bt"
    for path in ("/", "/E1/TKT", "/go?q=TKT", "/E1/TKT/sheet", "/E1/RISK/basket/1"):
        answer = client(postgres_dsn=dsn).get(path)
        assert (answer.status_code, Page(answer.text).said) == (
            503, ["The database does not answer."],
        )  # fmt: skip
        assert "hunter2" not in answer.text


def test_a_fault_says_no_more_than_its_kind(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*_: object, **__: object) -> None:
        raise ZeroDivisionError("secret")

    monkeypatch.setattr(terminal.psycopg, "connect", broken)
    answer = client(postgres_dsn="postgresql://bt@127.0.0.1/bt").get("/E1/TKT")
    assert answer.status_code == 500
    assert Page(answer.text).said == ["The terminal has a fault, ZeroDivisionError."]
    assert "secret" not in answer.text


def test_it_is_part_of_the_api() -> None:
    settings = Settings(_env_file=None, _secrets_dir=None, env="test")
    api = TestClient(
        create_app(settings, dep_checks={}), base_url=HOME, client=("127.0.0.1", 50000)
    )
    assert "A new book" in api.get("/new").text
    assert api.get("/api/v1/health").json()["status"] == "ok"
    assert "bt_build_info" in api.get("/metrics/").text
    assert api.get("/nothing").status_code == 404
    assert api.get("/api/v1/books").json()["detail"] == "BT_POSTGRES_DSN is not set"


def test_what_docker_and_prometheus_ask_for_needs_no_login() -> None:
    settings = Settings(_env_file=None, _secrets_dir=None, env="test", login_key="A" * 32)
    api = TestClient(create_app(settings, dep_checks={}), base_url=HOME)
    for path in ("/api/v1/health", "/api/v1/health/deps", "/metrics/"):
        assert api.get(path).status_code == 200
    for path in ("/new", "/api/v1/books", "/E1/TKT"):
        assert api.get(path).status_code == 401
    for path in ("/docs", "/redoc", "/api/docs"):  # they would run a script of another site
        assert "<script" not in api.get(path).text.partition("</head>")[2]
        assert api.get(path).status_code in (401, 404)
