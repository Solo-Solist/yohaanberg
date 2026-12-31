"""P4-11: the code that opens the terminal, who gets an answer without one, and the key."""

from __future__ import annotations

import base64
import datetime as dt
import io
import re
from typing import Any

import pytest
import segno
from fastapi.testclient import TestClient
from pydantic import SecretStr

from bt.common.errors import ConfigError
from bt.common.settings import Settings
from bt.common.timeutil import FixedClock, ist_datetime
from bt.jobs.login import main
from bt.live.notifier import Alert, Severity
from bt.terminal.app import create_terminal
from bt.terminal.login import PAUSE, STEP, Login, LoginError, code
from tests.unit.terminal.page import Page

RAW = b"12345678901234567890"  # the key of the examples in RFC 6238
KEY = base64.b32encode(RAW).decode()
HOME = "http://10.8.0.1:8080"
HERE, THERE = ("127.0.0.1", 50000), ("10.8.0.2", 50000)
NINE = ist_datetime(dt.date(2026, 6, 2), dt.time(9))


class Moving(FixedClock):
    def at(self, instant: dt.datetime) -> None:
        self._instant = instant


def typed_at(instant: dt.datetime, steps: int = 0) -> str:
    """What the phone shows ``steps`` half minutes later."""
    return code(RAW, int(instant.timestamp()) // STEP + steps)


def login(now: dt.datetime = NINE) -> tuple[Login, Moving, list[Alert]]:
    clock, sent = Moving(now), list[Alert]()
    return Login(SecretStr(KEY), clock, sent.append), clock, sent


class Browser:
    def __init__(
        self,
        client: tuple[str, int] = THERE,
        now: dt.datetime = NINE,
        key: str | None = KEY,
        **headers: str,
    ) -> None:
        self.clock = Moving(now)
        self.sent: list[Alert] = []
        settings = Settings(_env_file=None, _secrets_dir=None, env="test", login_key=key)  # type: ignore[call-arg]
        app = create_terminal(settings, self.clock, send=lambda alert, _: self.sent.append(alert))
        self.http = TestClient(
            app,
            base_url=HOME,
            headers={"origin": HOME, **headers},
            client=client,
            follow_redirects=False,
        )

    def log_in(self, typed: str | None = None, then: str = "/new") -> Any:
        typed = typed_at(self.clock.now()) if typed is None else typed
        return self.http.post("/login", data={"code": typed, "then": then})


# ----------------------------------------------------------------------------- the codes


@pytest.mark.parametrize(
    ("seconds", "digits"),
    [
        (59, "287082"),
        (1111111109, "081804"),
        (1111111111, "050471"),
        (1234567890, "005924"),
        (2000000000, "279037"),
        (20000000000, "353130"),
    ],
)
def test_the_codes_are_those_of_every_authenticator_app(seconds: int, digits: str) -> None:
    """RFC 6238, appendix B; the last six of its eight digits."""
    assert code(RAW, seconds // STEP) == digits


def test_a_clock_may_be_half_a_minute_off() -> None:
    for steps in (-1, 0, 1):
        login()[0].take(typed_at(NINE, steps), "x")
    for steps in (-2, 2):
        with pytest.raises(LoginError, match="not the code of this minute"):
            login()[0].take(typed_at(NINE, steps), "x")


def test_a_code_opens_once() -> None:
    door, clock, _ = login()
    digits = typed_at(NINE)
    door.take(f" {digits[:3]} {digits[3:]} ", "x")
    for steps in (0, -1):  # nor one that is older
        with pytest.raises(LoginError, match="used already: wait for the next one"):
            door.take(typed_at(NINE, steps), "x")
    clock.at(NINE + dt.timedelta(seconds=30))
    door.take(typed_at(clock.now()), "x")


def test_after_five_wrong_codes_none_is_taken_for_ten_minutes() -> None:
    door, clock, sent = login()
    right = typed_at(NINE)
    wrong = f"{(int(right) + 1) % 10**6:06}"
    for typed in (wrong, "", right[:5], "\N{ARABIC-INDIC DIGIT ONE}" * 6):
        with pytest.raises(LoginError, match="not the code"):
            door.take(typed, "x")
    assert sent == []
    with pytest.raises(LoginError, match="No code is taken until 09:10, because 5 were wrong"):
        door.take(wrong, "10.8.0.9")
    [alert] = sent
    assert (alert.key, alert.severity) == ("login", Severity.P2)
    assert alert.title == "Wrong codes at the terminal"
    assert alert.body.startswith("No code is taken until 09:10, because 5 were wrong. The last one")
    assert "from 10.8.0.9: if it was not you" in alert.body
    clock.at(NINE + PAUSE - dt.timedelta(seconds=1))
    with pytest.raises(LoginError, match="until 09:10"):
        door.take(typed_at(clock.now()), "x")
    clock.at(NINE + PAUSE)
    for _ in range(4):  # the count starts again
        with pytest.raises(LoginError, match="not the code"):
            door.take("0", "x")
    door.take(typed_at(clock.now()), "x")
    assert len(sent) == 1


def test_a_right_code_ends_the_count() -> None:
    door, clock, sent = login()
    for i in range(3):
        for _ in range(4):
            with pytest.raises(LoginError, match="not the code"):
                door.take("0", "x")
        clock.at(NINE + dt.timedelta(minutes=i))
        door.take(typed_at(clock.now()), "x")
    assert sent == []


def test_it_stays_closed_when_the_message_does_not_go_out() -> None:
    def broken(_: Alert) -> None:
        raise ConnectionError

    door = Login(SecretStr(KEY), Moving(NINE), broken)
    for _ in range(4):
        with pytest.raises(LoginError, match="not the code"):
            door.take("0", "x")
    for typed in ("0", typed_at(NINE)):
        with pytest.raises(LoginError, match="until 09:10"):
            door.take(typed, "x")


@pytest.mark.parametrize(
    ("time", "day"), [(dt.time(5, 59), 2), (dt.time(6), 3), (dt.time(23, 59), 3)]
)
def test_a_login_ends_at_six_in_the_morning(time: dt.time, day: int) -> None:
    door, _, _ = login(ist_datetime(dt.date(2026, 6, 2), time))
    assert door.morning() == ist_datetime(dt.date(2026, 6, day), dt.time(6))


@pytest.mark.parametrize("key", ["not base32!", "ABC", KEY.lower(), KEY[:24]])  # 15 bytes
def test_a_key_that_is_none(key: str) -> None:
    with pytest.raises(ConfigError, match="is not a key") as error:
        Login(SecretStr(key), Moving(NINE), print)
    assert key not in str(error.value)


# --------------------------------------------------------------------- who gets an answer


@pytest.mark.parametrize(
    ("client", "headers", "status"),
    [
        (HERE, {}, 200),
        (("::1", 1), {}, 200),
        (THERE, {}, 403),
        (("testclient", 1), {}, 403),
        (HERE, {"x-forwarded-for": "10.8.0.2"}, 403),  # a proxy on this machine
        (HERE, {"forwarded": "for=10.8.0.2"}, 403),
    ],
)
@pytest.mark.parametrize("key", [None, ""])
def test_without_a_key_only_this_machine_gets_an_answer(
    client: tuple[str, int], headers: dict[str, str], status: int, key: str | None
) -> None:
    browser = Browser(client, key=key, **headers)
    answer = browser.http.get("/new")
    assert answer.status_code == status
    api = browser.http.get("/api/v1/books")
    assert api.status_code == (503 if status == 200 else 403)  # there is no database
    if status == 403:
        assert "make a key with python -m bt.jobs.login new" in Page(answer.text).said[0]
        assert "make a key" in api.json()["detail"]
        assert browser.http.post("/new").status_code == 403
        assert browser.log_in().status_code == 403
    else:
        assert Page(browser.log_in().text).said == [
            "There is no login: make a key with python -m bt.jobs.login new."
        ]


@pytest.mark.parametrize("client", [HERE, THERE])
def test_a_code_opens_every_page_until_the_morning(client: tuple[str, int]) -> None:
    browser = Browser(client)
    closed = browser.http.get("/new")
    assert (closed.status_code, closed.headers["www-authenticate"]) == (401, "Bearer")
    page = Page(closed.text)
    assert (page.title, page.said) == ("Log in", [])
    assert "until 06:00 on Wed 3 Jun" in page.text
    [form] = page.forms
    assert (form.action, form.fields) == ("/login", {"code": "", "then": "/new"})

    wrong = browser.log_in("123")
    assert (wrong.status_code, wrong.headers["www-authenticate"]) == (401, "Bearer")
    page = Page(wrong.text)
    assert page.said == ["This is not the code of this minute."]
    assert page.forms[0].fields == {"code": "", "then": "/new"}
    assert "set-cookie" not in wrong.headers

    right = browser.log_in()
    assert (right.status_code, right.headers["location"]) == (303, "/new")
    kept = right.headers["set-cookie"]
    assert {"HttpOnly", "Path=/", "SameSite=strict", "Max-Age=75600"} <= {*kept.split("; ")}
    assert "Secure" not in kept
    assert browser.http.get("/new").status_code == 200
    assert browser.http.get("/login").headers["location"] == "/"
    assert browser.http.post("/new").status_code == 503  # and forms: there is no database
    browser.clock.at(NINE + dt.timedelta(hours=20, minutes=59))
    assert browser.http.get("/new").status_code == 200
    browser.clock.at(NINE + dt.timedelta(hours=21))
    assert browser.http.get("/new").status_code == 401


def test_the_cookie_of_a_safe_connection_stays_on_safe_ones() -> None:
    kept = Browser(**{"x-forwarded-proto": "https"}).log_in().headers["set-cookie"]
    assert "Secure" in kept.split("; ")


def test_log_out() -> None:
    browser = Browser()
    browser.log_in()
    answer = browser.http.post("/logout")
    assert (answer.status_code, answer.headers["location"]) == (303, "/")
    assert browser.http.get("/new").status_code == 401


@pytest.mark.parametrize(
    ("asked", "then", "location"),
    [
        ("/E1/SIG?symbol=M%26M", "/E1/SIG?symbol=M%26M", "/E1/SIG?symbol=M%26M"),
        ("/", "/", "/"),
        ("//evil.example/x", "//evil.example/x", "/evil.example/x"),
        ("/\\evil.example/x", "/\\evil.example/x", "/%5Cevil.example/x"),
    ],
)
def test_the_page_that_was_asked_for_comes_next(asked: str, then: str, location: str) -> None:
    browser = Browser()
    page = Page(browser.http.get(HOME + asked).text)
    if "evil" in asked:  # such a path may not even reach the terminal
        assert browser.log_in(then=then).headers["location"] == location
        return
    assert page.forms[0].fields["then"] == then
    assert browser.log_in(then=page.forms[0].fields["then"]).headers["location"] == location


def test_a_form_that_comes_too_late() -> None:
    """The page was left open over night."""
    answer = Browser().http.post("/E1/TKT/fill", data={"price": "1500"})
    page = Page(answer.text)
    assert answer.status_code == 401
    assert page.said == ["Nothing was written down: log in, then send it again."]
    assert page.forms[0].fields["then"] == "/E1/TKT"
    assert Page(Browser().http.post("/new").text).forms[0].fields["then"] == ""
    assert Browser().log_in(then="").headers["location"] == "/"


def test_the_message_names_the_sender_that_the_proxy_saw() -> None:
    for browser, sender in (
        (Browser(), "10.8.0.2"),
        (Browser(HERE, **{"x-forwarded-for": "1.1.1.1, 10.8.0.7"}), "10.8.0.7"),
    ):
        for _ in range(5):
            assert browser.log_in("0").status_code == 401
        assert f"from {sender}:" in browser.sent[0].body


def test_what_needs_no_login() -> None:
    http = Browser().http
    assert http.get("/static/terminal.css").status_code == 200


# ----------------------------------------------------------------------------- for scripts


def test_a_script_is_told_what_is_wrong() -> None:
    """RFC 9457."""
    answer = Browser().http.get("/api/v1/books/E1/POS")
    assert answer.headers["content-type"] == "application/problem+json"
    assert (answer.status_code, answer.headers["www-authenticate"]) == (401, "Bearer")
    assert answer.json() == {"title": "Unauthorized", "status": 401, "detail": "log in first"}
    missing = Browser().http.get("/api/v1/books/E1")
    assert (missing.status_code, missing.json()["title"]) == (404, "Not Found")
    assert "www-authenticate" not in missing.headers


def test_a_token_reads_and_nothing_else(capsys: pytest.CaptureFixture[str]) -> None:
    settings = Settings(_env_file=None, _secrets_dir=None, env="test", login_key=KEY)  # type: ignore[call-arg]
    assert main(["token", "--days", "2"], settings, FixedClock(NINE)) == 0
    out, err = capsys.readouterr()
    assert err == "good until 2026-06-04T09:00:00+05:30\n"
    token = out.strip()
    for name in ("Bearer", "bearer"):
        browser = Browser(authorization=f"{name} {token}")
        assert browser.http.get("/api/v1/books").status_code == 503  # there is no database
        assert browser.http.get("/new").status_code == 200
        answer = browser.http.post("/E1/RISK/stop")
        assert answer.status_code == 403
        assert Page(answer.text).said == ["This token can read and nothing else."]
    browser.clock.at(NINE + dt.timedelta(days=2, seconds=-1))
    assert browser.http.get("/new").status_code == 200
    browser.clock.at(NINE + dt.timedelta(days=2))
    assert browser.http.get("/new").status_code == 401
    kind, until, sign = token.split(".")
    for changed in (
        f"trader.{until}.{sign}",
        f"{kind}.{int(until) + 1}.{sign}",
        f"{kind}.{until}.{sign[:-1]}",
        f"{kind}.{until}.",
        f"{kind}.{until}",
        "",
    ):
        assert Browser(authorization=f"Bearer {changed}").http.get("/new").status_code == 401
    assert Browser(authorization=f"Basic {token}").http.get("/new").status_code == 401
    other = Browser(key="A" * 32, authorization=f"Bearer {token}")
    assert other.http.get("/new").status_code == 401


# --------------------------------------------------------------------------------- the key


def test_a_new_key_and_its_picture(capsys: pytest.CaptureFixture[str]) -> None:
    keys = set()
    for _ in range(2):
        assert main(["new"]) == 0
        out = capsys.readouterr().out
        [key] = re.findall(r"^BT_LOGIN_KEY=([A-Z2-7]{32})$", out, re.MULTILINE)
        keys.add(key)
        assert " ".join(re.findall("....", key)) in out
        drawn = io.StringIO()
        address = f"otpauth://totp/BharatTerminal?secret={key}&issuer=BharatTerminal"
        segno.make(address).terminal(drawn, compact=True)
        assert re.sub(r"\x1b\[[\d;]*m", "", out).startswith(drawn.getvalue().rstrip("\n"))
        assert out.startswith("\x1b[97;40m")  # light on dark, whatever the window is
    assert len(keys) == 2
    settings = Settings(_env_file=None, _secrets_dir=None, env="test", login_key=key)  # type: ignore[call-arg]
    assert main([], settings) == 0
    assert capsys.readouterr().out == out.partition("Then")[0]


def test_no_picture_without_a_key(capsys: pytest.CaptureFixture[str]) -> None:
    for key, said in ((None, "there is no key yet"), ("", "no key yet"), ("ABC", "is not a key")):
        settings = Settings(_env_file=None, _secrets_dir=None, env="test", login_key=key)  # type: ignore[call-arg]
        for argv in ([], ["token"]):
            assert main(argv, settings) == 1
            out, err = capsys.readouterr()
            assert out == ""
            assert err.startswith("not done: ")
            assert said in err
