"""Each rule has a sample that must trip it, and realistic clean code must pass.

Samples are assembled at run time so this file does not itself contain a forbidden
string (the gate scans tests too).
"""

from __future__ import annotations

import pytest

from tests.conftest import REPO
from tools import grep_gate as gate


def _j(*parts: str) -> str:
    return "".join(parts)


BAD: list[tuple[str, str]] = [
    ("R21-order-call", _j("kite.place", "_order(variety='regular', tradingsymbol='INFY')")),
    ("R21-order-call", _j("client.modify", "_order(order_id, price=101.5)")),
    ("R21-order-call", _j("await broker.cancel", "_order(oid)")),
    ("R21-order-call", _j("api.place", "order(symbol='SBIN')")),
    ("R21-order-call", _j("def cancel", "_all_orders(self):")),
    ("R21-order-call", _j("oa.place", "smartorder(strategy='x')")),
    ("R21-order-call", _j("x = exit", "_order (oid)")),
    ("R21-order-endpoint", _j("POST https://api.kite.trade", "/orders/", "regular")),
    ("R21-order-endpoint", _j("url = base + '/api/v1/", "placeorder'")),
    ("R21-order-endpoint", _j("'/api/v1/", "cancelallorder'")),
    ("R21-order-endpoint", _j("https://api.dhan.co/v2", "/orders/", "place")),
    ("R21-order-endpoint", _j("kite", "/gtt/", "triggers")),
    ("R21-order-sdk", _j("kite.place", "_gtt(trigger_type=kite.GTT_TYPE_OCO)")),
    ("R21-order-sdk", _j("client.close", "position(strategy='x')")),
    ("R21-order-cli", _j("kite orders pl", "ace --tradingsymbol INFY")),
    ("R21-order-cli", _j('["kite", "gtt", "del', 'ete", trigger]')),
    ("R21-order-cli", _j('("portfolio", "con', 'vert")')),
    ("R21-order-cli", _j("command.append('--", "confirm')")),
    ("R17-market-order", _j("order_type=kite.ORDER_TYPE", "_MARKET")),
    ("R17-market-order", _j("{'order_type': ", "'MARKET'}")),
    ("R17-market-order", _j('"pricetype": ', '"MARKET"')),
    ("R17-market-order", _j("ordertype = ", "'SL-M'")),
    ("SEC-private-key", _j("-----BEGIN OPENSSH ", "PRIVATE KEY-----")),
    ("SEC-age-key", _j("AGE-SECRET-", "KEY-1QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ")),
    ("SEC-telegram-token", _j("token = '1234567890", ":AAF", "x" * 32, "'")),
    ("SEC-anthropic-key", _j("sk-", "ant-api03-", "a" * 40)),
    ("SEC-aws-key", _j("AKIA", "IOSFODNN7EXAMPLE")),
    ("SEC-dsn-password", _j("postgresql://bt", ":hunter2secret", "@db:5432/bt")),
    ("SEC-dsn-password", _j("postgresql+psycopg://bt", ":s3cretpw", "@localhost/bt")),
]

CLEAN = [
    "tickets = build_trade_tickets(targets, positions)  # the trader places these by hand",
    "ticket = TradeTicket(side='BUY', qty=65, order_type='LIMIT', limit_low=101.0)",
    "basket_row = {'tradingsymbol': 'INFY', 'order_type': 'LIMIT', 'price': 1500.0}",
    "holdings = kite.holdings(); positions = kite.positions(); trades = kite.trades()",
    "quote = kite.quote(['NSE:INFY'])",
    "order_book = kite.orders()  # read-only list of the day's orders",
    '["kite", "--json", "orders", "trades"], ("portfolio", "holdings"), kite orders list',
    "GET /api/v1/orders?state=&date=",
    "market_orders_forbidden = True  # README R17",
    "def manual_execution_log(ticket_id: str) -> None: ...",
    "postgresql://bt:${POSTGRES_PASSWORD}@postgres:5432/bt",
    "dsn = f'postgresql://{user}@{host}/{db}'",
    "BT_POSTGRES_DSN=postgresql://bt:<password>@localhost:5432/bt",
    "reorder(columns); border(1); recorder.cancel(); orders = []",
    "session_type IN ('REGULAR','MUHURAT','SPECIAL')",
    "token_id: 1234567890",
]


@pytest.mark.parametrize(("rule_id", "sample"), BAD)
def test_each_rule_catches_its_violation(rule_id: str, sample: str) -> None:
    hits = {f.rule_id for f in gate.scan_text("bt/live/x.py", sample)}
    assert rule_id in hits, sample


def test_every_rule_has_a_failing_fixture() -> None:
    assert {r.rule_id for r in gate.RULES} == {rule_id for rule_id, _ in BAD}


@pytest.mark.parametrize("sample", CLEAN)
def test_clean_code_passes(sample: str) -> None:
    assert gate.scan_text("bt/live/x.py", sample) == []


def test_finding_reports_file_line_and_rule() -> None:
    text = "ok = 1\n" + BAD[0][1] + "\n"
    (finding,) = gate.scan_text("bt/live/broker.py", text)
    assert (finding.path, finding.line_no, finding.rule_id) == (
        "bt/live/broker.py",
        2,
        "R21-order-call",
    )
    assert finding.render().startswith("bt/live/broker.py:2: [R21-order-call]")


def test_scope() -> None:
    assert gate.is_scanned("bt/live/tickets.py")
    assert gate.is_scanned("tests/unit/test_x.py")
    assert gate.is_scanned("docker-compose.yml")
    assert not gate.is_scanned("docs/adr/0021-manual-trading.md")
    assert not gate.is_scanned("tools/grep_gate.py")
    assert not gate.is_scanned("uv.lock")
    assert not gate.is_scanned("ui/public/logo.png")


def test_repository_is_clean() -> None:
    findings = gate.scan_repo(REPO)
    assert findings == [], "\n".join(f.render() for f in findings)


def test_main_exit_codes(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert gate.main() == 0
    assert "grep gate passed" in capsys.readouterr().out
    bad = gate.Finding("bt/x.py", 1, "R21-order-call", "desc", "line")
    monkeypatch.setattr(gate, "scan_repo", lambda _repo: [bad])
    assert gate.main() == 1
    assert "grep gate FAILED: 1 finding(s)" in capsys.readouterr().out
