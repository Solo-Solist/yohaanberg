"""Grep gate: forbidden-pattern scan run in pre-commit and CI (ticket P0-02).

Rules
  R21  The system never places, modifies or cancels orders. Any broker order-entry call
       or endpoint in source is a failure. There is no inline opt-out: reversing R21 is
       a user decision that would change this file in a reviewed PR.
  R17  No market orders, in tickets, basket exports or anywhere else.
  SEC  No credentials in the repository.

Scope: every tracked file except documentation, the lock file and this gate's own
sources. Tests are scanned too; fixtures for this gate build their samples at run time.
"""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Rule:
    rule_id: str
    description: str
    pattern: re.Pattern[str]


def _rx(pattern: str) -> re.Pattern[str]:
    return re.compile(pattern, re.IGNORECASE)


RULES: tuple[Rule, ...] = (
    Rule(
        "R21-order-call",
        "broker order-entry call (place/modify/cancel/exit order, GTT, basket order)",
        _rx(
            r"\b(place|modify|cancel|exit|amend|replace|submit|send|split)_?(smart_?|basket_?|"
            r"bracket_?|cover_?|gtt_?|all_?)?orders?\s*\("
        ),
    ),
    Rule(
        "R21-order-endpoint",
        "broker order-entry endpoint",
        _rx(
            r"/orders/(regular|amo|co|iceberg|auction)\b|/gtt/triggers\b|"
            r"/api/v1/(place|modify|cancel|basket|split|closeposition|cancelall)\w*|"
            r"/v2/order/(place|modify|cancel)|/v2/super/orders|/orders/(place|modify|cancel)\b"
        ),
    ),
    Rule(
        "R21-order-sdk",
        "broker SDK order method",
        _rx(
            r"\.(place_gtt|modify_gtt|delete_gtt|placesmartorder|closeposition|cancelallorder|"
            r"convert_position|place_slice_order|place_forever)\s*\("
        ),
    ),
    Rule(
        "R21-order-cli",
        "command of Zerodha's Kite CLI that changes something",
        _rx(
            r"--confirm\b|\b(orders|gtt|alerts|portfolio|request)[\"',\s]+(place|modify|cancel|"
            r"create|delete|enable|disable|convert|post|put)\b"
        ),
    ),
    Rule(
        "R17-market-order",
        "market order type",
        _rx(
            r"ORDER_TYPE_(MARKET|SLM)\b|"
            r"""(order_?type|price_?type|ordertype)["']?\s*[:=]+\s*["'](MARKET|MKT|SL-M|SLM)["']"""
        ),
    ),
    Rule("SEC-private-key", "private key material", _rx(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    Rule("SEC-age-key", "age secret key", re.compile(r"AGE-SECRET-KEY-1[0-9A-Z]{20,}")),
    Rule("SEC-telegram-token", "Telegram bot token", re.compile(r"\b\d{8,10}:[A-Za-z0-9_-]{35}\b")),
    Rule("SEC-anthropic-key", "Anthropic API key", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    Rule("SEC-aws-key", "AWS access key id", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    Rule(
        "SEC-dsn-password",
        "database URL with an inline password",
        _rx(r"\bpostgres(ql)?(\+\w+)?://[^:/\s@$]+:[^@\s${<*]{3,}@"),
    ),
)

# Paths never scanned. Documentation discusses the forbidden names; the gate defines them.
EXCLUDED_PREFIXES = ("docs/", "notebooks/")
EXCLUDED_FILES = {"uv.lock", "tools/grep_gate.py", "README.md"}
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".ico", ".pdf", ".parquet", ".woff", ".woff2"}


@dataclass(frozen=True)
class Finding:
    path: str
    line_no: int
    rule_id: str
    description: str
    line: str

    def render(self) -> str:
        return f"{self.path}:{self.line_no}: [{self.rule_id}] {self.description}: {self.line[:160]}"


def scan_text(path: str, text: str) -> list[Finding]:
    findings: list[Finding] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        for rule in RULES:
            if rule.pattern.search(line):
                findings.append(
                    Finding(path, line_no, rule.rule_id, rule.description, line.strip())
                )
    return findings


def is_scanned(path: str) -> bool:
    if path in EXCLUDED_FILES or path.startswith(EXCLUDED_PREFIXES):
        return False
    return Path(path).suffix.lower() not in BINARY_SUFFIXES


def tracked_files(repo: Path) -> list[str]:
    """Tracked plus untracked-but-not-ignored files, so the gate also runs before `git add`."""
    out = subprocess.run(  # noqa: S603 - fixed argv
        ["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],  # noqa: S607
        check=True,
        capture_output=True,
    ).stdout.decode()
    return sorted(p for p in out.split("\0") if p)


def scan_repo(repo: Path) -> list[Finding]:
    findings: list[Finding] = []
    for rel in tracked_files(repo):
        if not is_scanned(rel):
            continue
        file = repo / rel
        if not file.is_file():
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(scan_text(rel, text))
    return findings


def main() -> int:
    findings = scan_repo(REPO)
    for finding in findings:
        print(finding.render())
    if findings:
        print(f"\ngrep gate FAILED: {len(findings)} finding(s). See README R17 and R21.")
        return 1
    print("grep gate passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
