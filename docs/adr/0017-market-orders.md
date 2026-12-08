# ADR 0017: Market orders

- Register id: R17
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

No conflict between spec sections; recorded as a standing rule.

## Decision

Never. Every child order is a limit order; CI grep gate.

## Effect of ADR 0021 (manual trading)

Still in force for everything the system writes (tickets, basket CSVs). Order-path parts superseded by R21.

## Where it is enforced

`tools/grep_gate.py` rule `R17-market-order`, run in pre-commit and CI.
