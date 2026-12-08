# ADR 0008: Paper trading length

- Register id: R8
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

08: max(60 sessions, 6 cycles, 2 expiries); doc gates: 63 sessions.

## Decision

max(63 sessions, 6 rebalance cycles, 2 monthly expiries for F&O).

## Where it is enforced

Not implemented yet. The ticket that implements it must name this ADR in its PR and add a test.
