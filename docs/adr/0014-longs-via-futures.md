# ADR 0014: Longs via futures

- Register id: R14
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

No conflict between spec sections; recorded as a standing rule.

## Decision

Longs in cash; SSF longs only for F&O names with expected hold < 10 sessions (roll STT ~67 bps/yr).

## Where it is enforced

Not implemented yet. The ticket that implements it must name this ADR in its PR and add a test.
