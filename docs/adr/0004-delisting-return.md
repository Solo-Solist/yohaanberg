# ADR 0004: Delisting return

- Register id: R4
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

02: -55% default (Shumway); 04: -100% compulsory.

## Decision

-55% default when no exit price, configurable; every backtest report also shows the -100% sensitivity. 0% for mergers with a known swap ratio.

## Where it is enforced

Not implemented yet. The ticket that implements it must name this ADR in its PR and add a test.
