# ADR 0007: Position limits in pre-trade checks

- Register id: R7
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

11 default max position 8% NAV.

## Decision

Pre-trade checks read `config/risk.yaml`, whose values are 07 s6.1 (long 3% soft / 4% hard, short 2% / 3%). 11's defaults are placeholders.

## Where it is enforced

`config/risk.yaml`, schema `RiskConfig`, same test as R3.
