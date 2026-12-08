# ADR 0003: Tradable universe liquidity

- Register id: R3
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

Earlier draft 20d median >= Rs 5 cr.

## Decision

04 D1: 63-day median traded value >= Rs 10 cr, >= 240 sessions history, circuit-hit ratio < 20% over 252d, ASM/GSM excluded. Risk-model coverage universe stays broader (07 s5.1).

## Where it is enforced

`config/universe.yaml`, schema `UniverseConfig`, test `test_repo_config_loads_and_matches_the_decision_register`.
