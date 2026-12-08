# ADR 0005: Execution timing

- Register id: R5
- Status: Accepted (2026-12-08), partly superseded by ADR 0021
- Source: `docs/spec/00-README.md` section 3

## Context

07 D6: solve 14:15, execute 14:30-15:30; 11 runbook: approve 08:45-09:10, execute from 09:20; 08 D3 default fill VWAP_NEXT.

## Decision

v1: signal + optimiser run after EOD data (19:45), human approval next morning 08:45-09:10, VWAP schedule 09:20-15:00 (matches backtest VWAP_NEXT from bhavcopy turnover/volume). v1.1: intraday 14:15 re-solve with closing-auction participation, only if TCA shows benefit.

## Effect of ADR 0021 (manual trading)

Order-path parts superseded by R21 (manual trading). The timing of the signal run and the VWAP_NEXT backtest convention stand.

## Where it is enforced

Not implemented yet. The ticket that implements it must name this ADR in its PR and add a test.
