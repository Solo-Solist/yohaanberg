# ADR 0006: Kill switch

- Register id: R6
- Status: Accepted (2026-12-08), partly superseded by ADR 0021
- Source: `docs/spec/00-README.md` section 3

## Context

07 has K0-K5; 11 has L1-L3.

## Decision

One ladder: K0-K5 from 07 s8. 11's L1 HALT_NEW, L2 CANCEL_ALL, L3 FLATTEN are the actions those levels invoke. FLATTEN always needs a human click.

## Effect of ADR 0021 (manual trading)

Order-path parts superseded by R21: kill levels are alerts with prescribed manual actions; nothing is cancelled or flattened automatically.

## Where it is enforced

Not implemented yet. The ticket that implements it must name this ADR in its PR and add a test.
