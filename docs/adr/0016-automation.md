# ADR 0016: Automation

- Register id: R16
- Status: Accepted (2026-12-08), partly superseded by ADR 0021
- Source: `docs/spec/00-README.md` section 3

## Context

No conflict between spec sections; recorded as a standing rule.

## Decision

Every order human-approved through P7; exits-only automation is a separately reviewed P8 item. Internal order cap 5/s (SEBI threshold 10/s).

## Effect of ADR 0021 (manual trading)

Superseded by R21: there is no automated order path at all, so approval of API orders no longer applies. The internal order-rate cap is moot.

## Where it is enforced

Not implemented yet. The ticket that implements it must name this ADR in its PR and add a test.
