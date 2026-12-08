# ADR 0018: Hosting

- Register id: R18
- Status: Accepted (2026-12-08), partly superseded by ADR 0021
- Source: `docs/spec/00-README.md` section 3

## Context

No conflict between spec sections; recorded as a standing rule.

## Decision

Ops host in Mumbai with static IP A, standby with static IP B; research host never holds order credentials.

## Effect of ADR 0021 (manual trading)

Static-IP whitelisting existed for API order placement and is out of scope. A Mumbai host is still wanted because exchange sites serve Indian IPs reliably (P1-20), and the research host still holds no broker credentials.

## Where it is enforced

Not implemented yet. The ticket that implements it must name this ADR in its PR and add a test.
