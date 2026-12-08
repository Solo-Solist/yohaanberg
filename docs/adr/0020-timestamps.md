# ADR 0020: Timestamps

- Register id: R20
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

02 tri-temporal vs 08 `knowledge_ts` naming.

## Decision

`published_at` (02) is the `knowledge_ts` used by 08's DataPortal; `sys_period` + `release_id` for audit replay.

## Where it is enforced

Naming convention for P1: `published_at` is the `knowledge_ts`.
