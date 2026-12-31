# ADR 0002: Orchestrator

- Register id: R2
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

11 Q3 asks Prefect vs Dagster.

## Decision

Prefect 3 self-hosted for batch flows only; live services are supervised containers.

## Where it is enforced

`docker-compose.yml` profile `batch` (prefect-server, prefect-worker). Live services are plain supervised containers.

The jobs of a trading day (P4-13) do not use Prefect: ADR 0068 says why, and what the way back is. Nothing runs in the profile `batch` yet.
