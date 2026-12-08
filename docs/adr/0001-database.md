# ADR 0001: Database

- Register id: R1
- Status: Accepted (2026-12-08)
- Source: `docs/spec/00-README.md` section 3

## Context

02 says Postgres 16+, 11 says 17; earlier draft said TimescaleDB.

## Decision

PostgreSQL 17 + btree_gist + pgvector as system of record. Parquet + DuckDB for market data. ClickHouse phase 2 for minute bars. No TimescaleDB, ArcticDB, kdb+ or Kafka.

## Where it is enforced

`docker-compose.yml` (pgvector/pgvector:pg17), `migrations/versions/0001_*`, `/api/v1/health/deps` fails if `btree_gist` or `vector` is missing, integration test `test_postgres_17_with_required_extensions`.
