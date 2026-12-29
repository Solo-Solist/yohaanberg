"""Append-only, hash-chained logs and the signal log: live.signal_log (P4-02).

Revision ID: 0010
Revises: 0009
"""

from __future__ import annotations

from alembic import op

revision: str = "0010"
down_revision: str | None = "0009"
branch_labels = None
depends_on = None

# Every log of schema ``live`` has the columns seq, created_at, prev_hash and row_hash and
# the two triggers of ``live.protect``. bt/live/chain.py checks the chain with code of its own.


def upgrade() -> None:
    op.execute("CREATE SCHEMA live")
    # RFC 8785 (JCS). A number keeps every digit it was given, also those a double cannot
    # hold, so that a change in any of them changes the hash.
    op.execute(
        """
        CREATE FUNCTION live.canonical_number(v numeric) RETURNS text
        LANGUAGE plpgsql IMMUTABLE STRICT AS $$
        DECLARE
          plain  text := abs(v)::text;
          whole  text := split_part(plain, '.', 1);
          every  text := whole || split_part(plain, '.', 2);
          digits text := ltrim(every, '0');
          -- digits before the decimal point, zero or less when the number starts with 0.0
          n int := length(whole) - length(every) + length(digits);
          k int;
        BEGIN
          IF v = 0 THEN RETURN '0'; END IF;
          digits := rtrim(digits, '0');
          k := length(digits);
          RETURN CASE WHEN v < 0 THEN '-' ELSE '' END || CASE
            WHEN n BETWEEN k AND 21 THEN digits || repeat('0', n - k)
            WHEN n BETWEEN 1 AND 21 THEN left(digits, n) || '.' || substr(digits, n + 1)
            WHEN n BETWEEN -5 AND 0 THEN '0.' || repeat('0', -n) || digits
            ELSE left(digits, 1) || CASE WHEN k > 1 THEN '.' ELSE '' END || substr(digits, 2)
                 || CASE WHEN n > 0 THEN 'e+' ELSE 'e-' END || abs(n - 1)
          END;
        END $$
        """
    )
    op.execute(
        """
        CREATE FUNCTION live.canonical_json(v jsonb) RETURNS text
        LANGUAGE plpgsql IMMUTABLE STRICT AS $$
        BEGIN
          CASE jsonb_typeof(v)
            WHEN 'object' THEN
              -- the order of JCS is that of UTF-16, which is byte order for ASCII only
              IF EXISTS (SELECT FROM jsonb_object_keys(v) AS key WHERE key ~ '[^ -~]') THEN
                RAISE EXCEPTION 'keys must be ASCII: %', v;
              END IF;
              RETURN '{' || coalesce((
                SELECT string_agg(to_json(key)::text || ':' || live.canonical_json(value), ','
                                  ORDER BY key COLLATE "C")
                  FROM jsonb_each(v)), '') || '}';
            WHEN 'array' THEN
              RETURN '[' || coalesce((
                SELECT string_agg(live.canonical_json(value), ',' ORDER BY n)
                  FROM jsonb_array_elements(v) WITH ORDINALITY AS item (value, n)), '') || ']';
            WHEN 'number' THEN RETURN live.canonical_number(v::numeric);
            ELSE RETURN v::text;
          END CASE;
        END $$
        """
    )
    # The lock is held to the end of the transaction, so rows are chained in the order in
    # which their transactions end. Nobody can choose seq, created_at or a hash.
    op.execute(
        """
        CREATE FUNCTION live.chain_row() RETURNS trigger
        LANGUAGE plpgsql
        SET search_path = pg_catalog, pg_temp SET timezone = 'UTC' SET extra_float_digits = 1
        AS $$
        DECLARE
          log text := TG_TABLE_SCHEMA || '.' || TG_TABLE_NAME;
        BEGIN
          PERFORM pg_advisory_xact_lock(hashtextextended(log, 0));
          EXECUTE format('SELECT seq, row_hash FROM %I.%I ORDER BY seq DESC LIMIT 1',
                         TG_TABLE_SCHEMA, TG_TABLE_NAME)
            INTO NEW.seq, NEW.prev_hash;
          NEW.seq := coalesce(NEW.seq, 0) + 1;
          NEW.prev_hash := coalesce(NEW.prev_hash, sha256(convert_to(log, 'UTF8')));
          NEW.created_at := clock_timestamp();
          NEW.row_hash := sha256(NEW.prev_hash || convert_to(live.canonical_json(
            to_jsonb(NEW) - '{seq,prev_hash,row_hash}'::text[]), 'UTF8'));
          RETURN NEW;
        END $$
        """
    )
    op.execute(
        """
        CREATE FUNCTION live.refuse_change() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
          RAISE EXCEPTION '%.% is append-only: % refused', TG_TABLE_SCHEMA, TG_TABLE_NAME, TG_OP
            USING ERRCODE = 'insufficient_privilege';
        END $$
        """
    )
    # ALWAYS: also when a session claims to be a replica (session_replication_role).
    op.execute(
        """
        CREATE FUNCTION live.protect(log regclass) RETURNS void LANGUAGE plpgsql AS $$
        BEGIN
          EXECUTE format('CREATE TRIGGER chain BEFORE INSERT ON %s '
                         'FOR EACH ROW EXECUTE FUNCTION live.chain_row()', log);
          EXECUTE format('CREATE TRIGGER append_only BEFORE UPDATE OR DELETE OR TRUNCATE ON %s '
                         'FOR EACH STATEMENT EXECUTE FUNCTION live.refuse_change()', log);
          EXECUTE format('ALTER TABLE %s ENABLE ALWAYS TRIGGER chain, '
                         'ENABLE ALWAYS TRIGGER append_only', log);
          EXECUTE format('REVOKE UPDATE, DELETE, TRUNCATE ON %s FROM CURRENT_USER', log);
        END $$
        """
    )
    # Columns as spec 11 s4.2. Additions: security_id (a symbol can change), the unique key
    # (a run that is repeated cannot log twice) and as_of <= created_at.
    op.execute(
        """
        CREATE TABLE live.signal_log (
          seq              BIGINT PRIMARY KEY,
          run_id           UUID NOT NULL,
          as_of            TIMESTAMPTZ NOT NULL,
          strategy_id      TEXT NOT NULL CHECK (strategy_id <> ''),
          strategy_version TEXT NOT NULL CHECK (strategy_version <> ''),
          code_git_sha     TEXT NOT NULL CHECK (code_git_sha <> ''),
          data_snapshot_id TEXT NOT NULL CHECK (data_snapshot_id <> ''),
          symbol           TEXT NOT NULL CHECK (symbol <> ''),
          security_id      BIGINT,
          signal_name      TEXT NOT NULL CHECK (signal_name <> ''),
          value            DOUBLE PRECISION CHECK (value > '-Infinity' AND value < 'Infinity'),
          target_weight    DOUBLE PRECISION
            CHECK (target_weight > '-Infinity' AND target_weight < 'Infinity'),
          feature_refs     JSONB NOT NULL,
          payload          JSONB NOT NULL,
          created_at       TIMESTAMPTZ NOT NULL,
          prev_hash        BYTEA NOT NULL,
          row_hash         BYTEA NOT NULL UNIQUE,
          CHECK (as_of <= created_at),
          UNIQUE (run_id, strategy_id, symbol, signal_name)
        )
        """
    )
    op.execute("SELECT live.protect('live.signal_log')")
    # The only way in for a role that does not own the table.
    op.execute(
        """
        CREATE FUNCTION live.append_signals(run_id uuid, rows jsonb) RETURNS void
        LANGUAGE sql SECURITY DEFINER SET search_path = pg_catalog, pg_temp AS $$
          INSERT INTO live.signal_log (run_id, as_of, strategy_id, strategy_version,
            code_git_sha, data_snapshot_id, symbol, security_id, signal_name, value,
            target_weight, feature_refs, payload)
          SELECT $1, as_of, strategy_id, strategy_version, code_git_sha, data_snapshot_id,
                 symbol, security_id, signal_name, value, target_weight, feature_refs, payload
            FROM ROWS FROM (jsonb_to_recordset($2) AS (as_of timestamptz, strategy_id text,
              strategy_version text, code_git_sha text, data_snapshot_id text, symbol text,
              security_id bigint, signal_name text, value float8, target_weight float8,
              feature_refs jsonb, payload jsonb)) WITH ORDINALITY
           ORDER BY ordinality
        $$
        """
    )
    op.execute("REVOKE EXECUTE ON FUNCTION live.append_signals FROM PUBLIC")


def downgrade() -> None:
    op.execute(
        """
        DO $$ BEGIN
          IF EXISTS (SELECT FROM live.signal_log) THEN
            RAISE EXCEPTION 'live.signal_log holds rows; a downgrade would destroy the record';
          END IF;
        END $$
        """
    )
    op.execute("DROP SCHEMA live CASCADE")
