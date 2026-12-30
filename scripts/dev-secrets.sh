#!/usr/bin/env bash
# Generate throwaway secrets for LOCAL development into .secrets/ (gitignored).
# Never use this on the ops host: there, scripts/secrets-decrypt.sh fills a tmpfs
# directory from the sops-encrypted file. Existing files are kept, so the database
# password stays in step with an existing data volume.
set -euo pipefail

dir="${BT_SECRETS_DIR:-$(cd "$(dirname "$0")/.." && pwd)/.secrets}"
mkdir -p "$dir"
chmod 755 "$dir"

rand() { head -c 24 /dev/urandom | od -An -tx1 | tr -d ' \n'; }

write() {  # write <name> <value>; containers run as different uids, so 0444 in dev
  local path="$dir/$1"
  if [[ ! -s "$path" ]]; then
    printf '%s' "$2" > "$path"
    echo "created $path"
  fi
  chmod 444 "$path"
}

write postgres_password "$(rand)"
pg_password="$(cat "$dir/postgres_password")"
write bt_postgres_dsn "postgresql://bt:${pg_password}@postgres:5432/bt"
write prefect_db_url "postgresql+asyncpg://bt:${pg_password}@postgres:5432/prefect"
write mlflow_db_url "postgresql+psycopg2://bt:${pg_password}@postgres:5432/mlflow"
write grafana_admin_password "$(rand)"
write bt_login_key "$(rand | tr 0-9a-f A-P)"  # base32
# Placeholder so the compose secret mount exists; the notifier stays in dry run.
if [[ ! -e "$dir/bt_telegram_bot_token" ]]; then : > "$dir/bt_telegram_bot_token"; fi
chmod 444 "$dir/bt_telegram_bot_token"
