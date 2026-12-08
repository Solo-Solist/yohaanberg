#!/usr/bin/env bash
# Decrypt secrets.enc.yaml into one file per key under BT_SECRETS_DIR.
# On the ops host BT_SECRETS_DIR must be on tmpfs (default /run/bt-secrets), so that
# plaintext secrets never touch disk (spec 11 s8.3). Run as root before `docker compose up`,
# and export the same BT_SECRETS_DIR for compose.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:-$repo/secrets.enc.yaml}"
dir="${BT_SECRETS_DIR:-/run/bt-secrets}"
app_gid="${BT_APP_GID:-10001}"     # gid of the bt user inside the app image
grafana_uid="${BT_GRAFANA_UID:-472}"

command -v sops >/dev/null || { echo "sops not found" >&2; exit 1; }
[[ -s "$src" ]] || { echo "$src not found; run scripts/secrets-init.sh first" >&2; exit 1; }

if [[ "${BT_ALLOW_DISK_SECRETS:-0}" != "1" ]]; then
  parent="$dir"; while [[ ! -e "$parent" ]]; do parent="$(dirname "$parent")"; done
  fstype="$(stat -f -c %T "$parent")"
  if [[ "$fstype" != "tmpfs" && "$fstype" != "ramfs" ]]; then
    echo "refusing to write secrets to $dir ($fstype, not tmpfs)." >&2
    echo "Use a tmpfs path, or set BT_ALLOW_DISK_SECRETS=1 for a throwaway test." >&2
    exit 1
  fi
fi

umask 077
mkdir -p "$dir"
chmod 755 "$dir"
plain="$(sops decrypt --output-type json "$src")"
count=0
while IFS= read -r key; do
  value="$(printf '%s' "$plain" | python3 -c 'import json,sys; print(json.load(sys.stdin)[sys.argv[1]], end="")' "$key")"
  if [[ "$value" == *CHANGE_ME* || "$value" == *"<same-password>"* ]]; then
    echo "secret '$key' still holds a placeholder; edit with: sops secrets.enc.yaml" >&2
    exit 1
  fi
  printf '%s' "$value" > "$dir/$key"
  # Readable by root (postgres and prefect read as root) and by one service group.
  if [[ $EUID -eq 0 ]]; then
    case "$key" in
      grafana_*) owner="$grafana_uid:0" ;;      # grafana runs as uid 472 from the start
      *)         owner="0:$app_gid" ;;
    esac
    chown "$owner" "$dir/$key"
    chmod 440 "$dir/$key"
  else
    chmod 400 "$dir/$key"
  fi
  count=$((count + 1))
done < <(printf '%s' "$plain" | python3 -c 'import json,sys; print("\n".join(json.load(sys.stdin)))')
echo "decrypted $count secrets into $dir"
