#!/usr/bin/env bash
# Copies of the database, the lake, the raw files and the heads of the logs, and the way back
# (P4-15, ADR 0070). What to do when a machine is lost: docs/recovery.md.
#
#   wal             every change of the database, as it happens
#   nightly         new files every minute, and `now` after 02:00 IST each night or as soon as the
#                   machine is on again
#   now             a full copy, which is then read back into the server of this container
#   restore [TIME]  all of it into empty volumes: as it was last, or at "YYYY-MM-DD HH:MM" IST
#
# /backup/wal has the changes, /backup/base the full copies of the last seven nights, and
# /backup/files all the rest.
set -euo pipefail
export LC_ALL=C TZ=IST-5:30 PGTZ=Asia/Kolkata PATH=/usr/lib/postgresql/17/bin:$PATH
export PGHOST=postgres PGUSER=bt PGDATABASE=bt PGCONNECT_TIMEOUT=10
export PGPASSWORD=${PGPASSWORD:-$(< /run/secrets/postgres_password)}
KEEP=7

fail() { echo "$*" >&2; exit 1; }
sql() { psql -v ON_ERROR_STOP=1 -qAtX "$@"; }

# Those that were read back, by the time when they were complete: the way back leads to every
# moment after it. The one that is being made is new.
copies() { find /backup/base -mindepth 1 -maxdepth 1 -name '????-??-??T??????' | sort; }

# The server of this container, with $PGDATA. Without the lock of `now`, which it would keep.
server() { pg_ctl --pgdata "$PGDATA" --silent --wait --timeout 86400 --log /tmp/server.log "$@" 9>&-; }
READ_ONLY="-c listen_addresses=* -c hba_file=/etc/postgresql/pg_hba.conf -c jit=off \
  -c shared_buffers=32MB -c default_transaction_read_only=on"

wal() {
  local newest goes_on before
  while true; do
    newest=$(ls /backup/wal | { grep -o '^[0-9A-F]\{24\}' || true; } | tail -n 1)
    goes_on=$(sql -c "SELECT count(*) FROM pg_replication_slots
                       WHERE slot_name = 'backup' AND wal_status IS DISTINCT FROM 'lost'
                         AND coalesce(pg_walfile_name(restart_lsn) <= '$newest', true)" || true)
    if [ "$goes_on" = 0 ]; then
      # The database is new or was brought back, it threw changes away because nobody had copied
      # them for too long, or they went into another folder. The older copies end here, and
      # `nightly` makes a new one at once.
      if [ -n "$(find /backup/wal /backup/base -mindepth 1 -print -quit)" ]; then
        before=/backup/before-$(date +%Y-%m-%dT%H%M%S)
        mkdir "$before"
        mv /backup/wal /backup/base "$before"
        mkdir /backup/wal /backup/base
      fi
      sql -c "SELECT pg_drop_replication_slot(slot_name) FROM pg_replication_slots
               WHERE slot_name = 'backup'"
      pg_receivewal --slot backup --create-slot
    fi
    [ -z "$goes_on" ] \
      || pg_receivewal --slot backup --no-loop --synchronous --directory /backup/wal || true
    sleep 5
  done
}

slot() { [ "$(sql -c "SELECT $1 FROM pg_replication_slots WHERE slot_name = 'backup'")" = t ]; }
within_a_minute() { timeout 60 bash -c 'until bash "$@"; do sleep 0.5; done' - "$0" "$@"; }

fetch() {  # fetch NAME TO: what the server asks for on the way back
  local file
  for file in "/backup/wal/$1" "/backup/wal/$1.partial"; do
    if [ -e "$file" ]; then
      cp "$file" "$2" || exit 255  # stops the server; 1 would be the end of the changes
      exit 0
    fi
  done
  exit 1
}

bring_back() {  # bring_back COPY OPTIONS: a copy and the changes after it into $PGDATA
  cp -r "$1/." "$PGDATA"
  chmod -R go= "$PGDATA"
  touch "$PGDATA/recovery.signal"
  server --options "$2 -c hot_standby=off -c restore_command='bash $0 fetch %f %p' \
    -c recovery_target_action=promote" start || true
  until pg_isready --quiet --host /var/run/postgresql; do  # pg_ctl does not wait for the changes
    pg_ctl --pgdata "$PGDATA" status > /dev/null \
      || fail "$(grep "FATAL\|PANIC" /tmp/server.log | tail -n 2)"
    sleep 0.2
  done
}

files() {  # files [compare]: none is ever changed, so only new ones are copied; all are compared
  local file wrong=0
  cd /data
  while read -r file; do
    if [ ! -e "/backup/files/$file" ]; then
      mkdir -p "/backup/files/${file%/*}"
      cp --preserve=timestamps "$file" "/backup/files/$file.new"
      mv "/backup/files/$file.new" "/backup/files/$file"
    elif [ "${1:-}" = compare ]; then
      cmp "$file" "/backup/files/$file" >&2 || wrong=1
    fi
  done < <(find . -type f ! -name '*.tmp*' -printf '%P\n')
  return $wrong
}

count() {  # count ID BYTES: the rows of every table, if none came or went in the meantime
  sql -c "UPDATE ops.backup SET ended_at = now(), bytes = $2, rows = ops.row_counts() WHERE id = $1"
  [ "$(sql -c "SELECT rows = ops.row_counts() FROM ops.backup WHERE id = $1")" = t ]
}

steps() {  # steps ID
  local copy after counted size new=/backup/base/new
  within_a_minute slot active || fail "nobody copies the changes: docker compose logs wal"
  pg_basebackup --pgdata $new --checkpoint fast --no-password
  copy=/backup/base/$(date +%Y-%m-%dT%H%M%S)
  pg_verifybackup --quiet $new
  size=$(du --summarize --bytes $new | cut -f 1)
  # Counted after the copy was made, so the way back has to go through the changes as well. It
  # ends with this count, because rows may be written at any time.
  within_a_minute count "$1" "$size" || fail "rows are written all the time, they cannot be counted"
  counted=$(sql -c "SELECT xmin FROM ops.backup WHERE id = $1")
  after=$(sql -c "SELECT pg_current_wal_flush_lsn()")
  within_a_minute slot "restart_lsn >= '$after'" \
    || fail "the last changes do not arrive: docker compose logs wal"
  [ ! -s "$PGDATA/postmaster.pid" ] || server --mode immediate stop
  find "$PGDATA" -mindepth 1 -delete
  bring_back $new "$READ_ONLY -c recovery_target_xid=$counted"
  files compare
  mv --no-target-directory $new "$copy"
  copies | head -n -$KEEP | xargs -r rm -r
  pg_archivecleanup /backup/wal "$(sed -n 's/^START WAL LOCATION: .* (file \(.*\))$/\1/p' \
    "$(copies | head -n 1)/backup_label")"
  echo "$copy: $size bytes, read back"
}

now() {
  local id same
  exec 9> /tmp/now.lock
  flock --nonblock 9 || fail "a copy is being made"
  rm -rf /backup/base/new
  [ "$(stat --format %d /backup)" = "$(stat --format %d "$PGDATA")" ] && same=true || same=false
  id=$(sql -c "INSERT INTO ops.backup (same_disk) VALUES ($same) RETURNING id")
  if ! bash "$0" steps "$id" 2> /tmp/said; then
    cat /tmp/said >&2
    rm -rf /backup/base/new
    sql -v id="$id" -v said="$(tail -c 1000 /tmp/said)" \
      <<< "UPDATE ops.backup SET problem = coalesce(nullif(:'said', ''), 'it broke off') WHERE id = :id"
    exit 1
  fi
}

due() {  # no good one since 02:00, none in the folder, or the last one was cut off
  if [ -z "$(copies)" ] || [ -e /backup/base/new ]; then
    echo t
    return
  fi
  sql << 'END'
SELECT NOT EXISTS (
  SELECT FROM ops.backup WHERE ended_at IS NOT NULL AND problem IS NULL AND started_at >=
    date_trunc('day', now() - interval '2 hours', 'Asia/Kolkata') + interval '2 hours')
END
}

nightly() {
  local again=0
  if [ -s "$PGDATA/PG_VERSION" ]; then
    rm -f "$PGDATA/postmaster.pid"  # of the container that was here before
    server --options "$READ_ONLY" start || tail -n 5 /tmp/server.log >&2
  fi
  while true; do
    bash "$0" files || true
    if [ $SECONDS -ge $again ] && [ "$(due || true)" = t ]; then
      bash "$0" now || again=$((SECONDS + 3600))
    fi
    sleep 60
  done
}

restore() {  # restore [TIME]
  local until=${1:+/backup/base/${1/ /T}} copy
  copy=$(copies | awk -v until="${until//:/}" 'until == "" || $0 < until' | tail -n 1)
  [ -n "$copy" ] || fail "there is no copy${1:+ from before $1}"
  bring_back "$copy" "-c listen_addresses= ${1:+-c recovery_target_time='$1+05:30'}"
  export PGHOST=/var/run/postgresql
  # The secrets of the new machine count, not those of the old one.
  sql -v new="$PGPASSWORD" <<< "ALTER USER bt PASSWORD :'new'"
  echo "The last change that came back: $(sql -c "SELECT coalesce(to_char(
    pg_last_xact_replay_timestamp(), 'YYYY-MM-DD HH24:MI:SS'), 'none after ${copy##*/}')")"
  server stop
}

if [ "$(id -u)" = 0 ]; then  # a new volume belongs to root
  mkdir -p /backup/{wal,base,files}
  chown postgres: "$PGDATA" /backup /backup/{wal,base,files}
  [ "$1" = restore ] || exec gosu postgres bash "$0" "$@"
  [[ "${2:-}" =~ ^(2[0-9]{3}-[0-9]{2}-[0-9]{2}\ [0-9]{2}:[0-9]{2}(:[0-9]{2})?)?$ ]] \
    || fail 'the time has to look like this: "2026-12-30 14:05"'
  [ -z "$(ls -A "$PGDATA")" ] || fail "there is a database already, see docs/recovery.md"
  [ -z "${2:-}" ] || [ -z "$(find /data -type f -print -quit)" ] \
    || fail "there are files that may be from later, see docs/recovery.md"
  chown -R postgres: /backup  # whoever brought it here
  # When it does not work, nothing is left, and it can be tried again.
  gosu postgres bash "$0" "$@" || { find "$PGDATA" -mindepth 1 -delete; exit 1; }
  cd /backup/files
  find . -type f ${2:+! -newermt "$2"} \
    -exec cp --parents --no-clobber --preserve=timestamps --target-directory /data {} +
  chown -R 10001:10001 /data/*
  echo "Files of the lake, raw files and heads of the logs: $(find /data -type f | wc -l)"
  exit
fi
"$@"
