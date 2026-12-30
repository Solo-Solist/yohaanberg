# Secrets

Spec 11 s8.3: sops + age, decrypted to tmpfs at deploy, mounted as files, never baked into images or put in container environments.

## Local development

`make dev-secrets` writes random throwaway values to `.secrets/` (gitignored). Nothing to configure.

## Ops host (first time)

1. Install `sops` and `age`.
2. `./scripts/secrets-init.sh` creates the age key at `~/.config/sops/age/keys.txt`, writes `.sops.yaml` with the public key, and creates `secrets.enc.yaml` with placeholders. **Back up the key file offline.** Without it the secrets cannot be decrypted.
3. `sops secrets.enc.yaml` and replace every placeholder.
4. Commit `.sops.yaml` and `secrets.enc.yaml` (both are safe to commit; values are encrypted).

## Every deploy

```bash
sudo BT_SECRETS_DIR=/run/bt-secrets ./scripts/secrets-decrypt.sh
BT_SECRETS_DIR=/run/bt-secrets docker compose --profile core --profile batch --profile live up -d --wait
```

`secrets-decrypt.sh` refuses to write to a non-tmpfs path and refuses placeholder values. Files are mode 0440, owned by root and the one service group that needs them.

## Inventory

| Secret file | Used by | Needed from |
|---|---|---|
| `postgres_password` | postgres | P0 |
| `bt_postgres_dsn` | api, migrate, jobs | P0 |
| `prefect_db_url` | prefect-server | P0 |
| `mlflow_db_url` | mlflow (trial registry) | P2-08 |
| `grafana_admin_password` | grafana | P0 |
| `bt_telegram_bot_token` | notifier, api | when Telegram alerts go live |
| `bt_login_key` | api: the codes that open the terminal | P4-11 |
| `bt_kite_api_key`, `bt_kite_api_secret` | read-only broker link | P4-05 |
| `bt_anthropic_api_key` | LLM extraction | P5-05 |
| `bt_s3_*` | a copy of the backups away from the machine | P4-01 |

Rotation: Telegram, Anthropic and S3 every 90 days; Postgres every 180 days; `bt_login_key` when a phone is lost (it ends every login and every token). The TOTP seed of the broker is never stored.

## Turning on Telegram alerts

1. Create a bot with @BotFather and put its token in `secrets.enc.yaml` as `bt_telegram_bot_token`.
2. Set `BT_TELEGRAM_CHAT_ID` and `BT_TELEGRAM_DRY_RUN=false` in the ops host `.env`.
3. Restart the notifier, then send a test: `docker compose --profile live exec notifier python -c "import urllib.request as u; print(u.urlopen(u.Request('http://127.0.0.1:8010/test', data=b'{}', headers={'content-type':'application/json'})).read())"`. The reply must be `{"outcomes":["sent"]}` and the message must arrive (P0-08 acceptance).
