#!/usr/bin/env bash
# One-time setup of sops + age for this repository. Run on the machine that will edit
# secrets. Creates an age key (if none), writes .sops.yaml with its PUBLIC key and
# creates secrets.enc.yaml from secrets.example.yaml. The private key never leaves
# ~/.config/sops/age/keys.txt: back it up offline; without it the secrets are lost.
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
key_file="${SOPS_AGE_KEY_FILE:-$HOME/.config/sops/age/keys.txt}"
command -v sops >/dev/null || { echo "sops not found (https://github.com/getsops/sops)" >&2; exit 1; }
command -v age-keygen >/dev/null || { echo "age not found (https://github.com/FiloSottile/age)" >&2; exit 1; }

if [[ ! -s "$key_file" ]]; then
  mkdir -p "$(dirname "$key_file")"
  (umask 077 && age-keygen -o "$key_file")
  echo "created age key at $key_file  <-- back this file up offline"
fi
recipient="$(age-keygen -y "$key_file")"

if [[ ! -e "$repo/.sops.yaml" ]]; then
  cat > "$repo/.sops.yaml" <<YAML
# Public age recipients that can decrypt secrets.enc.yaml. Safe to commit.
# Add the ops host's public key as a second recipient, then run: sops updatekeys secrets.enc.yaml
creation_rules:
  - path_regex: secrets\.enc\.yaml\$
    age: ${recipient}
YAML
  echo "wrote .sops.yaml for recipient ${recipient}"
fi

if [[ -e "$repo/secrets.enc.yaml" ]]; then
  echo "secrets.enc.yaml already exists; edit it with: sops secrets.enc.yaml"
  exit 0
fi
cd "$repo"
# The file is encrypted under its final name so that the .sops.yaml path rule applies.
cp secrets.example.yaml secrets.enc.yaml
SOPS_AGE_KEY_FILE="$key_file" sops encrypt --in-place secrets.enc.yaml
echo "created secrets.enc.yaml (placeholder values). Now run: sops secrets.enc.yaml"
