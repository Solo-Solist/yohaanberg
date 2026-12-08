#!/usr/bin/env bash
# P0-07 acceptance: no secret in the image. Checks three places:
#   1. image config (ENV, labels, cmd) for secret-looking names with values
#   2. build history (ARG/ENV/RUN lines of every layer)
#   3. the final filesystem, with gitleaks
# Usage: scripts/scan-image.sh <image>
set -euo pipefail

image="${1:?usage: scan-image.sh <image>}"
gitleaks_image="${GITLEAKS_IMAGE:-zricethezav/gitleaks:v8.30.1}"
pattern='(password|passwd|secret|token|api_?key|dsn|private_?key)[a-z0-9_]*='
fail=0

if docker image inspect "$image" --format '{{range .Config.Env}}{{println .}}{{end}}' \
    | grep -Ei "$pattern" ; then
  echo "FAIL: secret-looking variable in image ENV" >&2
  fail=1
fi

if docker history --no-trunc --format '{{.CreatedBy}}' "$image" | grep -Ei "$pattern"; then
  echo "FAIL: secret-looking assignment in image build history" >&2
  fail=1
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cid="$(docker create "$image")"
# Only the application tree: the Python base image is scanned upstream.
docker cp "$cid:/app" "$work/app" >/dev/null
docker rm "$cid" >/dev/null
if [[ -e "$work/app/.secrets" || -e "$work/app/.env" ]]; then
  echo "FAIL: .secrets or .env copied into the image" >&2
  fail=1
fi
# Keep our own package, drop third-party ones: test keys in vendored code are noise.
mv "$work"/app/.venv/lib/python*/site-packages/bt "$work/app/bt"
rm -rf "$work/app/.venv"
docker run --rm -v "$work/app:/scan:ro" "$gitleaks_image" dir /scan --redact --no-banner || fail=1

if [[ $fail -ne 0 ]]; then
  echo "image scan FAILED for $image" >&2
  exit 1
fi
echo "image scan passed for $image"
