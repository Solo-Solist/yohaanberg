.DEFAULT_GOAL := help
.PHONY: help setup fmt lint type gate test pitfalls cov check build up down integration dev-secrets
# Every signal keeps the version of the code that made it, so the image has to know it.
export BT_GIT_SHA := $(shell git rev-parse HEAD)

help:  ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "%-14s %s\n", $$1, $$2}'

setup:  ## install dependencies and git hooks
	uv sync --locked
	uv run pre-commit install

fmt:  ## format code
	uv run ruff format .
	uv run ruff check --fix .

lint:  ## ruff format check + lint
	uv run ruff format --check .
	uv run ruff check .

type:  ## mypy --strict
	uv run mypy

gate:  ## R17/R21/secrets grep gate
	uv run python tools/grep_gate.py

test:  ## unit tests
	OPENBLAS_NUM_THREADS=1 uv run pytest -n auto

pitfalls:  ## the backtest pitfall suite (spec 08 s7): every test marked pitfall
	uv run pytest -m pitfall

cov:  ## unit tests with the 85% coverage gate on bt/common, bt/eval, bt/costs
	OPENBLAS_NUM_THREADS=1 uv run pytest -n auto --cov --cov-report=term --cov-report=xml
	uv run coverage report --include='bt/common/*,bt/eval/*,bt/costs/*' --fail-under=85

check: lint type gate cov  ## everything CI runs except integration

dev-secrets:  ## generate throwaway local secrets into .secrets/ (never for the ops host)
	./scripts/dev-secrets.sh

build:  ## build the image of the terminal and its jobs
	docker compose --profile core build

up: dev-secrets  ## start the core and research profiles and wait until healthy
	docker compose --profile core --profile research up -d --build --wait

down:  ## stop everything (volumes are kept)
	docker compose --profile core --profile research --profile batch --profile live down

integration:  ## integration tests against the running core and research profiles
	uv run pytest -m "integration and not shared" -n auto --dist worksteal
	uv run pytest -m "integration and shared"
