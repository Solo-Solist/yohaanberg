# syntax=docker/dockerfile:1
# One image for every Python service (api, notifier, migrate, schedule with its jobs).
# Base image is pinned by digest (spec 11 s8.1); Renovate updates it.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64 AS base
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv

FROM base AS build
WORKDIR /app
# Optional build secret "extra_ca": a CA bundle for building behind a TLS-inspecting
# proxy. It is mounted for single RUN steps only and never lands in a layer.
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi \
    && pip install --no-cache-dir --disable-pip-version-check uv==0.11.32
# Extras to install on top of the base dependencies, as uv flags. Empty for the service
# image; "--extra research-ui" for the research UI image (P2-16).
ARG UV_EXTRAS=""
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/uv \
    if [ -s /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca; fi \
    && uv sync --locked --no-dev --no-install-project $UV_EXTRAS
COPY bt ./bt
# uv decides whether a cached build of the project is still good from pyproject.toml
# alone, and the uv cache outlives a build. Without --reinstall-package a change under
# bt/ that leaves pyproject.toml untouched would ship the previous build's code.
RUN --mount=type=secret,id=extra_ca,required=false \
    --mount=type=cache,target=/root/.cache/uv \
    if [ -s /run/secrets/extra_ca ]; then export SSL_CERT_FILE=/run/secrets/extra_ca; fi \
    && uv sync --locked --no-dev --no-editable --reinstall-package bharatterminal $UV_EXTRAS

FROM base AS runtime
RUN useradd --system --uid 10001 --user-group --no-create-home bt
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY alembic.ini ./
COPY migrations ./migrations
COPY config ./config
# A new volume takes over who owns the directory it is mounted on, and so does a folder of
# BT_DATA_DIR as long as it is empty. That has to be whom the programs run as (BT_USER).
ARG OWNER=10001:10001
RUN mkdir -p /data/lake /data/raw /data/anchors && chown "$OWNER" /data/*
ARG GIT_SHA=unknown
ENV PATH=/app/.venv/bin:$PATH \
    BT_GIT_SHA=$GIT_SHA \
    BT_CONFIG_DIR=/app/config
USER 10001:10001
EXPOSE 8000
CMD ["python", "-m", "bt.api"]
