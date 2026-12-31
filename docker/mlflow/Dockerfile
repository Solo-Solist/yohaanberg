# syntax=docker/dockerfile:1
# MLflow tracking server for the trial registry (spec 08 s5.4, ADR 0038).
# Same pinned base as the application image. Keep the mlflow version in step with the
# mlflow-skinny client in uv.lock; Renovate updates both.
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MLFLOW_DISABLE_AGENT_HINT=1 \
    MLFLOW_DISABLE_TELEMETRY=true
# Optional build secret "extra_ca": a CA bundle for building behind a TLS-inspecting
# proxy. It is mounted for this RUN step only and never lands in a layer.
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then export PIP_CERT=/run/secrets/extra_ca; fi \
    && pip install --no-cache-dir --disable-pip-version-check \
        mlflow==3.18.0 psycopg2-binary==2.9.13
# The artifact folder exists in the image with the right owner, so that a new named
# volume mounted on it is writable by the unprivileged user.
RUN useradd --system --uid 10002 --user-group --create-home --home-dir /home/mlflow mlflow \
    && mkdir -p /mlartifacts && chown 10002:10002 /mlartifacts
USER 10002:10002
WORKDIR /home/mlflow
EXPOSE 5000
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
