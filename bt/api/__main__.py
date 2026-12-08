"""``python -m bt.api`` starts the API server."""

from __future__ import annotations

import uvicorn

from bt.common.settings import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "bt.api.app:create_app",
        factory=True,
        host=settings.api_host,
        port=settings.api_port,
        log_config=None,  # structlog owns logging
        access_log=False,
    )


if __name__ == "__main__":
    main()
