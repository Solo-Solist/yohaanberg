"""``python -m bt.api`` starts the API server."""

from __future__ import annotations

import gc

import uvicorn

from bt.api.app import create_app
from bt.common.settings import get_settings


def main() -> None:
    settings = get_settings()
    app = create_app(settings)
    gc.collect()
    gc.freeze()  # nobody looks through what is loaded again: it took 0.1 s of some requests
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        log_config=None,  # structlog owns logging
        access_log=False,
    )


if __name__ == "__main__":
    main()
