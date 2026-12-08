"""``python -m bt.research_ui`` starts the research UI.

Streamlit's usage statistics are switched off: nothing about this installation is sent
anywhere. Host and port come from ``BT_RESEARCH_UI_HOST`` / ``BT_RESEARCH_UI_PORT``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from streamlit.web import cli

from bt.common.settings import get_settings


def arguments() -> list[str]:
    settings = get_settings()
    host = settings.research_ui_host
    # Naming the address stops Streamlit from asking an outside service for the
    # machine's public address when it binds to every interface.
    shown = "localhost" if host in {"0.0.0.0", "::"} else host  # noqa: S104
    return [
        "streamlit",
        "run",
        str(Path(__file__).with_name("app.py")),
        f"--server.address={host}",
        f"--browser.serverAddress={shown}",
        f"--server.port={settings.research_ui_port}",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--browser.gatherUsageStats=false",
        "--client.toolbarMode=minimal",
    ]


def main() -> None:
    sys.argv = arguments()
    cli.main()


if __name__ == "__main__":
    main()
