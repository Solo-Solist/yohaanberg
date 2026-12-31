"""The key of the terminal's login (ticket P4-11; ``bt/terminal/login.py``).

    python -m bt.jobs.login new                a new key, with its picture for the phone
    python -m bt.jobs.login                    the picture once more
    python -m bt.jobs.login token --days 30    for a script: it can read and nothing else

The key goes into ``.env`` as ``BT_LOGIN_KEY``, or into the secrets as ``bt_login_key``; then
start the API again. A new key ends every login and every token.
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import io
import secrets
import sys
from collections.abc import Sequence
from urllib.parse import urlencode

import segno

from bt.common.errors import BTError
from bt.common.settings import Settings, get_settings
from bt.common.timeutil import Clock, SystemClock, format_ist
from bt.terminal.login import Login, LoginError

NAME = "BharatTerminal"
SIZE = 20  # bytes, as many as the digest has (RFC 4226)


def picture(key: str) -> str:
    """For an authenticator app, in white on black whatever the colours of the window are."""
    drawn = io.StringIO()
    address = f"otpauth://totp/{NAME}?{urlencode({'secret': key, 'issuer': NAME})}"
    segno.make(address).terminal(drawn, compact=True)
    lines = [f"\033[97;40m{line}\033[0m\n" for line in drawn.getvalue().splitlines()]
    parts = " ".join(key[i : i + 4] for i in range(0, len(key), 4))
    return "".join(lines) + f"Scan it with an authenticator app, or type the key there: {parts}\n"


def main(
    argv: Sequence[str] | None = None, settings: Settings | None = None, clock: Clock | None = None
) -> int:
    parser = argparse.ArgumentParser(prog="python -m bt.jobs.login")
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("new")
    commands.add_parser("token").add_argument("--days", type=int, default=30)
    args = parser.parse_args(argv)
    if args.command == "new":
        key = base64.b32encode(secrets.token_bytes(SIZE)).decode()
        sys.stdout.write(f"{picture(key)}Then put this line into .env:\nBT_LOGIN_KEY={key}\n")
        return 0
    settings, clock = settings or get_settings(), clock or SystemClock()
    try:
        login = Login(settings.login_key, clock, lambda _: None)
        if not settings.login_key:
            raise LoginError("there is no key yet, make one with python -m bt.jobs.login new")
    except BTError as error:
        sys.stderr.write(f"not done: {error}\n")
        return 1
    if args.command == "token":
        until = clock.now() + dt.timedelta(days=args.days)
        sys.stderr.write(f"good until {format_ist(until)}\n")
        sys.stdout.write(f"{login.token('reader', until)}\n")
    else:
        sys.stdout.write(picture(settings.login_key.get_secret_value()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
