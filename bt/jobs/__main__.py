"""``python -m bt.jobs JOB ...`` starts a job the way the schedule does: when it breaks off, the
exit code is ``BROKE``. Python's own would be 1, by which a job says that it has sent a
message."""

from __future__ import annotations

import importlib
import sys
import traceback

from bt.jobs import BROKE


def main(argv: list[str]) -> int:
    name, *arguments = argv
    try:
        code: int = importlib.import_module(f"bt.jobs.{name}").main(arguments)
    except Exception as error:
        traceback.print_exc()
        sys.stderr.write(f"{type(error).__name__}: {' '.join(str(error).split())}\n")
        return BROKE
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
