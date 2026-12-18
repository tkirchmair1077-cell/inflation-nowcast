#!/usr/bin/env python3
"""Weekday FIPI refresh. Stops with no commit when the release window is empty."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fipi_lib import refresh

if __name__ == "__main__":
    as_of = None
    args = sys.argv[1:]
    if "--as-of" in args:
        as_of = args[args.index("--as-of") + 1]
    elif len(args) == 1 and not args[0].startswith("-"):
        as_of = args[0]
    raise SystemExit(refresh(as_of))
