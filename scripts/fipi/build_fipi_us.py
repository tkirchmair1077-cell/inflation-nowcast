#!/usr/bin/env python3
"""Rebuild check for FIPI-US from the component file already in the repo.

No network. The weekday workflow uses the same component formula after a fetch.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fipi_lib import rebuild_us

if __name__ == "__main__":
    raise SystemExit(rebuild_us())
