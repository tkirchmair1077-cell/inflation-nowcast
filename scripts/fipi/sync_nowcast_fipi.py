#!/usr/bin/env python3
"""Mirror the current FIPI-US composite (staff-fed/pressure_commodity/) to the Nowcasts copy
(root pressure_commodity/) and update the Nowcasts #pressure-commodity FIPI-US card.

Added 2 Jan 2027 (nav rollout round). The weekday FIPI refresh only writes the staff-fed copy,
so the root copy and the Nowcasts card stayed at info date 2026-11-30.
Idempotent: does nothing when the root copy and card already match staff-fed.
Fails (exit 1) without writing if the card markup is not recognised.
Usage: python3 scripts/fipi/sync_nowcast_fipi.py [--root REPO_ROOT] [--check]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

FILES = ("fipi_us_composite.json", "fipi_us_composite.csv", "fipi_us.png")
CARD_RE = re.compile(
    r'(<h3>FIPI-US</h3>.*?<span class="l">FIPI-US</span><span class="v">)([^<]*?)( \(d\)</span>.*?'
    r'<span class="l">Info date</span><span class="v">)([^<]*)(</span><span class="s">)([^<]*)(</span>)',
    re.S,
)


def signed(x: float) -> str:
    s = json.dumps(x)
    return "+" + s if x > 0 and not s.startswith("+") else s


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(Path(__file__).resolve().parents[2]))
    ap.add_argument("--check", action="store_true", help="report only, write nothing")
    a = ap.parse_args()
    root = Path(a.root)
    fed = root / "staff-fed" / "pressure_commodity"
    dst = root / "pressure_commodity"
    comp = json.loads((fed / "fipi_us_composite.json").read_text(encoding="utf-8"))
    info = str(comp["latest_info_date"])
    value = signed(comp["latest"])
    n = str(comp["n"])
    sub = f"{n} months" + (" · incomplete month, carry-forward" if comp.get("latest_incomplete") else "")
    idx = root / "index.html"
    text = idx.read_text(encoding="utf-8")
    b = text.find("<!--PRESSURE_COMMODITY:BEGIN-->")
    e = text.find("<!--PRESSURE_COMMODITY:END-->")
    if b < 0 or e < b:
        print("ERROR: PRESSURE_COMMODITY markers missing on index.html", file=sys.stderr)
        return 1
    block = text[b:e]
    m = CARD_RE.search(block)
    if not m or len(CARD_RE.findall(block)) != 1:
        print("ERROR: Nowcasts FIPI-US card markup not recognised", file=sys.stderr)
        return 1
    new_block = block[:m.start()] + m.group(1) + value + m.group(3) + info + m.group(5) + sub + m.group(7) + block[m.end():]
    changed_files = [f for f in FILES if (fed / f).is_file() and
                     (not (dst / f).is_file() or (dst / f).read_bytes() != (fed / f).read_bytes())]
    card_changed = new_block != block
    print(json.dumps({"info_date": info, "value": value, "card_changed": card_changed,
                      "files_to_copy": changed_files, "check_only": a.check}))
    if a.check:
        return 0
    for f in changed_files:
        shutil.copyfile(fed / f, dst / f)
    if card_changed:
        idx.write_text(text[:b] + new_block + text[e:], encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
