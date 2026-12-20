#!/usr/bin/env python3
"""Daily SPX GEX entrypoint: pull -> build -> plot -> render -> sanity checks."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build_spx_gex  # noqa: E402
import plot_spx_gex  # noqa: E402
import pull_spx_data  # noqa: E402
import render_spx_gex_page  # noqa: E402

PUBLISHED = (
    "spx_gex_summary.json",
    "spx_gex_by_strike.csv",
    "spx_gex_by_expiry.csv",
    "spx_gex_levels_map.png",
    "spx_gex_profile_and_expiry.png",
    "index.html",
)
FORBIDDEN_PUBLISH = (
    "spx_options_raw.csv",
    "spx_contracts_gex.csv",
    "spx_gex_profile_grid.csv",
    "spx_fetch_meta.json",
    "spx_ohlc_recent.csv",
    "fred_DTB3.csv",
)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run the daily SPX GEX refresh")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "spx-gex"))
    parser.add_argument(
        "--work-dir",
        default="",
        help="Intermediate directory. Defaults to a temp folder outside the repo.",
    )
    parser.add_argument("--skip-pull", action="store_true", help="Reuse existing work-dir intermediates")
    return parser.parse_args(argv)


def resolve_out_dir(out_dir: str) -> Path:
    path = Path(out_dir)
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


def sanity_checks(out_dir: Path, work_dir: Path) -> None:
    meta_path = work_dir / "spx_fetch_meta.json"
    raw_path = work_dir / "spx_options_raw.csv"
    if not meta_path.exists() or not raw_path.exists():
        raise SystemExit("Sanity check failed: missing pull intermediates in work-dir")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    contracts = int(meta.get("contracts_total") or 0)
    if contracts <= 5000:
        raise SystemExit(f"Sanity check failed: contracts_total={contracts} (need > 5,000)")

    summary = json.loads((out_dir / "spx_gex_summary.json").read_text(encoding="utf-8"))
    spot = summary.get("as_of", {}).get("spot")
    flip = ((summary.get("flips") or {}).get("all_expiry") or {}).get("primary_flip")
    flip_90 = ((summary.get("flips") or {}).get("le_90dte") or {}).get("primary_flip")
    if not isinstance(spot, (int, float)) or not (1000 <= float(spot) <= 20000):
        raise SystemExit(f"Sanity check failed: invalid spot {spot!r}")
    for label, value in (("all_expiry", flip), ("le_90dte", flip_90)):
        if not isinstance(value, (int, float)) or not (1000 <= float(value) <= 20000):
            raise SystemExit(f"Sanity check failed: invalid {label} flip {value!r}")

    for name in ("spx_gex_levels_map.png", "spx_gex_profile_and_expiry.png"):
        path = out_dir / name
        size = path.stat().st_size if path.exists() else 0
        if size <= 50 * 1024:
            raise SystemExit(f"Sanity check failed: {name} is {size} bytes (need > 50 KB)")

    html_path = out_dir / "index.html"
    if not html_path.exists() or html_path.stat().st_size < 1000:
        raise SystemExit("Sanity check failed: index.html was not generated")
    html = html_path.read_text(encoding="utf-8")
    for needle in (
        "../index.html",
        "spx_gex_levels_map.png?v=",
        "spx_gex_profile_and_expiry.png?v=",
        "Levels to Watch",
        "Expiry Roll-Off",
        "Regime Overview",
    ):
        if needle not in html:
            raise SystemExit(f"Sanity check failed: index.html missing {needle!r}")

    for name in PUBLISHED:
        if not (out_dir / name).exists():
            raise SystemExit(f"Sanity check failed: missing published file {name}")
    for name in FORBIDDEN_PUBLISH:
        if (out_dir / name).exists():
            raise SystemExit(f"Sanity check failed: intermediate {name} landed in out-dir")
    print("Sanity checks passed.")


def main(argv=None):
    args = parse_args(argv)
    out_dir = resolve_out_dir(args.out_dir)
    if args.work_dir:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        work_dir = Path(tempfile.mkdtemp(prefix="spx_gex_work_"))
        cleanup = False  # leave temp dir for post-mortem; it is outside the repo
    os.environ["SPX_GEX_WORK_DIR"] = str(work_dir)
    print(f"out-dir={out_dir}")
    print(f"work-dir={work_dir}")

    if not args.skip_pull:
        pull_spx_data.main(["--work-dir", str(work_dir)])
    build_spx_gex.main(["--work-dir", str(work_dir), "--out-dir", str(out_dir)])
    plot_spx_gex.main(["--work-dir", str(work_dir), "--out-dir", str(out_dir)])
    render_spx_gex_page.main(["--out-dir", str(out_dir)])
    sanity_checks(out_dir, work_dir)
    if cleanup:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
