#!/usr/bin/env python3
"""Daily fair-value refresh. Public data only. Exit 1 only on total failure."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
DATA = ROOT / "data"
RAW = ROOT / "raw"
CHECKS = ROOT / "checks"

STEPS = [
    "build_data.py",
    "us_debt_vintage_t.py",
    "bund_acm_recursive.py",
    "run_fv.py",
    "render_page.py",
]

NEEDED_RAW = [
    "acm_nyfed.xls",
    "gsw_feds200628.csv",
    "bbk_p_B0.csv",
    "bbk_R10XX.csv",
    "spf_dispersion_1.xlsx",
    "alfred_FYGFGDQ188S_allvintages.json",
]


def run_step(name: str) -> None:
    print(f"== {name} ==", flush=True)
    subprocess.check_call([sys.executable, str(CODE / name)], cwd=str(ROOT))


def have_last_good_page() -> bool:
    return (ROOT / "index.html").exists() and (DATA / "fv_monthly_US.csv").exists() and (DATA / "fv_monthly_DE.csv").exists()


def persist_lean() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    # keep last-good public extracts that the next run may need if FRED is down
    for src, dst in [
        (RAW / "dgs10.csv", DATA / "dgs10.csv"),
        (RAW / "fred_FYGFGDQ188S.csv", DATA / "fred_FYGFGDQ188S.csv"),
        (RAW / "alfred_FYGFGDQ188S_allvintages.json", DATA / "us_debt_vintages.json"),
    ]:
        if src.exists():
            shutil.copy2(src, dst)
    # drop bulky intermediate files from the committed set
    for bulky in [
        DATA / "curves_bund_zero_cc_monthly_grid.csv",
        DATA / "curves_us_gsw_zero_cc_monthly_grid.csv",
        DATA / "bbk_published_zeros.csv",
        DATA / "us_debt_vintage_t_panel.csv",
        DATA / "acm_us_daily_10y.csv",
        DATA / "drivers_asof_US.csv",
        DATA / "drivers_asof_DE.csv",
        DATA / "bund_acm_realtime_monthly.csv",
    ]:
        if bulky.exists():
            bulky.unlink()


def main() -> int:
    DATA.mkdir(parents=True, exist_ok=True)
    CHECKS.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(CODE))
    from fetch_raw import fetch_all

    fetch = fetch_all()
    missing_core = [n for n in NEEDED_RAW if not (RAW / n).exists()]
    if missing_core and not have_last_good_page():
        print("TOTAL FAILURE: missing core inputs and no last good page:", missing_core)
        return 1

    rebuilt = False
    if not missing_core:
        try:
            for step in STEPS:
                run_step(step)
            rebuilt = True
        except Exception:
            traceback.print_exc()
            if not have_last_good_page():
                print("TOTAL FAILURE: rebuild failed and no last good page")
                return 1
            print("Rebuild failed; keeping last good page and data")
    else:
        print("Core inputs missing; keeping last good page:", missing_core)

    if not rebuilt and have_last_good_page():
        # still refresh the page so the stale banner is visible
        try:
            run_step("render_page.py")
        except Exception:
            traceback.print_exc()

    status = {
        "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "pull_utc": fetch.get("pull_utc"),
        "stale": fetch.get("stale") or [],
        "missing": fetch.get("missing") or [],
        "notes": fetch.get("notes") or [],
        "any_stale": bool(fetch.get("stale") or fetch.get("missing") or not rebuilt),
        "rebuilt": rebuilt,
        "page_asof": None,
    }
    try:
        import pandas as pd
        us = pd.read_csv(DATA / "acm_us_daily_10y.csv", index_col=0, parse_dates=True)
        de = pd.read_csv(DATA / "daily_de_yields.csv", index_col=0, parse_dates=True)
        status["page_asof"] = str(max(us.index.max(), de.index.max()).date())
        status["us_acm_last"] = str(us.index.max().date())
        status["de_curve_last"] = str(de.index.max().date())
    except Exception:
        pass
    (DATA / "status.json").write_text(json.dumps(status, indent=1))
    if rebuilt:
        persist_lean()
        # re-render so the status stamp is current
        try:
            run_step("render_page.py")
        except Exception:
            traceback.print_exc()
    print(json.dumps(status, indent=1))
    if not have_last_good_page():
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
