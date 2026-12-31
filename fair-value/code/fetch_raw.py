#!/usr/bin/env python3
"""Fetch public inputs for the 10Y fair-value page. No API key, no paid source.

Sources match phase-1 fetch_raw.sh, plus FRED DGS10 (CSV, no key) and the
US Treasury daily par yield curve as a DGS10 fallback. ALFRED vintages are
taken from the FRED API only when FRED_API_KEY is set; otherwise the last
committed vintage file is kept and a new vintage is appended from the latest
FRED CSV when that CSV changes.

On any fetch failure the last good file in raw/ or data/ is kept.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
DATA = ROOT / "data"
SEED = ROOT / "seed"
UA = {"User-Agent": "Mozilla/5.0 (compatible; inflation-nowcast-fair-value/1.0)"}
TIMEOUT = 45

SOURCES = {
    "acm_nyfed.xls": [
        "https://www.newyorkfed.org/medialibrary/media/research/data_indicators/ACMTermPremium.xls",
    ],
    "gsw_feds200628.csv": [
        "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv",
    ],
    "spf_dispersion_1.xlsx": [
        "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/survey-of-professional-forecasters/historical-data/Dispersion_1.xlsx",
    ],
    "spf_release_dates.txt": [
        "https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-and-Data/survey-of-professional-forecasters/spf-release-dates.txt",
    ],
    "ecb_spf_lt_var.csv": [
        "https://data-api.ecb.europa.eu/service/data/SPF/Q.U2.HICP.POINT.LT.Q.VAR?format=csvdata",
    ],
    "eu_debt_de.json": [
        "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/gov_10q_ggdebt?geo=DE&unit=PC_GDP&sector=S13&na_item=GD&format=JSON",
    ],
    "eu_gdp_ea20.json": [
        "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/namq_10_gdp?geo=EA20&unit=CP_MEUR&s_adj=SCA&na_item=B1GQ&format=JSON",
    ],
    "ecb_ilm_assets.csv": [
        "https://data-api.ecb.europa.eu/service/data/ILM/W.U2.C.T000000.Z5.Z01?format=csvdata",
    ],
    "fd_mspd_table1.json": [
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/v1/debt/mspd/mspd_table_1?fields=record_date,security_type_desc,security_class_desc,debt_held_public_mil_amt&filter=security_type_desc:eq:Marketable&sort=record_date&page%5Bsize%5D=10000",
    ],
    "dgs10.csv": [
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DGS10",
        "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=DGS10",
    ],
    "fred_FYGFGDQ188S.csv": [
        "https://fred.stlouisfed.org/graph/fredgraph.csv?id=FYGFGDQ188S",
        "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=FYGFGDQ188S",
    ],
}

for _k in ["B0", "B1", "B2", "B3", "T1", "T2"]:
    SOURCES[f"bbk_p_{_k}.csv"] = [
        f"https://api.statistiken.bundesbank.de/rest/data/BBSIS/D.I.ZST.{_k}.EUR.S1311.B.A604._Z.R.A.A._Z._Z.A?format=csv&lang=en"
    ]
for _m in ["R01XX", "R03XX", "R10XX"]:
    SOURCES[f"bbk_{_m}.csv"] = [
        f"https://api.statistiken.bundesbank.de/rest/data/BBSIS/D.I.ZST.ZI.EUR.S1311.B.A604.{_m}.R.A.A._Z._Z.A?format=csv&lang=en"
    ]


def _ok_payload(name: str, content: bytes) -> bool:
    if not content or len(content) < 40:
        return False
    head = content[:200].lstrip().lower()
    if head.startswith(b"<!doctype") or head.startswith(b"<html"):
        return False
    if name.endswith(".xls") and not content.startswith(b"\xd0\xcf\x11\xe0"):
        return False
    if name.endswith(".xlsx") and not content.startswith(b"PK"):
        return False
    if name.endswith(".json"):
        try:
            json.loads(content.decode("utf-8"))
        except Exception:
            return False
    return True


def _download(url: str) -> bytes | None:
    last_err = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=TIMEOUT)
            if r.status_code == 200 and r.content:
                return r.content
            last_err = f"HTTP {r.status_code}"
        except Exception as exc:
            last_err = str(exc)
        time.sleep(1.5 * (attempt + 1))
    print(f"  fetch failed {url}: {last_err}")
    return None


def _write_if_good(name: str, content: bytes) -> bool:
    if not _ok_payload(name, content):
        print(f"  rejected payload for {name} ({len(content)} bytes)")
        return False
    RAW.mkdir(parents=True, exist_ok=True)
    tmp = RAW / (name + ".tmp")
    tmp.write_bytes(content)
    tmp.replace(RAW / name)
    return True


def _last_good(name: str) -> Path | None:
    for folder in (RAW, DATA, SEED):
        p = folder / name
        if p.exists() and p.stat().st_size > 40:
            return p
    # seed aliases
    aliases = {
        "fred_FYGFGDQ188S.csv": None,
        "alfred_FYGFGDQ188S_allvintages.json": SEED / "alfred_FYGFGDQ188S_allvintages.json",
        "dgs10.csv": SEED / "dgs10.csv",
    }
    p = aliases.get(name)
    if p and p.exists():
        return p
    data_alias = {
        "alfred_FYGFGDQ188S_allvintages.json": DATA / "us_debt_vintages.json",
        "dgs10.csv": DATA / "dgs10.csv",
        "fred_FYGFGDQ188S.csv": DATA / "fred_FYGFGDQ188S.csv",
    }
    p = data_alias.get(name)
    if p and p.exists():
        return p
    return None


def _restore(name: str) -> bool:
    src = _last_good(name)
    if src is None:
        return False
    RAW.mkdir(parents=True, exist_ok=True)
    dest = RAW / name
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    return dest.exists()


def _treasury_dgs10_fallback() -> bool:
    """Build a DGS10-like CSV from the public Treasury par yield curve."""
    year = datetime.now(timezone.utc).year
    frames = []
    for y in range(2010, year + 1):
        url = (
            "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
            f"daily-treasury-rates.csv/{y}/all?type=daily_treasury_yield_curve"
            f"&field_tdr_date_value={y}&page&_format=csv"
        )
        content = _download(url)
        if not content:
            continue
        try:
            df = pd.read_csv(pd.io.common.BytesIO(content))
        except Exception:
            continue
        if "Date" not in df.columns or "10 Yr" not in df.columns:
            continue
        frames.append(df[["Date", "10 Yr"]])
    if not frames:
        return False
    out = pd.concat(frames, ignore_index=True)
    out["Date"] = pd.to_datetime(out["Date"], format="%m/%d/%Y")
    out = out.dropna().drop_duplicates("Date").sort_values("Date")
    lines = ["observation_date,DGS10"]
    for d, v in zip(out["Date"], out["10 Yr"]):
        lines.append(f"{d.date()},{v}")
    return _write_if_good("dgs10.csv", ("\n".join(lines) + "\n").encode())


def _alfred_from_api() -> bool:
    key = (os.environ.get("FRED_API_KEY") or "").strip()
    if not key:
        return False
    url = (
        "https://api.stlouisfed.org/fred/series/observations"
        f"?series_id=FYGFGDQ188S&api_key={key}&file_type=json"
        "&realtime_start=1776-07-04&realtime_end=9999-12-31&output_type=1"
    )
    content = _download(url)
    if not content:
        return False
    try:
        payload = json.loads(content.decode("utf-8"))
        obs = payload["observations"]
        if len(obs) < 100:
            return False
    except Exception:
        return False
    return _write_if_good(
        "alfred_FYGFGDQ188S_allvintages.json",
        json.dumps({"observations": obs}).encode(),
    )


def _append_latest_vintage_from_csv() -> None:
    """If the latest FRED CSV has a newer observation than the vintage file, append it."""
    vpath = RAW / "alfred_FYGFGDQ188S_allvintages.json"
    cpath = RAW / "fred_FYGFGDQ188S.csv"
    if not vpath.exists() or not cpath.exists():
        return
    al = pd.DataFrame(json.load(open(vpath))["observations"])
    csv = pd.read_csv(cpath)
    date_col = "observation_date" if "observation_date" in csv.columns else csv.columns[0]
    val_col = "FYGFGDQ188S" if "FYGFGDQ188S" in csv.columns else csv.columns[1]
    csv[date_col] = pd.to_datetime(csv[date_col])
    csv[val_col] = pd.to_numeric(csv[val_col], errors="coerce")
    csv = csv.dropna()
    if csv.empty:
        return
    last_csv_date = csv[date_col].max()
    last_csv_val = float(csv.loc[csv[date_col] == last_csv_date, val_col].iloc[-1])
    al["date"] = pd.to_datetime(al["date"])
    al["realtime_start"] = pd.to_datetime(al["realtime_start"])
    current = al[al["realtime_end"].astype(str).str.startswith("9999")]
    if current.empty:
        current = al[al["realtime_start"] == al["realtime_start"].max()]
    last_v_date = current["date"].max()
    last_v_val = float(current.loc[current["date"] == last_v_date, "value"].iloc[-1])
    if last_csv_date <= last_v_date and abs(last_csv_val - last_v_val) < 1e-9:
        return
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    # close previous open vintage
    obs = json.load(open(vpath))["observations"]
    for row in obs:
        if str(row.get("realtime_end", "")).startswith("9999"):
            row["realtime_end"] = stamp
    for d, v in zip(csv[date_col], csv[val_col]):
        obs.append(
            dict(
                realtime_start=stamp,
                realtime_end="9999-12-31",
                date=str(pd.Timestamp(d).date()),
                value=f"{float(v):.5f}",
            )
        )
    vpath.write_text(json.dumps({"observations": obs}))
    print(f"  appended debt vintage {stamp} from latest FRED CSV")


def fetch_all() -> dict:
    RAW.mkdir(parents=True, exist_ok=True)
    status = {"fetched": {}, "stale": [], "missing": [], "notes": []}
    for name, urls in SOURCES.items():
        ok = False
        for url in urls:
            content = _download(url)
            if content and _write_if_good(name, content):
                ok = True
                status["fetched"][name] = {"ok": True, "bytes": (RAW / name).stat().st_size, "url": url}
                print(f"  ok {name} {(RAW / name).stat().st_size} from {url.split('?')[0]}")
                break
        if not ok:
            if name == "dgs10.csv" and _treasury_dgs10_fallback():
                status["fetched"][name] = {"ok": True, "bytes": (RAW / name).stat().st_size, "url": "treasury-par-fallback"}
                status["notes"].append("DGS10: FRED CSV unreachable; used US Treasury daily par 10Y")
                print("  ok dgs10.csv from Treasury par fallback")
                continue
            if _restore(name):
                status["stale"].append(name)
                status["fetched"][name] = {"ok": False, "kept_last_good": True}
                print(f"  stale {name}: kept last good")
            else:
                status["missing"].append(name)
                status["fetched"][name] = {"ok": False, "kept_last_good": False}
                print(f"  MISSING {name}")

    vintage_name = "alfred_FYGFGDQ188S_allvintages.json"
    if _alfred_from_api():
        status["fetched"][vintage_name] = {"ok": True, "url": "fred-api"}
        print("  ok ALFRED vintages from FRED API")
    elif _restore(vintage_name):
        status["fetched"][vintage_name] = {"ok": True, "kept_last_good": True, "url": "committed-vintages"}
        status["notes"].append(
            "ALFRED vintages: no FRED API key; reused the committed vintage file and appended a new vintage from the latest FRED CSV if that CSV moved"
        )
        print("  kept committed ALFRED vintages (no API key)")
        _append_latest_vintage_from_csv()
    else:
        status["missing"].append(vintage_name)
        print("  MISSING ALFRED vintages")

    status["pull_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (ROOT / "checks").mkdir(parents=True, exist_ok=True)
    json.dump(status, open(ROOT / "checks" / "fetch_status.json", "w"), indent=1)
    return status


if __name__ == "__main__":
    st = fetch_all()
    print(json.dumps({k: st[k] for k in ("stale", "missing", "notes", "pull_utc")}, indent=1))
