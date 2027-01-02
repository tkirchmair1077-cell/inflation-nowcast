#!/usr/bin/env python3
"""SPX GEX integrated page builder (production).

Pull -> compute -> render the integrated spx-gex page:
  Core Judgement (Long/Short Gamma + Most Important Levels), Regime Overview,
  Daily Interpretation, Charts (inline SVG), Tables, SPX 0DTE Card,
  Liquidity-Scaled SPX GEX + Next 4 Expirations, Nasdaq-100 (QQQ + NDX),
  Methodology, Datenlage und Quellen.

Sources (public): CBOE delayed-quote JSON (_SPX, _NDX, QQQ) first, Yahoo Finance v7
options fallback per ticker; Yahoo Finance v8 charts (ES=F, NQ=F, SPY, QQQ, ^SPX,
^NDX; fallback CBOE daily history); FRED DTB3.

Usage:
  python3 scripts/spx_gex/run_daily.py --out-dir spx-gex
  --out-dir may be relative to the repo root (default) or absolute.
Intermediates go to a temp work dir outside the repo and are never published.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import html as html_mod
import json
import math
import os
import re
import sys
import tempfile
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy.optimize import brentq
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]

sys.path.insert(0, str(HERE))
import gamma_box  # noqa: E402  (gamma comparison box, variant A)
import cone_gamma  # noqa: E402  (SPX probability cone)

ET = ZoneInfo("America/New_York")
CET = ZoneInfo("Europe/Zurich")
UTC = dt.timezone.utc

Q_DIV = {"spx": 0.0125, "ndx": 0.0070, "qqq": 0.0055}  # assumed dividend yields
UA = {"User-Agent": "Mozilla/5.0"}
CBOE_HEADERS = {"User-Agent": "Mozilla/5.0", "Accept": "application/json,text/plain,*/*",
                "Referer": "https://www.cboe.com/", "Origin": "https://www.cboe.com"}
CBOE_HOSTS = ("cdn-api.cboe.com", "cdn.cboe.com")
OCC_RE = re.compile(r"^([A-Z0-9]+?)(\d{2})(\d{2})(\d{2})([CP])(\d{8})$")

NYSE_HOLIDAYS = {
    dt.date(2025, 1, 1), dt.date(2025, 1, 9), dt.date(2025, 1, 20), dt.date(2025, 2, 17), dt.date(2025, 4, 18),
    dt.date(2025, 5, 26), dt.date(2025, 6, 19), dt.date(2025, 7, 4), dt.date(2025, 9, 1), dt.date(2025, 11, 27),
    dt.date(2025, 12, 25),
    dt.date(2026, 1, 1), dt.date(2026, 1, 19), dt.date(2026, 2, 16), dt.date(2026, 4, 3), dt.date(2026, 5, 25),
    dt.date(2026, 6, 19), dt.date(2026, 7, 3), dt.date(2026, 9, 7), dt.date(2026, 11, 26), dt.date(2026, 12, 25),
    dt.date(2027, 1, 1), dt.date(2027, 1, 18), dt.date(2027, 2, 15), dt.date(2027, 3, 26), dt.date(2027, 5, 31),
    dt.date(2027, 6, 18), dt.date(2027, 7, 5), dt.date(2027, 9, 6), dt.date(2027, 11, 25), dt.date(2027, 12, 24),
    dt.date(2028, 1, 17), dt.date(2028, 2, 21), dt.date(2028, 4, 14), dt.date(2028, 5, 29), dt.date(2028, 6, 19),
    dt.date(2028, 7, 4), dt.date(2028, 9, 4), dt.date(2028, 11, 23), dt.date(2028, 12, 25),
}


def is_trading_day(d: dt.date) -> bool:
    return d.weekday() < 5 and d not in NYSE_HOLIDAYS


def prev_trading_day(d: dt.date) -> dt.date:
    d = d - dt.timedelta(days=1)
    while not is_trading_day(d):
        d -= dt.timedelta(days=1)
    return d


def next_trading_day(d: dt.date) -> dt.date:
    d = d + dt.timedelta(days=1)
    while not is_trading_day(d):
        d += dt.timedelta(days=1)
    return d


def trading_days_between(start_exclusive: dt.date, end_inclusive: dt.date) -> int:
    if end_inclusive <= start_exclusive:
        return 1
    d = start_exclusive + dt.timedelta(days=1)
    cnt = 0
    while d <= end_inclusive:
        if is_trading_day(d):
            cnt += 1
        d += dt.timedelta(days=1)
    return max(1, cnt)


# ------------------------------------------------------------------ fetch log (optional, local only)
def log_fetch(**kw):
    try:
        sys.path.insert(0, "/workspace/research")
        from fetch_log import log_fetch as _lf  # type: ignore
        _lf(**kw)
    except Exception:
        pass


# ------------------------------------------------------------------ HTTP
def http_get(url, headers=None, params=None, tries=3, timeout=60):
    last = None
    for a in range(tries):
        try:
            r = requests.get(url, headers=headers or UA, params=params, timeout=timeout)
            if r.status_code == 200:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as e:  # network error
            last = str(e)
        time.sleep(1.5 * (a + 1))
    raise RuntimeError(f"GET failed {url}: {last}")


# ------------------------------------------------------------------ options chains
def fetch_cboe_chain(sym: str, today_et: dt.date):
    errs = []
    for host in CBOE_HOSTS:
        url = f"https://{host}/api/global/delayed_quotes/options/{sym}.json"
        try:
            r = http_get(url, headers=CBOE_HEADERS, tries=2)
            j = r.json()
            data = j.get("data") or {}
            opts = data.get("options") or []
            if not opts:
                raise RuntimeError("empty options list")
            rows = []
            for c in opts:
                m = OCC_RE.match(str(c.get("option") or ""))
                if not m:
                    continue
                root = m.group(1)
                if root.startswith("B") and root[1:2].isdigit():
                    continue  # adjusted contracts (e.g. B1QQQ) excluded
                exp = dt.date(2000 + int(m.group(2)), int(m.group(3)), int(m.group(4)))
                rows.append({
                    "expiry_date": exp.isoformat(),
                    "type": "call" if m.group(5) == "C" else "put",
                    "contractSymbol": c.get("option"),
                    "strike": int(m.group(6)) / 1000.0,
                    "lastPrice": c.get("last_trade_price"),
                    "bid": c.get("bid"), "ask": c.get("ask"),
                    "volume": c.get("volume"),
                    "openInterest": c.get("open_interest"),
                    "impliedVolatility": c.get("iv"),
                })
            df = pd.DataFrame(rows)
            spot = data.get("close") or data.get("current_price")
            return df, {"source": f"CBOE delayed quotes ({sym} options)", "url": url,
                        "snapshot_timestamp": j.get("timestamp"), "close": data.get("close"),
                        "current_price": data.get("current_price"), "prev_day_close": data.get("prev_day_close"),
                        "last_trade_time": data.get("last_trade_time"), "high": data.get("high"), "low": data.get("low"),
                        "open": data.get("open"), "spot_close": float(spot) if spot else None}
        except Exception as e:
            errs.append(f"{host}: {e}")
    raise RuntimeError("CBOE failed: " + " | ".join(errs))


_YH = {"session": None, "crumb": None, "host": None}


def yahoo_session():
    if _YH["crumb"]:
        return _YH["session"], _YH["crumb"], _YH["host"]
    s = requests.Session()
    s.headers.update(UA)
    try:
        s.get("https://fc.yahoo.com", timeout=20)
    except Exception:
        pass
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            r = s.get(f"https://{host}/v1/test/getcrumb", timeout=20)
            if r.status_code == 200 and 0 < len(r.text.strip()) <= 64:
                _YH.update(session=s, crumb=r.text.strip(), host=host)
                return s, r.text.strip(), host
        except Exception:
            pass
    raise RuntimeError("Yahoo crumb unavailable")


def fetch_yahoo_chain(ysym: str):
    s, crumb, host = yahoo_session()
    base = f"https://{host}/v7/finance/options/{ysym}"
    first = json.loads(http_get(base, headers=UA, params={"crumb": crumb}).text)["optionChain"]["result"][0]
    exps = first["expirationDates"]
    q = first.get("quote") or {}
    rows = []

    def add(res):
        if not res.get("options"):
            return None
        o = res["options"][0]
        ed = dt.datetime.fromtimestamp(o["expirationDate"], UTC).date().isoformat()
        for typ, key in (("call", "calls"), ("put", "puts")):
            for c in o.get(key, []):
                rows.append({"expiry_date": ed, "type": typ, "contractSymbol": c.get("contractSymbol"),
                             "strike": c.get("strike"), "lastPrice": c.get("lastPrice"), "bid": c.get("bid"),
                             "ask": c.get("ask"), "volume": c.get("volume"), "openInterest": c.get("openInterest"),
                             "impliedVolatility": c.get("impliedVolatility")})
        return o["expirationDate"]

    fe = add(first)
    failed = []
    fetched = 1
    for e in exps:
        if e == fe:
            continue
        want = dt.datetime.fromtimestamp(e, UTC).date().isoformat()
        ok = False
        for attempt in range(3):
            try:
                res = json.loads(http_get(base, headers=UA, params={"crumb": crumb, "date": e}).text)["optionChain"]["result"][0]
                got = dt.datetime.fromtimestamp(res["options"][0]["expirationDate"], UTC).date().isoformat() if res.get("options") else None
                if got != want:
                    time.sleep(1.0 + attempt)
                    continue
                add(res)
                fetched += 1
                ok = True
                break
            except Exception:
                time.sleep(1.0 + attempt)
        if not ok:
            failed.append(want)
        time.sleep(0.15)
    df = pd.DataFrame(rows)
    return df, {"source": f"Yahoo Finance v7 options ({ysym.replace('%5E', '^')})", "url": base,
                "expirations_total": len(exps), "expirations_fetched": fetched, "failed_expirations": failed,
                "spot_close": q.get("regularMarketPrice"), "marketState": q.get("marketState")}


def fetch_chain(tag: str, today_et: dt.date):
    cboe_sym = {"spx": "_SPX", "ndx": "_NDX", "qqq": "QQQ"}[tag]
    ysym = {"spx": "%5ESPX", "ndx": "%5ENDX", "qqq": "QQQ"}[tag]
    notes = []
    try:
        df, info = fetch_cboe_chain(cboe_sym, today_et)
        info["provider"] = "CBOE"
    except Exception as e:
        notes.append(f"CBOE {cboe_sym} failed ({e}); Yahoo v7 fallback")
        df, info = fetch_yahoo_chain(ysym)
        info["provider"] = "Yahoo"
    info["notes"] = notes
    info["contracts_total"] = int(len(df))
    log_fetch(quelle=info["source"], seriencode=f"{tag} options chain", einheit="USD/contracts/IV", frequenz="snapshot",
              referenzperiode=str(today_et), url=info["url"])
    return df, info


# ------------------------------------------------------------------ charts / daily
def yahoo_chart(sym, **params):
    last = None
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            r = http_get(f"https://{host}/v8/finance/chart/{sym}", headers=UA, params=params, tries=2)
            return r.json()["chart"]["result"][0]
        except Exception as e:
            last = e
    raise RuntimeError(f"Yahoo chart {sym} failed: {last}")


def daily_series(ysym, cboe_sym=None):
    try:
        c = yahoo_chart(ysym, range="3mo", interval="1d")
        q = c["indicators"]["quote"][0]
        df = pd.DataFrame({"date": [dt.datetime.fromtimestamp(t, ET).date().isoformat() for t in c["timestamp"]],
                           "open": q["open"], "high": q["high"], "low": q["low"], "close": q["close"],
                           "volume": q["volume"]}).dropna(subset=["close"])
        df = df.drop_duplicates("date", keep="last")
        return df, f"Yahoo Finance v8 chart ({ysym.replace('%5E', '^').replace('%3D', '=')})"
    except Exception as e:
        if not cboe_sym:
            raise
        for host in CBOE_HOSTS:
            try:
                j = http_get(f"https://{host}/api/global/delayed_quotes/charts/historical/{cboe_sym}.json",
                             headers=CBOE_HEADERS, tries=2).json()
                rows = j["data"]
                df = pd.DataFrame(rows)
                df = df.rename(columns={"date": "date"})
                df["date"] = df["date"].astype(str).str[:10]
                return df[["date", "open", "high", "low", "close", "volume"]], f"CBOE daily history ({cboe_sym})"
            except Exception:
                continue
        raise RuntimeError(f"daily series {ysym} unavailable: {e}")


def intraday_5m(ysym):
    c = yahoo_chart(ysym, range="5d", interval="5m", includePrePost="true")
    q = c["indicators"]["quote"][0]
    df = pd.DataFrame({"ts": [dt.datetime.fromtimestamp(t, UTC) for t in c["timestamp"]],
                       "close": q["close"], "volume": q["volume"]}).dropna(subset=["close"])
    meta = c.get("meta") or {}
    return df, meta


def fetch_dtb3():
    """FRED DTB3 as before; if FRED fails, US Treasury 13-week bill backup, then last published rate.

    Fallbacks (approved by Thomas, 25 Dec 2026): see _dtb3_treasury_backup and _dtb3_last_published.
    When FRED works the returned dict is unchanged: {"date", "pct", "source": "FRED DTB3"}.
    """
    fred_errors = []
    for url in ("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3",
                "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=DTB3"):
        try:
            txt = http_get(url, headers=UA, tries=3).text
            if "<html" in txt[:200].lower():
                fred_errors.append(f"{url}: HTML instead of CSV")
                continue
            lines = [ln for ln in txt.strip().splitlines()[1:] if ln]
            for ln in reversed(lines):
                d, v = ln.split(",")[:2]
                try:
                    return {"date": d, "pct": float(v), "source": "FRED DTB3"}
                except ValueError:
                    continue
            fred_errors.append(f"{url}: no numeric DTB3 row")
        except Exception as e:
            fred_errors.append(f"{url}: {type(e).__name__}: {e}")
            continue
    why_fred = "; ".join(fred_errors) or "unknown"
    print(f"DTB3 step 1 (FRED) failed: {why_fred}")
    run_date = dt.datetime.now(ET).date()

    tsy, why_tsy = _dtb3_treasury_backup(run_date)
    if tsy is not None:
        print(f"DTB3 step 2 used: US Treasury 13-week bill {tsy['pct']}% observed {tsy['date']} "
              f"(FRED failed: {why_fred})")
        return tsy
    print(f"DTB3 step 2 (US Treasury backup) failed: {why_tsy}")

    prev, why_prev = _dtb3_last_published(run_date)
    if prev is not None:
        print(f"DTB3 step 3 used: last published rate {prev['pct']}% observed {prev['date']} "
              f"(FRED failed: {why_fred}; Treasury failed: {why_tsy})")
        return prev
    print(f"DTB3 step 3 (last published rate) failed: {why_prev}")
    raise RuntimeError("FRED DTB3 unavailable")


# ---- DTB3 fallbacks (approved by Thomas, 25 Dec 2026) ----
# Plausible range for the 3-month bill rate, in percent.
DTB3_MIN_PCT, DTB3_MAX_PCT = -1.0, 20.0
# Staleness limit for both fallbacks: the observation must be at most 10 calendar days before the
# run date (US Eastern). The existing FRED path has no staleness check; 10 days covers a long
# holiday stretch (e.g. 24 Dec -> 4 Jan is 11 days only across two holiday weekends) while refusing
# a rate that is weeks old. An older fallback is rejected and the job fails as before.
DTB3_FALLBACK_MAX_AGE_DAYS = 10
TREASURY_BILL_CSV = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/"
                     "daily-treasury-rates.csv/{year}/all?type=daily_treasury_bill_rates"
                     "&field_tdr_date_value={year}&_format=csv")
TREASURY_13W_COL = "13 WEEKS BANK DISCOUNT"


def _dtb3_check(d: dt.date, pct: float, run_date: dt.date):
    """None if usable, else a short reason."""
    if not (DTB3_MIN_PCT <= pct <= DTB3_MAX_PCT):
        return f"rate {pct} outside {DTB3_MIN_PCT}..{DTB3_MAX_PCT}%"
    if d > run_date:
        return f"observation date {d} is after the run date {run_date}"
    age = (run_date - d).days
    if age > DTB3_FALLBACK_MAX_AGE_DAYS:
        return f"observation {d} is {age} days old (limit {DTB3_FALLBACK_MAX_AGE_DAYS})"
    return None


def _dtb3_parse_treasury(txt: str):
    """Rows [(date, pct)] from the Treasury bill CSV, parsed by header name. Raises on bad format."""
    import csv
    import io
    rows = list(csv.reader(io.StringIO(txt.lstrip("\ufeff"))))
    if not rows:
        raise ValueError("empty CSV")
    hdr = [h.strip().strip('"').upper() for h in rows[0]]
    if "DATE" not in hdr or TREASURY_13W_COL not in hdr:
        raise ValueError(f"header lacks Date or {TREASURY_13W_COL!r}")
    i_d, i_v = hdr.index("DATE"), hdr.index(TREASURY_13W_COL)
    out = []
    for row in rows[1:]:
        if len(row) <= max(i_d, i_v):
            continue
        try:
            d = dt.datetime.strptime(row[i_d].strip(), "%m/%d/%Y").date()
            v = float(row[i_v].strip())
        except ValueError:
            continue
        if math.isfinite(v):
            out.append((d, v))
    return out


def _dtb3_treasury_backup(run_date: dt.date):
    """Latest valid 13-week bank discount rate from the Treasury daily bill rates CSV.

    Year = run year; in January, if that file is missing, empty or has no usable row, the prior
    year's file is tried. Short timeout (15 s) and 2 tries per file.
    """
    years = [run_date.year] + ([run_date.year - 1] if run_date.month == 1 else [])
    reasons = []
    for year in years:
        url = TREASURY_BILL_CSV.format(year=year)
        try:
            txt = http_get(url, headers=UA, tries=2, timeout=15).text
        except Exception as e:
            reasons.append(f"{year}: {type(e).__name__}: {e}")
            continue
        if "<html" in txt[:300].lower():
            reasons.append(f"{year}: HTML instead of CSV")
            continue
        try:
            rows = _dtb3_parse_treasury(txt)
        except Exception as e:
            reasons.append(f"{year}: {e}")
            continue
        if not rows:
            reasons.append(f"{year}: no valid rows")
            continue
        bad = None
        pick = None
        for d, v in sorted(rows, key=lambda x: x[0], reverse=True):  # latest valid row
            bad = _dtb3_check(d, v, run_date)
            if bad is None:
                pick = (d, v)
                break
            if d <= run_date:
                break  # older rows would be older still
        if pick is None:
            reasons.append(f"{year}: latest row rejected: {bad}")
            continue
        d, v = pick
        return {"date": d.isoformat(), "pct": float(v),
                "source": "US Treasury daily bill rates, 13 weeks bank discount (FRED DTB3 backup)",
                "fallback": "treasury"}, None
    return None, "; ".join(reasons)


def _dtb3_last_published(run_date: dt.date):
    """The rate in the page's own committed spx-gex/spx_gex_summary.json, with its original date."""
    p = REPO_ROOT / "spx-gex" / "spx_gex_summary.json"
    try:
        prev = json.loads(p.read_text(encoding="utf-8")).get("dtb3") or {}
    except Exception as e:
        return None, f"cannot read {p.name}: {type(e).__name__}: {e}"
    try:
        d = dt.date.fromisoformat(str(prev["date"]))
        v = float(prev["pct"])
    except Exception:
        return None, "no usable dtb3 date/rate in the published summary"
    if not math.isfinite(v):
        return None, "published dtb3 rate is not finite"
    bad = _dtb3_check(d, v, run_date)
    if bad:
        return None, f"published rate rejected: {bad}"
    orig = prev.get("original_source") or prev.get("source") or "unknown"
    return {"date": d.isoformat(), "pct": v,
            "source": f"last published rate (originally {orig}); FRED and Treasury unavailable",
            "fallback": "last_published", "original_source": orig}, None


def dtb3_rate_text(dtb3):
    """Risk-free-rate text for the sources list; unchanged when FRED worked."""
    fb = dtb3.get("fallback")
    if fb == "treasury":
        return (f'US Treasury 13-week bill rate {dtb3["pct"]:.2f}% (observation {dtb3["date"]}); '
                f'FRED DTB3 was unavailable at run time, Treasury backup used')
    if fb == "last_published":
        return (f'last published rate {dtb3["pct"]:.2f}% (observation {dtb3["date"]}, carried forward); '
                f'FRED DTB3 and the Treasury backup were unavailable at run time')
    return f'FRED DTB3 {dtb3["pct"]:.2f}% (as of {dtb3["date"]})'


# ------------------------------------------------------------------ Black-Scholes
def bs_price_scalar(S, K, T, r, q, sigma, is_call):
    sqrtT = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    d2 = d1 - sigma * sqrtT
    if is_call:
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def bs_gamma_vec(S, K, T, r, q, sigma):
    sqrtT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * sqrtT)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * sqrtT)


def solve_iv_brentq(price, S, K, T, r, q, is_call):
    if price is None or not np.isfinite(price) or price <= 0.0 or T <= 0.0:
        return np.nan
    disc_S = S * math.exp(-q * T)
    disc_K = K * math.exp(-r * T)
    intrinsic = max(0.0, disc_S - disc_K) if is_call else max(0.0, disc_K - disc_S)
    if price <= intrinsic + 1e-6:
        return np.nan
    upper = disc_S if is_call else disc_K
    if price >= upper - 1e-6:
        return np.nan
    f = lambda sig: bs_price_scalar(S, K, T, r, q, sig, is_call) - price
    try:
        if f(1e-4) * f(5.0) > 0:
            return np.nan
        return float(brentq(f, 1e-4, 5.0, xtol=1e-6, maxiter=100))
    except Exception:
        return np.nan


def find_gamma_flip(s_grid, gex_curve):
    crossings = []
    for i in range(len(s_grid) - 1):
        y0, y1 = gex_curve[i], gex_curve[i + 1]
        if y0 == 0.0:
            crossings.append(float(s_grid[i]))
        elif (y0 < 0 < y1) or (y0 > 0 > y1):
            crossings.append(float(s_grid[i] + (0.0 - y0) * (s_grid[i + 1] - s_grid[i]) / (y1 - y0)))
    return crossings


# ------------------------------------------------------------------ engine
def prep(df_raw, S, q, r, val_date: dt.date, today_et: dt.date):
    df = df_raw.copy()
    for c in ["openInterest", "bid", "ask", "lastPrice", "impliedVolatility", "strike"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[["openInterest", "bid", "ask", "lastPrice"]] = df[["openInterest", "bid", "ask", "lastPrice"]].fillna(0.0)
    n_total = len(df)
    today_s = today_et.isoformat()
    df = df[df.expiry_date >= today_s]
    df = df[df.openInterest > 0].copy().reset_index(drop=True)
    n_nz = len(df)
    df["T"] = df.expiry_date.map(lambda e: trading_days_between(val_date, dt.date.fromisoformat(e)) / 252.0)
    df["dte_cal"] = df.expiry_date.map(lambda e: (dt.date.fromisoformat(e) - val_date).days)
    iv = np.full(len(df), np.nan)
    src = [""] * len(df)
    cnt = {"brentq_mid": 0, "brentq_last": 0, "pcp": 0, "smile_interp": 0, "unsolved": 0}
    K_ = df.strike.values; T_ = df["T"].values; call_ = (df.type == "call").values
    bid_ = df.bid.values; ask_ = df.ask.values; last_ = df.lastPrice.values
    for i in range(len(df)):
        if bid_[i] > 0 and ask_[i] > 0:
            v = solve_iv_brentq(0.5 * (bid_[i] + ask_[i]), S, K_[i], T_[i], r, q, call_[i])
            if np.isfinite(v):
                iv[i] = v; src[i] = "brentq_mid"; cnt["brentq_mid"] += 1
                continue
        v = solve_iv_brentq(last_[i], S, K_[i], T_[i], r, q, call_[i])
        if np.isfinite(v):
            iv[i] = v; src[i] = "brentq_last"; cnt["brentq_last"] += 1
    df["iv"] = iv
    look = {(a, b, c): v for a, b, c, v in zip(df.expiry_date, df.strike, df.type, df.iv) if np.isfinite(v)}
    for i in range(len(df)):
        if not np.isfinite(df.at[i, "iv"]):
            opp = "put" if df.at[i, "type"] == "call" else "call"
            v = look.get((df.at[i, "expiry_date"], df.at[i, "strike"], opp), np.nan)
            if np.isfinite(v):
                df.at[i, "iv"] = v; src[i] = "pcp"; cnt["pcp"] += 1
    for ed, g in df.groupby("expiry_date"):
        miss = g.index[~np.isfinite(g.iv)]
        if len(miss) == 0:
            continue
        ok = g[np.isfinite(g.iv)]
        otm = ok[((ok.type == "put") & (ok.strike <= S)) | ((ok.type == "call") & (ok.strike > S))]
        if len(otm) < 3:
            otm = ok
        if len(otm) == 0:
            continue
        sm = otm.groupby("strike").iv.median().sort_index()
        for i in miss:
            df.at[i, "iv"] = float(np.interp(df.at[i, "strike"], sm.index.values, sm.values))
            src[i] = "smile_interp"; cnt["smile_interp"] += 1
    df["iv_source"] = src
    cnt["unsolved"] = int(df.iv.isna().sum())
    df = df[df.iv.notna() & (df.iv > 0)].copy()
    df["gamma"] = bs_gamma_vec(S, df.strike.values, df["T"].values, r, q, df.iv.values)
    df["gex"] = np.where(df.type == "call", 1.0, -1.0) * df.openInterest * df.gamma * S * S
    cnt["contracts_total"] = int(n_total)
    cnt["contracts_nonzero_oi"] = int(n_nz)
    cnt["contracts_solved"] = int(len(df))
    return df, cnt


def curve(df, grid, r, q):
    if len(df) == 0:
        return np.zeros(len(grid))
    K, T, iv, oi = df.strike.values, df["T"].values, df.iv.values, df.openInterest.values
    sg = np.where(df.type.values == "call", 1.0, -1.0)
    return np.array([np.sum(sg * oi * bs_gamma_vec(x, K, T, r, q, iv) * x * x) / 1e9 for x in grid])


def flip(df, S, r, q, lo=0.90, hi=1.08):
    if len(df) == 0:
        return None, []
    step = max(0.5, round(S * 0.0007, 1))
    grid = np.arange(np.floor(S * lo / step) * step, S * hi + step, step)
    cr = find_gamma_flip(grid, curve(df, grid, r, q))
    return (min(cr, key=lambda x: abs(x - S)) if cr else None), cr


def strike_table(d):
    g = d.groupby(["strike", "type"]).gex.sum().unstack(fill_value=0.0)
    for c in ("call", "put"):
        if c not in g:
            g[c] = 0.0
    g["net"] = g["call"] + g["put"]
    g["call_oi"] = d[d.type == "call"].groupby("strike").openInterest.sum()
    g["put_oi"] = d[d.type == "put"].groupby("strike").openInterest.sum()
    g = g.fillna(0.0)
    g["total_oi"] = g["call_oi"] + g["put_oi"]
    return g


def walls(d, ref):
    g = strike_table(d)
    cw_c = g[g.index >= ref]["call"]
    pw_c = g[g.index <= ref]["put"]
    cw = float(cw_c.idxmax()) if len(cw_c) else None
    pw = float(pw_c.idxmin()) if len(pw_c) else None
    return {"call_wall": cw, "call_wall_gex_b": float(g.loc[cw, "call"]) / 1e9 if cw is not None else None,
            "put_wall": pw, "put_wall_gex_b": float(g.loc[pw, "put"]) / 1e9 if pw is not None else None}


def netb(d):
    return float(d.gex.sum()) / 1e9


def adv20(df, val_date):
    d = df[df.date <= val_date.isoformat()].tail(20)
    dv = pd.to_numeric(d.close) * pd.to_numeric(d.volume)
    return {"first": str(d.date.iloc[0]), "last": str(d.date.iloc[-1]), "n": int(len(d)),
            "adv_usd": float(dv.mean()), "adv_usd_b": float(dv.mean()) / 1e9}

# ------------------------------------------------------------------ orchestration
def session_context(now_et: dt.datetime):
    today = now_et.date()
    t = now_et.time()
    if is_trading_day(today) and t < dt.time(9, 30):
        return {"mode": "premarket", "val_date": prev_trading_day(today), "session_date": today}
    if is_trading_day(today) and t < dt.time(16, 15):
        return {"mode": "intraday", "val_date": prev_trading_day(today), "session_date": today}
    if is_trading_day(today):
        return {"mode": "postclose", "val_date": today, "session_date": next_trading_day(today)}
    vd = today
    while not is_trading_day(vd):
        vd -= dt.timedelta(days=1)
    return {"mode": "closed", "val_date": vd, "session_date": next_trading_day(vd)}


def close_on(df, d: dt.date):
    row = df[df.date == d.isoformat()]
    return float(row.close.iloc[-1]) if len(row) else None


def indicated_from_futures(fut_sym, cash_close, val_date, mode):
    """Indicated cash level from futures vs futures price at val_date 16:00 ET (5m bar)."""
    out = {"futures_symbol": fut_sym.replace("%3D", "="), "ok": False}
    if mode not in ("premarket",) or cash_close is None:
        return out
    try:
        df, meta = intraday_5m(fut_sym)
        stamp = dt.datetime.combine(val_date, dt.time(16, 0), ET).astimezone(UTC)
        ref = df[df.ts == stamp]
        if not len(ref):
            return out
        ref_px = float(ref.close.iloc[-1])
        last = df.iloc[-1]
        now_px = float(meta.get("regularMarketPrice") or last.close)
        ts = meta.get("regularMarketTime")
        ts_utc = dt.datetime.fromtimestamp(ts, UTC) if ts else last.ts
        # stale guard: futures quote must be after the reference bar
        if ts_utc <= stamp:
            return out
        out.update(ok=True, fut_now=now_px, fut_ref=ref_px, fut_time_utc=ts_utc.isoformat(),
                   fut_time_cet=ts_utc.astimezone(CET).strftime("%H:%M"), pct=(now_px / ref_px - 1) * 100,
                   indicated=cash_close * now_px / ref_px)
    except Exception as e:
        out["error"] = str(e)
    return out


def etf_premarket(sym, mode):
    out = {"symbol": sym, "ok": False}
    if mode != "premarket":
        return out
    try:
        df, meta = intraday_5m(sym)
        last = df.iloc[-1]
        out.update(ok=True, pm=float(last.close), ts_utc=last.ts.isoformat(),
                   ts_cet=last.ts.astimezone(CET).strftime("%H:%M"))
    except Exception as e:
        out["error"] = str(e)
    return out


def build_all(work: Path):
    now_utc = dt.datetime.now(UTC)
    now_et = now_utc.astimezone(ET)
    ctx = session_context(now_et)
    mode, val_date, session_date = ctx["mode"], ctx["val_date"], ctx["session_date"]
    print(f"mode={mode} val_date={val_date} session_date={session_date} now_et={now_et.isoformat()}")

    dtb3 = fetch_dtb3()
    r = dtb3["pct"] / 100.0
    if not dtb3.get("fallback"):
        log_fetch(quelle="FRED", seriencode="DTB3", einheit="percent", frequenz="daily", referenzperiode=dtb3["date"],
                  url="https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3")
    else:
        print(f"DTB3 in use: {dtb3_rate_text(dtb3)}")

    daily = {}
    for tag, ys, cs in (("spx", "%5ESPX", "_SPX"), ("ndx", "%5ENDX", "_NDX"), ("spy", "SPY", "SPY"), ("qqq", "QQQ", "QQQ")):
        daily[tag] = daily_series(ys, cs)
        daily[tag][0].to_csv(work / f"{tag}_daily.csv", index=False)

    chains = {}
    for tag in ("spx", "ndx", "qqq"):
        df, info = fetch_chain(tag, now_et.date())
        df.to_csv(work / f"{tag}_options_raw.csv", index=False)
        chains[tag] = (df, info)
        print(tag, info["provider"], info["source"], "contracts", len(df), info.get("notes"))

    closes = {t: close_on(daily[t][0], val_date) for t in daily}
    if closes["spx"] is None:
        raise RuntimeError(f"no SPX close for valuation date {val_date}")

    # indicated spots
    fut_es = indicated_from_futures("ES%3DF", closes["spx"], val_date, mode)
    fut_nq_ndx = indicated_from_futures("NQ%3DF", closes["ndx"], val_date, mode)
    spy_pm = etf_premarket("SPY", mode)
    qqq_pm = etf_premarket("QQQ", mode)

    def pick_indicated(close, fut, etf_pm, etf_close):
        etf_ind = None
        if etf_pm.get("ok") and etf_close:
            etf_ind = close * etf_pm["pm"] / etf_close
        if fut.get("ok"):
            return fut["indicated"], "futures", etf_ind
        if etf_ind is not None:
            return etf_ind, "etf_premarket", etf_ind
        return close, "close", etf_ind

    ind_spx, ind_spx_method, ind_spx_spy = pick_indicated(closes["spx"], fut_es, spy_pm, closes["spy"])
    ind_ndx, ind_ndx_method, _ = pick_indicated(closes["ndx"] or 0, fut_nq_ndx, qqq_pm, closes["qqq"])
    if qqq_pm.get("ok"):
        ind_qqq, ind_qqq_method = qqq_pm["pm"], "qqq_premarket"
    elif fut_nq_ndx.get("ok"):
        ind_qqq, ind_qqq_method = closes["qqq"] * fut_nq_ndx["fut_now"] / fut_nq_ndx["fut_ref"], "futures"
    else:
        ind_qqq, ind_qqq_method = closes["qqq"], "close"

    adv_spy = adv20(daily["spy"][0], val_date)
    adv_qqq = adv20(daily["qqq"][0], val_date)

    res = {"generated_utc": now_utc.isoformat(), "generated_cet": now_utc.astimezone(CET).isoformat(),
           "mode": mode, "val_date": val_date.isoformat(), "session_date": session_date.isoformat(),
           "dtb3": dtb3, "daily_sources": {t: daily[t][1] for t in daily}}

    # ---------------- SPX ----------------
    S0 = closes["spx"]
    q = Q_DIV["spx"]
    spx_df, spx_cnt = prep(chains["spx"][0], S0, q, r, val_date, now_et.date())
    exps = sorted(spx_df.expiry_date.unique())
    zero_exp = exps[0]
    z = spx_df[spx_df.expiry_date == zero_exp]
    le90 = spx_df[spx_df.dte_cal <= 90]
    f0, f0c = flip(z, S0, r, q, 0.93, 1.05)
    f90, _ = flip(le90, S0, r, q)
    fall, _ = flip(spx_df, S0, r, q)
    w0 = walls(z, ind_spx)
    k_atm = float(z.iloc[(z.strike - S0).abs().argsort()].strike.iloc[0])
    atm = z[z.strike == k_atm]
    iv0 = float(atm.iv.mean())
    T0 = float(z["T"].iloc[0])
    sig_pts = ind_spx * iv0 * math.sqrt(T0)
    zc = z[(z.strike == k_atm) & (z.type == "call")]
    zp = z[(z.strike == k_atm) & (z.type == "put")]
    strad = None
    if len(zc) and len(zp):
        cm = 0.5 * (zc.bid.iloc[0] + zc.ask.iloc[0]) if zc.bid.iloc[0] > 0 and zc.ask.iloc[0] > 0 else zc.lastPrice.iloc[0]
        pm = 0.5 * (zp.bid.iloc[0] + zp.ask.iloc[0]) if zp.bid.iloc[0] > 0 and zp.ask.iloc[0] > 0 else zp.lastPrice.iloc[0]
        strad = float(cm + pm)

    def p_below(K, S, iv, T):
        d2 = (math.log(S / K) + (r - q - 0.5 * iv * iv) * T) / (iv * math.sqrt(T))
        return float(norm.cdf(-d2))

    odds = None
    if f0 is not None and f90 is not None:
        lo_sw, hi_sw = sorted([f0, f90])
        p_lo = p_below(lo_sw, ind_spx, iv0, T0)
        p_hi = p_below(hi_sw, ind_spx, iv0, T0)
        n_lo = float(norm.cdf((lo_sw - ind_spx) / sig_pts))
        n_hi = float(1 - norm.cdf((hi_sw - ind_spx) / sig_pts))
        odds = {"below_lower_switch": p_lo, "between_switches": p_hi - p_lo, "above_upper_switch": 1 - p_hi,
                "lower_switch": lo_sw, "upper_switch": hi_sw,
                "lower_is": "0DTE" if lo_sw == f0 else "FullBoard<=90DTE",
                "upper_is": "0DTE" if hi_sw == f0 else "FullBoard<=90DTE",
                "normal": {"below_lower_switch": n_lo, "between_switches": 1 - n_lo - n_hi, "above_upper_switch": n_hi}}

    tot_abs = float(spx_df.gex.abs().sum()) / 1e9
    le90_abs = float(le90.gex.abs().sum()) / 1e9
    next4 = []
    for e in exps[:4]:
        d = spx_df[spx_df.expiry_date == e]
        fe, _ = flip(d, S0, r, q, 0.93, 1.05)
        w = walls(d, ind_spx)
        nb = netb(d)
        next4.append({"expiry": e, "net_gex_b": nb, "pct_adv": nb / adv_spy["adv_usd_b"] * 100, "flip": fe,
                      "call_wall": w["call_wall"], "put_wall": w["put_wall"],
                      "gross_abs_gex_b": float(d.gex.abs().sum()) / 1e9,
                      "share_gross_all_pct": float(d.gex.abs().sum()) / 1e9 / tot_abs * 100,
                      "share_gross_le90_pct": float(d.gex.abs().sum()) / 1e9 / le90_abs * 100,
                      "total_oi": int(d.openInterest.sum())})

    allg = strike_table(spx_df)
    band_lo, band_hi = S0 * 0.93, S0 * 1.06
    near = allg[(allg.index >= band_lo) & (allg.index <= band_hi)]
    top_pos = near.sort_values("net", ascending=False).head(5)
    top_neg = near.sort_values("net").head(5)
    above = allg[allg.index > S0].sort_values("net", ascending=False)
    call_walls_above = [float(k) for k in above.head(2).index]
    below_neg = allg[(allg.index < S0) & (allg.net < 0)].sort_values("net")
    put_shelves = [float(k) for k in below_neg.head(4).index]

    # horizon: last expiry on/before the Friday of the valuation week (or next Friday)
    vd_friday = val_date + dt.timedelta(days=(4 - val_date.weekday()) % 7)
    if vd_friday <= val_date:
        vd_friday += dt.timedelta(days=7)
    hz = [e for e in exps if dt.date.fromisoformat(e) <= vd_friday]
    horizon = hz[-1] if hz else exps[min(3, len(exps) - 1)]
    dh = spx_df[spx_df.expiry_date == horizon]
    kh = float(dh.iloc[(dh.strike - S0).abs().argsort()].strike.iloc[0])
    ah = dh[dh.strike == kh]
    ivh = float(ah.iv.mean()); Th = float(dh["T"].iloc[0])
    sigh = S0 * ivh * math.sqrt(Th)
    z50 = norm.ppf(0.75)
    strh = None
    hc = dh[(dh.strike == kh) & (dh.type == "call")]; hp = dh[(dh.strike == kh) & (dh.type == "put")]
    if len(hc) and len(hp):
        cm = 0.5 * (hc.bid.iloc[0] + hc.ask.iloc[0]) if hc.bid.iloc[0] > 0 and hc.ask.iloc[0] > 0 else hc.lastPrice.iloc[0]
        pm = 0.5 * (hp.bid.iloc[0] + hp.ask.iloc[0]) if hp.bid.iloc[0] > 0 and hp.ask.iloc[0] > 0 else hp.lastPrice.iloc[0]
        strh = float(cm + pm)

    post_h = spx_df[spx_df.expiry_date > horizon]
    spxd = daily["spx"][0]
    srow = spxd[spxd.date == val_date.isoformat()].iloc[-1]
    spx_net_all, spx_net_90, spx_net_0 = netb(spx_df), netb(le90), netb(z)
    res["spx"] = {
        "close": S0, "close_date": val_date.isoformat(),
        "session_open": float(srow.open) if pd.notna(srow.open) else None,
        "session_high": float(srow.high) if pd.notna(srow.high) else None,
        "session_low": float(srow.low) if pd.notna(srow.low) else None,
        "indicated": ind_spx, "indicated_method": ind_spx_method, "futures": fut_es,
        "indicated_spy_check": ind_spx_spy, "spy_premarket": spy_pm, "spy_close": closes["spy"],
        "q": q, "counts": spx_cnt, "chain": chains["spx"][1], "adv_spy": adv_spy,
        "zero_dte_expiry": zero_exp, "is_0dte": zero_exp == session_date.isoformat(),
        "net_gex_all_b": spx_net_all, "net_gex_le90_b": spx_net_90, "net_gex_0dte_b": spx_net_0,
        "net_gex_post_horizon_b": netb(post_h),
        "net_gex_all_at_indicated_b": float(curve(spx_df, np.array([ind_spx]), r, q)[0]),
        "net_gex_0dte_at_indicated_b": float(curve(z, np.array([ind_spx]), r, q)[0]),
        "net_gex_all_pct_adv": spx_net_all / adv_spy["adv_usd_b"] * 100,
        "net_gex_le90_pct_adv": spx_net_90 / adv_spy["adv_usd_b"] * 100,
        "net_gex_0dte_pct_adv": spx_net_0 / adv_spy["adv_usd_b"] * 100,
        "flip_0dte": f0, "flip_0dte_crossings": f0c, "flip_le90": f90, "flip_all": fall,
        "walls_0dte": w0, "atm_strike": k_atm, "atm_iv_0dte": iv0, "T0": T0,
        "sigma1_pts": sig_pts, "sigma1_pct": iv0 * math.sqrt(T0) * 100, "atm_straddle": strad,
        "odds": odds, "next4": next4, "cum_next4_share_le90_pct": sum(x["share_gross_le90_pct"] for x in next4),
        "call_walls_above": call_walls_above, "put_shelves": put_shelves,
        "horizon_expiry": horizon, "horizon_atm_strike": kh, "horizon_iv": ivh, "horizon_T": Th,
        "horizon_sigma_pts": sigh, "horizon_band50": [S0 - z50 * sigh, S0 + z50 * sigh], "horizon_straddle": strh,
    }

    # ---------------- NDX / QQQ ----------------
    def block(tag, close, ind, method):
        qq = Q_DIV[tag]
        d, cnt = prep(chains[tag][0], close, qq, r, val_date, now_et.date())
        ex = sorted(d.expiry_date.unique())
        zz = d[d.expiry_date == ex[0]]
        l90 = d[d.dte_cal <= 90]
        fa, _ = flip(d, close, r, qq)
        f9, _ = flip(l90, close, r, qq)
        fz, _ = flip(zz, close, r, qq, 0.93, 1.05)
        w = walls(d, ind)
        wz = walls(zz, ind) if len(zz) else {}
        na = netb(d)
        return d, {"close": close, "indicated": ind, "indicated_method": method, "q": qq, "counts": cnt,
                   "chain": chains[tag][1], "zero_dte_expiry": ex[0],
                   "net_gex_all_b": na, "net_gex_le90_b": netb(l90), "net_gex_0dte_b": netb(zz),
                   "net_gex_all_pct_adv": na / adv_qqq["adv_usd_b"] * 100, "adv": adv_qqq,
                   "flip_all": fa, "flip_le90": f9, "flip_0dte": fz, "walls_all": w, "walls_0dte": wz}

    ndx_d, ndx_b = block("ndx", closes["ndx"], ind_ndx, ind_ndx_method)
    qqq_d, qqq_b = block("qqq", closes["qqq"], ind_qqq, ind_qqq_method)
    ndx_b["futures"] = fut_nq_ndx
    qqq_b["premarket"] = qqq_pm
    res["ndx"], res["qqq"] = ndx_b, qqq_b

    # ---------------- gamma history comparison box (variant A, 23 Dec 2026) ----------------
    try:
        gh_cache = [HERE / ".spx_gex_sqm_last_good.json"]
        res["gamma_history"] = gamma_box.load_gamma_history(
            http_get, UA, val_date, gh_cache + [REPO_ROOT / "spx-gex" / "spx_gex_summary.json"])
    except Exception as e:  # never block the page build
        res["gamma_history"] = {"unavailable": True, "error": str(e), "val_date": val_date.isoformat()}
    ghs = res["gamma_history"]
    print("gamma history:", {k: ghs.get(k) for k in ("data_date", "pct_1y", "mult_1y_median", "fallback", "unavailable", "error")})

    # ---------------- SPX probability cone (23 Dec 2026) ----------------
    # Never blocks the page. On failure the last good cone stored in the published
    # spx-gex/spx_gex_summary.json (committed by the workflow) is shown with its date; if none is
    # stored, a dated "unavailable" note is shown.
    cone_levels = []
    spx_blk = res["spx"]
    if spx_blk.get("flip_all") is not None:
        cone_levels.append([float(spx_blk["flip_all"]), "Gamma flip", "#a9741a"])
    if spx_blk.get("call_walls_above"):
        cone_levels.append([float(spx_blk["call_walls_above"][0]), "Call wall", "#2e8b5a"])
    if (spx_blk.get("walls_0dte") or {}).get("put_wall") is not None:
        cone_levels.append([float(spx_blk["walls_0dte"]["put_wall"]), "Put wall", "#c4514c"])
    try:
        cone = cone_gamma.build_cone(spx_df, daily["spx"][0], S0, val_date, r, q,
                                     trading_days_between, is_trading_day)
        cone["status"] = "current"
        cone["levels"] = cone_levels
        res["cone"] = cone
        res["cone_last_good"] = cone
    except Exception as e:
        reason = f"{type(e).__name__}: {e}" if not isinstance(e, RuntimeError) else str(e)
        print("cone failed:", reason)
        prev = None
        try:
            p = REPO_ROOT / "spx-gex" / "spx_gex_summary.json"
            if p.exists():
                j = json.loads(p.read_text(encoding="utf-8"))
                cand = j.get("cone_last_good")
                if cand and cand.get("nodes") and cand.get("val_date"):
                    prev = cand
        except Exception as e2:
            print("cone fallback read failed:", e2)
        if prev is not None:
            prev = dict(prev)
            prev["status"] = "fallback"
            prev["reason"] = reason
            prev["run_val_date"] = val_date.isoformat()
            res["cone"] = prev
            res["cone_last_good"] = {k: v for k, v in prev.items() if k not in ("status", "reason", "run_val_date")}
        else:
            res["cone"] = {"status": "unavailable", "reason": reason, "run_val_date": val_date.isoformat()}
    print("cone:", res["cone"].get("status"), res["cone"].get("val_date"), res["cone"].get("reason"))

    frames = {"spx": spx_df, "ndx": ndx_d, "qqq": qqq_d}
    return res, frames


# ------------------------------------------------------------------ rendering helpers
def f(x, d=0):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:,.{d}f}"


def bb(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+,.{d}f}"


def esc(s):
    return html_mod.escape(str(s))


def fmt_date(s):
    return dt.date.fromisoformat(s).strftime("%a %d %b %Y")


def strike_chart(d, lo, hi, markers, title, width=760, height=390):
    d = d[(d.strike >= lo) & (d.strike <= hi)].copy()
    L, R, T, Bt = 58, 14, 34, 46
    pw, ph = width - L - R, height - T - Bt
    ks = d.strike.values
    step = np.min(np.diff(ks)) if len(ks) > 1 else 1
    xmin, xmax = lo - step, hi + step
    ymax = max(1e-9, float(np.nanmax(np.abs(np.r_[d.call_gex_m.values, d.put_gex_m.values])))) * 1.12
    X = lambda k: L + (k - xmin) / (xmax - xmin) * pw
    Y = lambda v: T + (ymax - v) / (2 * ymax) * ph
    bw = max(1.5, pw / max(1, (xmax - xmin) / step) * 0.38)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(title)}" class="svgchart">']
    o.append(f'<text x="{L}" y="20" font-size="15" font-weight="700" fill="#0f172a">{esc(title)}</text>')
    for t in np.linspace(-ymax, ymax, 5):
        o.append(f'<line x1="{L}" x2="{width-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#e2e8f0"/><text x="{L-6}" y="{Y(t)+4:.1f}" font-size="11" text-anchor="end" fill="#475569">{t:+,.0f}</text>')
    for _, rr in d.iterrows():
        x = X(rr.strike)
        for val, col, dx in ((rr.call_gex_m, "#2e8b5a", -bw), (rr.put_gex_m, "#c4514c", 0)):
            y0, y1 = Y(max(val, 0)), Y(min(val, 0))
            o.append(f'<rect x="{x+dx:.1f}" y="{y0:.1f}" width="{bw:.1f}" height="{max(0.3, y1-y0):.1f}" fill="{col}" opacity="0.88"/>')
    if len(ks):
        for k in np.linspace(lo, hi, 7):
            kk = ks[np.argmin(np.abs(ks - k))]
            o.append(f'<text x="{X(kk):.1f}" y="{height-Bt+18}" font-size="11" text-anchor="middle" fill="#475569">{kk:,.0f}</text>')
    lab_y = [T + 14, T + 30, T + 46, T + 62, T + 78]
    for i, (k, lab, col) in enumerate(markers):
        if k is None or k < xmin or k > xmax:
            continue
        x = X(k)
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{T+ph}" stroke="{col}" stroke-width="1.6" stroke-dasharray="5,4"/>')
        anchor = "start" if x < width * 0.7 else "end"
        tx = x + 4 if anchor == "start" else x - 4
        o.append(f'<text x="{tx:.1f}" y="{lab_y[i % 5]}" font-size="11.5" font-weight="700" text-anchor="{anchor}" fill="{col}" stroke="#fff" stroke-width="3" paint-order="stroke">{esc(lab)}</text>')
    o.append(f'<rect x="{width-R-190}" y="{height-16}" width="10" height="10" fill="#2e8b5a"/><text x="{width-R-176}" y="{height-7}" font-size="11" fill="#334155">Calls (+)</text>')
    o.append(f'<rect x="{width-R-110}" y="{height-16}" width="10" height="10" fill="#c4514c"/><text x="{width-R-96}" y="{height-7}" font-size="11" fill="#334155">Puts (−)</text>')
    o.append(f'<text x="{L}" y="{height-7}" font-size="11" fill="#64748b">GEX USD m per 1% move · naive OI sign</text></svg>')
    return "".join(o)


def strike_frame(d):
    g = strike_table(d)
    return pd.DataFrame({"strike": g.index.values, "call_gex_m": g["call"].values / 1e6,
                         "put_gex_m": g["put"].values / 1e6, "net_gex_m": g["net"].values / 1e6})


def profile_chart(P, width=760, height=380):
    grid = P["grid"]
    curves = P["curves"]
    L, R, T, Bt = 58, 14, 36, 44
    pw, ph = width - L - R, height - T - Bt
    ys = np.concatenate(list(curves.values()))
    ymax, ymin = ys.max() * 1.08 + 1e-9, min(ys.min() * 1.08, -1)
    X = lambda x: L + (x - grid[0]) / (grid[-1] - grid[0]) * pw
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * ph
    spx = P["spx"]
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="SPX net GEX profile" class="svgchart">']
    o.append(f'<text x="{L}" y="20" font-size="15" font-weight="700" fill="#0f172a">SPX Net Dealer GEX profile across spot (−8% to +5%, sticky-strike IV)</text>')
    span = ymax - ymin
    stepv = 10 ** math.floor(math.log10(max(span / 5, 1e-6)))
    for t in np.arange(math.floor(ymin / stepv) * stepv, ymax + stepv, stepv):
        if ymin <= t <= ymax:
            o.append(f'<line x1="{L}" x2="{width-R}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="#e2e8f0"/><text x="{L-6}" y="{Y(t)+4:.1f}" font-size="11" text-anchor="end" fill="#475569">{t:+.0f}</text>')
    o.append(f'<line x1="{L}" x2="{width-R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#475569"/>')
    styles = {"all": ("#0f1c30", ""), "le90": ("#2f5d9e", "6,4"), "post_0dte": ("#2e8b5a", "3,3"), "post_horizon": ("#7c3aed", "8,3,2,3")}
    for key, arr in curves.items():
        col, dash = styles[key]
        pts = " ".join(f"{X(x):.1f},{Y(v):.1f}" for x, v in zip(grid, arr))
        o.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.2" stroke-dasharray="{dash}"/>')
    ind, S0 = spx["indicated"], spx["close"]
    labels = [(ind, f'{P["spot_label"]} {f(ind)}', "#1d4ed8", 16)]
    if abs(ind - S0) > 1e-9:
        labels.append((S0, f"Close {f(S0)}", "#475569", 32))
    for x, lab, col, dy in labels:
        if grid[0] <= x <= grid[-1]:
            o.append(f'<line x1="{X(x):.1f}" x2="{X(x):.1f}" y1="{T}" y2="{T+ph}" stroke="{col}" stroke-dasharray="2,3"/><text x="{X(x)+4:.1f}" y="{T+dy}" font-size="11.5" font-weight="700" fill="{col}">{lab}</text>')
    fl = spx["flip_all"]
    if fl is not None and grid[0] <= fl <= grid[-1]:
        o.append(f'<circle cx="{X(fl):.1f}" cy="{Y(0):.1f}" r="5" fill="#fdf2d9" stroke="#a9741a" stroke-width="2"/><text x="{X(fl)-8:.1f}" y="{Y(0)+34:.1f}" font-size="11.5" font-weight="700" text-anchor="end" fill="#a9741a">All-exp flip {f(fl)}</text>')
    tick = 100 if S0 > 3000 else 50
    for x in np.arange(math.ceil(grid[0] / tick) * tick, grid[-1] + 1, tick):
        o.append(f'<text x="{X(x):.1f}" y="{height-Bt+18}" font-size="11" text-anchor="middle" fill="#475569">{x:,.0f}</text>')
    lx = L + 8
    ly = T + ph - 78
    legend = [("all", f'All-expiry (flip {f(spx["flip_all"])})'), ("le90", f'≤90DTE (flip {f(spx["flip_le90"])})'),
              ("post_0dte", f'After next expiry ({spx["zero_dte_expiry"]})'), ("post_horizon", f'After {spx["horizon_expiry"]}')]
    for i, (key, lab) in enumerate(legend):
        col, dash = styles[key]
        yy = ly + i * 17
        o.append(f'<line x1="{lx}" x2="{lx+26}" y1="{yy}" y2="{yy}" stroke="{col}" stroke-width="2.4" stroke-dasharray="{dash}"/><text x="{lx+32}" y="{yy+4}" font-size="11.5" fill="#0f172a">{lab}</text>')
    o.append(f'<text x="{L}" y="{height-6}" font-size="11" fill="#64748b">Net GEX USD B per 1% SPX move</text></svg>')
    return "".join(o)


def expiry_chart(exp, next4_exps, width=760, height=300):
    e = exp[exp.dte_cal <= 100].reset_index(drop=True)
    L, R, T, Bt = 58, 14, 32, 62
    pw, ph = width - L - R, height - T - Bt
    vals = e.net_gex_b.values
    ymax = max(vals.max(), 0) * 1.25 or 1
    ymin = min(vals.min(), 0) * 1.3
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * ph
    n = len(e)
    bw = pw / max(n, 1) * 0.7
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="SPX net GEX by expiry" class="svgchart">']
    o.append(f'<text x="{L}" y="20" font-size="15" font-weight="700" fill="#0f172a">SPX Net GEX by expiration, next ~100 calendar days ({n} expiries)</text>')
    o.append(f'<line x1="{L}" x2="{width-R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#475569"/>')
    label_idx = set(range(min(4, n)))
    order = np.argsort(-np.abs(vals))[:2]
    label_idx |= set(int(i) for i in order)
    for i, rr in e.iterrows():
        cx = L + pw * (i + 0.5) / n
        v = rr.net_gex_b
        o.append(f'<rect x="{cx-bw/2:.1f}" y="{Y(max(v,0)):.1f}" width="{bw:.1f}" height="{abs(Y(v)-Y(0)):.1f}" fill="{"#2e8b5a" if v >= 0 else "#c4514c"}" opacity="0.88"/>')
        o.append(f'<text transform="translate({cx:.1f},{height-Bt+8}) rotate(55)" font-size="10" fill="#334155">{pd.Timestamp(rr.expiry_date).strftime("%d %b")}</text>')
        if i in label_idx:
            yy = Y(v) - 5 if v >= 0 else Y(v) + 13
            o.append(f'<text x="{cx:.1f}" y="{yy:.1f}" font-size="10.5" font-weight="700" text-anchor="middle" fill="#0f172a">{v:+.1f}</text>')
    o.append(f'<text x="{L}" y="{height-6}" font-size="11" fill="#64748b">Net GEX USD B per 1% move · labels on next-4 expiries and two largest |net| expiries</text></svg>')
    return "".join(o)


def next4_chart(rows, width=760, height=250):
    L, R, T, Bt = 58, 14, 30, 44
    pw, ph = width - L - R, height - T - Bt
    vals = [x["net_gex_b"] for x in rows]
    ymax = max(max(vals), 0) * 1.35 + 1e-9
    ymin = min(0, min(vals) * 1.35) - 1e-9
    if ymax - ymin < 1e-6:
        ymax = ymin + 1
    Y = lambda v: T + (ymax - v) / (ymax - ymin) * ph
    n = len(rows)
    bw = pw / n * 0.5
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="SPX net GEX next 4 expiries" class="svgchart">']
    o.append(f'<text x="{L}" y="19" font-size="15" font-weight="700" fill="#0f172a">SPX Net GEX — next 4 expiries (USD B / 1%)</text>')
    o.append(f'<line x1="{L}" x2="{width-R}" y1="{Y(0):.1f}" y2="{Y(0):.1f}" stroke="#475569"/>')
    for i, x in enumerate(rows):
        cx = L + pw * (i + 0.5) / n
        v = x["net_gex_b"]
        o.append(f'<rect x="{cx-bw/2:.1f}" y="{Y(max(v,0)):.1f}" width="{bw:.1f}" height="{abs(Y(v)-Y(0)):.1f}" fill="{"#2e8b5a" if v >= 0 else "#c4514c"}" opacity="0.88"/>')
        yl = Y(v) - 6 if v >= 0 else Y(v) + 14
        o.append(f'<text x="{cx:.1f}" y="{yl:.1f}" font-size="12" font-weight="700" text-anchor="middle" fill="#0f172a">{v:+.2f}B · {x["pct_adv"]:+.1f}% ADV</text>')
        o.append(f'<text x="{cx:.1f}" y="{height-Bt+18}" font-size="12" text-anchor="middle" fill="#334155">{x["expiry"][5:]}{" (0DTE)" if i == 0 else ""}</text>')
        o.append(f'<text x="{cx:.1f}" y="{height-Bt+33}" font-size="11" text-anchor="middle" fill="#64748b">flip {f(x["flip"])}</text>')
    o.append("</svg>")
    return "".join(o)


def levels_map(P, width=760, height=660):
    spx = P["spx"]
    S0, ind = spx["close"], spx["indicated"]
    w0 = spx["walls_0dte"]
    allg = P["allg"]
    levels = []
    for i, k in enumerate(spx["call_walls_above"][:2]):
        levels.append((k, f"{f(k)} · #{i+1} call wall (net {allg.loc[k, 'net']/1e9:+.2f}B)", "#2e8b5a"))
    if w0["call_wall"] is not None and w0["call_wall"] not in spx["call_walls_above"][:2]:
        levels.append((w0["call_wall"], f"{f(w0['call_wall'])} · next-expiry call wall", "#2e8b5a"))
    levels.append((S0, f"{f(S0,2)} · SPX close {fmt_date(spx['close_date'])}", "#14305a"))
    if abs(ind - S0) > 1e-9:
        levels.append((ind, f"{f(ind,1)} · {P['spot_label']} SPX", "#1d4ed8"))
    if w0["put_wall"] is not None:
        levels.append((w0["put_wall"], f"{f(w0['put_wall'])} · next-expiry put wall", "#c4514c"))
    if spx["flip_0dte"] is not None:
        levels.append((spx["flip_0dte"], f"{f(spx['flip_0dte'])} · next-expiry gamma flip", "#a9741a"))
    if spx["flip_all"] is not None:
        levels.append((spx["flip_all"], f"{f(spx['flip_all'])} · all-expiry flip", "#a9741a"))
    if spx["flip_le90"] is not None:
        levels.append((spx["flip_le90"], f"{f(spx['flip_le90'])} · ≤90DTE full-board flip", "#7c3aed"))
    for k in spx["put_shelves"][:3]:
        if all(abs(k - lv[0]) > 0.5 for lv in levels):
            levels.append((k, f"{f(k)} · put shelf (net {allg.loc[k, 'net']/1e9:+.2f}B)", "#c4514c"))
    vals = [lv[0] for lv in levels] + list(spx["horizon_band50"])
    lo = min(vals) - S0 * 0.006
    hi = max(vals) + S0 * 0.006
    T, Bt = 36, 30
    ph = height - T - Bt
    Y = lambda v: T + (hi - v) / (hi - lo) * ph
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-label="SPX levels map" class="svgchart">']
    o.append(f'<text x="16" y="22" font-size="15" font-weight="700" fill="#0f172a">SPX Levels Map · close {fmt_date(spx["close_date"])}</text>')
    tick = 50 if S0 > 3000 else 25
    y0 = math.ceil(lo / tick) * tick
    while y0 <= hi:
        o.append(f'<line x1="70" x2="{width-16}" y1="{Y(y0):.1f}" y2="{Y(y0):.1f}" stroke="#eef1f5"/><text x="64" y="{Y(y0)+4:.1f}" font-size="11" text-anchor="end" fill="#64748b">{y0:,.0f}</text>')
        y0 += tick
    b0, b1 = spx["horizon_band50"]
    o.append(f'<rect x="70" y="{Y(b1):.1f}" width="{width-86}" height="{max(0.5, Y(b0)-Y(b1)):.1f}" fill="#dbeafe" opacity="0.45"/>')
    o.append(f'<text x="{width-20}" y="{Y(b1)+14:.1f}" font-size="11" text-anchor="end" fill="#1d4ed8">{spx["horizon_expiry"]} 50% band {f(b0)}–{f(b1)}</text>')
    lab = {lv[0]: Y(lv[0]) for lv in levels}
    order = sorted(lab, reverse=True)
    gap = 24
    for _ in range(80):
        for i in range(1, len(order)):
            a, b = order[i-1], order[i]
            if lab[b] - lab[a] < gap:
                mid = (lab[a] + lab[b]) / 2
                lab[a] = mid - gap / 2
                lab[b] = mid + gap / 2
    ax = 250
    o.append(f'<line x1="{ax}" x2="{ax}" y1="{T}" y2="{T+ph}" stroke="#94a3b8" stroke-width="1.5"/>')
    for v, txt, col in levels:
        y = Y(v)
        yl = lab[v]
        o.append(f'<line x1="{ax-14}" x2="{ax+14}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="3"/>')
        o.append(f'<circle cx="{ax}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
        o.append(f'<polyline points="{ax+6},{y:.1f} {ax+34},{yl:.1f} {ax+44},{yl:.1f}" fill="none" stroke="{col}" stroke-width="1"/>')
        o.append(f'<text x="{ax+50}" y="{yl+4:.1f}" font-size="12.5" font-weight="600" fill="{col}">{esc(txt)}</text>')
    o.append("</svg>")
    return "".join(o)


# ------------------------------------------------------------------ page
BASE_CSS = r'''
:root{
  --bg:#f5f7fa; --surface:#ffffff; --surface-2:#f9fafc; --border:#e2e7ee; --border-strong:#cfd7e2;
  --text:#0f1c30; --text-2:#56657c; --text-3:#8391a6; --grid:#e8ecf2;
  --navy:#14305a; --navy-ink:#ffffff; --accent:#2f5d9e;
  --green:#2e8b5a; --green-bg:#e7f4ec; --red:#c4514c; --red-bg:#fbebea; --amber:#a9741a; --amber-bg:#fdf2d9; --neutral-bg:#eef1f5;
  --shadow:0 1px 2px rgba(15,28,48,.04);
  --font:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
}
html[data-theme="dark"]{
  --bg:#0a111e; --surface:#111a2b; --surface-2:#0e1626; --border:#223149; --border-strong:#2f4262;
  --text:#e5ebf4; --text-2:#9aabc3; --text-3:#6f819b; --grid:#1d2a40;
  --navy:#3d6cb3; --navy-ink:#ffffff; --accent:#7ba5e6;
  --green:#4cc08a; --green-bg:#12301f; --red:#ec7b76; --red-bg:#3a1a1a; --amber:#e3b25a; --amber-bg:#33280f; --neutral-bg:#18233a;
  --shadow:none;
}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%;scroll-padding-top:84px}
body{margin:0;background:var(--bg);color:var(--text);font-family:var(--font);font-size:14px;line-height:1.5;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}
.wrap{max-width:1180px;margin:0 auto;padding:0 28px}
header.top{position:sticky;top:44px;z-index:20;background:var(--surface);border-bottom:1px solid var(--border)}
.top-inner{display:flex;align-items:center;gap:20px;padding:14px 28px;max-width:1180px;margin:0 auto;flex-wrap:wrap}
.brand{flex:1 1 260px;min-width:200px}
.brand h1{margin:0;font-size:22px;font-weight:650;letter-spacing:-.01em}
.brand .sub{color:var(--text-2);font-size:12.5px;margin-top:2px}
.meta{display:flex;align-items:center;gap:18px;flex-wrap:wrap;color:var(--text-2);font-size:12.5px}
.meta .lbl{display:block;font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;color:var(--text-3)}
.meta .val{color:var(--text);font-weight:550}
.btn-ghost{background:transparent;border:1px solid var(--border-strong);color:var(--text);border-radius:8px;padding:6px 10px;font:inherit;font-size:12.5px;cursor:pointer;margin-left:auto}
.btn-ghost:hover{background:var(--surface-2)}
.back{display:inline-block;margin:16px 0 0;color:var(--accent);font-weight:600;text-decoration:none}
.back:hover{text-decoration:underline}
main{padding:8px 0 48px}
.sec-head{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin:28px 0 12px;flex-wrap:wrap}
.sec-head h2{margin:0;font-size:16px;font-weight:650;letter-spacing:-.01em}
.sec-head .hint{color:var(--text-3);font-size:12px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:18px 20px;box-shadow:var(--shadow)}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px;box-shadow:var(--shadow)}
.kpi .l{display:block;font-size:10.5px;letter-spacing:.05em;text-transform:uppercase;color:var(--text-3);font-weight:600}
.kpi .v{display:block;font-size:26px;font-weight:650;margin-top:4px;letter-spacing:-.02em}
.kpi .s{display:block;font-size:12px;color:var(--text-2);margin-top:4px;line-height:1.4}
.callout{border-radius:12px;padding:14px 16px;border:1px solid var(--border);margin:0 0 12px}
.callout.green{background:var(--green-bg);border-color:transparent;color:var(--text)}
.callout.amber{background:var(--amber-bg);border-color:transparent}
.callout.red{background:var(--red-bg);border-color:transparent}
.callout b{display:block;font-size:15px;margin-bottom:4px}
.callout.green b{color:var(--green)} .callout.amber b{color:var(--amber)} .callout.red b{color:var(--red)}
.bullets{margin:0;padding-left:18px}
.bullets li{margin:0 0 8px;line-height:1.55}
.charts{display:grid;grid-template-columns:minmax(0,1fr);gap:16px}
.chart-card img{display:block;width:100%;height:auto;border-radius:8px;border:1px solid var(--border);background:#fff}
.cap{font-size:12px;color:var(--text-2);margin:8px 0 0}
.seg{display:inline-flex;border:1px solid var(--border-strong);border-radius:8px;overflow:hidden;background:var(--surface)}
.seg button{background:transparent;border:0;padding:7px 13px;font:inherit;font-size:12.5px;color:var(--text-2);font-weight:550;border-right:1px solid var(--border);cursor:pointer}
.seg button:last-child{border-right:0}
.seg button.active{background:var(--navy);color:var(--navy-ink)}
.tblwrap{overflow-x:auto;-webkit-overflow-scrolling:touch}
table{width:100%;border-collapse:collapse;font-size:12.5px}
th,td{padding:8px 10px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}
th{font-size:10.5px;letter-spacing:.05em;text-transform:uppercase;color:var(--text-3);font-weight:600;border-bottom:1px solid var(--border-strong)}
th.l,td.l{text-align:left}
.hidden{display:none}
.caveat{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:16px 20px;box-shadow:var(--shadow)}
.caveat h2{margin:0 0 8px;font-size:15px}
.caveat ul{margin:0;padding:0 0 0 18px}
.caveat li{margin:0 0 6px;font-size:12.5px;line-height:1.5}
.fine{margin:10px 0 0;font-size:11.5px;color:var(--text-3)}
.d{font-size:11px;font-weight:650;color:var(--text-3);margin-left:2px}
.legend-d{margin:10px 0 0;font-size:12px;color:var(--text-2)}
@media (max-width:900px){
  .kpis{grid-template-columns:repeat(2,minmax(0,1fr))}
  .wrap,.top-inner{padding-left:16px;padding-right:16px}
}
@media (max-width:560px){
  .kpis{grid-template-columns:minmax(0,1fr)}
  .kpi .v{font-size:22px}
  .brand h1{font-size:19px}
  header.top{position:static}
  .top-inner{padding:10px 16px;gap:10px}
  .brand .sub{display:none}
  .meta{gap:10px;width:100%}
  .btn-ghost{margin-left:0}
}
'''
NAV_CSS = r'''#sitenav{position:sticky;top:0;z-index:9999;display:flex;flex-wrap:nowrap;align-items:center;gap:6px;height:44px;box-sizing:border-box;padding:0 12px;overflow-x:auto;scrollbar-width:none;background:rgba(15,23,42,.96);backdrop-filter:blur(4px);border-bottom:1px solid #334155;font:600 13px/1.2 system-ui,-apple-system,Segoe UI,sans-serif}#sitenav a{color:#e2e8f0;text-decoration:none;white-space:nowrap;flex:0 0 auto;padding:5px 12px;border-radius:999px;border:1px solid #475569}#sitenav a:hover{background:#1e293b}#sitenav a.active{background:#e2e8f0;color:#0f172a;border-color:#e2e8f0}'''
SITENAV = '<nav id="sitenav" aria-label="Pages"><a href="/inflation-nowcast/">Nowcasts</a><a href="/inflation-nowcast/staff/">Staff</a><a href="/inflation-nowcast/staff-fed/">Fed</a><a href="/inflation-nowcast/staff-ecb/">ECB</a><a href="/inflation-nowcast/staff-snb/">SNB</a><a href="/inflation-nowcast/consumer-health/">Consumer Health</a><a href="/inflation-nowcast/ai-token/">AI / Token</a><a href="/inflation-nowcast/fear-greed/">Fear &amp; Greed</a><a href="/inflation-nowcast/labour/">Labour</a><a href="/inflation-nowcast/spx-gex/" class="active" aria-current="page">SPX GEX</a><a href="/inflation-nowcast/fx-1m/">FX 1M Setup</a><a href="/inflation-nowcast/regimes/">Regimes</a><a href="/inflation-nowcast/fair-value/">Fair Value</a><a href="/inflation-nowcast/cb-diffusion/">CB Diffusion</a></nav>'
EXTRA_CSS = """
.svgchart{display:block;width:100%;height:auto;border-radius:8px;border:1px solid var(--border);background:#fff}
.cj{border:1px solid var(--border);border-top:5px solid var(--navy);border-radius:14px;background:var(--surface);padding:18px 20px;box-shadow:var(--shadow)}
.cjgrid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:12px 0}
.verdict{border-radius:12px;padding:12px 14px;border:1px solid var(--border)}
.verdict.long{background:var(--green-bg)} .verdict.short{background:var(--red-bg)} .verdict.mixed{background:var(--amber-bg)}
.verdict .vh{font-weight:700;font-size:15px;margin-bottom:4px}
.verdict.long .vh{color:var(--green)} .verdict.short .vh{color:var(--red)} .verdict.mixed .vh{color:var(--amber)}
.verdict p{margin:4px 0;font-size:13px}
table.levels td.trig,table.levels td.l.trig{white-space:normal;text-align:left;min-width:170px;font-size:12px}
.odds{display:flex;height:30px;border-radius:8px;overflow:hidden;font-size:12px;font-weight:700;color:#fff;margin:6px 0}
.odds div{display:flex;align-items:center;justify-content:center;white-space:nowrap}
.addon{display:inline-block;font-size:10.5px;font-weight:700;letter-spacing:.05em;padding:2px 7px;border-radius:999px;background:var(--amber-bg);color:var(--amber);margin-left:6px;vertical-align:middle}
.kpis3{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}
@media (max-width:900px){.cjgrid{grid-template-columns:minmax(0,1fr)}.kpis3{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media (max-width:560px){.kpis3{grid-template-columns:minmax(0,1fr)}}
"""



# ---- How to read this GEX page (explainer, 28 Dec 2026). Static; inserted after Core Judgement. ----
GEX_EXPLAINER_CSS = r'''
/* How to read this GEX page (explainer, 28 Dec 2026) */
.gx-guide{margin:18px 0 0;border:1px solid var(--border);border-radius:14px;background:var(--surface);box-shadow:var(--shadow)}
.gx-guide>summary{cursor:pointer;list-style:none;display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:12px 18px;font-weight:650;font-size:14.5px;color:var(--text);border-radius:14px}
.gx-guide>summary::-webkit-details-marker{display:none}
.gx-guide>summary::before{content:"";flex:0 0 auto;width:8px;height:8px;border-right:2px solid var(--accent);border-bottom:2px solid var(--accent);transform:rotate(-45deg);transition:transform .15s;margin:0 2px}
.gx-guide[open]>summary::before{transform:rotate(45deg)}
.gx-guide>summary:hover{background:var(--surface-2)}
.gx-guide>summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.gx-guide .gx-sum-hint{font-weight:450;font-size:12px;color:var(--text-3)}
.gx-guide .gx-body{padding:2px 18px 18px}
.gx-intro{margin:4px 0 12px;font-size:13px;color:var(--text-2)}
.gx-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.gx-card{min-width:0;border:1px solid var(--border);border-radius:12px;background:var(--surface-2);padding:14px 16px}
.gx-card h3{margin:0 0 8px;font-size:14px;font-weight:650;display:flex;align-items:baseline;gap:8px}
.gx-num{flex:0 0 auto;display:inline-flex;align-items:center;justify-content:center;width:22px;height:22px;border-radius:999px;background:var(--navy);color:var(--navy-ink);font-size:12px;font-weight:700}
.gx-card p{margin:6px 0;font-size:13px;line-height:1.55}
.gx-card ul,.gx-card ol{margin:6px 0 4px;padding-left:20px}
.gx-card li{margin:0 0 6px;font-size:13px;line-height:1.5}
.gx-note{margin:8px 0 0;padding:8px 10px;border-left:3px solid var(--amber);background:var(--amber-bg);border-radius:6px;font-size:12.5px;line-height:1.5}
.gx-foot{margin:12px 0 0;font-size:12.5px;color:var(--text-2)}
.gx-mini{display:block;width:100%;max-width:460px;height:auto;margin:2px 0 8px;border:1px solid var(--border);border-radius:8px;background:var(--surface)}
.gx-mini text{font-family:var(--font);font-size:11px;fill:var(--text-2)}
.gx-mini text.gx-b{font-weight:700}
.gx-mini .gx-call{fill:var(--green)}
.gx-mini .gx-put{fill:var(--red)}
.gx-mini text.gx-call-t{fill:var(--green);font-weight:700}
.gx-mini text.gx-put-t{fill:var(--red);font-weight:700}
.gx-mini text.gx-spot-t{fill:var(--accent);font-weight:700}
.gx-mini .gx-spot{stroke:var(--accent)}
.gx-mini .gx-axis{stroke:var(--border-strong)}
.gx-mini .gx-grid-l{stroke:var(--grid)}
.gx-mini .gx-flip{stroke:var(--amber)}
.gx-mini text.gx-flip-t{fill:var(--amber);font-weight:700}
.gx-mini .gx-arrow-g{stroke:var(--green);fill:var(--green)}
.gx-mini .gx-arrow-r{stroke:var(--red);fill:var(--red)}
.gx-mini .gx-path{stroke:var(--text-3);fill:none}
.gx-mini .gx-band{fill:var(--green-bg)}
.gx-mini .gx-band-r{fill:var(--red-bg)}
@media (max-width:900px){.gx-grid{grid-template-columns:minmax(0,1fr)}}
@media (max-width:560px){.gx-guide>summary{padding:11px 14px}.gx-guide .gx-body{padding:2px 12px 14px}.gx-card{padding:12px 12px}.gx-guide .gx-sum-hint{flex-basis:100%;padding-left:22px}}
'''
GEX_EXPLAINER_HTML = r'''<!-- gex-explainer:start -->
  <details class="gx-guide" id="how-to-read-gex">
    <summary><span>How to read this GEX page</span><span class="gx-sum-hint">Four short cards: the bars, the walls and the flip, the gamma regime, and a pre-trade checklist · open / close</span></summary>
    <div class="gx-body">
      <p class="gx-intro">Gamma exposure (GEX) estimates how much dealers would have to trade to stay hedged when the index moves by 1%. Read as a map of where hedging flows are likely to lean against price or push with it. Schematic diagrams below; the live levels are in the sections of this page.</p>
      <div class="gx-grid">

        <div class="gx-card" id="gx-bars">
          <h3><span class="gx-num">1</span>Reading the bars and the spot line</h3>
          <svg class="gx-mini" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 190" role="img" aria-label="Schematic GEX by strike: green call gamma bars above zero, red put gamma bars below zero, dashed spot line">
            <line class="gx-grid-l" x1="36" x2="404" y1="40" y2="40"/>
            <line class="gx-grid-l" x1="36" x2="404" y1="140" y2="140"/>
            <line class="gx-axis" x1="36" x2="404" y1="90" y2="90"/>
            <text x="32" y="44" text-anchor="end">+</text>
            <text x="32" y="94" text-anchor="end">0</text>
            <text x="32" y="144" text-anchor="end">−</text>
            <rect class="gx-call" x="52" y="78" width="16" height="12"/>
            <rect class="gx-put" x="52" y="90" width="16" height="8"/>
            <rect class="gx-call" x="84" y="70" width="16" height="20"/>
            <rect class="gx-put" x="84" y="90" width="16" height="14"/>
            <rect class="gx-call" x="116" y="74" width="16" height="16"/>
            <rect class="gx-put" x="116" y="90" width="16" height="56"/>
            <rect class="gx-call" x="148" y="62" width="16" height="28"/>
            <rect class="gx-put" x="148" y="90" width="16" height="30"/>
            <rect class="gx-call" x="180" y="72" width="16" height="18"/>
            <rect class="gx-put" x="180" y="90" width="16" height="22"/>
            <rect class="gx-call" x="212" y="58" width="16" height="32"/>
            <rect class="gx-put" x="212" y="90" width="16" height="12"/>
            <rect class="gx-call" x="244" y="66" width="16" height="24"/>
            <rect class="gx-put" x="244" y="90" width="16" height="10"/>
            <rect class="gx-call" x="276" y="30" width="16" height="60"/>
            <rect class="gx-put" x="276" y="90" width="16" height="14"/>
            <rect class="gx-call" x="308" y="64" width="16" height="26"/>
            <rect class="gx-put" x="308" y="90" width="16" height="8"/>
            <rect class="gx-call" x="340" y="72" width="16" height="18"/>
            <rect class="gx-put" x="340" y="90" width="16" height="6"/>
            <rect class="gx-call" x="372" y="76" width="16" height="14"/>
            <rect class="gx-put" x="372" y="90" width="16" height="5"/>
            <line class="gx-spot" x1="236" x2="236" y1="18" y2="156" stroke-width="1.6" stroke-dasharray="5 4"/>
            <text class="gx-spot-t" x="236" y="14" text-anchor="middle">Spot</text>
            <text class="gx-put-t" x="124" y="170" text-anchor="middle">Put wall</text>
            <text class="gx-call-t" x="284" y="170" text-anchor="middle">Call wall</text>
            <text x="404" y="184" text-anchor="end">Strike →</text>
          </svg>
          <ul>
            <li><b>One bar per strike.</b> On the by-strike charts (for example the SPX 0DTE GEX by strike chart), each strike shows its call gamma in green above zero and its put gamma in red below zero.</li>
            <li><b>The dashed spot line</b> marks the reference SPX level, so you can see which concentrations sit above and below the market.</li>
            <li><b>Tall bars mark strikes where hedging is concentrated.</b> The larger the gamma at a strike, the more dealers must trade as the index moves through it, which is why price often reacts there.</li>
            <li>Bar size is in USD per 1% move. The net GEX profile chart instead plots total net gamma as a curve across hypothetical spot levels; the gamma flip is where that curve crosses zero.</li>
          </ul>
        </div>

        <div class="gx-card" id="gx-walls">
          <h3><span class="gx-num">2</span>Call wall, put wall and gamma flip</h3>
          <svg class="gx-mini" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 150" role="img" aria-label="Schematic ladder: put wall below, gamma flip in the middle, spot above the flip, call wall above">
            <line class="gx-axis" x1="40" x2="40" y1="16" y2="136" stroke-width="2"/>
            <line class="gx-call" x1="28" x2="150" y1="28" y2="28" stroke="var(--green)" stroke-width="3"/>
            <text class="gx-call-t" x="158" y="32">Call wall · rallies often stall or pin here</text>
            <line class="gx-spot" x1="28" x2="150" y1="58" y2="58" stroke-width="2" stroke-dasharray="5 4"/>
            <text class="gx-spot-t" x="158" y="62">Spot (reference)</text>
            <line class="gx-flip" x1="28" x2="150" y1="88" y2="88" stroke="var(--amber)" stroke-width="3"/>
            <text class="gx-flip-t" x="158" y="92">Gamma flip · regime boundary</text>
            <line class="gx-put" x1="28" x2="150" y1="122" y2="122" stroke="var(--red)" stroke-width="3"/>
            <text class="gx-put-t" x="158" y="126">Put wall · cushion, faster if broken</text>
          </svg>
          <ul>
            <li><b>Call wall:</b> the strike with the largest call gamma above spot. In a long-gamma market, rallies often slow or pin near it, so it works as an upper reference.</li>
            <li><b>Put wall:</b> the strike with the largest put gamma below spot. It often cushions declines; if it breaks while gamma is short, hedging can speed the move up.</li>
            <li><b>Gamma flip:</b> the SPX level where estimated dealer gamma changes sign. Above it hedging tends to stabilise the market; below it, to amplify moves. This page shows a next-expiry (0DTE) flip and a full-board (≤90DTE / all-expiry) flip, which can differ.</li>
            <li>All three are <b>dynamic hedging zones, not guaranteed barriers</b>. They shift with spot, time and open interest, and are recalculated at each refresh.</li>
          </ul>
        </div>

        <div class="gx-card" id="gx-regime">
          <h3><span class="gx-num">3</span>Positive (long) vs negative (short) gamma</h3>
          <svg class="gx-mini" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 420 172" role="img" aria-label="Schematic: in positive gamma price oscillates in a range; in negative gamma moves extend into trends">
            <rect class="gx-band" x="14" y="30" width="186" height="92" rx="6"/>
            <rect class="gx-band-r" x="220" y="30" width="186" height="92" rx="6"/>
            <text class="gx-call-t" x="107" y="22" text-anchor="middle">Positive gamma: dampened</text>
            <text class="gx-put-t" x="313" y="22" text-anchor="middle">Negative gamma: amplified</text>
            <path class="gx-path" d="M22 78 C 36 50, 50 50, 64 78 S 92 106, 106 78 S 134 50, 148 78 S 176 106, 192 78" stroke-width="2"/>
            <line class="gx-grid-l" x1="22" x2="192" y1="78" y2="78" stroke-dasharray="3 3"/>
            <path class="gx-path" d="M228 52 L 262 66 L 280 60 L 312 92 L 330 86 L 362 112 L 398 116" stroke-width="2"/>
            <path class="gx-arrow-r" d="M392 110 L 402 118 L 390 121 Z"/>
            <text x="107" y="141" text-anchor="middle">Hedges lean against the move</text>
            <text x="313" y="141" text-anchor="middle">Hedges push with the move</text>
            <text x="210" y="163" text-anchor="middle">Size of moves, not their direction</text>
          </svg>
          <p><b>Positive net GEX (long gamma).</b> Dealers hedge against price: they tend to sell rallies and buy dips. Moves are dampened, realised volatility tends to be lower, and the index can stick in a range between the walls.</p>
          <p><b>Negative net GEX (short gamma).</b> Dealers hedge with price: they tend to sell into declines and buy into rallies. Trends can extend faster and intraday swings get wider; breaks of a wall or the flip carry more follow-through.</p>
          <p>Core Judgement states the regime, and “How long or short gamma is the market?” compares it with its own history and with the distance to the flip. The history table there shows that lower-gamma days have had larger next-day moves on average.</p>
          <p class="gx-note"><b>Assumption, not observation.</b> GEX on this page rests on the standard dealer-positioning convention (dealers net long calls, net short puts) applied to public open interest. Actual dealer books are not observable, and spreads or boxes are not netted.</p>
        </div>

        <div class="gx-card" id="gx-checklist">
          <h3><span class="gx-num">4</span>Four checks before a trade, using this page</h3>
          <ol>
            <li><b>Regime and flip.</b> In Core Judgement and Regime Overview, check whether SPX is long, short or mixed gamma, where the reference spot sits versus the next-expiry and full-board flips, and the sign and size of net GEX.</li>
            <li><b>Walls and spot position.</b> In “Most Important Levels at a glance”, find the call wall and put wall and see whether spot is close to one of them or has room in between. Read the trigger lines as rules of thumb.</li>
            <li><b>Near-dated gamma and expected range.</b> Compare the SPX 0DTE card with “Liquidity-Scaled SPX GEX &amp; Next 4 Expirations” (flip, walls and expiry cliff per expiry), then read the implied 1-sigma move and the SPX Probability Cone for the range options imply.</li>
            <li><b>Scale and tail context.</b> Read liquidity-scaled net GEX as a share of SPY 20-day dollar volume to judge how large the hedging is relative to market liquidity, and use the 1-Year SPX Option-Implied Tail Odds as longer-horizon context.</li>
          </ol>
          <p class="gx-foot">GEX shows where moves may slow down or speed up. It does not predict direction, and every level here is derived from public data. Research only, not a recommendation.</p>
        </div>

      </div>
    </div>
  </details>
  <!-- gex-explainer:end -->
'''

def regime_word(S, fl):
    if fl is None:
        return None
    return S > fl


def render_page(res, frames):
    spx, qqq, ndx = res["spx"], res["qqq"], res["ndx"]
    mode = res["mode"]
    S0, ind = spx["close"], spx["indicated"]
    spot_label = {"futures": "Indicated pre-market", "etf_premarket": "Indicated pre-market", "close": "Reference (close)"}[spx["indicated_method"]]
    zero_lbl = "0DTE" if spx["is_0dte"] else "Next expiry"
    w0 = spx["walls_0dte"]
    od = spx["odds"]
    adv = spx["adv_spy"]
    spx_df = frames["spx"]
    allg = strike_table(spx_df)
    grid = np.arange(np.floor(S0 * 0.92 / 5) * 5, S0 * 1.05 + 5, 5)
    r = res["dtb3"]["pct"] / 100
    q = spx["q"]
    P = {"spx": spx, "allg": allg, "grid": grid, "spot_label": spot_label,
         "curves": {"all": curve(spx_df, grid, r, q), "le90": curve(spx_df[spx_df.dte_cal <= 90], grid, r, q),
                    "post_0dte": curve(spx_df[spx_df.expiry_date > spx["zero_dte_expiry"]], grid, r, q),
                    "post_horizon": curve(spx_df[spx_df.expiry_date > spx["horizon_expiry"]], grid, r, q)}}
    exp = spx_df.groupby("expiry_date").agg(net_gex_b=("gex", lambda x: x.sum() / 1e9), dte_cal=("dte_cal", "first")).reset_index()

    # ---------- regimes ----------
    spx_long0 = regime_word(ind, spx["flip_0dte"])
    spx_longF = regime_word(ind, spx["flip_le90"])
    if spx_long0 and spx_longF:
        spx_cls, spx_title = "long", "SPX: Long Gamma (Positive Gamma) Environment"
    elif spx_long0 is False and spx_longF is False:
        spx_cls, spx_title = "short", "SPX: Short Gamma (Negative Gamma) Environment"
    else:
        spx_cls, spx_title = "mixed", "SPX: Mixed Gamma Environment (between the switches)"
    qi = qqq["indicated"]
    q_long = regime_word(qi, qqq["flip_all"])
    q_cls = "long" if q_long else ("short" if q_long is False else "mixed")
    q_title = {"long": "Nasdaq-100 (QQQ primary): Long Gamma (Positive Gamma) Environment",
               "short": "Nasdaq-100 (QQQ primary): Short Gamma (Negative Gamma) Environment",
               "mixed": "Nasdaq-100 (QQQ primary): Gamma flip unavailable"}[q_cls]

    def beh(long):
        return ("Long gamma = dealer hedging dampens moves: rallies tend to be sold into call walls, dips cushioned near put walls."
                if long else "Short gamma = dealer hedging amplifies moves: breakouts and breakdowns can accelerate.")

    f0, f90 = spx["flip_0dte"], spx["flip_le90"]
    dist0 = ind - f0 if f0 is not None else None
    cw0, pw0 = w0["call_wall"], w0["put_wall"]
    cwa = spx["call_walls_above"]
    shelves = spx["put_shelves"]
    spx_lines = [f'<p>{spot_label} SPX <b>{f(ind,1)}</b> vs next-expiry ({spx["zero_dte_expiry"]}) flip <b>{f(f0)}</b> and full-board ≤90DTE flip <b>{f(f90)}</b>.</p>']
    if spx_cls == "long":
        spx_lines.append(f'<p>{beh(True)} Upside reference: {zero_lbl} call wall <b>{f(cw0)}</b>; downside cushion around {zero_lbl} put wall <b>{f(pw0)}</b>.</p>')
        spx_lines.append(f'<p>Distance to the {zero_lbl} switch: <b>{dist0:+.1f} pts</b>' + (' — the cushion is thin.' if abs(dist0) < S0 * 0.003 else '.') + '</p>')
    elif spx_cls == "short":
        spx_lines.append(f'<p>{beh(False)} Downside reference: put shelves ' + ", ".join(f"<b>{f(k)}</b>" for k in shelves[:3]) + f'; reclaiming <b>{f(f0)}</b> / <b>{f(f90)}</b> shifts back toward stabilising long gamma.</p>')
    else:
        spx_lines.append(f'<p>Spot sits between the {zero_lbl} switch and the full-board switch; hedging flows can change character quickly around these pivots.</p>')
    if od:
        spx_lines.append(f'<p class="tag">IV-implied odds of closing above {f(od["upper_switch"])}: {od["above_upper_switch"]*100:.1f}% (d).</p>')

    qz = qqq["walls_0dte"]; qw = qqq["walls_all"]
    q_lines = [f'<p>QQQ {("pre-market" if qqq["indicated_method"] != "close" else "close")} <b>{f(qi,2)}</b> vs all-expiry flip <b>{f(qqq["flip_all"],1)}</b> and next-expiry flip <b>{f(qqq["flip_0dte"],1)}</b>.</p>']
    if q_long:
        q_lines.append(f'<p>{beh(True)} Upside reference: call wall <b>{f(qw["call_wall"])}</b>; downside cushion near put wall <b>{f(qw["put_wall"])}</b>.</p>')
    elif q_long is False:
        q_lines.append(f'<p>{beh(False)} Downside reference: next-expiry put wall <b>{f(qz.get("put_wall"))}</b> and full-board put wall <b>{f(qw["put_wall"])}</b>; reclaiming <b>{f(qqq["flip_all"],1)}–{f(qqq["flip_0dte"],1)}</b> shifts back into stabilising long gamma.</p>')
    n_long = regime_word(ndx["indicated"], ndx["flip_all"])
    q_lines.append(f'<p class="tag">NDX check: indicated {f(ndx["indicated"])} {"above" if n_long else "below"} its flip {f(ndx["flip_all"])} (NDX open interest is thin: {ndx["chain"].get("total_oi_nonzero", 0):,.0f} vs QQQ {qqq["chain"].get("total_oi_nonzero", 0):,.0f}).</p>')

    # triggers
    lower_shelves = [k for k in shelves if f90 is None or k < f90][:2]
    trig_spx0_above = f'Above {f(cw0)} → test of the {zero_lbl} call wall; in long gamma rallies tend to stall there'
    trig_spx0_below = f'Below {f(f0)} → loses {zero_lbl} long-gamma cushion; moves less dampened'
    trig_fb_above = f'Above {f(cwa[0]) if cwa else "n/a"} → #1 call wall; pinning more likely while ≤90DTE GEX stays positive'
    trig_fb_below = f'Below {f(f90)} → full-board short gamma; breakdowns can accelerate' + (f' toward {" / ".join(f(k) for k in lower_shelves)}' if lower_shelves else '')
    q_up = max(x for x in [qqq["flip_all"], qqq["flip_0dte"]] if x is not None) if (qqq["flip_all"] or qqq["flip_0dte"]) else None
    if q_long:
        trig_q_above = f'Above {f(qw["call_wall"])} → call wall; in long gamma rallies tend to stall there'
        trig_q_below = f'Below {f(qqq["flip_all"],1)} → loses long gamma; moves can accelerate toward {f(qw["put_wall"])}'
    else:
        trig_q_above = f'Above {f(q_up,1)} → back above the flip; hedging turns stabilising (long gamma)'
        trig_q_below = f'Below {f(qz.get("put_wall"))} → next-expiry put wall; in short gamma weakness can extend toward {f(qw["put_wall"])}'

    levels_tbl = f"""
<div class="tblwrap"><table class="levels">
<tr><th class="l">Level</th><th>SPX {zero_lbl} ({spx["zero_dte_expiry"]})</th><th>SPX Full Board (≤90DTE)</th><th>QQQ (Nasdaq-100)</th></tr>
<tr><td class="l">{spot_label} spot</td><td><b>{f(ind,1)}</b></td><td><b>{f(ind,1)}</b></td><td><b>{f(qi,2)}</b></td></tr>
<tr><td class="l">Close {fmt_date(spx["close_date"])}</td><td>{f(S0,2)}</td><td>{f(S0,2)}</td><td>{f(qqq["close"],2)}</td></tr>
<tr><td class="l">{zero_lbl} gamma flip</td><td><b>{f(f0)}</b></td><td>{f(f0)}</td><td>{f(qqq["flip_0dte"],1)}</td></tr>
<tr><td class="l">Full-board gamma flip</td><td>{f(f90)} (≤90DTE)</td><td><b>{f(f90)}</b> · all-exp {f(spx["flip_all"])}</td><td><b>{f(qqq["flip_all"],1)}</b></td></tr>
<tr><td class="l">Call wall</td><td><b>{f(cw0)}</b></td><td><b>{f(cwa[0]) if cwa else "n/a"}</b>{f" (#2 {f(cwa[1])})" if len(cwa) > 1 else ""}</td><td><b>{f(qw["call_wall"])}</b> (next-expiry {f(qz.get("call_wall"))})</td></tr>
<tr><td class="l">Put wall</td><td><b>{f(pw0)}</b></td><td><b>{f(shelves[0]) if shelves else "n/a"}</b>{(" (then " + " / ".join(f(k) for k in shelves[1:3]) + ")") if len(shelves) > 1 else ""}</td><td><b>{f(qw["put_wall"])}</b> (next-expiry {f(qz.get("put_wall"))})</td></tr>
<tr><td class="l trig">Trigger: above</td><td class="trig">{trig_spx0_above}</td><td class="trig">{trig_fb_above}</td><td class="trig">{trig_q_above}</td></tr>
<tr><td class="l trig">Trigger: below</td><td class="trig">{trig_spx0_below}</td><td class="trig">{trig_fb_below}</td><td class="trig">{trig_q_below}</td></tr>
</table></div>"""

    # ---------- charts ----------
    z = spx_df[spx_df.expiry_date == spx["zero_dte_expiry"]]
    chart_0dte = strike_chart(strike_frame(z), ind * 0.975, ind * 1.03,
                              [(ind, f'{spot_label} {f(ind)}', "#1d4ed8"), (f0, f'{zero_lbl} flip {f(f0)}', "#a9741a"),
                               (f90, f'≤90DTE flip {f(f90)}', "#7c3aed"), (cw0, f'Call wall {f(cw0)}', "#2e8b5a"),
                               (pw0, f'Put wall {f(pw0)}', "#c4514c")],
                              f'SPX {zero_lbl} ({spx["zero_dte_expiry"]}) GEX by strike')
    chart_qqq = strike_chart(strike_frame(frames["qqq"]), qi * 0.93, qi * 1.05,
                             [(qi, f'Indicated {f(qi,1)}', "#1d4ed8"), (qqq["flip_all"], f'Flip {f(qqq["flip_all"],1)}', "#a9741a"),
                              (qw["call_wall"], f'Call wall {f(qw["call_wall"])}', "#2e8b5a"),
                              (qw["put_wall"], f'Put wall {f(qw["put_wall"])}', "#c4514c")],
                             "QQQ all-expiry GEX by strike (primary Nasdaq-100 proxy)")
    nw = ndx["walls_all"]
    chart_ndx = strike_chart(strike_frame(frames["ndx"]), ndx["indicated"] * 0.93, ndx["indicated"] * 1.05,
                             [(ndx["indicated"], f'Indicated {f(ndx["indicated"])}', "#1d4ed8"), (ndx["flip_all"], f'Flip {f(ndx["flip_all"])}', "#a9741a"),
                              (nw["call_wall"], f'Call wall {f(nw["call_wall"])}', "#2e8b5a"),
                              (nw["put_wall"], f'Put wall {f(nw["put_wall"])}', "#c4514c")],
                             "NDX all-expiry GEX by strike (thin OI)")

    n4rows = "".join(
        f'<tr><td class="l">{x["expiry"]}{" <b>(0DTE)</b>" if i == 0 and spx["is_0dte"] else ""}</td><td>{bb(x["net_gex_b"])}</td><td>{x["pct_adv"]:+.1f}%</td><td>{f(x["flip"])}</td>'
        f'<td>{f(x["call_wall"])}</td><td>{f(x["put_wall"])}</td><td>{x["share_gross_le90_pct"]:.1f}%</td><td>{x["total_oi"]:,}</td></tr>'
        for i, x in enumerate(spx["next4"]))
    wall_rows = "".join(
        f'<tr><td class="l">{f(k)}</td><td>{bb(rw["call"]/1e9)}</td><td>{bb(rw["put"]/1e9)}</td><td>{bb(rw["net"]/1e9)}</td><td>{rw["call_oi"]:,.0f}</td><td>{rw["put_oi"]:,.0f}</td></tr>'
        for k, rw in pd.concat([near_top(allg, S0, True), near_top(allg, S0, False)]).sort_index(ascending=False).iterrows())
    exp_rows = ""
    for ed, g in spx_df.groupby("expiry_date"):
        cg = g[g.type == "call"].gex.sum() / 1e9
        pg = g[g.type == "put"].gex.sum() / 1e9
        exp_rows += (f'<tr><td class="l">{ed}</td><td>{int(g.dte_cal.iloc[0])}</td><td>{bb(cg)}</td><td>{bb(pg)}</td><td>{bb(cg+pg)}</td>'
                     f'<td>{g.openInterest.sum():,.0f}</td><td>{len(g)}</td></tr>')

    odds_html = ""
    if od:
        odds_html = f"""
    <h3 style="font-size:14px;margin:14px 0 4px">{zero_lbl} IV-implied switch odds <span class="legend-d">(derived / IV-implied, not proprietary flow)</span></h3>
    <div class="odds"><div style="width:{od["below_lower_switch"]*100:.2f}%;background:#c4514c">{od["below_lower_switch"]*100:.1f}%</div><div style="width:{od["between_switches"]*100:.2f}%;background:#d97706">{od["between_switches"]*100:.1f}%</div><div style="width:{od["above_upper_switch"]*100:.2f}%;background:#2e8b5a">{od["above_upper_switch"]*100:.1f}%</div></div>
    <div class="tblwrap"><table><tr><th class="l">Zone (close {fmt_date(res["session_date"])})</th><th>Lognormal</th><th>Normal check</th></tr>
      <tr><td class="l">Below {f(od["lower_switch"])} ({od["lower_is"]})</td><td>{od["below_lower_switch"]*100:.1f}%</td><td>{od["normal"]["below_lower_switch"]*100:.1f}%</td></tr>
      <tr><td class="l">Between {f(od["lower_switch"])} and {f(od["upper_switch"])}</td><td>{od["between_switches"]*100:.1f}%</td><td>{od["normal"]["between_switches"]*100:.1f}%</td></tr>
      <tr><td class="l">Above {f(od["upper_switch"])} ({od["upper_is"]})</td><td>{od["above_upper_switch"]*100:.1f}%</td><td>{od["normal"]["above_upper_switch"]*100:.1f}%</td></tr></table></div>
    <p class="cap">Risk-neutral lognormal from the reference spot, next-expiry ATM IV, T = trading days to expiry / 252; skew not modelled.</p>"""

    # indicated description
    fut = spx["futures"]
    if spx["indicated_method"] == "futures":
        ind_desc = (f'ES=F {f(fut["fut_now"],2)} at {fut["fut_time_cet"]} CET vs {f(fut["fut_ref"],2)} at 16:00 ET {fmt_date(spx["close_date"])} '
                    f'({fut["pct"]:+.2f}%) × close {f(S0,2)}')
    elif spx["indicated_method"] == "etf_premarket":
        ind_desc = f'SPY pre-market change applied to close {f(S0,2)} (ES=F unavailable)'
    else:
        ind_desc = f'Cash close {fmt_date(spx["close_date"])} (no pre-market indication in this run)'
    if spx.get("indicated_spy_check") and spx["indicated_method"] == "futures":
        ind_desc += f' · SPY check {f(spx["indicated_spy_check"],1)}'

    gen_cet = dt.datetime.fromisoformat(res["generated_cet"])
    mode_lbl = {"premarket": "pre-market", "intraday": "intraday", "postclose": "after the US close", "closed": "market closed"}[mode]
    src_spx = spx["chain"]["source"]
    oi_note = ("prior session" if mode in ("premarket", "intraday") else "latest session")

    jan = ""
    # ---- SPX probability cone (23 Dec 2026)
    try:
        cone = res.get("cone") or {"status": "unavailable", "reason": "not computed", "run_val_date": spx.get("close_date", "")}
        if cone.get("status") == "fallback" and cone.get("levels") is not None:
            lv = [tuple(x) for x in cone["levels"]]
        else:
            lv = []
            if spx.get("flip_all") is not None:
                lv.append((float(spx["flip_all"]), "Gamma flip", "#a9741a"))
            if spx.get("call_walls_above"):
                lv.append((float(spx["call_walls_above"][0]), "Call wall", "#2e8b5a"))
            if spx["walls_0dte"].get("put_wall") is not None:
                lv.append((float(spx["walls_0dte"]["put_wall"]), "Put wall", "#c4514c"))
        cone_html = cone_gamma.cone_section(cone, lv)
    except Exception as e:  # never block the page build
        cone_html = ('<div class="sec-head" id="cone"><h2>SPX Probability Cone</h2></div>'
                     f'<div class="cone-card"><p>SPX probability cone unavailable for the valuation close '
                     f'{esc(spx.get("close_date", ""))} ({esc(type(e).__name__)}).</p></div>')

    # ---- gamma comparison box (variant A, 23 Dec 2026)
    try:
        gamma_html = gamma_box.gamma_section(res.get("gamma_history"), spx)
    except Exception as e:  # never block the page build
        gamma_html = ('<div class="sec-head" id="gamma-box"><h2>How long or short gamma is the market?</h2></div>'
                      f'<div class="gamma-card"><p>The gamma comparison is unavailable for the valuation close '
                      f'{esc(spx.get("close_date", ""))} ({esc(type(e).__name__)}).</p></div>')
    callout_cls = {"long": "green", "short": "red", "mixed": "amber"}[spx_cls]
    H = f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SPX Dealer GEX · public options snapshot</title>
<meta name="color-scheme" content="light dark">
<meta name="description" content="Public-data SPX dealer gamma exposure map with 0DTE and Nasdaq-100 add-ons, from public options data and FRED DTB3. Research only.">
<style>{BASE_CSS}{EXTRA_CSS}{gamma_box.GAMMA_CSS}{cone_gamma.CONE_CSS}</style>
<style>{NAV_CSS}</style>
{SFS_CSS_BLOCK}<style>{GEX_EXPLAINER_CSS}</style>
</head>
<body>
{SITENAV}
<header class="top">
  <div class="top-inner">
    <div class="brand">
      <h1>SPX Dealer GEX</h1>
      <div class="sub">Public-data gamma exposure, flip levels, expiry roll-off · plus 0DTE, liquidity-scaled and Nasdaq-100 · research only</div>
    </div>
    <div class="meta">
      <div><span class="lbl">Updated</span><span class="val">{gen_cet.strftime("%d %b %Y %H:%M")} CET · {mode_lbl}</span></div>
      <div><span class="lbl">Valuation date</span><span class="val">{res["val_date"]} (close) · session {res["session_date"]}</span></div>
    </div>
    <button class="btn-ghost" id="themeBtn" type="button" aria-label="Toggle dark mode">◐ Theme</button>
  </div>
</header>
<main class="wrap">
  <a class="back" href="../index.html">&larr; Back to the main hub</a>

  <div class="sec-head"><h2>Core Judgement</h2><span class="hint">Derived metrics (d) · commentary: Opinion, not a recommendation</span></div>
  <div class="cj">
    <div class="cjgrid">
      <div class="verdict {spx_cls}"><div class="vh">{spx_title}</div>{"".join(spx_lines)}</div>
      <div class="verdict {q_cls}"><div class="vh">{q_title}</div>{"".join(q_lines)}</div>
    </div>
    <h3 style="font-size:14px;margin:6px 0 6px">Most Important Levels at a glance</h3>
    {levels_tbl}
    <p class="legend-d">Levels (d) derived from the public option chain (naive OI dealer-sign). Trigger lines are rule-of-thumb readings of those levels — Opinion, not a recommendation.</p>
  </div>
{GEX_EXPLAINER_HTML}

{cone_html}

{gamma_html}

  <div class="sec-head"><h2>Regime Overview</h2><span class="hint">Session range {f(spx["session_low"])} – {f(spx["session_high"])}</span></div>
  <div class="kpis">
    <div class="kpi"><span class="l">SPX Spot</span><span class="v">{f(S0,2)}</span><span class="s">{fmt_date(spx["close_date"])} close · {spot_label.lower()} {f(ind,1)} (d)</span></div>
    <div class="kpi"><span class="l">All-Expiry Flip</span><span class="v">{f(spx["flip_all"])} <span class="d">(d)</span></span><span class="s">≤90DTE {f(f90)} (d) · {zero_lbl} ({spx["zero_dte_expiry"]}) {f(f0)} (d)</span></div>
    <div class="kpi"><span class="l">Net GEX / 1% (≤90DTE)</span><span class="v">{bb(spx["net_gex_le90_b"])}B <span class="d">(d)</span></span><span class="s">All-exp {bb(spx["net_gex_all_b"])}B (d) · After {spx["horizon_expiry"]} {bb(spx["net_gex_post_horizon_b"])}B (d)</span></div>
    <div class="kpi"><span class="l">Implied 1-Sigma Move ({spx["horizon_expiry"]})</span><span class="v">±{spx["horizon_sigma_pts"]:.0f} <span class="d">(d)</span></span><span class="s">ATM IV {spx["horizon_iv"]*100:.1f}% (d) · 50% band {f(spx["horizon_band50"][0])}–{f(spx["horizon_band50"][1])} (d)</span></div>
  </div>
  <p class="legend-d">(d) = derived from public option chain</p>

  <div class="sec-head"><h2>Daily Interpretation</h2><span class="hint">Deterministic rules from the published summary · no model text generation</span></div>
  <div class="card">
    <div class="callout {callout_cls}"><b>{spx_title.split(": ",1)[1]}</b> Close {f(S0,2)} vs all-expiry flip (d) {f(spx["flip_all"])}; {spot_label.lower()} {f(ind,1)} vs {zero_lbl} flip (d) {f(f0)} ({dist0:+.1f} pts).</div>
    <ul class="bullets">
      <li>Upside cap: near-spot call walls {", ".join(f(k) for k in cwa)} (net GEX (d) {", ".join(f"{allg.loc[k,'net']/1e6:+,.0f}M" for k in cwa)}); {zero_lbl} call wall {f(cw0)}.</li>
      <li>Downside pivots: {zero_lbl} flip (d) {f(f0)}; all-expiry flip (d) {f(spx["flip_all"])}; ≤90DTE flip (d) {f(f90)}; put shelves at {", ".join(f"{f(k)} (net (d) {allg.loc[k,'net']/1e6:+,.0f}M)" for k in shelves[:3])}.</li>
      <li>Expiry cushion: ≤90DTE net GEX (d) {bb(spx["net_gex_le90_b"])}B vs all-expiry (d) {bb(spx["net_gex_all_b"])}B; {zero_lbl} {spx["zero_dte_expiry"]} carries {bb(spx["net_gex_0dte_b"])}B (d).</li>
      <li>Implied range (d): {spx["horizon_expiry"]} ATM IV {spx["horizon_iv"]*100:.1f}% (d), straddle {f(spx["horizon_straddle"],2)}, 1σ ±{spx["horizon_sigma_pts"]:.0f} pts (d); normal 50% band {f(spx["horizon_band50"][0])}–{f(spx["horizon_band50"][1])} (d).</li>
    </ul>
  </div>

  <div class="sec-head"><h2>Charts</h2><span class="hint">Inline SVG · Levels to Watch and Expiry Roll-Off</span></div>
  <div class="charts">
    <div class="card chart-card">{levels_map(P)}<p class="cap">Levels to Watch: close, reference spot, gamma flips, call walls, put shelves, and the {spx["horizon_expiry"]} 50% implied band.</p></div>
    <div class="card chart-card">{profile_chart(P)}<p class="cap">Gamma profile across spot: all-expiry, ≤90DTE, after the next expiry and after {spx["horizon_expiry"]}.</p></div>
    <div class="card chart-card">{expiry_chart(exp, [x["expiry"] for x in spx["next4"]])}<p class="cap">Expiry Roll-Off: net GEX by expiration.</p></div>
  </div>

  <div class="sec-head"><h2>Tables</h2></div>
  <div class="card">
    <h3 style="font-size:14px;margin:0 0 6px">Key strike levels (all-expiry, ±~6% around spot: top 5 positive and top 5 negative net GEX)</h3>
    <div class="tblwrap"><table><tr><th class="l">Strike</th><th>Call GEX (B)</th><th>Put GEX (B)</th><th>Net GEX (B)</th><th>Call OI</th><th>Put OI</th></tr>{wall_rows}</table></div>
    <h3 style="font-size:14px;margin:16px 0 6px">Net GEX by expiration</h3>
    <div class="tblwrap"><table><tr><th class="l">Expiry</th><th>DTE (cal)</th><th>Call GEX (B)</th><th>Put GEX (B)</th><th>Net GEX (B)</th><th>OI</th><th>Contracts</th></tr>{exp_rows}</table></div>
    <p class="cap">Net GEX by expiration in USD billions per 1% SPX move. Large quarterly expiries can include multi-leg institutional open interest.</p>
  </div>

  <div class="sec-head"><h2>SPX {zero_lbl} Card <span class="addon">0DTE</span></h2><span class="hint">Expiry {spx["zero_dte_expiry"]} · {mode_lbl}</span></div>
  <div class="card">
    <div class="kpis3">
      <div class="kpi"><span class="l">{spot_label} SPX</span><span class="v">{f(ind,1)}</span><span class="s">{ind_desc}</span></div>
      <div class="kpi"><span class="l">{zero_lbl} Gamma Flip</span><span class="v">{f(f0)} <span class="d">(d)</span></span><span class="s">Full board ≤90DTE {f(f90)} · all-exp {f(spx["flip_all"])}</span></div>
      <div class="kpi"><span class="l">{zero_lbl} Call / Put Wall</span><span class="v">{f(cw0)} / {f(pw0)}</span><span class="s">call {bb(w0["call_wall_gex_b"])}B · put {bb(w0["put_wall_gex_b"])}B (d)</span></div>
      <div class="kpi"><span class="l">{zero_lbl} Net GEX</span><span class="v">{bb(spx["net_gex_0dte_b"])}B <span class="d">(d)</span></span><span class="s">at close spot · {spx["net_gex_0dte_pct_adv"]:+.1f}% SPY 20d ADV · at reference spot {bb(spx["net_gex_0dte_at_indicated_b"])}B</span></div>
      <div class="kpi"><span class="l">{zero_lbl} ATM IV / 1σ</span><span class="v">{spx["atm_iv_0dte"]*100:.2f}%</span><span class="s">±{f(spx["sigma1_pts"],1)} pts (±{spx["sigma1_pct"]:.2f}%) · strike {f(spx["atm_strike"])} · straddle {f(spx["atm_straddle"],2)} · T={spx["T0"]*252:.0f}/252 (d)</span></div>
    </div>{odds_html}
    <div style="margin-top:12px">{chart_0dte}</div>
  </div>

  <div class="sec-head"><h2>Liquidity-Scaled SPX GEX &amp; Next 4 Expirations <span class="addon">ADD-ON</span></h2></div>
  <div class="card">
    <div class="kpis3">
      <div class="kpi"><span class="l">Net GEX All-Expiry</span><span class="v">{bb(spx["net_gex_all_b"])}B</span><span class="s">{spx["net_gex_all_pct_adv"]:+.1f}% of SPY 20d ADV (d)</span></div>
      <div class="kpi"><span class="l">Net GEX ≤90DTE</span><span class="v">{bb(spx["net_gex_le90_b"])}B</span><span class="s">{spx["net_gex_le90_pct_adv"]:+.1f}% of SPY 20d ADV (d)</span></div>
      <div class="kpi"><span class="l">Net GEX {zero_lbl}</span><span class="v">{bb(spx["net_gex_0dte_b"])}B</span><span class="s">{spx["net_gex_0dte_pct_adv"]:+.1f}% of SPY 20d ADV (d)</span></div>
      <div class="kpi"><span class="l">Denominator</span><span class="v">USD {adv["adv_usd_b"]:.2f}B</span><span class="s">SPY 20d avg daily dollar volume ({adv["first"]} – {adv["last"]}, n={adv["n"]})</span></div>
    </div>
    <p class="cap">Liquidity-scaled GEX = Net GEX (USD per 1% move) ÷ SPY 20d average daily dollar volume. SPY is a partial proxy for S&amp;P 500 liquidity (excludes index futures).</p>
    <div class="tblwrap" style="margin-top:10px"><table><tr><th class="l">Expiry</th><th>Net GEX (B)</th><th>% SPY ADV</th><th>Flip</th><th>Call wall</th><th>Put wall</th><th>Expiry cliff*</th><th>OI</th></tr>{n4rows}
      <tr><td class="l"><b>Next 4 combined</b></td><td></td><td></td><td></td><td></td><td></td><td><b>{spx["cum_next4_share_le90_pct"]:.1f}%</b></td><td></td></tr></table></div>
    <p class="cap">*Expiry cliff = expiry gross |GEX| as % of ≤90DTE gross |GEX|. Walls relative to reference spot {f(ind,1)}.</p>
    <div style="margin-top:10px">{next4_chart(spx["next4"])}</div>
  </div>

  <div class="sec-head"><h2>Nasdaq-100 GEX: QQQ (primary) + NDX <span class="addon">ADD-ON</span></h2></div>
  <div class="card">
    <p class="cap">Sources: QQQ {qqq["chain"]["source"]}; NDX {ndx["chain"]["source"]}. QQQ total OI {qqq["chain"].get("total_oi_nonzero", 0):,.0f} vs NDX {ndx["chain"].get("total_oi_nonzero", 0):,.0f}.</p>
    <div class="tblwrap"><table><tr><th class="l">Metric</th><th>QQQ</th><th>NDX</th></tr>
      <tr><td class="l">Close {fmt_date(spx["close_date"])}</td><td>{f(qqq["close"],2)}</td><td>{f(ndx["close"],2)}</td></tr>
      <tr><td class="l">Reference spot ({"pre-market" if qqq["indicated_method"] != "close" else "close"})</td><td>{f(qqq["indicated"],2)}</td><td>{f(ndx["indicated"],1)}</td></tr>
      <tr><td class="l">Net GEX All-Expiry (B / 1%)</td><td>{bb(qqq["net_gex_all_b"],3)}</td><td>{bb(ndx["net_gex_all_b"],3)}</td></tr>
      <tr><td class="l">Liquidity-scaled (% QQQ 20d ADV USD {qqq["adv"]["adv_usd_b"]:.2f}B)</td><td>{qqq["net_gex_all_pct_adv"]:+.1f}%</td><td>{ndx["net_gex_all_pct_adv"]:+.1f}%</td></tr>
      <tr><td class="l">Net GEX ≤90DTE</td><td>{bb(qqq["net_gex_le90_b"],3)}</td><td>{bb(ndx["net_gex_le90_b"],3)}</td></tr>
      <tr><td class="l">Gamma Flip (All-Expiry)</td><td>{f(qqq["flip_all"],1)}</td><td>{f(ndx["flip_all"])}</td></tr>
      <tr><td class="l">Call Wall / Put Wall</td><td>{f(qw["call_wall"])} / {f(qw["put_wall"])}</td><td>{f(nw["call_wall"])} / {f(nw["put_wall"])}</td></tr>
      <tr><td class="l">Next-expiry Net GEX</td><td>{bb(qqq["net_gex_0dte_b"],3)}B</td><td>{bb(ndx["net_gex_0dte_b"],3)}B</td></tr>
      <tr><td class="l">Next-expiry Flip</td><td>{f(qqq["flip_0dte"],1)}</td><td>{f(ndx["flip_0dte"])}</td></tr>
      <tr><td class="l">Next-expiry Call / Put Wall</td><td>{f(qz.get("call_wall"))} / {f(qz.get("put_wall"))}</td><td>{f(ndx["walls_0dte"].get("call_wall"))} / {f(ndx["walls_0dte"].get("put_wall"))}</td></tr>
    </table></div>
    <div style="margin-top:12px">{chart_qqq}</div>
    <div style="margin-top:12px">{chart_ndx}</div>
  </div>

  <div class="sec-head"><h2>Methodology &amp; Public-Data Caveats</h2></div>
  <div class="card"><ul class="bullets">
    <li><b>Dealer sign.</b> Naive OI convention: calls +, puts −; GEX = sign × OI × gamma × 100 × S² × 0.01 (USD per 1% move). Customer vs dealer side is unknown; multi-leg spreads are not netted.</li>
    <li><b>IV.</b> Black-Scholes IV solved with brentq from mid quotes, else last price; ITM failures via put-call parity; remainder via smile interpolation. Sticky-strike IV on the spot grid. SPX solved {spx["counts"]["contracts_solved"]:,} of {spx["counts"]["contracts_nonzero_oi"]:,} non-zero-OI contracts.</li>
    <li><b>Flips and ranges.</b> The gamma flip is the sticky-strike spot where net GEX crosses zero. Implied ranges use the horizon expiry ATM straddle and ATM IV (normal bands). Horizon for this snapshot: {spx["horizon_expiry"]}.</li>
    <li><b>Automation.</b> A weekday GitHub Actions job runs after the US cash close and again at 14:00 CET pre-market (Mon–Fri), rebuilds the published files in this folder, and commits only when <code>spx-gex/</code> changed. Research output, not investment advice.</li>
  </ul></div>

  <div class="sec-head"><h2>⚠️ Data status and sources: caveats</h2></div>
  <div class="caveat callout amber">
    <ul>
      <li><b>Options sources:</b> SPX {spx["chain"]["source"]}; NDX {ndx["chain"]["source"]}; QQQ {qqq["chain"]["source"]}. CBOE delayed quotes are tried first, with Yahoo Finance v7 as fallback. Generated {gen_cet.strftime("%d %b %Y %H:%M")} CET ({mode_lbl}).</li>
      <li><b>Open interest</b> reflects the {oi_note}'s OI. Delayed quotes can be stale outside US trading hours; NDX/QQQ quotes may lack bid/ask, in which case IV comes from last prices.</li>
      <li><b>Daily prices:</b> {res["daily_sources"]["spx"]}; SPY/QQQ volumes for the 20d dollar ADV. <b>Risk-free rate:</b> {dtb3_rate_text(res["dtb3"])}.</li>
      <li><b>Pre-market indication:</b> {ind_desc}. Futures quotes can be delayed.</li>
      <li><b>Assumptions:</b> dividend yield q = 1.25% SPX, 0.70% NDX, 0.55% QQQ. T = trading days from the valuation close / 252. Liquidity scaling uses SPY / QQQ 20d dollar ADV only.</li>
      <li><b>Naive OI dealer-sign</b> does not net spreads or boxes; magnitudes are not comparable to flow-based vendor GEX. NDX open interest is thin.</li>
      <li>Derived metrics are marked (d); switch odds are IV-implied; regime verdicts and trigger lines are opinion, not a recommendation. Public data only.</li>
      <li><b>Gamma history comparison:</b> SqueezeMetrics free daily DIX/GEX file (<a href="https://squeezemetrics.com/monitor/dix">squeezemetrics.com/monitor/dix</a>); only derived values (percentiles, multiple of the one-year median, next-day move statistics) are shown. If the file cannot be fetched, the last good reading is shown with its date.</li>
      <li><b>Probability cone:</b> risk-neutral, skew-adjusted ranges from each listed expiry: parity forward, out-of-the-money mid-price implied vols, one smooth SVI curve per expiry, Breeden-Litzenberger density; interpolated between expiries in total variance. Expiries failing the quality checks are left out. If the cone cannot be built, the last good cone is shown with its date. Option-implied, not a forecast.</li>
    </ul>
  </div>
</main>
<script>
(function(){{
  var root=document.documentElement;
  var btn=document.getElementById('themeBtn');
  try{{ var saved=localStorage.getItem('nowcast-theme'); if(saved) root.setAttribute('data-theme', saved); }}catch(e){{}}
  btn.addEventListener('click', function(){{
    var next=root.getAttribute('data-theme')==='dark'?'light':'dark';
    root.setAttribute('data-theme', next);
    try{{localStorage.setItem('nowcast-theme', next)}}catch(e){{}}
  }});
}})();
</script>
</body>
</html>"""
    return H


def near_top(allg, S0, positive):
    near = allg[(allg.index >= S0 * 0.93) & (allg.index <= S0 * 1.06)]
    return near.sort_values("net", ascending=not positive).head(5)




# ------------------------------------------------------------------ HTML-only additions (27 Dec 2026)
# The published /spx-gex/ page carries three additions that were applied to index.html only:
# the Regimes nav tab, the 1-Year SPX Option-Implied Tail Odds section, and the Strategy-Fund
# Strikes table plus its levels-map overlay. None of them has a data file or workflow in the repo.
# Each refresh therefore carries the blocks forward from the page already in the output folder,
# and falls back to the verified 28 Dec 2026 snapshot embedded below if a block is missing.
# The levels-map overlay is reused byte-for-byte while the freshly rendered levels map is the
# 26 Dec 2026 map the overlay was built on; if that map changes, the overlay is redrawn on the
# new map from the preserved fund strikes so the GEX levels stay current.

_SFS_CSS_B64 = (
    "PHN0eWxlPgouc2ZzLWNhcmR7bWFyZ2luLXRvcDoxMnB4fQouc2ZzLWNvdW50e2Rpc3BsYXk6aW5saW5lLWJsb2NrO2ZvbnQtc2l6"
    "ZToxMXB4O2ZvbnQtd2VpZ2h0OjcwMDtwYWRkaW5nOjJweCA4cHg7Ym9yZGVyLXJhZGl1czo5OTlweDtiYWNrZ3JvdW5kOiNlZGU5"
    "ZmU7Y29sb3I6IzZkMjhkOTttYXJnaW4tbGVmdDo2cHg7dmVydGljYWwtYWxpZ246bWlkZGxlfQp0YWJsZS5zZnMtdGFie3dpZHRo"
    "OjEwMCU7Ym9yZGVyLWNvbGxhcHNlOmNvbGxhcHNlO2ZvbnQtc2l6ZToxMnB4fQp0YWJsZS5zZnMtdGFiIHRoLHRhYmxlLnNmcy10"
    "YWIgdGR7cGFkZGluZzo2cHggNXB4O2JvcmRlci1ib3R0b206MXB4IHNvbGlkICNlMmU3ZWU7dGV4dC1hbGlnbjpyaWdodDt2ZXJ0"
    "aWNhbC1hbGlnbjp0b3A7d2hpdGUtc3BhY2U6bm93cmFwfQp0YWJsZS5zZnMtdGFiIHRoe3doaXRlLXNwYWNlOm5vcm1hbH0KdGFi"
    "bGUuc2ZzLXRhYiB0aC5sLHRhYmxlLnNmcy10YWIgdGQubHt0ZXh0LWFsaWduOmxlZnR9CnRhYmxlLnNmcy10YWIgdGQubDpsYXN0"
    "LWNoaWxke3doaXRlLXNwYWNlOm5vcm1hbDttaW4td2lkdGg6MTUwcHh9CnRhYmxlLnNmcy10YWIgdGQubDpudGgtY2hpbGQoOCl7"
    "d2hpdGUtc3BhY2U6bm9ybWFsO21pbi13aWR0aDo5MnB4fQpAbWVkaWEgKG1heC13aWR0aDo2NDBweCl7Ci5zZnMtY2FyZCAudGJs"
    "d3JhcHtvdmVyZmxvdy14OnZpc2libGV9CnRhYmxlLnNmcy10YWIsdGFibGUuc2ZzLXRhYiB0Ym9keSx0YWJsZS5zZnMtdGFiIHRy"
    "LHRhYmxlLnNmcy10YWIgdGR7ZGlzcGxheTpibG9jazt3aWR0aDphdXRvfQp0YWJsZS5zZnMtdGFiIHRoZWFke2Rpc3BsYXk6bm9u"
    "ZX0KdGFibGUuc2ZzLXRhYiB0cntib3JkZXI6MXB4IHNvbGlkICNlMmU3ZWU7Ym9yZGVyLXJhZGl1czoxMHB4O3BhZGRpbmc6NnB4"
    "IDhweDttYXJnaW46MCAwIDhweDtiYWNrZ3JvdW5kOiNmZmZ9CnRhYmxlLnNmcy10YWIgdGR7ZGlzcGxheTpmbGV4O2p1c3RpZnkt"
    "Y29udGVudDpzcGFjZS1iZXR3ZWVuO2dhcDoxMHB4O3RleHQtYWxpZ246cmlnaHQ7d2hpdGUtc3BhY2U6bm9ybWFsO2JvcmRlci1i"
    "b3R0b206MXB4IGRhc2hlZCAjZWVmMWY1O3BhZGRpbmc6NHB4IDJweH0KdGFibGUuc2ZzLXRhYiB0ZDpsYXN0LWNoaWxke2JvcmRl"
    "ci1ib3R0b206bm9uZX0KdGFibGUuc2ZzLXRhYiB0ZDo6YmVmb3Jle2NvbnRlbnQ6YXR0cihkYXRhLWxhYmVsKTtmb250LXdlaWdo"
    "dDo2MDA7Y29sb3I6IzU2NjU3Yzt0ZXh0LWFsaWduOmxlZnQ7ZmxleDowIDAgMzglfQp0YWJsZS5zZnMtdGFiIHRkIC5zZnMtc3Vi"
    "e2Rpc3BsYXk6YmxvY2t9CnRhYmxlLnNmcy10YWIgdGQgPiBzcGFuOm5vdCguc2ZzLXN1Yil7ZGlzcGxheTppbmxpbmUtYmxvY2t9"
    "CnRhYmxlLnNmcy10YWIgdGQubDpsYXN0LWNoaWxkLHRhYmxlLnNmcy10YWIgdGQubDpudGgtY2hpbGQoOCl7bWluLXdpZHRoOjB9"
    "Cn0KdGFibGUuc2ZzLXRhYiB0aHtmb250LXNpemU6MTAuNXB4O2NvbG9yOiM1NjY1N2M7YmFja2dyb3VuZDojZjlmYWZjfQouc2Zz"
    "LXN1YntkaXNwbGF5OmJsb2NrO2ZvbnQtc2l6ZToxMC41cHg7Y29sb3I6IzY0NzQ4Yjtmb250LXdlaWdodDo0MDA7d2hpdGUtc3Bh"
    "Y2U6bm9ybWFsfQouc2ZzLWlue2Rpc3BsYXk6aW5saW5lLWJsb2NrO2ZvbnQtc2l6ZToxMC41cHg7Zm9udC13ZWlnaHQ6NzAwO3Bh"
    "ZGRpbmc6MnB4IDdweDtib3JkZXItcmFkaXVzOjk5OXB4O2JhY2tncm91bmQ6I2VkZTlmZTtjb2xvcjojNmQyOGQ5fQouc2ZzLW91"
    "dHtkaXNwbGF5OmlubGluZS1ibG9jaztmb250LXNpemU6MTAuNXB4O2ZvbnQtd2VpZ2h0OjYwMDtwYWRkaW5nOjJweCA3cHg7Ym9y"
    "ZGVyLXJhZGl1czo5OTlweDtiYWNrZ3JvdW5kOiNmMWY1Zjk7Y29sb3I6IzY0NzQ4Yn0KdHIuc2ZzLXJvdy1pbiB0ZHtiYWNrZ3Jv"
    "dW5kOiNmYWY4ZmZ9Ci5zZnMtbm90ZXttYXJnaW46OHB4IDAgMDtmb250LXNpemU6MTEuNXB4fQouc2ZzLW5vd3JhcHt3aGl0ZS1z"
    "cGFjZTpub3dyYXB9Ci5zZnMtdmFse2Rpc3BsYXk6Y29udGVudHN9CkBtZWRpYSAobWF4LXdpZHRoOjY0MHB4KXsuc2ZzLXZhbHtk"
    "aXNwbGF5OmJsb2NrO2ZsZXg6MSAxIGF1dG87dGV4dC1hbGlnbjpyaWdodDttaW4td2lkdGg6MH0uc2ZzLXZhbCAuc2ZzLXN1Yntk"
    "aXNwbGF5OmJsb2NrfX0KPC9zdHlsZT4K"
)
_TAIL_B64 = (
    "PCEtLSB0YWlsLW9kZHMtMXk6c3RhcnQgLS0+CiAgPGRpdiBpZD0idGFpbC1vZGRzLTF5Ij4KICA8c3R5bGU+I3RhaWwtb2Rkcy0x"
    "eSAudG8tc3Zne2JhY2tncm91bmQ6I2ZmZn0jdGFpbC1vZGRzLTF5IHRyLnRvLWhsIHRke2JhY2tncm91bmQ6dmFyKC0tc3VyZmFj"
    "ZS0yKTtmb250LXdlaWdodDo2NTB9I3RhaWwtb2Rkcy0xeSAua3BpIC52e2NvbG9yOnZhcigtLW5hdnkpfSN0YWlsLW9kZHMtMXkg"
    "LnRvLW5vdGV7bWFyZ2luLXRvcDoxMnB4fSN0YWlsLW9kZHMtMXkgLnRvLWNoYXJ0e21hcmdpbi10b3A6MTRweH0jdGFpbC1vZGRz"
    "LTF5IC50Ymx3cmFwe21hcmdpbi10b3A6MTRweH0jdGFpbC1vZGRzLTF5IC50by1jYXJkc3tkaXNwbGF5Om5vbmV9I3RhaWwtb2Rk"
    "cy0xeSBzdHJvbmd7Zm9udC13ZWlnaHQ6NzAwfUBtZWRpYSAobWF4LXdpZHRoOjY0MHB4KXsjdGFpbC1vZGRzLTF5IC50Ymx3cmFw"
    "e2Rpc3BsYXk6bm9uZX0jdGFpbC1vZGRzLTF5IC50by1jYXJkc3tkaXNwbGF5OmdyaWQ7Z2FwOjhweDttYXJnaW4tdG9wOjE0cHh9"
    "I3RhaWwtb2Rkcy0xeSAudG8tY2FyZHtib3JkZXI6MXB4IHNvbGlkIHZhcigtLWJvcmRlcik7Ym9yZGVyLXJhZGl1czoxMHB4O3Bh"
    "ZGRpbmc6MTBweCAxMnB4O2JhY2tncm91bmQ6dmFyKC0tc3VyZmFjZS0yKX0jdGFpbC1vZGRzLTF5IC50by1jYXJkIGgze21hcmdp"
    "bjowIDAgNnB4O2ZvbnQtc2l6ZToxMy41cHh9I3RhaWwtb2Rkcy0xeSAudG8tY2FyZCBkbHtkaXNwbGF5OmdyaWQ7Z3JpZC10ZW1w"
    "bGF0ZS1jb2x1bW5zOm1pbm1heCgwLDFmcikgYXV0bztnYXA6MnB4IDEwcHg7bWFyZ2luOjA7Zm9udC1zaXplOjEyLjVweH0jdGFp"
    "bC1vZGRzLTF5IC50by1jYXJkIGR0e2NvbG9yOnZhcigtLXRleHQtMil9I3RhaWwtb2Rkcy0xeSAudG8tY2FyZCBkZHttYXJnaW46"
    "MDt0ZXh0LWFsaWduOnJpZ2h0O2ZvbnQtd2VpZ2h0OjYwMH19PC9zdHlsZT4KICA8ZGl2IGNsYXNzPSJzZWMtaGVhZCI+PGgyPjEt"
    "WWVhciBTUFggT3B0aW9uLUltcGxpZWQgVGFpbCBPZGRzPC9oMj48c3BhbiBjbGFzcz0iaGludCI+U1BYIDE3IERlYyAyMDI3IMK3"
    "IDI0IERlYyAyMDI2IGNsb3NlIDcsNDMwLjkzIMK3IChkKTwvc3Bhbj48L2Rpdj4KICA8ZGl2IGNsYXNzPSJjYXJkIj4KICAgIDxk"
    "aXYgY2xhc3M9ImtwaXMiPjxkaXYgY2xhc3M9ImtwaSI+PHNwYW4gY2xhc3M9ImwiPuKIkjMwJSBDcmFzaCAoNSwyMDApPC9zcGFu"
    "PjxzcGFuIGNsYXNzPSJ2Ij41LjYlPC9zcGFuPjxzcGFuIGNsYXNzPSJzIj50ZXJtaW5hbCBRIChyaXNrLW5ldXRyYWwpPGJyPn4x"
    "MS4xJSBvbmUtdG91Y2ggZXN0Ljxicj52cyAyLjQlIHJlYWwtd29ybGQgUCAoRVJQICs0JSk8YnI+MS4zNSUgaGlzdG9yaWNhbCAx"
    "WSwgMTk1MOKAkzIwMjY8L3NwYW4+PC9kaXY+PGRpdiBjbGFzcz0ia3BpIj48c3BhbiBjbGFzcz0ibCI+4oiSMjAlIEJlYXIgKDUs"
    "OTQ1KTwvc3Bhbj48c3BhbiBjbGFzcz0idiI+MTAuMiU8L3NwYW4+PHNwYW4gY2xhc3M9InMiPnRlcm1pbmFsIFEgKHJpc2stbmV1"
    "dHJhbCk8YnI+fjIwLjclIG9uZS10b3VjaCBlc3QuPGJyPnZzIDUuNCUgcmVhbC13b3JsZCBQIChFUlAgKzQlKTxicj4zLjclIGhp"
    "c3RvcmljYWwgMVksIDE5NTDigJMyMDI2PC9zcGFuPjwvZGl2PjxkaXYgY2xhc3M9ImtwaSI+PHNwYW4gY2xhc3M9ImwiPisxNyUg"
    "VXBzaWRlICg4LDcwMCk8L3NwYW4+PHNwYW4gY2xhc3M9InYiPjIyLjMlPC9zcGFuPjxzcGFuIGNsYXNzPSJzIj50ZXJtaW5hbCBR"
    "IChyaXNrLW5ldXRyYWwpPGJyPn40MC4yJSBvbmUtdG91Y2ggZXN0Ljxicj52cyAyNy42JSByZWFsLXdvcmxkIFAgKEVSUCArNCUp"
    "PGJyPjMwLjklIGhpc3RvcmljYWwgMVksIDE5NTDigJMyMDI2PC9zcGFuPjwvZGl2PjxkaXYgY2xhc3M9ImtwaSI+PHNwYW4gY2xh"
    "c3M9ImwiPisyNSUgUmlnaHQgVGFpbCAoOSwyODkpPC9zcGFuPjxzcGFuIGNsYXNzPSJ2Ij43LjQlPC9zcGFuPjxzcGFuIGNsYXNz"
    "PSJzIj50ZXJtaW5hbCBRIChyaXNrLW5ldXRyYWwpPGJyPn4xMy41JSBvbmUtdG91Y2ggZXN0Ljxicj52cyA5LjklIHJlYWwtd29y"
    "bGQgUCAoRVJQICs0JSk8YnI+MTUuNSUgaGlzdG9yaWNhbCAxWSwgMTk1MOKAkzIwMjY8L3NwYW4+PC9kaXY+PC9kaXY+CiAgICA8"
    "ZGl2IGNsYXNzPSJ0by1jaGFydCI+PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA3"
    "NjAgNDQwIiByb2xlPSJpbWciIGFyaWEtbGFiZWw9IlNQWCAxLXllYXIgdGVybWluYWwgcHJvYmFiaWxpdHkgZGVuc2l0eSBmb3Ig"
    "MTcgRGVjIDIwMjcsIHJpc2stbmV1dHJhbCBRIHZlcnN1cyByZWFsLXdvcmxkIFAgd2l0aCBFUlAgKzQlIiBjbGFzcz0iY2ctc3Zn"
    "IGNnLWQgdG8tc3ZnIj48cmVjdCB4PSIwIiB5PSIwIiB3aWR0aD0iNzYwIiBoZWlnaHQ9IjQ0MCIgZmlsbD0iI2ZmZmZmZiIvPjx0"
    "ZXh0IHg9IjU2IiB5PSIyMiIgZm9udC1zaXplPSIxNSIgZm9udC13ZWlnaHQ9IjcwMCIgZmlsbD0iIzBmMTcyYSI+U1BYIDEteWVh"
    "ciB0ZXJtaW5hbCBkZW5zaXR5LCAxNyBEZWMgMjAyNzwvdGV4dD48dGV4dCB4PSI1NiIgeT0iMzkiIGZvbnQtc2l6ZT0iMTEuNSIg"
    "ZmlsbD0iIzQ3NTU2OSI+MjQgRGVjIDIwMjYgY2xvc2UgNyw0MzAuOTMgwrcgcmlzay1uZXV0cmFsIFEgdnMgcmVhbC13b3JsZCBQ"
    "IChFUlAgKzQlKTwvdGV4dD48bGluZSB4MT0iNTYiIHgyPSI3OCIgeTE9IjU0IiB5Mj0iNTQiIHN0cm9rZT0iIzJmNWQ5ZSIgc3Ry"
    "b2tlLXdpZHRoPSIyLjYiLz48dGV4dCB4PSI4NCIgeT0iNTgiIGZvbnQtc2l6ZT0iMTEuNSIgZmlsbD0iIzMzNDE1NSI+Umlzay1u"
    "ZXV0cmFsIFE8L3RleHQ+PGxpbmUgeDE9IjIwNiIgeDI9IjIyOCIgeTE9IjU0IiB5Mj0iNTQiIHN0cm9rZT0iI2M0NTE0YyIgc3Ry"
    "b2tlLXdpZHRoPSIyLjYiLz48dGV4dCB4PSIyMzQiIHk9IjU4IiBmb250LXNpemU9IjExLjUiIGZpbGw9IiMzMzQxNTUiPlJlYWwt"
    "d29ybGQgUCAoRVJQICs0JSk8L3RleHQ+PGxpbmUgeDE9IjU2IiB4Mj0iNzMyIiB5MT0iMzE2LjQiIHkyPSIzMTYuNCIgc3Ryb2tl"
    "PSIjZThlY2YyIi8+PGxpbmUgeDE9IjU2IiB4Mj0iNzMyIiB5MT0iMjU0LjkiIHkyPSIyNTQuOSIgc3Ryb2tlPSIjZThlY2YyIi8+"
    "PGxpbmUgeDE9IjU2IiB4Mj0iNzMyIiB5MT0iMTkzLjMiIHkyPSIxOTMuMyIgc3Ryb2tlPSIjZThlY2YyIi8+PGxpbmUgeDE9IjU2"
    "IiB4Mj0iNzMyIiB5MT0iMTMxLjciIHkyPSIxMzEuNyIgc3Ryb2tlPSIjZThlY2YyIi8+PGxpbmUgeDE9IjU2IiB4Mj0iNzMyIiB5"
    "MT0iMzc4LjAiIHkyPSIzNzguMCIgc3Ryb2tlPSIjY2ZkN2UyIi8+PHRleHQgdHJhbnNmb3JtPSJ0cmFuc2xhdGUoMTQgMjQ1LjAp"
    "IHJvdGF0ZSgtOTApIiBmb250LXNpemU9IjExLjUiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZpbGw9IiM2NDc0OGIiPkRlbnNpdHk8"
    "L3RleHQ+PGxpbmUgeDE9Ijk1LjgiIHgyPSI5NS44IiB5MT0iMzc4LjAiIHkyPSIzODIuMCIgc3Ryb2tlPSIjY2ZkN2UyIi8+PHRl"
    "eHQgeD0iOTUuOCIgeT0iMzk2LjAiIGZvbnQtc2l6ZT0iMTEuNSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZmlsbD0iIzY0NzQ4YiI+"
    "NCwwMDA8L3RleHQ+PGxpbmUgeDE9IjE3NS4zIiB4Mj0iMTc1LjMiIHkxPSIzNzguMCIgeTI9IjM4Mi4wIiBzdHJva2U9IiNjZmQ3"
    "ZTIiLz48dGV4dCB4PSIxNzUuMyIgeT0iMzk2LjAiIGZvbnQtc2l6ZT0iMTEuNSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZmlsbD0i"
    "IzY0NzQ4YiI+NSwwMDA8L3RleHQ+PGxpbmUgeDE9IjI1NC44IiB4Mj0iMjU0LjgiIHkxPSIzNzguMCIgeTI9IjM4Mi4wIiBzdHJv"
    "a2U9IiNjZmQ3ZTIiLz48dGV4dCB4PSIyNTQuOCIgeT0iMzk2LjAiIGZvbnQtc2l6ZT0iMTEuNSIgdGV4dC1hbmNob3I9Im1pZGRs"
    "ZSIgZmlsbD0iIzY0NzQ4YiI+NiwwMDA8L3RleHQ+PGxpbmUgeDE9IjMzNC40IiB4Mj0iMzM0LjQiIHkxPSIzNzguMCIgeTI9IjM4"
    "Mi4wIiBzdHJva2U9IiNjZmQ3ZTIiLz48dGV4dCB4PSIzMzQuNCIgeT0iMzk2LjAiIGZvbnQtc2l6ZT0iMTEuNSIgdGV4dC1hbmNo"
    "b3I9Im1pZGRsZSIgZmlsbD0iIzY0NzQ4YiI+NywwMDA8L3RleHQ+PGxpbmUgeDE9IjQxMy45IiB4Mj0iNDEzLjkiIHkxPSIzNzgu"
    "MCIgeTI9IjM4Mi4wIiBzdHJva2U9IiNjZmQ3ZTIiLz48dGV4dCB4PSI0MTMuOSIgeT0iMzk2LjAiIGZvbnQtc2l6ZT0iMTEuNSIg"
    "dGV4dC1hbmNob3I9Im1pZGRsZSIgZmlsbD0iIzY0NzQ4YiI+OCwwMDA8L3RleHQ+PGxpbmUgeDE9IjQ5My40IiB4Mj0iNDkzLjQi"
    "IHkxPSIzNzguMCIgeTI9IjM4Mi4wIiBzdHJva2U9IiNjZmQ3ZTIiLz48dGV4dCB4PSI0OTMuNCIgeT0iMzk2LjAiIGZvbnQtc2l6"
    "ZT0iMTEuNSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZmlsbD0iIzY0NzQ4YiI+OSwwMDA8L3RleHQ+PGxpbmUgeDE9IjU3Mi45IiB4"
    "Mj0iNTcyLjkiIHkxPSIzNzguMCIgeTI9IjM4Mi4wIiBzdHJva2U9IiNjZmQ3ZTIiLz48dGV4dCB4PSI1NzIuOSIgeT0iMzk2LjAi"
    "IGZvbnQtc2l6ZT0iMTEuNSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZmlsbD0iIzY0NzQ4YiI+MTAsMDAwPC90ZXh0PjxsaW5lIHgx"
    "PSI2NTIuNSIgeDI9IjY1Mi41IiB5MT0iMzc4LjAiIHkyPSIzODIuMCIgc3Ryb2tlPSIjY2ZkN2UyIi8+PHRleHQgeD0iNjUyLjUi"
    "IHk9IjM5Ni4wIiBmb250LXNpemU9IjExLjUiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZpbGw9IiM2NDc0OGIiPjExLDAwMDwvdGV4"
    "dD48bGluZSB4MT0iNzMyLjAiIHgyPSI3MzIuMCIgeTE9IjM3OC4wIiB5Mj0iMzgyLjAiIHN0cm9rZT0iI2NmZDdlMiIvPjx0ZXh0"
    "IHg9IjczMi4wIiB5PSIzOTYuMCIgZm9udC1zaXplPSIxMS41IiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj4xMiww"
    "MDA8L3RleHQ+PHRleHQgeD0iMzk0LjAiIHk9IjQyOCIgZm9udC1zaXplPSIxMS41IiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBmaWxs"
    "PSIjNDc1NTY5Ij5TUFggbGV2ZWwgYXQgZXhwaXJ5LCAxNyBEZWMgMjAyNzwvdGV4dD48cGF0aCBkPSJNNTYuMCwzNzguMCBMNTYu"
    "MCwzNzMuNCBMNTkuMSwzNzMuMyBMNjIuMiwzNzMuMSBMNjUuMywzNzMuMCBMNjguNCwzNzIuOCBMNzEuNCwzNzIuNiBMNzQuNSwz"
    "NzIuNCBMNzcuNiwzNzIuMSBMODAuNywzNzEuOSBMODMuOCwzNzEuNiBMODYuOSwzNzEuNCBMOTAuMCwzNzEuMiBMOTMuMCwzNzEu"
    "MCBMOTYuMSwzNzAuOCBMOTkuMiwzNzAuNiBMMTAyLjMsMzcwLjMgTDEwNS40LDM3MC4xIEwxMDguNSwzNjkuOCBMMTExLjYsMzY5"
    "LjAgTDExNC42LDM3MC42IEwxMTcuNywzNjcuOSBMMTIwLjgsMzY2LjYgTDEyMy45LDM2OS45IEwxMjcuMCwzNjcuNCBMMTMwLjEs"
    "MzY2LjYgTDEzMy4yLDM2Ny4zIEwxMzYuMywzNjcuNyBMMTM5LjMsMzYzLjggTDE0Mi40LDM2NS4zIEwxNDUuNSwzNjUuNCBMMTQ4"
    "LjYsMzY0LjYgTDE1MS43LDM2NC4zIEwxNTQuOCwzNjMuOCBMMTU3LjksMzYzLjIgTDE2MS4wLDM2Mi41IEwxNjQuMCwzNjEuOSBM"
    "MTY3LjEsMzYxLjQgTDE3MC4yLDM2MC41IEwxNzMuMywzNjAuMSBMMTc2LjQsMzU5LjUgTDE3OS41LDM1OC44IEwxODIuNiwzNTgu"
    "NSBMMTg1LjYsMzU3LjggTDE4OC43LDM1Ny40IEwxOTEuOCwzNTYuNiBMMTk0LjksMzU1LjkgTDE5OC4wLDM1NS4wIEwyMDEuMSwz"
    "NTQuMyBMMjA0LjIsMzUzLjEgTDIwNy4zLDM1Mi41IEwyMTAuMywzNTEuNSBMMjEzLjQsMzUwLjYgTDIxNi41LDM1MC4wIEwyMTku"
    "NiwzNDkuNSBMMjIyLjcsMzQ4LjcgTDIyNS44LDM0OC4wIEwyMjguOSwzNDYuOCBMMjMxLjksMzQ1LjggTDIzNS4wLDM0NC43IEwy"
    "MzguMSwzNDMuMyBMMjQxLjIsMzQxLjggTDI0NC4zLDM0MC45IEwyNDcuNCwzMzkuOSBMMjUwLjUsMzM5LjEgTDI1My42LDMzOC4y"
    "IEwyNTYuNiwzMzcuNCBMMjU5LjcsMzM2LjAgTDI2Mi44LDMzNC4zIEwyNjUuOSwzMzIuOCBMMjY5LjAsMzMwLjkgTDI3Mi4xLDMy"
    "OS4zIEwyNzUuMiwzMjcuOCBMMjc4LjIsMzI2LjYgTDI4MS4zLDMyNS42IEwyODQuNCwzMjQuNCBMMjg3LjUsMzIzLjIgTDI5MC42"
    "LDMyMS40IEwyOTMuNywzMTkuMyBMMjk2LjgsMzE2LjkgTDI5OS45LDMxNC42IEwzMDIuOSwzMTMuMiBMMzA2LjAsMzExLjUgTDMw"
    "OS4xLDMxMC43IEwzMTIuMiwzMDkuNSBMMzE1LjMsMzA3LjggTDMxOC40LDMwNS42IEwzMjEuNSwzMDMuMCBMMzI0LjYsMjk5Ljkg"
    "TDMyNy42LDI5Ny45IEwzMzAuNywyOTYuMyBMMzMzLjgsMjk1LjEgTDMzNi45LDI5NC4yIEwzNDAuMCwyOTIuNSBMMzQzLjEsMjg5"
    "LjYgTDM0Ni4yLDI4Ni41IEwzNDkuMiwyODMuMSBMMzUyLjMsMjgwLjMgTDM1NS40LDI3OS4wIEwzNTguNSwyNzcuOSBMMzYxLjYs"
    "Mjc1LjggTDM2NC43LDI3Mi45IEwzNjcuOCwyNjguNCBMMzcwLjksMjYzLjcgTDM3My45LDI2MC4xIEwzNzcuMCwyNTcuNiBMMzgw"
    "LjEsMjU1LjcgTDM4My4yLDI1Mi4wIEwzODYuMywyNDYuNyBMMzg5LjQsMjM5LjggTDM5Mi41LDIzMy41IEwzOTUuNSwyMjkuMyBM"
    "Mzk4LjYsMjI1LjkgTDQwMS43LDIyMS40IEw0MDQuOCwyMTMuOCBMNDA3LjksMjA1LjEgTDQxMS4wLDE5Ny45IEw0MTQuMSwxOTMu"
    "MSBMNDE3LjIsMTg5LjkgTDQyMC4yLDE4NC4zIEw0MjMuMywxNzYuNCBMNDI2LjQsMTY5LjggTDQyOS41LDE2Ny45IEw0MzIuNiwx"
    "NzAuMiBMNDM1LjcsMTUwLjQgTDQzOC44LDE2OS41IEw0NDEuOCwxNjAuMCBMNDQ0LjksMTY2LjIgTDQ0OC4wLDE3Mi4zIEw0NTEu"
    "MSwxNzYuNyBMNDU0LjIsMTc5LjQgTDQ1Ny4zLDE4Mi41IEw0NjAuNCwxOTAuOCBMNDYzLjUsMTk4LjkgTDQ2Ni41LDIwNS4yIEw0"
    "NjkuNiwyMDguNCBMNDcyLjcsMjE0LjQgTDQ3NS44LDIyMy4xIEw0NzguOSwyMzAuNSBMNDgyLjAsMjM1LjIgTDQ4NS4xLDIzOS44"
    "IEw0ODguMSwyNDYuOCBMNDkxLjIsMjU0LjIgTDQ5NC4zLDI2MC45IEw0OTcuNCwyNjUuOSBMNTAwLjUsMjcwLjggTDUwMy42LDI3"
    "Ny4wIEw1MDYuNywyODMuOCBMNTA5LjgsMjkwLjMgTDUxMi44LDI5NS4wIEw1MTUuOSwyOTkuOCBMNTE5LjAsMzA1LjAgTDUyMi4x"
    "LDMxMC43IEw1MjUuMiwzMTYuMyBMNTI4LjMsMzIwLjQgTDUzMS40LDMyNC41IEw1MzQuNCwzMjguNCBMNTM3LjUsMzMyLjMgTDU0"
    "MC42LDMzNy4xIEw1NDMuNywzNDAuMyBMNTQ2LjgsMzQzLjIgTDU0OS45LDM0Ni4xIEw1NTMuMCwzNDkuMCBMNTU2LjEsMzUyLjAg"
    "TDU1OS4xLDM1NC4yIEw1NjIuMiwzNTYuMSBMNTY1LjMsMzU4LjAgTDU2OC40LDM1OS45IEw1NzEuNSwzNjEuOCBMNTc0LjYsMzYz"
    "LjMgTDU3Ny43LDM2NC41IEw1ODAuNywzNjUuNiBMNTgzLjgsMzY2LjcgTDU4Ni45LDM2Ny45IEw1OTAuMCwzNjguOCBMNTkzLjEs"
    "MzY5LjUgTDU5Ni4yLDM3MC4yIEw1OTkuMywzNzAuOSBMNjAyLjQsMzcxLjYgTDYwNS40LDM3Mi4yIEw2MDguNSwzNzIuNiBMNjEx"
    "LjYsMzczLjAgTDYxNC43LDM3My40IEw2MTcuOCwzNzMuNyBMNjIwLjksMzc0LjEgTDYyNC4wLDM3NC40IEw2MjcuMSwzNzQuNiBM"
    "NjMwLjEsMzc0LjkgTDYzMy4yLDM3NS4yIEw2MzYuMywzNzUuNCBMNjM5LjQsMzc1LjYgTDY0Mi41LDM3NS43IEw2NDUuNiwzNzUu"
    "OSBMNjQ4LjcsMzc2LjAgTDY1MS43LDM3Ni4yIEw2NTQuOCwzNzYuMyBMNjU3LjksMzc2LjQgTDY2MS4wLDM3Ni42IEw2NjQuMSwz"
    "NzYuNyBMNjY3LjIsMzc2LjggTDY3MC4zLDM3Ni45IEw2NzMuNCwzNzYuOSBMNjc2LjQsMzc3LjAgTDY3OS41LDM3Ny4wIEw2ODIu"
    "NiwzNzcuMSBMNjg1LjcsMzc3LjIgTDY4OC44LDM3Ny4yIEw2OTEuOSwzNzcuMyBMNjk1LjAsMzc3LjMgTDY5OC4wLDM3Ny40IEw3"
    "MDEuMSwzNzcuNCBMNzA0LjIsMzc3LjUgTDcwNy4zLDM3Ny41IEw3MTAuNCwzNzcuNiBMNzEzLjUsMzc3LjcgTDcxNi42LDM3Ny43"
    "IEw3MTkuNywzNzcuOCBMNzIyLjcsMzc3LjggTDcyNS44LDM3Ny45IEw3MjguOSwzNzcuOSBMNzMyLjAsMzc4LjAgTDczMi4wLDM3"
    "OC4wIFoiIGZpbGw9IiMyZjVkOWUiIGZpbGwtb3BhY2l0eT0iMC4xMCIvPjxwYXRoIGQ9Ik01Ni4wLDM3OC4wIEw1Ni4wLDM3Ni4z"
    "IEw1OS4xLDM3Ni4yIEw2Mi4yLDM3Ni4xIEw2NS4zLDM3Ni4xIEw2OC40LDM3Ni4wIEw3MS40LDM3NS45IEw3NC41LDM3NS43IEw3"
    "Ny42LDM3NS42IEw4MC43LDM3NS41IEw4My44LDM3NS4zIEw4Ni45LDM3NS4yIEw5MC4wLDM3NS4xIEw5My4wLDM3NS4wIEw5Ni4x"
    "LDM3NC44IEw5OS4yLDM3NC43IEwxMDIuMywzNzQuNiBMMTA1LjQsMzc0LjQgTDEwOC41LDM3NC4yIEwxMTEuNiwzNzMuOCBMMTE0"
    "LjYsMzc0LjUgTDExNy43LDM3My4yIEwxMjAuOCwzNzIuNSBMMTIzLjksMzc0LjAgTDEyNy4wLDM3Mi44IEwxMzAuMSwzNzIuMyBM"
    "MTMzLjIsMzcyLjYgTDEzNi4zLDM3Mi44IEwxMzkuMywzNzAuNyBMMTQyLjQsMzcxLjQgTDE0NS41LDM3MS40IEwxNDguNiwzNzAu"
    "OSBMMTUxLjcsMzcwLjYgTDE1NC44LDM3MC4zIEwxNTcuOSwzNjkuOSBMMTYxLjAsMzY5LjUgTDE2NC4wLDM2OS4wIEwxNjcuMSwz"
    "NjguNiBMMTcwLjIsMzY4LjEgTDE3My4zLDM2Ny43IEwxNzYuNCwzNjcuMiBMMTc5LjUsMzY2LjcgTDE4Mi42LDM2Ni40IEwxODUu"
    "NiwzNjYuMCBMMTg4LjcsMzY1LjYgTDE5MS44LDM2NS4wIEwxOTQuOSwzNjQuNCBMMTk4LjAsMzYzLjggTDIwMS4xLDM2My4yIEwy"
    "MDQuMiwzNjIuMyBMMjA3LjMsMzYxLjggTDIxMC4zLDM2MS4wIEwyMTMuNCwzNjAuMyBMMjE2LjUsMzU5LjcgTDIxOS42LDM1OS4y"
    "IEwyMjIuNywzNTguNSBMMjI1LjgsMzU3LjkgTDIyOC45LDM1Ni45IEwyMzEuOSwzNTYuMSBMMjM1LjAsMzU1LjEgTDIzOC4xLDM1"
    "My45IEwyNDEuMiwzNTIuNyBMMjQ0LjMsMzUxLjggTDI0Ny40LDM1MC45IEwyNTAuNSwzNTAuMSBMMjUzLjYsMzQ5LjIgTDI1Ni42"
    "LDM0OC40IEwyNTkuNywzNDcuMSBMMjYyLjgsMzQ1LjcgTDI2NS45LDM0NC4zIEwyNjkuMCwzNDIuNiBMMjcyLjEsMzQxLjEgTDI3"
    "NS4yLDMzOS42IEwyNzguMiwzMzguNCBMMjgxLjMsMzM3LjMgTDI4NC40LDMzNi4xIEwyODcuNSwzMzQuOSBMMjkwLjYsMzMzLjEg"
    "TDI5My43LDMzMS4xIEwyOTYuOCwzMjguOCBMMjk5LjksMzI2LjYgTDMwMi45LDMyNS4wIEwzMDYuMCwzMjMuMiBMMzA5LjEsMzIy"
    "LjIgTDMxMi4yLDMyMC44IEwzMTUuMywzMTguOSBMMzE4LjQsMzE2LjYgTDMyMS41LDMxMy45IEwzMjQuNiwzMTAuOSBMMzI3LjYs"
    "MzA4LjYgTDMzMC43LDMwNi44IEwzMzMuOCwzMDUuMyBMMzM2LjksMzA0LjAgTDM0MC4wLDMwMS45IEwzNDMuMSwyOTguOCBMMzQ2"
    "LjIsMjk1LjUgTDM0OS4yLDI5MS44IEwzNTIuMywyODguNyBMMzU1LjQsMjg2LjkgTDM1OC41LDI4NS4zIEwzNjEuNiwyODIuNyBM"
    "MzY0LjcsMjc5LjQgTDM2Ny44LDI3NC41IEwzNzAuOSwyNjkuMyBMMzczLjksMjY1LjIgTDM3Ny4wLDI2Mi4wIEwzODAuMSwyNTku"
    "NCBMMzgzLjIsMjU1LjAgTDM4Ni4zLDI0OS4xIEwzODkuNCwyNDEuNCBMMzkyLjUsMjM0LjMgTDM5NS41LDIyOS4yIEwzOTguNiwy"
    "MjQuOCBMNDAxLjcsMjE5LjMgTDQwNC44LDIxMC42IEw0MDcuOSwyMDAuNyBMNDExLjAsMTkyLjIgTDQxNC4xLDE4Ni4xIEw0MTcu"
    "MiwxODEuNSBMNDIwLjIsMTc0LjUgTDQyMy4zLDE2NC45IEw0MjYuNCwxNTYuNiBMNDI5LjUsMTUzLjMgTDQzMi42LDE1NC41IEw0"
    "MzUuNywxMzEuNyBMNDM4LjgsMTUxLjEgTDQ0MS44LDEzOS40IEw0NDQuOSwxNDQuOCBMNDQ4LjAsMTUwLjIgTDQ1MS4xLDE1My44"
    "IEw0NTQuMiwxNTUuNSBMNDU3LjMsMTU3LjggTDQ2MC40LDE2NS45IEw0NjMuNSwxNzQuMCBMNDY2LjUsMTgwLjAgTDQ2OS42LDE4"
    "Mi42IEw0NzIuNywxODguNSBMNDc1LjgsMTk3LjYgTDQ3OC45LDIwNS4zIEw0ODIuMCwyMDkuOCBMNDg1LjEsMjE0LjMgTDQ4OC4x"
    "LDIyMS44IEw0OTEuMiwyMjkuOSBMNDk0LjMsMjM3LjEgTDQ5Ny40LDI0Mi4zIEw1MDAuNSwyNDcuNiBMNTAzLjYsMjU0LjUgTDUw"
    "Ni43LDI2Mi4yIEw1MDkuOCwyNjkuNiBMNTEyLjgsMjc0LjkgTDUxNS45LDI4MC4zIEw1MTkuMCwyODYuNCBMNTIyLjEsMjkzLjAg"
    "TDUyNS4yLDI5OS43IEw1MjguMywzMDQuNiBMNTMxLjQsMzA5LjQgTDUzNC40LDMxNC4yIEw1MzcuNSwzMTguOSBMNTQwLjYsMzI0"
    "LjggTDU0My43LDMyOC43IEw1NDYuOCwzMzIuMyBMNTQ5LjksMzM1LjkgTDU1My4wLDMzOS42IEw1NTYuMSwzNDMuMyBMNTU5LjEs"
    "MzQ2LjEgTDU2Mi4yLDM0OC41IEw1NjUuMywzNTAuOSBMNTY4LjQsMzUzLjQgTDU3MS41LDM1NS45IEw1NzQuNiwzNTcuOCBMNTc3"
    "LjcsMzU5LjMgTDU4MC43LDM2MC44IEw1ODMuOCwzNjIuMyBMNTg2LjksMzYzLjggTDU5MC4wLDM2NS4xIEw1OTMuMSwzNjYuMCBM"
    "NTk2LjIsMzY2LjkgTDU5OS4zLDM2Ny44IEw2MDIuNCwzNjguOCBMNjA1LjQsMzY5LjYgTDYwOC41LDM3MC4yIEw2MTEuNiwzNzAu"
    "NyBMNjE0LjcsMzcxLjIgTDYxNy44LDM3MS44IEw2MjAuOSwzNzIuMyBMNjI0LjAsMzcyLjYgTDYyNy4xLDM3My4wIEw2MzAuMSwz"
    "NzMuNCBMNjMzLjIsMzczLjcgTDYzNi4zLDM3NC4xIEw2MzkuNCwzNzQuMyBMNjQyLjUsMzc0LjYgTDY0NS42LDM3NC44IEw2NDgu"
    "NywzNzUuMCBMNjUxLjcsMzc1LjIgTDY1NC44LDM3NS40IEw2NTcuOSwzNzUuNiBMNjYxLjAsMzc1LjcgTDY2NC4xLDM3NS45IEw2"
    "NjcuMiwzNzYuMSBMNjcwLjMsMzc2LjIgTDY3My40LDM3Ni4zIEw2NzYuNCwzNzYuNCBMNjc5LjUsMzc2LjUgTDY4Mi42LDM3Ni41"
    "IEw2ODUuNywzNzYuNiBMNjg4LjgsMzc2LjcgTDY5MS45LDM3Ni44IEw2OTUuMCwzNzYuOSBMNjk4LjAsMzc3LjAgTDcwMS4xLDM3"
    "Ny4xIEw3MDQuMiwzNzcuMiBMNzA3LjMsMzc3LjIgTDcxMC40LDM3Ny4zIEw3MTMuNSwzNzcuNCBMNzE2LjYsMzc3LjUgTDcxOS43"
    "LDM3Ny42IEw3MjIuNywzNzcuNyBMNzI1LjgsMzc3LjggTDcyOC45LDM3Ny45IEw3MzIuMCwzNzguMCBMNzMyLjAsMzc4LjAgWiIg"
    "ZmlsbD0iI2M0NTE0YyIgZmlsbC1vcGFjaXR5PSIwLjEwIi8+PHBvbHlsaW5lIHBvaW50cz0iNTYuMCwzNzMuNCA1OS4xLDM3My4z"
    "IDYyLjIsMzczLjEgNjUuMywzNzMuMCA2OC40LDM3Mi44IDcxLjQsMzcyLjYgNzQuNSwzNzIuNCA3Ny42LDM3Mi4xIDgwLjcsMzcx"
    "LjkgODMuOCwzNzEuNiA4Ni45LDM3MS40IDkwLjAsMzcxLjIgOTMuMCwzNzEuMCA5Ni4xLDM3MC44IDk5LjIsMzcwLjYgMTAyLjMs"
    "MzcwLjMgMTA1LjQsMzcwLjEgMTA4LjUsMzY5LjggMTExLjYsMzY5LjAgMTE0LjYsMzcwLjYgMTE3LjcsMzY3LjkgMTIwLjgsMzY2"
    "LjYgMTIzLjksMzY5LjkgMTI3LjAsMzY3LjQgMTMwLjEsMzY2LjYgMTMzLjIsMzY3LjMgMTM2LjMsMzY3LjcgMTM5LjMsMzYzLjgg"
    "MTQyLjQsMzY1LjMgMTQ1LjUsMzY1LjQgMTQ4LjYsMzY0LjYgMTUxLjcsMzY0LjMgMTU0LjgsMzYzLjggMTU3LjksMzYzLjIgMTYx"
    "LjAsMzYyLjUgMTY0LjAsMzYxLjkgMTY3LjEsMzYxLjQgMTcwLjIsMzYwLjUgMTczLjMsMzYwLjEgMTc2LjQsMzU5LjUgMTc5LjUs"
    "MzU4LjggMTgyLjYsMzU4LjUgMTg1LjYsMzU3LjggMTg4LjcsMzU3LjQgMTkxLjgsMzU2LjYgMTk0LjksMzU1LjkgMTk4LjAsMzU1"
    "LjAgMjAxLjEsMzU0LjMgMjA0LjIsMzUzLjEgMjA3LjMsMzUyLjUgMjEwLjMsMzUxLjUgMjEzLjQsMzUwLjYgMjE2LjUsMzUwLjAg"
    "MjE5LjYsMzQ5LjUgMjIyLjcsMzQ4LjcgMjI1LjgsMzQ4LjAgMjI4LjksMzQ2LjggMjMxLjksMzQ1LjggMjM1LjAsMzQ0LjcgMjM4"
    "LjEsMzQzLjMgMjQxLjIsMzQxLjggMjQ0LjMsMzQwLjkgMjQ3LjQsMzM5LjkgMjUwLjUsMzM5LjEgMjUzLjYsMzM4LjIgMjU2LjYs"
    "MzM3LjQgMjU5LjcsMzM2LjAgMjYyLjgsMzM0LjMgMjY1LjksMzMyLjggMjY5LjAsMzMwLjkgMjcyLjEsMzI5LjMgMjc1LjIsMzI3"
    "LjggMjc4LjIsMzI2LjYgMjgxLjMsMzI1LjYgMjg0LjQsMzI0LjQgMjg3LjUsMzIzLjIgMjkwLjYsMzIxLjQgMjkzLjcsMzE5LjMg"
    "Mjk2LjgsMzE2LjkgMjk5LjksMzE0LjYgMzAyLjksMzEzLjIgMzA2LjAsMzExLjUgMzA5LjEsMzEwLjcgMzEyLjIsMzA5LjUgMzE1"
    "LjMsMzA3LjggMzE4LjQsMzA1LjYgMzIxLjUsMzAzLjAgMzI0LjYsMjk5LjkgMzI3LjYsMjk3LjkgMzMwLjcsMjk2LjMgMzMzLjgs"
    "Mjk1LjEgMzM2LjksMjk0LjIgMzQwLjAsMjkyLjUgMzQzLjEsMjg5LjYgMzQ2LjIsMjg2LjUgMzQ5LjIsMjgzLjEgMzUyLjMsMjgw"
    "LjMgMzU1LjQsMjc5LjAgMzU4LjUsMjc3LjkgMzYxLjYsMjc1LjggMzY0LjcsMjcyLjkgMzY3LjgsMjY4LjQgMzcwLjksMjYzLjcg"
    "MzczLjksMjYwLjEgMzc3LjAsMjU3LjYgMzgwLjEsMjU1LjcgMzgzLjIsMjUyLjAgMzg2LjMsMjQ2LjcgMzg5LjQsMjM5LjggMzky"
    "LjUsMjMzLjUgMzk1LjUsMjI5LjMgMzk4LjYsMjI1LjkgNDAxLjcsMjIxLjQgNDA0LjgsMjEzLjggNDA3LjksMjA1LjEgNDExLjAs"
    "MTk3LjkgNDE0LjEsMTkzLjEgNDE3LjIsMTg5LjkgNDIwLjIsMTg0LjMgNDIzLjMsMTc2LjQgNDI2LjQsMTY5LjggNDI5LjUsMTY3"
    "LjkgNDMyLjYsMTcwLjIgNDM1LjcsMTUwLjQgNDM4LjgsMTY5LjUgNDQxLjgsMTYwLjAgNDQ0LjksMTY2LjIgNDQ4LjAsMTcyLjMg"
    "NDUxLjEsMTc2LjcgNDU0LjIsMTc5LjQgNDU3LjMsMTgyLjUgNDYwLjQsMTkwLjggNDYzLjUsMTk4LjkgNDY2LjUsMjA1LjIgNDY5"
    "LjYsMjA4LjQgNDcyLjcsMjE0LjQgNDc1LjgsMjIzLjEgNDc4LjksMjMwLjUgNDgyLjAsMjM1LjIgNDg1LjEsMjM5LjggNDg4LjEs"
    "MjQ2LjggNDkxLjIsMjU0LjIgNDk0LjMsMjYwLjkgNDk3LjQsMjY1LjkgNTAwLjUsMjcwLjggNTAzLjYsMjc3LjAgNTA2LjcsMjgz"
    "LjggNTA5LjgsMjkwLjMgNTEyLjgsMjk1LjAgNTE1LjksMjk5LjggNTE5LjAsMzA1LjAgNTIyLjEsMzEwLjcgNTI1LjIsMzE2LjMg"
    "NTI4LjMsMzIwLjQgNTMxLjQsMzI0LjUgNTM0LjQsMzI4LjQgNTM3LjUsMzMyLjMgNTQwLjYsMzM3LjEgNTQzLjcsMzQwLjMgNTQ2"
    "LjgsMzQzLjIgNTQ5LjksMzQ2LjEgNTUzLjAsMzQ5LjAgNTU2LjEsMzUyLjAgNTU5LjEsMzU0LjIgNTYyLjIsMzU2LjEgNTY1LjMs"
    "MzU4LjAgNTY4LjQsMzU5LjkgNTcxLjUsMzYxLjggNTc0LjYsMzYzLjMgNTc3LjcsMzY0LjUgNTgwLjcsMzY1LjYgNTgzLjgsMzY2"
    "LjcgNTg2LjksMzY3LjkgNTkwLjAsMzY4LjggNTkzLjEsMzY5LjUgNTk2LjIsMzcwLjIgNTk5LjMsMzcwLjkgNjAyLjQsMzcxLjYg"
    "NjA1LjQsMzcyLjIgNjA4LjUsMzcyLjYgNjExLjYsMzczLjAgNjE0LjcsMzczLjQgNjE3LjgsMzczLjcgNjIwLjksMzc0LjEgNjI0"
    "LjAsMzc0LjQgNjI3LjEsMzc0LjYgNjMwLjEsMzc0LjkgNjMzLjIsMzc1LjIgNjM2LjMsMzc1LjQgNjM5LjQsMzc1LjYgNjQyLjUs"
    "Mzc1LjcgNjQ1LjYsMzc1LjkgNjQ4LjcsMzc2LjAgNjUxLjcsMzc2LjIgNjU0LjgsMzc2LjMgNjU3LjksMzc2LjQgNjYxLjAsMzc2"
    "LjYgNjY0LjEsMzc2LjcgNjY3LjIsMzc2LjggNjcwLjMsMzc2LjkgNjczLjQsMzc2LjkgNjc2LjQsMzc3LjAgNjc5LjUsMzc3LjAg"
    "NjgyLjYsMzc3LjEgNjg1LjcsMzc3LjIgNjg4LjgsMzc3LjIgNjkxLjksMzc3LjMgNjk1LjAsMzc3LjMgNjk4LjAsMzc3LjQgNzAx"
    "LjEsMzc3LjQgNzA0LjIsMzc3LjUgNzA3LjMsMzc3LjUgNzEwLjQsMzc3LjYgNzEzLjUsMzc3LjcgNzE2LjYsMzc3LjcgNzE5Ljcs"
    "Mzc3LjggNzIyLjcsMzc3LjggNzI1LjgsMzc3LjkgNzI4LjksMzc3LjkgNzMyLjAsMzc4LjAiIGZpbGw9Im5vbmUiIHN0cm9rZT0i"
    "IzJmNWQ5ZSIgc3Ryb2tlLXdpZHRoPSIyLjIiIHN0cm9rZS1saW5lam9pbj0icm91bmQiLz48cG9seWxpbmUgcG9pbnRzPSI1Ni4w"
    "LDM3Ni4zIDU5LjEsMzc2LjIgNjIuMiwzNzYuMSA2NS4zLDM3Ni4xIDY4LjQsMzc2LjAgNzEuNCwzNzUuOSA3NC41LDM3NS43IDc3"
    "LjYsMzc1LjYgODAuNywzNzUuNSA4My44LDM3NS4zIDg2LjksMzc1LjIgOTAuMCwzNzUuMSA5My4wLDM3NS4wIDk2LjEsMzc0Ljgg"
    "OTkuMiwzNzQuNyAxMDIuMywzNzQuNiAxMDUuNCwzNzQuNCAxMDguNSwzNzQuMiAxMTEuNiwzNzMuOCAxMTQuNiwzNzQuNSAxMTcu"
    "NywzNzMuMiAxMjAuOCwzNzIuNSAxMjMuOSwzNzQuMCAxMjcuMCwzNzIuOCAxMzAuMSwzNzIuMyAxMzMuMiwzNzIuNiAxMzYuMywz"
    "NzIuOCAxMzkuMywzNzAuNyAxNDIuNCwzNzEuNCAxNDUuNSwzNzEuNCAxNDguNiwzNzAuOSAxNTEuNywzNzAuNiAxNTQuOCwzNzAu"
    "MyAxNTcuOSwzNjkuOSAxNjEuMCwzNjkuNSAxNjQuMCwzNjkuMCAxNjcuMSwzNjguNiAxNzAuMiwzNjguMSAxNzMuMywzNjcuNyAx"
    "NzYuNCwzNjcuMiAxNzkuNSwzNjYuNyAxODIuNiwzNjYuNCAxODUuNiwzNjYuMCAxODguNywzNjUuNiAxOTEuOCwzNjUuMCAxOTQu"
    "OSwzNjQuNCAxOTguMCwzNjMuOCAyMDEuMSwzNjMuMiAyMDQuMiwzNjIuMyAyMDcuMywzNjEuOCAyMTAuMywzNjEuMCAyMTMuNCwz"
    "NjAuMyAyMTYuNSwzNTkuNyAyMTkuNiwzNTkuMiAyMjIuNywzNTguNSAyMjUuOCwzNTcuOSAyMjguOSwzNTYuOSAyMzEuOSwzNTYu"
    "MSAyMzUuMCwzNTUuMSAyMzguMSwzNTMuOSAyNDEuMiwzNTIuNyAyNDQuMywzNTEuOCAyNDcuNCwzNTAuOSAyNTAuNSwzNTAuMSAy"
    "NTMuNiwzNDkuMiAyNTYuNiwzNDguNCAyNTkuNywzNDcuMSAyNjIuOCwzNDUuNyAyNjUuOSwzNDQuMyAyNjkuMCwzNDIuNiAyNzIu"
    "MSwzNDEuMSAyNzUuMiwzMzkuNiAyNzguMiwzMzguNCAyODEuMywzMzcuMyAyODQuNCwzMzYuMSAyODcuNSwzMzQuOSAyOTAuNiwz"
    "MzMuMSAyOTMuNywzMzEuMSAyOTYuOCwzMjguOCAyOTkuOSwzMjYuNiAzMDIuOSwzMjUuMCAzMDYuMCwzMjMuMiAzMDkuMSwzMjIu"
    "MiAzMTIuMiwzMjAuOCAzMTUuMywzMTguOSAzMTguNCwzMTYuNiAzMjEuNSwzMTMuOSAzMjQuNiwzMTAuOSAzMjcuNiwzMDguNiAz"
    "MzAuNywzMDYuOCAzMzMuOCwzMDUuMyAzMzYuOSwzMDQuMCAzNDAuMCwzMDEuOSAzNDMuMSwyOTguOCAzNDYuMiwyOTUuNSAzNDku"
    "MiwyOTEuOCAzNTIuMywyODguNyAzNTUuNCwyODYuOSAzNTguNSwyODUuMyAzNjEuNiwyODIuNyAzNjQuNywyNzkuNCAzNjcuOCwy"
    "NzQuNSAzNzAuOSwyNjkuMyAzNzMuOSwyNjUuMiAzNzcuMCwyNjIuMCAzODAuMSwyNTkuNCAzODMuMiwyNTUuMCAzODYuMywyNDku"
    "MSAzODkuNCwyNDEuNCAzOTIuNSwyMzQuMyAzOTUuNSwyMjkuMiAzOTguNiwyMjQuOCA0MDEuNywyMTkuMyA0MDQuOCwyMTAuNiA0"
    "MDcuOSwyMDAuNyA0MTEuMCwxOTIuMiA0MTQuMSwxODYuMSA0MTcuMiwxODEuNSA0MjAuMiwxNzQuNSA0MjMuMywxNjQuOSA0MjYu"
    "NCwxNTYuNiA0MjkuNSwxNTMuMyA0MzIuNiwxNTQuNSA0MzUuNywxMzEuNyA0MzguOCwxNTEuMSA0NDEuOCwxMzkuNCA0NDQuOSwx"
    "NDQuOCA0NDguMCwxNTAuMiA0NTEuMSwxNTMuOCA0NTQuMiwxNTUuNSA0NTcuMywxNTcuOCA0NjAuNCwxNjUuOSA0NjMuNSwxNzQu"
    "MCA0NjYuNSwxODAuMCA0NjkuNiwxODIuNiA0NzIuNywxODguNSA0NzUuOCwxOTcuNiA0NzguOSwyMDUuMyA0ODIuMCwyMDkuOCA0"
    "ODUuMSwyMTQuMyA0ODguMSwyMjEuOCA0OTEuMiwyMjkuOSA0OTQuMywyMzcuMSA0OTcuNCwyNDIuMyA1MDAuNSwyNDcuNiA1MDMu"
    "NiwyNTQuNSA1MDYuNywyNjIuMiA1MDkuOCwyNjkuNiA1MTIuOCwyNzQuOSA1MTUuOSwyODAuMyA1MTkuMCwyODYuNCA1MjIuMSwy"
    "OTMuMCA1MjUuMiwyOTkuNyA1MjguMywzMDQuNiA1MzEuNCwzMDkuNCA1MzQuNCwzMTQuMiA1MzcuNSwzMTguOSA1NDAuNiwzMjQu"
    "OCA1NDMuNywzMjguNyA1NDYuOCwzMzIuMyA1NDkuOSwzMzUuOSA1NTMuMCwzMzkuNiA1NTYuMSwzNDMuMyA1NTkuMSwzNDYuMSA1"
    "NjIuMiwzNDguNSA1NjUuMywzNTAuOSA1NjguNCwzNTMuNCA1NzEuNSwzNTUuOSA1NzQuNiwzNTcuOCA1NzcuNywzNTkuMyA1ODAu"
    "NywzNjAuOCA1ODMuOCwzNjIuMyA1ODYuOSwzNjMuOCA1OTAuMCwzNjUuMSA1OTMuMSwzNjYuMCA1OTYuMiwzNjYuOSA1OTkuMywz"
    "NjcuOCA2MDIuNCwzNjguOCA2MDUuNCwzNjkuNiA2MDguNSwzNzAuMiA2MTEuNiwzNzAuNyA2MTQuNywzNzEuMiA2MTcuOCwzNzEu"
    "OCA2MjAuOSwzNzIuMyA2MjQuMCwzNzIuNiA2MjcuMSwzNzMuMCA2MzAuMSwzNzMuNCA2MzMuMiwzNzMuNyA2MzYuMywzNzQuMSA2"
    "MzkuNCwzNzQuMyA2NDIuNSwzNzQuNiA2NDUuNiwzNzQuOCA2NDguNywzNzUuMCA2NTEuNywzNzUuMiA2NTQuOCwzNzUuNCA2NTcu"
    "OSwzNzUuNiA2NjEuMCwzNzUuNyA2NjQuMSwzNzUuOSA2NjcuMiwzNzYuMSA2NzAuMywzNzYuMiA2NzMuNCwzNzYuMyA2NzYuNCwz"
    "NzYuNCA2NzkuNSwzNzYuNSA2ODIuNiwzNzYuNSA2ODUuNywzNzYuNiA2ODguOCwzNzYuNyA2OTEuOSwzNzYuOCA2OTUuMCwzNzYu"
    "OSA2OTguMCwzNzcuMCA3MDEuMSwzNzcuMSA3MDQuMiwzNzcuMiA3MDcuMywzNzcuMiA3MTAuNCwzNzcuMyA3MTMuNSwzNzcuNCA3"
    "MTYuNiwzNzcuNSA3MTkuNywzNzcuNiA3MjIuNywzNzcuNyA3MjUuOCwzNzcuOCA3MjguOSwzNzcuOSA3MzIuMCwzNzguMCIgZmls"
    "bD0ibm9uZSIgc3Ryb2tlPSIjYzQ1MTRjIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIvPjxsaW5l"
    "IHgxPSIxOTEuMiIgeDI9IjE5MS4yIiB5MT0iMTEyIiB5Mj0iMzc4LjAiIHN0cm9rZT0iIzdjM2FlZCIgc3Ryb2tlLXdpZHRoPSIx"
    "LjMiIHN0cm9rZS1kYXNoYXJyYXk9IjUsNCIvPjx0ZXh0IHg9IjE5MS4yIiB5PSIxMDQuMCIgZm9udC1zaXplPSIxMS41IiBmb250"
    "LXdlaWdodD0iNzAwIiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBmaWxsPSIjN2MzYWVkIiBzdHJva2U9IiNmZmYiIHN0cm9rZS13aWR0"
    "aD0iMyIgcGFpbnQtb3JkZXI9InN0cm9rZSI+NSwyMDAgKOKIkjMwJSk8L3RleHQ+PGxpbmUgeDE9IjM2OC42IiB4Mj0iMzY4LjYi"
    "IHkxPSIxMTIiIHkyPSIzNzguMCIgc3Ryb2tlPSIjMGYxNzJhIiBzdHJva2Utd2lkdGg9IjEuMyIgc3Ryb2tlLWRhc2hhcnJheT0i"
    "NSw0Ii8+PHRleHQgeD0iMzY4LjYiIHk9IjEwNC4wIiBmb250LXNpemU9IjExLjUiIGZvbnQtd2VpZ2h0PSI3MDAiIHRleHQtYW5j"
    "aG9yPSJtaWRkbGUiIGZpbGw9IiMwZjE3MmEiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIzIiBwYWludC1vcmRlcj0ic3Ry"
    "b2tlIj5TcG90IDcsNDMxPC90ZXh0PjxsaW5lIHgxPSIzOTIuNSIgeDI9IjM5Mi41IiB5MT0iMTEyIiB5Mj0iMzc4LjAiIHN0cm9r"
    "ZT0iIzJlOGI1YSIgc3Ryb2tlLXdpZHRoPSIxLjMiIHN0cm9rZS1kYXNoYXJyYXk9IjUsNCIvPjx0ZXh0IHg9IjM5Mi41IiB5PSI4"
    "OC4wIiBmb250LXNpemU9IjExLjUiIGZvbnQtd2VpZ2h0PSI3MDAiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZpbGw9IiMyZThiNWEi"
    "IHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIzIiBwYWludC1vcmRlcj0ic3Ryb2tlIj5Gd2QgNyw3MzI8L3RleHQ+PGxpbmUg"
    "eDE9IjQ2OS42IiB4Mj0iNDY5LjYiIHkxPSIxMTIiIHkyPSIzNzguMCIgc3Ryb2tlPSIjYTk3NDFhIiBzdHJva2Utd2lkdGg9IjEu"
    "MyIgc3Ryb2tlLWRhc2hhcnJheT0iNSw0Ii8+PHRleHQgeD0iNDY5LjYiIHk9IjEwNC4wIiBmb250LXNpemU9IjExLjUiIGZvbnQt"
    "d2VpZ2h0PSI3MDAiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZpbGw9IiNhOTc0MWEiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRo"
    "PSIzIiBwYWludC1vcmRlcj0ic3Ryb2tlIj44LDcwMCAoKzE3JSk8L3RleHQ+PC9zdmc+PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53"
    "My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAzODAgNDcwIiByb2xlPSJpbWciIGFyaWEtbGFiZWw9IlNQWCAxLXllYXIgdGVy"
    "bWluYWwgcHJvYmFiaWxpdHkgZGVuc2l0eSBmb3IgMTcgRGVjIDIwMjcsIHJpc2stbmV1dHJhbCBRIHZlcnN1cyByZWFsLXdvcmxk"
    "IFAgd2l0aCBFUlAgKzQlIiBjbGFzcz0iY2ctc3ZnIGNnLW0gdG8tc3ZnIj48cmVjdCB4PSIwIiB5PSIwIiB3aWR0aD0iMzgwIiBo"
    "ZWlnaHQ9IjQ3MCIgZmlsbD0iI2ZmZmZmZiIvPjx0ZXh0IHg9IjQyIiB5PSIyMiIgZm9udC1zaXplPSIxNCIgZm9udC13ZWlnaHQ9"
    "IjcwMCIgZmlsbD0iIzBmMTcyYSI+U1BYIDEteWVhciB0ZXJtaW5hbCBkZW5zaXR5LCAxNyBEZWMgMjAyNzwvdGV4dD48dGV4dCB4"
    "PSI0MiIgeT0iNDAiIGZvbnQtc2l6ZT0iMTEiIGZpbGw9IiM0NzU1NjkiPjI0IERlYyAyMDI2IGNsb3NlIDcsNDMwLjkzPC90ZXh0"
    "Pjx0ZXh0IHg9IjQyIiB5PSI1NSIgZm9udC1zaXplPSIxMSIgZmlsbD0iIzQ3NTU2OSI+Umlzay1uZXV0cmFsIFEgdnMgcmVhbC13"
    "b3JsZCBQIChFUlAgKzQlKTwvdGV4dD48bGluZSB4MT0iNDIiIHgyPSI2NCIgeTE9IjcwIiB5Mj0iNzAiIHN0cm9rZT0iIzJmNWQ5"
    "ZSIgc3Ryb2tlLXdpZHRoPSIyLjYiLz48dGV4dCB4PSI3MCIgeT0iNzQiIGZvbnQtc2l6ZT0iMTEiIGZpbGw9IiMzMzQxNTUiPlJp"
    "c2stbmV1dHJhbCBRPC90ZXh0PjxsaW5lIHgxPSIxNzAiIHgyPSIxOTIiIHkxPSI3MCIgeTI9IjcwIiBzdHJva2U9IiNjNDUxNGMi"
    "IHN0cm9rZS13aWR0aD0iMi42Ii8+PHRleHQgeD0iMTk4IiB5PSI3NCIgZm9udC1zaXplPSIxMSIgZmlsbD0iIzMzNDE1NSI+UmVh"
    "bC13b3JsZCBQIChFUlAgKzQlKTwvdGV4dD48bGluZSB4MT0iNDIiIHgyPSIzNTIiIHkxPSIzNDguMyIgeTI9IjM0OC4zIiBzdHJv"
    "a2U9IiNlOGVjZjIiLz48bGluZSB4MT0iNDIiIHgyPSIzNTIiIHkxPSIyODguNiIgeTI9IjI4OC42IiBzdHJva2U9IiNlOGVjZjIi"
    "Lz48bGluZSB4MT0iNDIiIHgyPSIzNTIiIHkxPSIyMjguOCIgeTI9IjIyOC44IiBzdHJva2U9IiNlOGVjZjIiLz48bGluZSB4MT0i"
    "NDIiIHgyPSIzNTIiIHkxPSIxNjkuMSIgeTI9IjE2OS4xIiBzdHJva2U9IiNlOGVjZjIiLz48bGluZSB4MT0iNDIiIHgyPSIzNTIi"
    "IHkxPSI0MDguMCIgeTI9IjQwOC4wIiBzdHJva2U9IiNjZmQ3ZTIiLz48dGV4dCB0cmFuc2Zvcm09InRyYW5zbGF0ZSgxNCAyNzku"
    "MCkgcm90YXRlKC05MCkiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZpbGw9IiM2NDc0OGIiPkRlbnNpdHk8"
    "L3RleHQ+PGxpbmUgeDE9IjYwLjIiIHgyPSI2MC4yIiB5MT0iNDA4LjAiIHkyPSI0MTIuMCIgc3Ryb2tlPSIjY2ZkN2UyIi8+PHRl"
    "eHQgeD0iNjAuMiIgeT0iNDI2LjAiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJtaWRkbGUiIGZpbGw9IiM2NDc0OGIiPjQs"
    "MDAwPC90ZXh0PjxsaW5lIHgxPSIxMzMuMiIgeDI9IjEzMy4yIiB5MT0iNDA4LjAiIHkyPSI0MTIuMCIgc3Ryb2tlPSIjY2ZkN2Uy"
    "Ii8+PHRleHQgeD0iMTMzLjIiIHk9IjQyNi4wIiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBmaWxsPSIjNjQ3"
    "NDhiIj42LDAwMDwvdGV4dD48bGluZSB4MT0iMjA2LjEiIHgyPSIyMDYuMSIgeTE9IjQwOC4wIiB5Mj0iNDEyLjAiIHN0cm9rZT0i"
    "I2NmZDdlMiIvPjx0ZXh0IHg9IjIwNi4xIiB5PSI0MjYuMCIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZmls"
    "bD0iIzY0NzQ4YiI+OCwwMDA8L3RleHQ+PGxpbmUgeDE9IjI3OS4xIiB4Mj0iMjc5LjEiIHkxPSI0MDguMCIgeTI9IjQxMi4wIiBz"
    "dHJva2U9IiNjZmQ3ZTIiLz48dGV4dCB4PSIyNzkuMSIgeT0iNDI2LjAiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJtaWRk"
    "bGUiIGZpbGw9IiM2NDc0OGIiPjEwLDAwMDwvdGV4dD48bGluZSB4MT0iMzUyLjAiIHgyPSIzNTIuMCIgeTE9IjQwOC4wIiB5Mj0i"
    "NDEyLjAiIHN0cm9rZT0iI2NmZDdlMiIvPjx0ZXh0IHg9IjM1Mi4wIiB5PSI0MjYuMCIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNo"
    "b3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+MTIsMDAwPC90ZXh0Pjx0ZXh0IHg9IjE5Ny4wIiB5PSI0NTgiIGZvbnQtc2l6ZT0iMTEi"
    "IHRleHQtYW5jaG9yPSJtaWRkbGUiIGZpbGw9IiM0NzU1NjkiPlNQWCBsZXZlbCBhdCBleHBpcnksIDE3IERlYyAyMDI3PC90ZXh0"
    "PjxwYXRoIGQ9Ik00Mi4wLDQwOC4wIEw0Mi4wLDQwMy41IEw0My40LDQwMy40IEw0NC44LDQwMy4zIEw0Ni4yLDQwMy4xIEw0Ny43"
    "LDQwMy4wIEw0OS4xLDQwMi44IEw1MC41LDQwMi42IEw1MS45LDQwMi4zIEw1My4zLDQwMi4xIEw1NC43LDQwMS44IEw1Ni4yLDQw"
    "MS42IEw1Ny42LDQwMS40IEw1OS4wLDQwMS4yIEw2MC40LDQwMS4wIEw2MS44LDQwMC44IEw2My4yLDQwMC42IEw2NC43LDQwMC40"
    "IEw2Ni4xLDQwMC4wIEw2Ny41LDM5OS4yIEw2OC45LDQwMC45IEw3MC4zLDM5OC4yIEw3MS43LDM5Ni45IEw3My4xLDQwMC4xIEw3"
    "NC42LDM5Ny43IEw3Ni4wLDM5Ni45IEw3Ny40LDM5Ny42IEw3OC44LDM5OC4wIEw4MC4yLDM5NC4zIEw4MS42LDM5NS43IEw4My4x"
    "LDM5NS43IEw4NC41LDM5NS4wIEw4NS45LDM5NC43IEw4Ny4zLDM5NC4yIEw4OC43LDM5My42IEw5MC4xLDM5My4wIEw5MS41LDM5"
    "Mi40IEw5My4wLDM5MS45IEw5NC40LDM5MS4wIEw5NS44LDM5MC42IEw5Ny4yLDM5MC4wIEw5OC42LDM4OS4zIEwxMDAuMCwzODku"
    "MCBMMTAxLjUsMzg4LjQgTDEwMi45LDM4OC4wIEwxMDQuMywzODcuMiBMMTA1LjcsMzg2LjUgTDEwNy4xLDM4NS43IEwxMDguNSwz"
    "ODUuMCBMMTA5LjksMzgzLjggTDExMS40LDM4My4yIEwxMTIuOCwzODIuMyBMMTE0LjIsMzgxLjQgTDExNS42LDM4MC45IEwxMTcu"
    "MCwzODAuNCBMMTE4LjQsMzc5LjYgTDExOS45LDM3OC45IEwxMjEuMywzNzcuOCBMMTIyLjcsMzc2LjggTDEyNC4xLDM3NS43IEwx"
    "MjUuNSwzNzQuMyBMMTI2LjksMzcyLjkgTDEyOC4zLDM3Mi4wIEwxMjkuOCwzNzEuMCBMMTMxLjIsMzcwLjIgTDEzMi42LDM2OS40"
    "IEwxMzQuMCwzNjguNyBMMTM1LjQsMzY3LjIgTDEzNi44LDM2NS42IEwxMzguMywzNjQuMiBMMTM5LjcsMzYyLjMgTDE0MS4xLDM2"
    "MC43IEwxNDIuNSwzNTkuMyBMMTQzLjksMzU4LjEgTDE0NS4zLDM1Ny4yIEwxNDYuOCwzNTYuMCBMMTQ4LjIsMzU0LjkgTDE0OS42"
    "LDM1My4xIEwxNTEuMCwzNTEuMCBMMTUyLjQsMzQ4LjcgTDE1My44LDM0Ni41IEwxNTUuMiwzNDUuMSBMMTU2LjcsMzQzLjUgTDE1"
    "OC4xLDM0Mi43IEwxNTkuNSwzNDEuNiBMMTYwLjksMzM5LjkgTDE2Mi4zLDMzNy44IEwxNjMuNywzMzUuMiBMMTY1LjIsMzMyLjMg"
    "TDE2Ni42LDMzMC4zIEwxNjguMCwzMjguOCBMMTY5LjQsMzI3LjYgTDE3MC44LDMyNi43IEwxNzIuMiwzMjUuMSBMMTczLjYsMzIy"
    "LjMgTDE3NS4xLDMxOS4zIEwxNzYuNSwzMTYuMCBMMTc3LjksMzEzLjMgTDE3OS4zLDMxMi4wIEwxODAuNywzMTAuOSBMMTgyLjEs"
    "MzA4LjkgTDE4My42LDMwNi4xIEwxODUuMCwzMDEuNyBMMTg2LjQsMjk3LjEgTDE4Ny44LDI5My43IEwxODkuMiwyOTEuMiBMMTkw"
    "LjYsMjg5LjQgTDE5Mi4wLDI4NS44IEwxOTMuNSwyODAuNyBMMTk0LjksMjc0LjAgTDE5Ni4zLDI2Ny45IEwxOTcuNywyNjMuNyBM"
    "MTk5LjEsMjYwLjUgTDIwMC41LDI1Ni4xIEwyMDIuMCwyNDguNyBMMjAzLjQsMjQwLjMgTDIwNC44LDIzMy4zIEwyMDYuMiwyMjgu"
    "NiBMMjA3LjYsMjI1LjUgTDIwOS4wLDIyMC4xIEwyMTAuNCwyMTIuNCBMMjExLjksMjA2LjAgTDIxMy4zLDIwNC4yIEwyMTQuNywy"
    "MDYuNSBMMjE2LjEsMTg3LjIgTDIxNy41LDIwNS44IEwyMTguOSwxOTYuNiBMMjIwLjQsMjAyLjYgTDIyMS44LDIwOC41IEwyMjMu"
    "MiwyMTIuOCBMMjI0LjYsMjE1LjQgTDIyNi4wLDIxOC40IEwyMjcuNCwyMjYuNCBMMjI4LjgsMjM0LjMgTDIzMC4zLDI0MC40IEwy"
    "MzEuNywyNDMuNSBMMjMzLjEsMjQ5LjMgTDIzNC41LDI1Ny44IEwyMzUuOSwyNjUuMCBMMjM3LjMsMjY5LjUgTDIzOC44LDI3My45"
    "IEwyNDAuMiwyODAuOCBMMjQxLjYsMjg4LjAgTDI0My4wLDI5NC41IEwyNDQuNCwyOTkuMiBMMjQ1LjgsMzA0LjAgTDI0Ny4zLDMx"
    "MC4xIEwyNDguNywzMTYuNiBMMjUwLjEsMzIyLjkgTDI1MS41LDMyNy41IEwyNTIuOSwzMzIuMSBMMjU0LjMsMzM3LjIgTDI1NS43"
    "LDM0Mi43IEwyNTcuMiwzNDguMSBMMjU4LjYsMzUyLjEgTDI2MC4wLDM1Ni4xIEwyNjEuNCwzNTkuOSBMMjYyLjgsMzYzLjcgTDI2"
    "NC4yLDM2OC4zIEwyNjUuNywzNzEuNCBMMjY3LjEsMzc0LjMgTDI2OC41LDM3Ny4xIEwyNjkuOSwzNzkuOSBMMjcxLjMsMzgyLjcg"
    "TDI3Mi43LDM4NC45IEwyNzQuMSwzODYuNyBMMjc1LjYsMzg4LjYgTDI3Ny4wLDM5MC41IEwyNzguNCwzOTIuMyBMMjc5LjgsMzkz"
    "LjggTDI4MS4yLDM5NC45IEwyODIuNiwzOTYuMCBMMjg0LjEsMzk3LjEgTDI4NS41LDM5OC4yIEwyODYuOSwzOTkuMSBMMjg4LjMs"
    "Mzk5LjggTDI4OS43LDQwMC40IEwyOTEuMSw0MDEuMSBMMjkyLjUsNDAxLjggTDI5NC4wLDQwMi40IEwyOTUuNCw0MDIuNyBMMjk2"
    "LjgsNDAzLjEgTDI5OC4yLDQwMy41IEwyOTkuNiw0MDMuOSBMMzAxLjAsNDA0LjIgTDMwMi41LDQwNC41IEwzMDMuOSw0MDQuNyBM"
    "MzA1LjMsNDA1LjAgTDMwNi43LDQwNS4yIEwzMDguMSw0MDUuNSBMMzA5LjUsNDA1LjcgTDMxMS4wLDQwNS44IEwzMTIuNCw0MDUu"
    "OSBMMzEzLjgsNDA2LjEgTDMxNS4yLDQwNi4yIEwzMTYuNiw0MDYuNCBMMzE4LjAsNDA2LjUgTDMxOS40LDQwNi42IEwzMjAuOSw0"
    "MDYuNyBMMzIyLjMsNDA2LjggTDMyMy43LDQwNi45IEwzMjUuMSw0MDcuMCBMMzI2LjUsNDA3LjAgTDMyNy45LDQwNy4xIEwzMjku"
    "NCw0MDcuMSBMMzMwLjgsNDA3LjIgTDMzMi4yLDQwNy4yIEwzMzMuNiw0MDcuMyBMMzM1LjAsNDA3LjMgTDMzNi40LDQwNy40IEwz"
    "MzcuOCw0MDcuNCBMMzM5LjMsNDA3LjUgTDM0MC43LDQwNy42IEwzNDIuMSw0MDcuNiBMMzQzLjUsNDA3LjcgTDM0NC45LDQwNy43"
    "IEwzNDYuMyw0MDcuOCBMMzQ3LjgsNDA3LjggTDM0OS4yLDQwNy45IEwzNTAuNiw0MDcuOSBMMzUyLjAsNDA4LjAgTDM1Mi4wLDQw"
    "OC4wIFoiIGZpbGw9IiMyZjVkOWUiIGZpbGwtb3BhY2l0eT0iMC4xMCIvPjxwYXRoIGQ9Ik00Mi4wLDQwOC4wIEw0Mi4wLDQwNi4z"
    "IEw0My40LDQwNi4zIEw0NC44LDQwNi4yIEw0Ni4yLDQwNi4xIEw0Ny43LDQwNi4wIEw0OS4xLDQwNS45IEw1MC41LDQwNS44IEw1"
    "MS45LDQwNS43IEw1My4zLDQwNS42IEw1NC43LDQwNS40IEw1Ni4yLDQwNS4zIEw1Ny42LDQwNS4yIEw1OS4wLDQwNS4wIEw2MC40"
    "LDQwNC45IEw2MS44LDQwNC44IEw2My4yLDQwNC43IEw2NC43LDQwNC41IEw2Ni4xLDQwNC4zIEw2Ny41LDQwMy45IEw2OC45LDQw"
    "NC42IEw3MC4zLDQwMy40IEw3MS43LDQwMi43IEw3My4xLDQwNC4yIEw3NC42LDQwMi45IEw3Ni4wLDQwMi41IEw3Ny40LDQwMi44"
    "IEw3OC44LDQwMi45IEw4MC4yLDQwMC45IEw4MS42LDQwMS42IEw4My4xLDQwMS42IEw4NC41LDQwMS4xIEw4NS45LDQwMC45IEw4"
    "Ny4zLDQwMC41IEw4OC43LDQwMC4xIEw5MC4xLDM5OS43IEw5MS41LDM5OS4zIEw5My4wLDM5OC45IEw5NC40LDM5OC4zIEw5NS44"
    "LDM5OC4wIEw5Ny4yLDM5Ny42IEw5OC42LDM5Ny4xIEwxMDAuMCwzOTYuOCBMMTAxLjUsMzk2LjMgTDEwMi45LDM5Ni4wIEwxMDQu"
    "MywzOTUuNCBMMTA1LjcsMzk0LjggTDEwNy4xLDM5NC4yIEwxMDguNSwzOTMuNiBMMTA5LjksMzkyLjggTDExMS40LDM5Mi4yIEwx"
    "MTIuOCwzOTEuNSBMMTE0LjIsMzkwLjggTDExNS42LDM5MC4zIEwxMTcuMCwzODkuOCBMMTE4LjQsMzg5LjEgTDExOS45LDM4OC41"
    "IEwxMjEuMywzODcuNSBMMTIyLjcsMzg2LjcgTDEyNC4xLDM4NS44IEwxMjUuNSwzODQuNiBMMTI2LjksMzgzLjQgTDEyOC4zLDM4"
    "Mi42IEwxMjkuOCwzODEuNyBMMTMxLjIsMzgwLjkgTDEzMi42LDM4MC4xIEwxMzQuMCwzNzkuMyBMMTM1LjQsMzc4LjAgTDEzNi44"
    "LDM3Ni42IEwxMzguMywzNzUuMyBMMTM5LjcsMzczLjYgTDE0MS4xLDM3Mi4yIEwxNDIuNSwzNzAuOCBMMTQzLjksMzY5LjYgTDE0"
    "NS4zLDM2OC42IEwxNDYuOCwzNjcuNCBMMTQ4LjIsMzY2LjIgTDE0OS42LDM2NC41IEwxNTEuMCwzNjIuNSBMMTUyLjQsMzYwLjMg"
    "TDE1My44LDM1OC4xIEwxNTUuMiwzNTYuNiBMMTU2LjcsMzU0LjkgTDE1OC4xLDM1My44IEwxNTkuNSwzNTIuNSBMMTYwLjksMzUw"
    "LjcgTDE2Mi4zLDM0OC41IEwxNjMuNywzNDUuOSBMMTY1LjIsMzQyLjkgTDE2Ni42LDM0MC43IEwxNjguMCwzMzguOSBMMTY5LjQs"
    "MzM3LjUgTDE3MC44LDMzNi4yIEwxNzIuMiwzMzQuMiBMMTczLjYsMzMxLjIgTDE3NS4xLDMyNy45IEwxNzYuNSwzMjQuNCBMMTc3"
    "LjksMzIxLjQgTDE3OS4zLDMxOS43IEwxODAuNywzMTguMSBMMTgyLjEsMzE1LjYgTDE4My42LDMxMi4zIEwxODUuMCwzMDcuNiBM"
    "MTg2LjQsMzAyLjYgTDE4Ny44LDI5OC42IEwxODkuMiwyOTUuNSBMMTkwLjYsMjkzLjAgTDE5Mi4wLDI4OC43IEwxOTMuNSwyODMu"
    "MCBMMTk0LjksMjc1LjUgTDE5Ni4zLDI2OC43IEwxOTcuNywyNjMuNyBMMTk5LjEsMjU5LjUgTDIwMC41LDI1NC4xIEwyMDIuMCwy"
    "NDUuNyBMMjAzLjQsMjM2LjAgTDIwNC44LDIyNy44IEwyMDYuMiwyMjEuOCBMMjA3LjYsMjE3LjUgTDIwOS4wLDIxMC42IEwyMTAu"
    "NCwyMDEuMyBMMjExLjksMTkzLjMgTDIxMy4zLDE5MC4xIEwyMTQuNywxOTEuMiBMMjE2LjEsMTY5LjEgTDIxNy41LDE4Ny45IEwy"
    "MTguOSwxNzYuNSBMMjIwLjQsMTgxLjggTDIyMS44LDE4Ny4xIEwyMjMuMiwxOTAuNiBMMjI0LjYsMTkyLjIgTDIyNi4wLDE5NC40"
    "IEwyMjcuNCwyMDIuMyBMMjI4LjgsMjEwLjIgTDIzMC4zLDIxNi4wIEwyMzEuNywyMTguNSBMMjMzLjEsMjI0LjIgTDIzNC41LDIz"
    "My4wIEwyMzUuOSwyNDAuNSBMMjM3LjMsMjQ0LjggTDIzOC44LDI0OS4yIEwyNDAuMiwyNTYuNSBMMjQxLjYsMjY0LjMgTDI0My4w"
    "LDI3MS40IEwyNDQuNCwyNzYuNCBMMjQ1LjgsMjgxLjUgTDI0Ny4zLDI4OC4zIEwyNDguNywyOTUuNyBMMjUwLjEsMzAyLjkgTDI1"
    "MS41LDMwOC4wIEwyNTIuOSwzMTMuMiBMMjU0LjMsMzE5LjEgTDI1NS43LDMyNS42IEwyNTcuMiwzMzIuMSBMMjU4LjYsMzM2Ljgg"
    "TDI2MC4wLDM0MS41IEwyNjEuNCwzNDYuMSBMMjYyLjgsMzUwLjYgTDI2NC4yLDM1Ni40IEwyNjUuNywzNjAuMiBMMjY3LjEsMzYz"
    "LjcgTDI2OC41LDM2Ny4yIEwyNjkuOSwzNzAuNyBMMjcxLjMsMzc0LjMgTDI3Mi43LDM3Ny4wIEwyNzQuMSwzNzkuNCBMMjc1LjYs"
    "MzgxLjcgTDI3Ny4wLDM4NC4xIEwyNzguNCwzODYuNiBMMjc5LjgsMzg4LjQgTDI4MS4yLDM4OS45IEwyODIuNiwzOTEuMyBMMjg0"
    "LjEsMzkyLjggTDI4NS41LDM5NC4yIEwyODYuOSwzOTUuNSBMMjg4LjMsMzk2LjQgTDI4OS43LDM5Ny4zIEwyOTEuMSwzOTguMiBM"
    "MjkyLjUsMzk5LjEgTDI5NC4wLDM5OS45IEwyOTUuNCw0MDAuNCBMMjk2LjgsNDAwLjkgTDI5OC4yLDQwMS40IEwyOTkuNiw0MDEu"
    "OSBMMzAxLjAsNDAyLjUgTDMwMi41LDQwMi44IEwzMDMuOSw0MDMuMiBMMzA1LjMsNDAzLjUgTDMwNi43LDQwMy45IEwzMDguMSw0"
    "MDQuMiBMMzA5LjUsNDA0LjUgTDMxMS4wLDQwNC43IEwzMTIuNCw0MDQuOSBMMzEzLjgsNDA1LjEgTDMxNS4yLDQwNS4zIEwzMTYu"
    "Niw0MDUuNSBMMzE4LjAsNDA1LjYgTDMxOS40LDQwNS44IEwzMjAuOSw0MDYuMCBMMzIyLjMsNDA2LjIgTDMyMy43LDQwNi4zIEwz"
    "MjUuMSw0MDYuMyBMMzI2LjUsNDA2LjQgTDMyNy45LDQwNi41IEwzMjkuNCw0MDYuNiBMMzMwLjgsNDA2LjcgTDMzMi4yLDQwNi44"
    "IEwzMzMuNiw0MDYuOCBMMzM1LjAsNDA2LjkgTDMzNi40LDQwNy4wIEwzMzcuOCw0MDcuMSBMMzM5LjMsNDA3LjIgTDM0MC43LDQw"
    "Ny4zIEwzNDIuMSw0MDcuNCBMMzQzLjUsNDA3LjQgTDM0NC45LDQwNy41IEwzNDYuMyw0MDcuNiBMMzQ3LjgsNDA3LjcgTDM0OS4y"
    "LDQwNy44IEwzNTAuNiw0MDcuOSBMMzUyLjAsNDA4LjAgTDM1Mi4wLDQwOC4wIFoiIGZpbGw9IiNjNDUxNGMiIGZpbGwtb3BhY2l0"
    "eT0iMC4xMCIvPjxwb2x5bGluZSBwb2ludHM9IjQyLjAsNDAzLjUgNDMuNCw0MDMuNCA0NC44LDQwMy4zIDQ2LjIsNDAzLjEgNDcu"
    "Nyw0MDMuMCA0OS4xLDQwMi44IDUwLjUsNDAyLjYgNTEuOSw0MDIuMyA1My4zLDQwMi4xIDU0LjcsNDAxLjggNTYuMiw0MDEuNiA1"
    "Ny42LDQwMS40IDU5LjAsNDAxLjIgNjAuNCw0MDEuMCA2MS44LDQwMC44IDYzLjIsNDAwLjYgNjQuNyw0MDAuNCA2Ni4xLDQwMC4w"
    "IDY3LjUsMzk5LjIgNjguOSw0MDAuOSA3MC4zLDM5OC4yIDcxLjcsMzk2LjkgNzMuMSw0MDAuMSA3NC42LDM5Ny43IDc2LjAsMzk2"
    "LjkgNzcuNCwzOTcuNiA3OC44LDM5OC4wIDgwLjIsMzk0LjMgODEuNiwzOTUuNyA4My4xLDM5NS43IDg0LjUsMzk1LjAgODUuOSwz"
    "OTQuNyA4Ny4zLDM5NC4yIDg4LjcsMzkzLjYgOTAuMSwzOTMuMCA5MS41LDM5Mi40IDkzLjAsMzkxLjkgOTQuNCwzOTEuMCA5NS44"
    "LDM5MC42IDk3LjIsMzkwLjAgOTguNiwzODkuMyAxMDAuMCwzODkuMCAxMDEuNSwzODguNCAxMDIuOSwzODguMCAxMDQuMywzODcu"
    "MiAxMDUuNywzODYuNSAxMDcuMSwzODUuNyAxMDguNSwzODUuMCAxMDkuOSwzODMuOCAxMTEuNCwzODMuMiAxMTIuOCwzODIuMyAx"
    "MTQuMiwzODEuNCAxMTUuNiwzODAuOSAxMTcuMCwzODAuNCAxMTguNCwzNzkuNiAxMTkuOSwzNzguOSAxMjEuMywzNzcuOCAxMjIu"
    "NywzNzYuOCAxMjQuMSwzNzUuNyAxMjUuNSwzNzQuMyAxMjYuOSwzNzIuOSAxMjguMywzNzIuMCAxMjkuOCwzNzEuMCAxMzEuMiwz"
    "NzAuMiAxMzIuNiwzNjkuNCAxMzQuMCwzNjguNyAxMzUuNCwzNjcuMiAxMzYuOCwzNjUuNiAxMzguMywzNjQuMiAxMzkuNywzNjIu"
    "MyAxNDEuMSwzNjAuNyAxNDIuNSwzNTkuMyAxNDMuOSwzNTguMSAxNDUuMywzNTcuMiAxNDYuOCwzNTYuMCAxNDguMiwzNTQuOSAx"
    "NDkuNiwzNTMuMSAxNTEuMCwzNTEuMCAxNTIuNCwzNDguNyAxNTMuOCwzNDYuNSAxNTUuMiwzNDUuMSAxNTYuNywzNDMuNSAxNTgu"
    "MSwzNDIuNyAxNTkuNSwzNDEuNiAxNjAuOSwzMzkuOSAxNjIuMywzMzcuOCAxNjMuNywzMzUuMiAxNjUuMiwzMzIuMyAxNjYuNiwz"
    "MzAuMyAxNjguMCwzMjguOCAxNjkuNCwzMjcuNiAxNzAuOCwzMjYuNyAxNzIuMiwzMjUuMSAxNzMuNiwzMjIuMyAxNzUuMSwzMTku"
    "MyAxNzYuNSwzMTYuMCAxNzcuOSwzMTMuMyAxNzkuMywzMTIuMCAxODAuNywzMTAuOSAxODIuMSwzMDguOSAxODMuNiwzMDYuMSAx"
    "ODUuMCwzMDEuNyAxODYuNCwyOTcuMSAxODcuOCwyOTMuNyAxODkuMiwyOTEuMiAxOTAuNiwyODkuNCAxOTIuMCwyODUuOCAxOTMu"
    "NSwyODAuNyAxOTQuOSwyNzQuMCAxOTYuMywyNjcuOSAxOTcuNywyNjMuNyAxOTkuMSwyNjAuNSAyMDAuNSwyNTYuMSAyMDIuMCwy"
    "NDguNyAyMDMuNCwyNDAuMyAyMDQuOCwyMzMuMyAyMDYuMiwyMjguNiAyMDcuNiwyMjUuNSAyMDkuMCwyMjAuMSAyMTAuNCwyMTIu"
    "NCAyMTEuOSwyMDYuMCAyMTMuMywyMDQuMiAyMTQuNywyMDYuNSAyMTYuMSwxODcuMiAyMTcuNSwyMDUuOCAyMTguOSwxOTYuNiAy"
    "MjAuNCwyMDIuNiAyMjEuOCwyMDguNSAyMjMuMiwyMTIuOCAyMjQuNiwyMTUuNCAyMjYuMCwyMTguNCAyMjcuNCwyMjYuNCAyMjgu"
    "OCwyMzQuMyAyMzAuMywyNDAuNCAyMzEuNywyNDMuNSAyMzMuMSwyNDkuMyAyMzQuNSwyNTcuOCAyMzUuOSwyNjUuMCAyMzcuMywy"
    "NjkuNSAyMzguOCwyNzMuOSAyNDAuMiwyODAuOCAyNDEuNiwyODguMCAyNDMuMCwyOTQuNSAyNDQuNCwyOTkuMiAyNDUuOCwzMDQu"
    "MCAyNDcuMywzMTAuMSAyNDguNywzMTYuNiAyNTAuMSwzMjIuOSAyNTEuNSwzMjcuNSAyNTIuOSwzMzIuMSAyNTQuMywzMzcuMiAy"
    "NTUuNywzNDIuNyAyNTcuMiwzNDguMSAyNTguNiwzNTIuMSAyNjAuMCwzNTYuMSAyNjEuNCwzNTkuOSAyNjIuOCwzNjMuNyAyNjQu"
    "MiwzNjguMyAyNjUuNywzNzEuNCAyNjcuMSwzNzQuMyAyNjguNSwzNzcuMSAyNjkuOSwzNzkuOSAyNzEuMywzODIuNyAyNzIuNywz"
    "ODQuOSAyNzQuMSwzODYuNyAyNzUuNiwzODguNiAyNzcuMCwzOTAuNSAyNzguNCwzOTIuMyAyNzkuOCwzOTMuOCAyODEuMiwzOTQu"
    "OSAyODIuNiwzOTYuMCAyODQuMSwzOTcuMSAyODUuNSwzOTguMiAyODYuOSwzOTkuMSAyODguMywzOTkuOCAyODkuNyw0MDAuNCAy"
    "OTEuMSw0MDEuMSAyOTIuNSw0MDEuOCAyOTQuMCw0MDIuNCAyOTUuNCw0MDIuNyAyOTYuOCw0MDMuMSAyOTguMiw0MDMuNSAyOTku"
    "Niw0MDMuOSAzMDEuMCw0MDQuMiAzMDIuNSw0MDQuNSAzMDMuOSw0MDQuNyAzMDUuMyw0MDUuMCAzMDYuNyw0MDUuMiAzMDguMSw0"
    "MDUuNSAzMDkuNSw0MDUuNyAzMTEuMCw0MDUuOCAzMTIuNCw0MDUuOSAzMTMuOCw0MDYuMSAzMTUuMiw0MDYuMiAzMTYuNiw0MDYu"
    "NCAzMTguMCw0MDYuNSAzMTkuNCw0MDYuNiAzMjAuOSw0MDYuNyAzMjIuMyw0MDYuOCAzMjMuNyw0MDYuOSAzMjUuMSw0MDcuMCAz"
    "MjYuNSw0MDcuMCAzMjcuOSw0MDcuMSAzMjkuNCw0MDcuMSAzMzAuOCw0MDcuMiAzMzIuMiw0MDcuMiAzMzMuNiw0MDcuMyAzMzUu"
    "MCw0MDcuMyAzMzYuNCw0MDcuNCAzMzcuOCw0MDcuNCAzMzkuMyw0MDcuNSAzNDAuNyw0MDcuNiAzNDIuMSw0MDcuNiAzNDMuNSw0"
    "MDcuNyAzNDQuOSw0MDcuNyAzNDYuMyw0MDcuOCAzNDcuOCw0MDcuOCAzNDkuMiw0MDcuOSAzNTAuNiw0MDcuOSAzNTIuMCw0MDgu"
    "MCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjMmY1ZDllIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIv"
    "Pjxwb2x5bGluZSBwb2ludHM9IjQyLjAsNDA2LjMgNDMuNCw0MDYuMyA0NC44LDQwNi4yIDQ2LjIsNDA2LjEgNDcuNyw0MDYuMCA0"
    "OS4xLDQwNS45IDUwLjUsNDA1LjggNTEuOSw0MDUuNyA1My4zLDQwNS42IDU0LjcsNDA1LjQgNTYuMiw0MDUuMyA1Ny42LDQwNS4y"
    "IDU5LjAsNDA1LjAgNjAuNCw0MDQuOSA2MS44LDQwNC44IDYzLjIsNDA0LjcgNjQuNyw0MDQuNSA2Ni4xLDQwNC4zIDY3LjUsNDAz"
    "LjkgNjguOSw0MDQuNiA3MC4zLDQwMy40IDcxLjcsNDAyLjcgNzMuMSw0MDQuMiA3NC42LDQwMi45IDc2LjAsNDAyLjUgNzcuNCw0"
    "MDIuOCA3OC44LDQwMi45IDgwLjIsNDAwLjkgODEuNiw0MDEuNiA4My4xLDQwMS42IDg0LjUsNDAxLjEgODUuOSw0MDAuOSA4Ny4z"
    "LDQwMC41IDg4LjcsNDAwLjEgOTAuMSwzOTkuNyA5MS41LDM5OS4zIDkzLjAsMzk4LjkgOTQuNCwzOTguMyA5NS44LDM5OC4wIDk3"
    "LjIsMzk3LjYgOTguNiwzOTcuMSAxMDAuMCwzOTYuOCAxMDEuNSwzOTYuMyAxMDIuOSwzOTYuMCAxMDQuMywzOTUuNCAxMDUuNywz"
    "OTQuOCAxMDcuMSwzOTQuMiAxMDguNSwzOTMuNiAxMDkuOSwzOTIuOCAxMTEuNCwzOTIuMiAxMTIuOCwzOTEuNSAxMTQuMiwzOTAu"
    "OCAxMTUuNiwzOTAuMyAxMTcuMCwzODkuOCAxMTguNCwzODkuMSAxMTkuOSwzODguNSAxMjEuMywzODcuNSAxMjIuNywzODYuNyAx"
    "MjQuMSwzODUuOCAxMjUuNSwzODQuNiAxMjYuOSwzODMuNCAxMjguMywzODIuNiAxMjkuOCwzODEuNyAxMzEuMiwzODAuOSAxMzIu"
    "NiwzODAuMSAxMzQuMCwzNzkuMyAxMzUuNCwzNzguMCAxMzYuOCwzNzYuNiAxMzguMywzNzUuMyAxMzkuNywzNzMuNiAxNDEuMSwz"
    "NzIuMiAxNDIuNSwzNzAuOCAxNDMuOSwzNjkuNiAxNDUuMywzNjguNiAxNDYuOCwzNjcuNCAxNDguMiwzNjYuMiAxNDkuNiwzNjQu"
    "NSAxNTEuMCwzNjIuNSAxNTIuNCwzNjAuMyAxNTMuOCwzNTguMSAxNTUuMiwzNTYuNiAxNTYuNywzNTQuOSAxNTguMSwzNTMuOCAx"
    "NTkuNSwzNTIuNSAxNjAuOSwzNTAuNyAxNjIuMywzNDguNSAxNjMuNywzNDUuOSAxNjUuMiwzNDIuOSAxNjYuNiwzNDAuNyAxNjgu"
    "MCwzMzguOSAxNjkuNCwzMzcuNSAxNzAuOCwzMzYuMiAxNzIuMiwzMzQuMiAxNzMuNiwzMzEuMiAxNzUuMSwzMjcuOSAxNzYuNSwz"
    "MjQuNCAxNzcuOSwzMjEuNCAxNzkuMywzMTkuNyAxODAuNywzMTguMSAxODIuMSwzMTUuNiAxODMuNiwzMTIuMyAxODUuMCwzMDcu"
    "NiAxODYuNCwzMDIuNiAxODcuOCwyOTguNiAxODkuMiwyOTUuNSAxOTAuNiwyOTMuMCAxOTIuMCwyODguNyAxOTMuNSwyODMuMCAx"
    "OTQuOSwyNzUuNSAxOTYuMywyNjguNyAxOTcuNywyNjMuNyAxOTkuMSwyNTkuNSAyMDAuNSwyNTQuMSAyMDIuMCwyNDUuNyAyMDMu"
    "NCwyMzYuMCAyMDQuOCwyMjcuOCAyMDYuMiwyMjEuOCAyMDcuNiwyMTcuNSAyMDkuMCwyMTAuNiAyMTAuNCwyMDEuMyAyMTEuOSwx"
    "OTMuMyAyMTMuMywxOTAuMSAyMTQuNywxOTEuMiAyMTYuMSwxNjkuMSAyMTcuNSwxODcuOSAyMTguOSwxNzYuNSAyMjAuNCwxODEu"
    "OCAyMjEuOCwxODcuMSAyMjMuMiwxOTAuNiAyMjQuNiwxOTIuMiAyMjYuMCwxOTQuNCAyMjcuNCwyMDIuMyAyMjguOCwyMTAuMiAy"
    "MzAuMywyMTYuMCAyMzEuNywyMTguNSAyMzMuMSwyMjQuMiAyMzQuNSwyMzMuMCAyMzUuOSwyNDAuNSAyMzcuMywyNDQuOCAyMzgu"
    "OCwyNDkuMiAyNDAuMiwyNTYuNSAyNDEuNiwyNjQuMyAyNDMuMCwyNzEuNCAyNDQuNCwyNzYuNCAyNDUuOCwyODEuNSAyNDcuMywy"
    "ODguMyAyNDguNywyOTUuNyAyNTAuMSwzMDIuOSAyNTEuNSwzMDguMCAyNTIuOSwzMTMuMiAyNTQuMywzMTkuMSAyNTUuNywzMjUu"
    "NiAyNTcuMiwzMzIuMSAyNTguNiwzMzYuOCAyNjAuMCwzNDEuNSAyNjEuNCwzNDYuMSAyNjIuOCwzNTAuNiAyNjQuMiwzNTYuNCAy"
    "NjUuNywzNjAuMiAyNjcuMSwzNjMuNyAyNjguNSwzNjcuMiAyNjkuOSwzNzAuNyAyNzEuMywzNzQuMyAyNzIuNywzNzcuMCAyNzQu"
    "MSwzNzkuNCAyNzUuNiwzODEuNyAyNzcuMCwzODQuMSAyNzguNCwzODYuNiAyNzkuOCwzODguNCAyODEuMiwzODkuOSAyODIuNiwz"
    "OTEuMyAyODQuMSwzOTIuOCAyODUuNSwzOTQuMiAyODYuOSwzOTUuNSAyODguMywzOTYuNCAyODkuNywzOTcuMyAyOTEuMSwzOTgu"
    "MiAyOTIuNSwzOTkuMSAyOTQuMCwzOTkuOSAyOTUuNCw0MDAuNCAyOTYuOCw0MDAuOSAyOTguMiw0MDEuNCAyOTkuNiw0MDEuOSAz"
    "MDEuMCw0MDIuNSAzMDIuNSw0MDIuOCAzMDMuOSw0MDMuMiAzMDUuMyw0MDMuNSAzMDYuNyw0MDMuOSAzMDguMSw0MDQuMiAzMDku"
    "NSw0MDQuNSAzMTEuMCw0MDQuNyAzMTIuNCw0MDQuOSAzMTMuOCw0MDUuMSAzMTUuMiw0MDUuMyAzMTYuNiw0MDUuNSAzMTguMCw0"
    "MDUuNiAzMTkuNCw0MDUuOCAzMjAuOSw0MDYuMCAzMjIuMyw0MDYuMiAzMjMuNyw0MDYuMyAzMjUuMSw0MDYuMyAzMjYuNSw0MDYu"
    "NCAzMjcuOSw0MDYuNSAzMjkuNCw0MDYuNiAzMzAuOCw0MDYuNyAzMzIuMiw0MDYuOCAzMzMuNiw0MDYuOCAzMzUuMCw0MDYuOSAz"
    "MzYuNCw0MDcuMCAzMzcuOCw0MDcuMSAzMzkuMyw0MDcuMiAzNDAuNyw0MDcuMyAzNDIuMSw0MDcuNCAzNDMuNSw0MDcuNCAzNDQu"
    "OSw0MDcuNSAzNDYuMyw0MDcuNiAzNDcuOCw0MDcuNyAzNDkuMiw0MDcuOCAzNTAuNiw0MDcuOSAzNTIuMCw0MDguMCIgZmlsbD0i"
    "bm9uZSIgc3Ryb2tlPSIjYzQ1MTRjIiBzdHJva2Utd2lkdGg9IjIuMiIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCIvPjxsaW5lIHgx"
    "PSIxMDQuMCIgeDI9IjEwNC4wIiB5MT0iMTUwIiB5Mj0iNDA4LjAiIHN0cm9rZT0iIzdjM2FlZCIgc3Ryb2tlLXdpZHRoPSIxLjMi"
    "IHN0cm9rZS1kYXNoYXJyYXk9IjUsNCIvPjx0ZXh0IHg9IjEwNC4wIiB5PSIxNDIuMCIgZm9udC1zaXplPSIxMSIgZm9udC13ZWln"
    "aHQ9IjcwMCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZmlsbD0iIzdjM2FlZCIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjMi"
    "IHBhaW50LW9yZGVyPSJzdHJva2UiPjUsMjAwICjiiJIzMCUpPC90ZXh0PjxsaW5lIHgxPSIxODUuNCIgeDI9IjE4NS40IiB5MT0i"
    "MTUwIiB5Mj0iNDA4LjAiIHN0cm9rZT0iIzBmMTcyYSIgc3Ryb2tlLXdpZHRoPSIxLjMiIHN0cm9rZS1kYXNoYXJyYXk9IjUsNCIv"
    "Pjx0ZXh0IHg9IjE4NS40IiB5PSIxMTAuMCIgZm9udC1zaXplPSIxMSIgZm9udC13ZWlnaHQ9IjcwMCIgdGV4dC1hbmNob3I9Im1p"
    "ZGRsZSIgZmlsbD0iIzBmMTcyYSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjMiIHBhaW50LW9yZGVyPSJzdHJva2UiPlNw"
    "b3QgNyw0MzE8L3RleHQ+PGxpbmUgeDE9IjE5Ni4zIiB4Mj0iMTk2LjMiIHkxPSIxNTAiIHkyPSI0MDguMCIgc3Ryb2tlPSIjMmU4"
    "YjVhIiBzdHJva2Utd2lkdGg9IjEuMyIgc3Ryb2tlLWRhc2hhcnJheT0iNSw0Ii8+PHRleHQgeD0iMTk2LjMiIHk9IjEyNi4wIiBm"
    "b250LXNpemU9IjExIiBmb250LXdlaWdodD0iNzAwIiB0ZXh0LWFuY2hvcj0ibWlkZGxlIiBmaWxsPSIjMmU4YjVhIiBzdHJva2U9"
    "IiNmZmYiIHN0cm9rZS13aWR0aD0iMyIgcGFpbnQtb3JkZXI9InN0cm9rZSI+RndkIDcsNzMyPC90ZXh0PjxsaW5lIHgxPSIyMzEu"
    "NiIgeDI9IjIzMS42IiB5MT0iMTUwIiB5Mj0iNDA4LjAiIHN0cm9rZT0iI2E5NzQxYSIgc3Ryb2tlLXdpZHRoPSIxLjMiIHN0cm9r"
    "ZS1kYXNoYXJyYXk9IjUsNCIvPjx0ZXh0IHg9IjIzMS42IiB5PSIxNDIuMCIgZm9udC1zaXplPSIxMSIgZm9udC13ZWlnaHQ9Ijcw"
    "MCIgdGV4dC1hbmNob3I9Im1pZGRsZSIgZmlsbD0iI2E5NzQxYSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjMiIHBhaW50"
    "LW9yZGVyPSJzdHJva2UiPjgsNzAwICgrMTclKTwvdGV4dD48L3N2Zz48L2Rpdj4KICAgIDxwIGNsYXNzPSJjYXAiPlJpc2stbmV1"
    "dHJhbCAoUSkgYW5kIHJlYWwtd29ybGQgKFAsIEVSUCArNCUpIHRlcm1pbmFsIGRlbnNpdHkgb2YgU1BYIG9uIDE3IERlYyAyMDI3"
    "LiBEYXNoZWQgbGluZXM6IDUsMjAwICjiiJIzMCUpLCBzcG90IDcsNDMxLCBpbXBsaWVkIGZvcndhcmQgNyw3MzIsIDgsNzAwICgr"
    "MTclKS4gKGQpPC9wPgogICAgPGRpdiBjbGFzcz0idGJsd3JhcCI+PHRhYmxlIGNsYXNzPSJndGFiIj4KPHRyPjx0aCBjbGFzcz0i"
    "bCI+U3RyaWtlPC90aD48dGggY2xhc3M9ImwiPkV2ZW50PC90aD48dGg+USBUZXJtaW5hbDwvdGg+PHRoPlNQWSBCaWQvQXNrIEJv"
    "dW5kczwvdGg+PHRoPlJlYWwtV29ybGQgUDxicj4oRVJQICs0JSk8L3RoPjx0aD5IaXN0b3JpY2FsIDFZIFRlcm1pbmFsPGJyPigx"
    "OTUw4oCTMjAyNik8L3RoPjx0aD5RIE9uZS1Ub3VjaCBFc3QuPC90aD48dGg+SGlzdG9yaWNhbCAxWSBUb3VjaDwvdGg+PC90cj4K"
    "PHRyPjx0ZCBjbGFzcz0ibCI+NCw4MzAgKOKIkjM1JSk8L3RkPjx0ZCBjbGFzcz0ibCI+YmVsb3c8L3RkPjx0ZD40LjIlPC90ZD48"
    "dGQ+NC4yJSBbMy43JeKAkzQuOCVdPC90ZD48dGQ+MS42JTwvdGQ+PHRkPjAuOSU8L3RkPjx0ZD44LjIlPC90ZD48dGQ+MS44JTwv"
    "dGQ+PC90cj4KPHRyIGNsYXNzPSJ0by1obCI+PHRkIGNsYXNzPSJsIj41LDIwMCAo4oiSMzAlKTwvdGQ+PHRkIGNsYXNzPSJsIj5i"
    "ZWxvdzwvdGQ+PHRkPjUuNiU8L3RkPjx0ZD41LjYlIFs1LjAl4oCTNi4zJV08L3RkPjx0ZD4yLjQlPC90ZD48dGQ+MS4zNSU8L3Rk"
    "Pjx0ZD4xMS4xJTwvdGQ+PHRkPjMuNyU8L3RkPjwvdHI+Cjx0cj48dGQgY2xhc3M9ImwiPjUsNTczICjiiJIyNSUpPC90ZD48dGQg"
    "Y2xhc3M9ImwiPmJlbG93PC90ZD48dGQ+Ny42JTwvdGQ+PHRkPjcuNyUgWzYuOCXigJM4LjUlXTwvdGQ+PHRkPjMuNiU8L3RkPjx0"
    "ZD4yLjElPC90ZD48dGQ+MTUuMiU8L3RkPjx0ZD43LjElPC90ZD48L3RyPgo8dHI+PHRkIGNsYXNzPSJsIj41LDk0NSAo4oiSMjAl"
    "KTwvdGQ+PHRkIGNsYXNzPSJsIj5iZWxvdzwvdGQ+PHRkPjEwLjIlPC90ZD48dGQ+MTAuNSUgWzguNyXigJMxMi4zJV08L3RkPjx0"
    "ZD41LjQlPC90ZD48dGQ+My43JTwvdGQ+PHRkPjIwLjclPC90ZD48dGQ+MTIuMCU8L3RkPjwvdHI+Cjx0cj48dGQgY2xhc3M9Imwi"
    "PjYsMzE2ICjiiJIxNSUpPC90ZD48dGQgY2xhc3M9ImwiPmJlbG93PC90ZD48dGQ+MTMuNyU8L3RkPjx0ZD4xNC42JSBbMTIuOSXi"
    "gJMxNi4zJV08L3RkPjx0ZD44LjAlPC90ZD48dGQ+Ni45JTwvdGQ+PHRkPjI4LjIlPC90ZD48dGQ+MTkuMSU8L3RkPjwvdHI+Cjx0"
    "cj48dGQgY2xhc3M9ImwiPjYsNjg4ICjiiJIxMCUpPC90ZD48dGQgY2xhc3M9ImwiPmJlbG93PC90ZD48dGQ+MTguMyU8L3RkPjx0"
    "ZD4xOS44JSBbMTcuOCXigJMyMS45JV08L3RkPjx0ZD4xMS43JTwvdGQ+PHRkPjEyLjAlPC90ZD48dGQ+MzguNCU8L3RkPjx0ZD4z"
    "MS4yJTwvdGQ+PC90cj4KPHRyPjx0ZCBjbGFzcz0ibCI+Nyw0MzEgKHNwb3QpPC90ZD48dGQgY2xhc3M9ImwiPmJlbG93PC90ZD48"
    "dGQ+MzEuNyU8L3RkPjx0ZD4zNS43JSBbMzEuNCXigJM0MC4wJV08L3RkPjx0ZD4yMy44JTwvdGQ+PHRkPjI1LjIlPC90ZD48dGQ+"
    "4oCUPC90ZD48dGQ+4oCUPC90ZD48L3RyPgo8dHI+PHRkIGNsYXNzPSJsIj44LDE3NCAoKzEwJSk8L3RkPjx0ZCBjbGFzcz0ibCI+"
    "YWJvdmU8L3RkPjx0ZD40NC4yJTwvdGQ+PHRkPjQzLjklIFszOS44JeKAkzQ3LjklXTwvdGQ+PHRkPjUxLjklPC90ZD48dGQ+NTEu"
    "OCU8L3RkPjx0ZD43OS40JTwvdGQ+PHRkPjY1LjglPC90ZD48L3RyPgo8dHIgY2xhc3M9InRvLWhsIj48dGQgY2xhc3M9ImwiPjgs"
    "NzAwICgrMTclKTwvdGQ+PHRkIGNsYXNzPSJsIj5hYm92ZTwvdGQ+PHRkPjIyLjMlPC90ZD48dGQ+MjIuNyUgWzIxLjIl4oCTMjQu"
    "MiVdPC90ZD48dGQ+MjcuNiU8L3RkPjx0ZD4zMC45JTwvdGQ+PHRkPjQwLjIlPC90ZD48dGQ+NDAuOSU8L3RkPjwvdHI+Cjx0cj48"
    "dGQgY2xhc3M9ImwiPjgsOTE3ICgrMjAlKTwvdGQ+PHRkIGNsYXNzPSJsIj5hYm92ZTwvdGQ+PHRkPjE1LjUlPC90ZD48dGQ+MTYu"
    "MSUgWzE0LjQl4oCTMTcuNyVdPC90ZD48dGQ+MTkuNyU8L3RkPjx0ZD4yNC43JTwvdGQ+PHRkPjI4LjAlPC90ZD48dGQ+MzIuOCU8"
    "L3RkPjwvdHI+Cjx0cj48dGQgY2xhc3M9ImwiPjksMjg5ICgrMjUlKTwvdGQ+PHRkIGNsYXNzPSJsIj5hYm92ZTwvdGQ+PHRkPjcu"
    "NCU8L3RkPjx0ZD43LjYlIFs3LjAl4oCTOC4xJV08L3RkPjx0ZD45LjklPC90ZD48dGQ+MTUuNSU8L3RkPjx0ZD4xMy41JTwvdGQ+"
    "PHRkPjIxLjIlPC90ZD48L3RyPgo8L3RhYmxlPjwvZGl2PgogICAgPGRpdiBjbGFzcz0idG8tY2FyZHMiPjxkaXYgY2xhc3M9InRv"
    "LWNhcmQiPjxoMz40LDgzMCAo4oiSMzUlKSDCtyBiZWxvdzwvaDM+PGRsPjxkdD5RIFRlcm1pbmFsPC9kdD48ZGQ+NC4yJTwvZGQ+"
    "PGR0PlNQWSBCaWQvQXNrIEJvdW5kczwvZHQ+PGRkPjQuMiUgWzMuNyXigJM0LjglXTwvZGQ+PGR0PlJlYWwtV29ybGQgUCAoRVJQ"
    "ICs0JSk8L2R0PjxkZD4xLjYlPC9kZD48ZHQ+SGlzdG9yaWNhbCAxWSBUZXJtaW5hbCAoMTk1MOKAkzIwMjYpPC9kdD48ZGQ+MC45"
    "JTwvZGQ+PGR0PlEgT25lLVRvdWNoIEVzdC48L2R0PjxkZD44LjIlPC9kZD48ZHQ+SGlzdG9yaWNhbCAxWSBUb3VjaDwvZHQ+PGRk"
    "PjEuOCU8L2RkPjwvZGw+PC9kaXY+PGRpdiBjbGFzcz0idG8tY2FyZCB0by1obCI+PGgzPjUsMjAwICjiiJIzMCUpIMK3IGJlbG93"
    "PC9oMz48ZGw+PGR0PlEgVGVybWluYWw8L2R0PjxkZD41LjYlPC9kZD48ZHQ+U1BZIEJpZC9Bc2sgQm91bmRzPC9kdD48ZGQ+NS42"
    "JSBbNS4wJeKAkzYuMyVdPC9kZD48ZHQ+UmVhbC1Xb3JsZCBQIChFUlAgKzQlKTwvZHQ+PGRkPjIuNCU8L2RkPjxkdD5IaXN0b3Jp"
    "Y2FsIDFZIFRlcm1pbmFsICgxOTUw4oCTMjAyNik8L2R0PjxkZD4xLjM1JTwvZGQ+PGR0PlEgT25lLVRvdWNoIEVzdC48L2R0Pjxk"
    "ZD4xMS4xJTwvZGQ+PGR0Pkhpc3RvcmljYWwgMVkgVG91Y2g8L2R0PjxkZD4zLjclPC9kZD48L2RsPjwvZGl2PjxkaXYgY2xhc3M9"
    "InRvLWNhcmQiPjxoMz41LDU3MyAo4oiSMjUlKSDCtyBiZWxvdzwvaDM+PGRsPjxkdD5RIFRlcm1pbmFsPC9kdD48ZGQ+Ny42JTwv"
    "ZGQ+PGR0PlNQWSBCaWQvQXNrIEJvdW5kczwvZHQ+PGRkPjcuNyUgWzYuOCXigJM4LjUlXTwvZGQ+PGR0PlJlYWwtV29ybGQgUCAo"
    "RVJQICs0JSk8L2R0PjxkZD4zLjYlPC9kZD48ZHQ+SGlzdG9yaWNhbCAxWSBUZXJtaW5hbCAoMTk1MOKAkzIwMjYpPC9kdD48ZGQ+"
    "Mi4xJTwvZGQ+PGR0PlEgT25lLVRvdWNoIEVzdC48L2R0PjxkZD4xNS4yJTwvZGQ+PGR0Pkhpc3RvcmljYWwgMVkgVG91Y2g8L2R0"
    "PjxkZD43LjElPC9kZD48L2RsPjwvZGl2PjxkaXYgY2xhc3M9InRvLWNhcmQiPjxoMz41LDk0NSAo4oiSMjAlKSDCtyBiZWxvdzwv"
    "aDM+PGRsPjxkdD5RIFRlcm1pbmFsPC9kdD48ZGQ+MTAuMiU8L2RkPjxkdD5TUFkgQmlkL0FzayBCb3VuZHM8L2R0PjxkZD4xMC41"
    "JSBbOC43JeKAkzEyLjMlXTwvZGQ+PGR0PlJlYWwtV29ybGQgUCAoRVJQICs0JSk8L2R0PjxkZD41LjQlPC9kZD48ZHQ+SGlzdG9y"
    "aWNhbCAxWSBUZXJtaW5hbCAoMTk1MOKAkzIwMjYpPC9kdD48ZGQ+My43JTwvZGQ+PGR0PlEgT25lLVRvdWNoIEVzdC48L2R0Pjxk"
    "ZD4yMC43JTwvZGQ+PGR0Pkhpc3RvcmljYWwgMVkgVG91Y2g8L2R0PjxkZD4xMi4wJTwvZGQ+PC9kbD48L2Rpdj48ZGl2IGNsYXNz"
    "PSJ0by1jYXJkIj48aDM+NiwzMTYgKOKIkjE1JSkgwrcgYmVsb3c8L2gzPjxkbD48ZHQ+USBUZXJtaW5hbDwvZHQ+PGRkPjEzLjcl"
    "PC9kZD48ZHQ+U1BZIEJpZC9Bc2sgQm91bmRzPC9kdD48ZGQ+MTQuNiUgWzEyLjkl4oCTMTYuMyVdPC9kZD48ZHQ+UmVhbC1Xb3Js"
    "ZCBQIChFUlAgKzQlKTwvZHQ+PGRkPjguMCU8L2RkPjxkdD5IaXN0b3JpY2FsIDFZIFRlcm1pbmFsICgxOTUw4oCTMjAyNik8L2R0"
    "PjxkZD42LjklPC9kZD48ZHQ+USBPbmUtVG91Y2ggRXN0LjwvZHQ+PGRkPjI4LjIlPC9kZD48ZHQ+SGlzdG9yaWNhbCAxWSBUb3Vj"
    "aDwvZHQ+PGRkPjE5LjElPC9kZD48L2RsPjwvZGl2PjxkaXYgY2xhc3M9InRvLWNhcmQiPjxoMz42LDY4OCAo4oiSMTAlKSDCtyBi"
    "ZWxvdzwvaDM+PGRsPjxkdD5RIFRlcm1pbmFsPC9kdD48ZGQ+MTguMyU8L2RkPjxkdD5TUFkgQmlkL0FzayBCb3VuZHM8L2R0Pjxk"
    "ZD4xOS44JSBbMTcuOCXigJMyMS45JV08L2RkPjxkdD5SZWFsLVdvcmxkIFAgKEVSUCArNCUpPC9kdD48ZGQ+MTEuNyU8L2RkPjxk"
    "dD5IaXN0b3JpY2FsIDFZIFRlcm1pbmFsICgxOTUw4oCTMjAyNik8L2R0PjxkZD4xMi4wJTwvZGQ+PGR0PlEgT25lLVRvdWNoIEVz"
    "dC48L2R0PjxkZD4zOC40JTwvZGQ+PGR0Pkhpc3RvcmljYWwgMVkgVG91Y2g8L2R0PjxkZD4zMS4yJTwvZGQ+PC9kbD48L2Rpdj48"
    "ZGl2IGNsYXNzPSJ0by1jYXJkIj48aDM+Nyw0MzEgKHNwb3QpIMK3IGJlbG93PC9oMz48ZGw+PGR0PlEgVGVybWluYWw8L2R0Pjxk"
    "ZD4zMS43JTwvZGQ+PGR0PlNQWSBCaWQvQXNrIEJvdW5kczwvZHQ+PGRkPjM1LjclIFszMS40JeKAkzQwLjAlXTwvZGQ+PGR0PlJl"
    "YWwtV29ybGQgUCAoRVJQICs0JSk8L2R0PjxkZD4yMy44JTwvZGQ+PGR0Pkhpc3RvcmljYWwgMVkgVGVybWluYWwgKDE5NTDigJMy"
    "MDI2KTwvZHQ+PGRkPjI1LjIlPC9kZD48ZHQ+USBPbmUtVG91Y2ggRXN0LjwvZHQ+PGRkPuKAlDwvZGQ+PGR0Pkhpc3RvcmljYWwg"
    "MVkgVG91Y2g8L2R0PjxkZD7igJQ8L2RkPjwvZGw+PC9kaXY+PGRpdiBjbGFzcz0idG8tY2FyZCI+PGgzPjgsMTc0ICgrMTAlKSDC"
    "tyBhYm92ZTwvaDM+PGRsPjxkdD5RIFRlcm1pbmFsPC9kdD48ZGQ+NDQuMiU8L2RkPjxkdD5TUFkgQmlkL0FzayBCb3VuZHM8L2R0"
    "PjxkZD40My45JSBbMzkuOCXigJM0Ny45JV08L2RkPjxkdD5SZWFsLVdvcmxkIFAgKEVSUCArNCUpPC9kdD48ZGQ+NTEuOSU8L2Rk"
    "PjxkdD5IaXN0b3JpY2FsIDFZIFRlcm1pbmFsICgxOTUw4oCTMjAyNik8L2R0PjxkZD41MS44JTwvZGQ+PGR0PlEgT25lLVRvdWNo"
    "IEVzdC48L2R0PjxkZD43OS40JTwvZGQ+PGR0Pkhpc3RvcmljYWwgMVkgVG91Y2g8L2R0PjxkZD42NS44JTwvZGQ+PC9kbD48L2Rp"
    "dj48ZGl2IGNsYXNzPSJ0by1jYXJkIHRvLWhsIj48aDM+OCw3MDAgKCsxNyUpIMK3IGFib3ZlPC9oMz48ZGw+PGR0PlEgVGVybWlu"
    "YWw8L2R0PjxkZD4yMi4zJTwvZGQ+PGR0PlNQWSBCaWQvQXNrIEJvdW5kczwvZHQ+PGRkPjIyLjclIFsyMS4yJeKAkzI0LjIlXTwv"
    "ZGQ+PGR0PlJlYWwtV29ybGQgUCAoRVJQICs0JSk8L2R0PjxkZD4yNy42JTwvZGQ+PGR0Pkhpc3RvcmljYWwgMVkgVGVybWluYWwg"
    "KDE5NTDigJMyMDI2KTwvZHQ+PGRkPjMwLjklPC9kZD48ZHQ+USBPbmUtVG91Y2ggRXN0LjwvZHQ+PGRkPjQwLjIlPC9kZD48ZHQ+"
    "SGlzdG9yaWNhbCAxWSBUb3VjaDwvZHQ+PGRkPjQwLjklPC9kZD48L2RsPjwvZGl2PjxkaXYgY2xhc3M9InRvLWNhcmQiPjxoMz44"
    "LDkxNyAoKzIwJSkgwrcgYWJvdmU8L2gzPjxkbD48ZHQ+USBUZXJtaW5hbDwvZHQ+PGRkPjE1LjUlPC9kZD48ZHQ+U1BZIEJpZC9B"
    "c2sgQm91bmRzPC9kdD48ZGQ+MTYuMSUgWzE0LjQl4oCTMTcuNyVdPC9kZD48ZHQ+UmVhbC1Xb3JsZCBQIChFUlAgKzQlKTwvZHQ+"
    "PGRkPjE5LjclPC9kZD48ZHQ+SGlzdG9yaWNhbCAxWSBUZXJtaW5hbCAoMTk1MOKAkzIwMjYpPC9kdD48ZGQ+MjQuNyU8L2RkPjxk"
    "dD5RIE9uZS1Ub3VjaCBFc3QuPC9kdD48ZGQ+MjguMCU8L2RkPjxkdD5IaXN0b3JpY2FsIDFZIFRvdWNoPC9kdD48ZGQ+MzIuOCU8"
    "L2RkPjwvZGw+PC9kaXY+PGRpdiBjbGFzcz0idG8tY2FyZCI+PGgzPjksMjg5ICgrMjUlKSDCtyBhYm92ZTwvaDM+PGRsPjxkdD5R"
    "IFRlcm1pbmFsPC9kdD48ZGQ+Ny40JTwvZGQ+PGR0PlNQWSBCaWQvQXNrIEJvdW5kczwvZHQ+PGRkPjcuNiUgWzcuMCXigJM4LjEl"
    "XTwvZGQ+PGR0PlJlYWwtV29ybGQgUCAoRVJQICs0JSk8L2R0PjxkZD45LjklPC9kZD48ZHQ+SGlzdG9yaWNhbCAxWSBUZXJtaW5h"
    "bCAoMTk1MOKAkzIwMjYpPC9kdD48ZGQ+MTUuNSU8L2RkPjxkdD5RIE9uZS1Ub3VjaCBFc3QuPC9kdD48ZGQ+MTMuNSU8L2RkPjxk"
    "dD5IaXN0b3JpY2FsIDFZIFRvdWNoPC9kdD48ZGQ+MjEuMiU8L2RkPjwvZGw+PC9kaXY+PC9kaXY+CiAgICA8cCBjbGFzcz0iZ3Rh"
    "Yi1ub3RlIj5RID0gcmlzay1uZXV0cmFsLCBmcm9tIENib2UgZGVsYXllZCBvcHRpb25zIHF1b3Rlcy4gU1BZIGJvdW5kcyA9IG1p"
    "ZCBbYmlkL2Fza10gYXQgZXF1aXZhbGVudCBtb25leW5lc3MuIE9uZS10b3VjaCA9IGVzdGltYXRlZCBjaGFuY2Ugb2YgdHJhZGlu"
    "ZyB0aHJvdWdoIHRoZSBsZXZlbCBhdCBhbnkgdGltZSBiZWZvcmUgZXhwaXJ5LiAoZCk8L3A+CiAgICA8ZGl2IGNsYXNzPSJjYWxs"
    "b3V0IGFtYmVyIHRvLW5vdGUiPjxwIHN0eWxlPSJtYXJnaW46MCAwIDhweCI+PHN0cm9uZz5SaWNoIHZzIGNoZWFwLjwvc3Ryb25n"
    "PiBEb3duc2lkZSBjcmFzaCBwcm90ZWN0aW9uIGlzIHJpY2g6IHRoZSB0ZXJtaW5hbCByaXNrLW5ldXRyYWwgb2RkcyBvZiBTUFgg"
    "YmVsb3cgNSwyMDAgKOKIkjMwJSkgb24gMTcgRGVjIDIwMjcgYXJlIDxzdHJvbmc+NS42JTwvc3Ryb25nPiwgYWdhaW5zdCA8c3Ry"
    "b25nPjIuNCU8L3N0cm9uZz4gcmVhbC13b3JsZCAoRVJQICs0JSkgYW5kIDxzdHJvbmc+MS4zNSU8L3N0cm9uZz4gaW4gdGhlIGhp"
    "c3RvcmljYWwgMS15ZWFyIHJlY29yZC4gVGhlIGZhciB1cHNpZGUgaXMgY2hlYXAgdW5kZXIgUTogZmluaXNoaW5nIGFib3ZlIDgs"
    "NzAwICgrMTclKSBpcyA8c3Ryb25nPjIyLjMlPC9zdHJvbmc+IHJpc2stbmV1dHJhbCwgYWdhaW5zdCA8c3Ryb25nPjI3LjYlPC9z"
    "dHJvbmc+IHJlYWwtd29ybGQgYW5kIDxzdHJvbmc+MzAuOSU8L3N0cm9uZz4gaGlzdG9yaWNhbDsgYWJvdmUgOSwyODkgKCsyNSUp"
    "IGl0IGlzIDxzdHJvbmc+Ny40JTwvc3Ryb25nPiBhZ2FpbnN0IDxzdHJvbmc+OS45JTwvc3Ryb25nPiBhbmQgPHN0cm9uZz4xNS41"
    "JTwvc3Ryb25nPi4gVGhlIG9uZS10b3VjaCBlc3RpbWF0ZXMsIHdoaWNoIGNvdW50IGEgaGl0IGF0IGFueSB0aW1lIGJlZm9yZSBl"
    "eHBpcnksIGFyZSB+MTEuMSUgYXQgNSwyMDAgYW5kIH40MC4yJSBhdCA4LDcwMC4gT3B0aW9uLWltcGxpZWQgb2RkcyBhcmUgbm90"
    "IGEgZm9yZWNhc3QuPC9wPjxwIHN0eWxlPSJtYXJnaW46MDtmb250LXNpemU6MTIuNXB4Ij48c3Ryb25nPk1ldGhvZG9sb2d5IGFu"
    "ZCBkYXRhLjwvc3Ryb25nPiBTbmFwc2hvdCBvZiB0aGUgMjQgRGVjIDIwMjYgY2xvc2U7IGV4cGlyeSBTUFggMTcgRGVjIDIwMjcg"
    "KDM1OCBkYXlzKS4gU291cmNlOiBDYm9lIGRlbGF5ZWQgb3B0aW9ucyBxdW90ZXMuIEhvbGlkYXkgc25hcHNob3Q6IGV2ZXJ5IFNQ"
    "WCBiaWQgYW5kIGFzayBpbiB0aGUgc25hcHNob3QgaXMgMCwgc28gdGhlIFNQWCBzdXJmYWNlIHVzZXMgdGhlIENib2UgdGhlbyBw"
    "cmljZXMuIFRlcm1pbmFsIHByb2JhYmlsaXRpZXMgY29tZSBmcm9tIHRoZSBCcmVlZGVu4oCTTGl0emVuYmVyZ2VyIGRlbnNpdHkg"
    "b2YgYSBzbW9vdGggY3VydmUgdGhyb3VnaCBvdXQtb2YtdGhlLW1vbmV5IHByaWNlczsgdGhlIGRpc2NvdW50IGZhY3RvciBhbmQg"
    "dGhlIGltcGxpZWQgZm9yd2FyZCAoNyw3MzEuNTAsIHNob3duIGFzIDcsNzMyKSBjb21lIGZyb20gcHV0LWNhbGwgcGFyaXR5LiBT"
    "UFkgYmlkL2FzayBib3VuZHMgYXJlIFNQWSAxNyBEZWMgMjAyNyBxdW90ZSBib3VuZHMgYXQgZXF1aXZhbGVudCBtb25leW5lc3Ms"
    "IHNob3duIGFzIG1pZCBbbG934oCTaGlnaF0uIFVTIFRyZWFzdXJ5IDFZIHBhciB5aWVsZCBvbiAyNCBEZWMgMjAyNjogNC43NyUu"
    "IFJlYWwtd29ybGQgUCByZXdlaWdodHMgdGhlIHJpc2stbmV1dHJhbCBkZW5zaXR5IHNvIHRoZSBleHBlY3RlZCBpbmRleCBsZXZl"
    "bCBlcXVhbHMgdGhlIGZvcndhcmQgZ3Jvd24gYnkgYW4gZXF1aXR5IHJpc2sgcHJlbWl1bSBvZiArNCUuIE9uZS10b3VjaCBlc3Rp"
    "bWF0ZXMgdXNlIGEgcmVmbGVjdGlvbi1wcmluY2lwbGUgYXBwcm94aW1hdGlvbiAoY29udGludW91cyBtb25pdG9yaW5nLCBjb25z"
    "dGFudCB2b2xhdGlsaXR5KSBzY2FsZWQgdG8gdGhlIHNrZXctYWRqdXN0ZWQgdGVybWluYWwgcHJvYmFiaWxpdHkuIEhpc3Rvcmlj"
    "YWwgZnJlcXVlbmNpZXMgdXNlIFMmYW1wO1AgNTAwIGRhaWx5IGNsb3NlcyAoPGNvZGU+XkdTUEM8L2NvZGU+LCAxOTUw4oCTMjAy"
    "NiwgdmlhIFlhaG9vIEZpbmFuY2U7IHJldHJpZXZlZCAyNyBEZWMgMjAyNiBhbG9uZ3NpZGUgQ2JvZSBkZWxheWVkIGNoYWlucyBh"
    "bmQgVVMgVHJlYXN1cnkgcGFyIHlpZWxkcykgb3ZlciBvdmVybGFwcGluZyAxLXllYXIgd2luZG93czsgZm9yIDgsNzAwIHRoZSAr"
    "MTclIGhpc3RvcmljYWwgZnJlcXVlbmN5IGlzIHVzZWQuIEF0IHNwb3QsIHRoZSBldmVudCBpcyBhIGZpbmlzaCBiZWxvdyB0aGUg"
    "c3BvdCBjbG9zZSwgYW5kIHRvdWNoIGlzIG5vdCBkZWZpbmVkLjwvcD48L2Rpdj4KICA8L2Rpdj4KICA8L2Rpdj4KPCEtLSB0YWls"
    "LW9kZHMtMXk6ZW5kIC0tPgo="
)
_SFS_CARD_B64 = (
    "PGRpdiBjbGFzcz0iY2FyZCBzZnMtY2FyZCIgaWQ9InN0cmF0ZWd5LWZ1bmQtc3RyaWtlcyI+CiAgICA8aDMgc3R5bGU9ImZvbnQt"
    "c2l6ZToxNHB4O21hcmdpbjowIDAgNHB4Ij5TdHJhdGVneS1GdW5kIFN0cmlrZXMgPHNwYW4gY2xhc3M9InNmcy1jb3VudCI+NyBp"
    "biBsb29rb3V0IHdpbmRvdzwvc3Bhbj48L2gzPgogICAgPHAgY2xhc3M9ImNhcCIgc3R5bGU9Im1hcmdpbjowIDAgOHB4Ij5Mb29r"
    "b3V0IHdpbmRvdzogc3RyaWtlIHdpdGhpbiDiiJIxMCUgdG8gKzYlIG9mIHRoZSBTUFggY2xvc2UgNyw0MzAuOTMgKDYsNjg44oCT"
    "Nyw4NzcpIChkKSBhbmQg4omkMzAgY2FsZW5kYXIgZGF5cyB0byBleHBpcnksIGNvdW50ZWQgZnJvbSB0aGUgR0VYIHZhbHVhdGlv"
    "biBkYXRlIDI0IERlYyAyMDI2LiBQdXJwbGUgZGFzaGVkIGxpbmVzIGFuZCBkaWFtb25kcyBvbiB0aGUgbGV2ZWxzIG1hcCBtYXJr"
    "IHN0cmlrZXMgaW4gdGhlIHdpbmRvdy4gU1BZIHN0cmlrZXMgYXJlIGNvbnZlcnRlZCB0byBTUFgtZXF1aXZhbGVudHMgd2l0aCBT"
    "UFgvU1BZID0gMTAuMDM4NyAoZCkgKGNsb3NlcyAyNCBEZWMgMjAyNikuPC9wPgogICAgPGRpdiBjbGFzcz0idGJsd3JhcCI+PHRh"
    "YmxlIGNsYXNzPSJzZnMtdGFiIj4KICAgICAgPHRoZWFkPjx0cj48dGggY2xhc3M9ImwiPkZ1bmQ8L3RoPjx0aCBjbGFzcz0ibCI+"
    "TGVnPC90aD48dGg+U3RyaWtlIChTUFggLyBTUFgtZXEpPC90aD48dGg+RGlzdGFuY2UgdnMgU3BvdDwvdGg+PHRoPkV4cGlyeSAo"
    "RFRFKTwvdGg+PHRoPkNvbnRyYWN0czwvdGg+PHRoIGNsYXNzPSJsIj5WZW51ZTwvdGg+PHRoIGNsYXNzPSJsIj5TdGF0dXM8L3Ro"
    "Pjx0aCBjbGFzcz0ibCI+SG9sZGluZ3MgRGF0ZSAmYW1wOyBTb3VyY2U8L3RoPjwvdHI+PC90aGVhZD4KICAgICAgPHRib2R5Pjx0"
    "ciBjbGFzcz0iIj48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkZ1bmQiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48Yj5IRUxPPC9i"
    "Pjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+U2hvcnQgQ2Fs"
    "bDwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJTdHJpa2UgKFNQWCAvIFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj44"
    "LDA1MSAoZCkgPHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSA4MDI8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSBvcHRp"
    "b24g4oaSIFNQWCBlcS48L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkRpc3RhbmNlIHZzIFNwb3QiPjxzcGFuIGNs"
    "YXNzPSJzZnMtdmFsIj4rOC4zNCUgKGQpPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkV4cGlyeSAoRFRFKSI+PHNwYW4gY2xh"
    "c3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4zMSBEZWMgMjAyNjwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1"
    "YiI+NyBEVEUgKGQpPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJDb250cmFjdHMiPjxzcGFuIGNsYXNzPSJzZnMt"
    "dmFsIj4yMSw0NTA8L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IlZlbnVlIj48c3BhbiBjbGFzcz0ic2ZzLXZh"
    "bCI+U1BZIG9wdGlvbnMgKGxpc3RlZC9GTEVYIG5vdCBzdGF0ZWQgaW4gZmlsZSk8L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRh"
    "dGEtbGFiZWw9IlN0YXR1cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtb3V0Ij5PdXRzaWRlIHdpbmRv"
    "dzwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+KHN0cmlrZSBvdXRzaWRlIOKIkjEwJS8rNiUpPC9zcGFuPjwvc3Bhbj48L3Rk"
    "Pjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iSG9sZGluZ3MgRGF0ZSAmYW1wOyBTb3VyY2UiPjxzcGFuIGNsYXNzPSJzZnMtdmFs"
    "Ij48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+MjQgRGVjIDIwMjY8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPkpQTW9yZ2Fu"
    "IEFNIGRhaWx5IGhvbGRpbmdzIFhMU1ggKENVU0lQIDQ2NjU0UTcyNCk8L3NwYW4+PC9zcGFuPjwvdGQ+PC90cj48dHIgY2xhc3M9"
    "InNmcy1yb3ctaW4iPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iRnVuZCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxiPkhFTE88"
    "L2I+PC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJMZWciPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5Mb25nIFB1"
    "dDwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJTdHJpa2UgKFNQWCAvIFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj43"
    "LDI1OCAoZCkgPHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSA3MjM8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSBvcHRp"
    "b24g4oaSIFNQWCBlcS48L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkRpc3RhbmNlIHZzIFNwb3QiPjxzcGFuIGNs"
    "YXNzPSJzZnMtdmFsIj4tMi4zMyUgKGQpPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkV4cGlyeSAoRFRFKSI+PHNwYW4gY2xh"
    "c3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4zMSBEZWMgMjAyNjwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1"
    "YiI+NyBEVEUgKGQpPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJDb250cmFjdHMiPjxzcGFuIGNsYXNzPSJzZnMt"
    "dmFsIj4yMSw0NTA8L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IlZlbnVlIj48c3BhbiBjbGFzcz0ic2ZzLXZh"
    "bCI+U1BZIG9wdGlvbnMgKGxpc3RlZC9GTEVYIG5vdCBzdGF0ZWQgaW4gZmlsZSk8L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRh"
    "dGEtbGFiZWw9IlN0YXR1cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtaW4iPklOIFdJTkRPVzwvc3Bh"
    "bj48L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkhvbGRpbmdzIERhdGUgJmFtcDsgU291cmNlIj48c3BhbiBj"
    "bGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjI0IERlYyAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMt"
    "c3ViIj5KUE1vcmdhbiBBTSBkYWlseSBob2xkaW5ncyBYTFNYIChDVVNJUCA0NjY1NFE3MjQpPC9zcGFuPjwvc3Bhbj48L3RkPjwv"
    "dHI+PHRyIGNsYXNzPSIiPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iRnVuZCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxiPkhF"
    "TE88L2I+PC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJMZWciPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5TaG9y"
    "dCBQdXQ8L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iU3RyaWtlIChTUFggLyBTUFgtZXEpIj48c3BhbiBjbGFzcz0ic2ZzLXZh"
    "bCI+NiwxMjQgKGQpIDxzcGFuIGNsYXNzPSJzZnMtc3ViIj5TUFkgNjEwPC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj5TUFkg"
    "b3B0aW9uIOKGkiBTUFggZXEuPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJEaXN0YW5jZSB2cyBTcG90Ij48c3Bh"
    "biBjbGFzcz0ic2ZzLXZhbCI+LTE3LjU5JSAoZCk8L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iRXhwaXJ5IChEVEUpIj48c3Bh"
    "biBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjMxIERlYyAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJz"
    "ZnMtc3ViIj43IERURSAoZCk8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkNvbnRyYWN0cyI+PHNwYW4gY2xhc3M9"
    "InNmcy12YWwiPjIxLDQ1MDwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iVmVudWUiPjxzcGFuIGNsYXNzPSJz"
    "ZnMtdmFsIj5TUFkgb3B0aW9ucyAobGlzdGVkL0ZMRVggbm90IHN0YXRlZCBpbiBmaWxlKTwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0i"
    "bCIgZGF0YS1sYWJlbD0iU3RhdHVzIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1vdXQiPk91dHNpZGUg"
    "d2luZG93PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj4oc3RyaWtlIG91dHNpZGUg4oiSMTAlLys2JSk8L3NwYW4+PC9zcGFu"
    "PjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJIb2xkaW5ncyBEYXRlICZhbXA7IFNvdXJjZSI+PHNwYW4gY2xhc3M9InNm"
    "cy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4yNCBEZWMgMjAyNjwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+SlBN"
    "b3JnYW4gQU0gZGFpbHkgaG9sZGluZ3MgWExTWCAoQ1VTSVAgNDY2NTRRNzI0KTwvc3Bhbj48L3NwYW4+PC90ZD48L3RyPjx0ciBj"
    "bGFzcz0iIj48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkZ1bmQiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48Yj5IRUxPPC9iPjwv"
    "c3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+U2hvcnQgQ2FsbDwv"
    "c3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJTdHJpa2UgKFNQWCAvIFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj43LDk3"
    "MSAoZCkgPHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSA3OTQ8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSBvcHRpb24g"
    "4oaSIFNQWCBlcS48L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkRpc3RhbmNlIHZzIFNwb3QiPjxzcGFuIGNsYXNz"
    "PSJzZnMtdmFsIj4rNy4yNiUgKGQpPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkV4cGlyeSAoRFRFKSI+PHNwYW4gY2xhc3M9"
    "InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4yOSBKYW4gMjAyNzwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+"
    "MzYgRFRFIChkKTwvc3Bhbj48L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iQ29udHJhY3RzIj48c3BhbiBjbGFzcz0ic2ZzLXZh"
    "bCI+MjEsNDUwPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJWZW51ZSI+PHNwYW4gY2xhc3M9InNmcy12YWwi"
    "PlNQWSBvcHRpb25zIChsaXN0ZWQvRkxFWCBub3Qgc3RhdGVkIGluIGZpbGUpPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRh"
    "LWxhYmVsPSJTdGF0dXMiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW91dCI+T3V0c2lkZSB3aW5kb3c8"
    "L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPihzdHJpa2Ugb3V0c2lkZSDiiJIxMCUvKzYlOyAzNiBEVEUgKGQpICZndDsgMzAp"
    "PC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iSG9sZGluZ3MgRGF0ZSAmYW1wOyBTb3VyY2UiPjxz"
    "cGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+MjQgRGVjIDIwMjY8L3NwYW4+PHNwYW4gY2xhc3M9"
    "InNmcy1zdWIiPkpQTW9yZ2FuIEFNIGRhaWx5IGhvbGRpbmdzIFhMU1ggKENVU0lQIDQ2NjU0UTcyNCk8L3NwYW4+PC9zcGFuPjwv"
    "dGQ+PC90cj48dHIgY2xhc3M9IiI+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJGdW5kIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+"
    "PGI+SEVMTzwvYj48L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkxlZyI+PHNwYW4gY2xhc3M9InNmcy12YWwi"
    "PkxvbmcgUHV0PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IlN0cmlrZSAoU1BYIC8gU1BYLWVxKSI+PHNwYW4gY2xhc3M9InNm"
    "cy12YWwiPjcsMTg4IChkKSA8c3BhbiBjbGFzcz0ic2ZzLXN1YiI+U1BZIDcxNjwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+"
    "U1BZIG9wdGlvbiDihpIgU1BYIGVxLjwvc3Bhbj48L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iRGlzdGFuY2UgdnMgU3BvdCI+"
    "PHNwYW4gY2xhc3M9InNmcy12YWwiPi0zLjI3JSAoZCk8L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iRXhwaXJ5IChEVEUpIj48"
    "c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjI5IEphbiAyMDI3PC9zcGFuPjxzcGFuIGNsYXNz"
    "PSJzZnMtc3ViIj4zNiBEVEUgKGQpPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJDb250cmFjdHMiPjxzcGFuIGNs"
    "YXNzPSJzZnMtdmFsIj4yMSw0NTA8L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IlZlbnVlIj48c3BhbiBjbGFz"
    "cz0ic2ZzLXZhbCI+U1BZIG9wdGlvbnMgKGxpc3RlZC9GTEVYIG5vdCBzdGF0ZWQgaW4gZmlsZSk8L3NwYW4+PC90ZD48dGQgY2xh"
    "c3M9ImwiIGRhdGEtbGFiZWw9IlN0YXR1cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtb3V0Ij5PdXRz"
    "aWRlIHdpbmRvdzwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+KDM2IERURSAoZCkgJmd0OyAzMCk8L3NwYW4+PC9zcGFuPjwv"
    "dGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJIb2xkaW5ncyBEYXRlICZhbXA7IFNvdXJjZSI+PHNwYW4gY2xhc3M9InNmcy12"
    "YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4yNCBEZWMgMjAyNjwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+SlBNb3Jn"
    "YW4gQU0gZGFpbHkgaG9sZGluZ3MgWExTWCAoQ1VTSVAgNDY2NTRRNzI0KTwvc3Bhbj48L3NwYW4+PC90ZD48L3RyPjx0ciBjbGFz"
    "cz0iIj48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkZ1bmQiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48Yj5IRUxPPC9iPjwvc3Bh"
    "bj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+U2hvcnQgUHV0PC9zcGFu"
    "PjwvdGQ+PHRkIGRhdGEtbGFiZWw9IlN0cmlrZSAoU1BYIC8gU1BYLWVxKSI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjYsMDczIChk"
    "KSA8c3BhbiBjbGFzcz0ic2ZzLXN1YiI+U1BZIDYwNTwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+U1BZIG9wdGlvbiDihpIg"
    "U1BYIGVxLjwvc3Bhbj48L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iRGlzdGFuY2UgdnMgU3BvdCI+PHNwYW4gY2xhc3M9InNm"
    "cy12YWwiPi0xOC4yNyUgKGQpPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkV4cGlyeSAoRFRFKSI+PHNwYW4gY2xhc3M9InNm"
    "cy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4yOSBKYW4gMjAyNzwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+MzYg"
    "RFRFIChkKTwvc3Bhbj48L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iQ29udHJhY3RzIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+"
    "MjEsNDUwPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJWZW51ZSI+PHNwYW4gY2xhc3M9InNmcy12YWwiPlNQ"
    "WSBvcHRpb25zIChsaXN0ZWQvRkxFWCBub3Qgc3RhdGVkIGluIGZpbGUpPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxh"
    "YmVsPSJTdGF0dXMiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW91dCI+T3V0c2lkZSB3aW5kb3c8L3Nw"
    "YW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPihzdHJpa2Ugb3V0c2lkZSDiiJIxMCUvKzYlOyAzNiBEVEUgKGQpICZndDsgMzApPC9z"
    "cGFuPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iSG9sZGluZ3MgRGF0ZSAmYW1wOyBTb3VyY2UiPjxzcGFu"
    "IGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+MjQgRGVjIDIwMjY8L3NwYW4+PHNwYW4gY2xhc3M9InNm"
    "cy1zdWIiPkpQTW9yZ2FuIEFNIGRhaWx5IGhvbGRpbmdzIFhMU1ggKENVU0lQIDQ2NjU0UTcyNCk8L3NwYW4+PC9zcGFuPjwvdGQ+"
    "PC90cj48dHIgY2xhc3M9IiI+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJGdW5kIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PGI+"
    "SEVMTzwvYj48L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkxlZyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPlNo"
    "b3J0IENhbGw8L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iU3RyaWtlIChTUFggLyBTUFgtZXEpIj48c3BhbiBjbGFzcz0ic2Zz"
    "LXZhbCI+Nyw3MzAgKGQpIDxzcGFuIGNsYXNzPSJzZnMtc3ViIj5TUFkgNzcwPC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj5T"
    "UFkgb3B0aW9uIOKGkiBTUFggZXEuPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJEaXN0YW5jZSB2cyBTcG90Ij48"
    "c3BhbiBjbGFzcz0ic2ZzLXZhbCI+KzQuMDIlIChkKTwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJFeHBpcnkgKERURSkiPjxz"
    "cGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+MjYgRmViIDIwMjc8L3NwYW4+PHNwYW4gY2xhc3M9"
    "InNmcy1zdWIiPjY0IERURSAoZCk8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkNvbnRyYWN0cyI+PHNwYW4gY2xh"
    "c3M9InNmcy12YWwiPjIxLDQ1MDwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iVmVudWUiPjxzcGFuIGNsYXNz"
    "PSJzZnMtdmFsIj5TUFkgb3B0aW9ucyAobGlzdGVkL0ZMRVggbm90IHN0YXRlZCBpbiBmaWxlKTwvc3Bhbj48L3RkPjx0ZCBjbGFz"
    "cz0ibCIgZGF0YS1sYWJlbD0iU3RhdHVzIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1vdXQiPk91dHNp"
    "ZGUgd2luZG93PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj4oNjQgRFRFIChkKSAmZ3Q7IDMwKTwvc3Bhbj48L3NwYW4+PC90"
    "ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkhvbGRpbmdzIERhdGUgJmFtcDsgU291cmNlIj48c3BhbiBjbGFzcz0ic2ZzLXZh"
    "bCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjI0IERlYyAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj5KUE1vcmdh"
    "biBBTSBkYWlseSBob2xkaW5ncyBYTFNYIChDVVNJUCA0NjY1NFE3MjQpPC9zcGFuPjwvc3Bhbj48L3RkPjwvdHI+PHRyIGNsYXNz"
    "PSIiPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iRnVuZCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxiPkhFTE88L2I+PC9zcGFu"
    "PjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJMZWciPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5Mb25nIFB1dDwvc3Bhbj48"
    "L3RkPjx0ZCBkYXRhLWxhYmVsPSJTdHJpa2UgKFNQWCAvIFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj42LDk2NyAoZCkg"
    "PHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSA2OTQ8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSBvcHRpb24g4oaSIFNQ"
    "WCBlcS48L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkRpc3RhbmNlIHZzIFNwb3QiPjxzcGFuIGNsYXNzPSJzZnMt"
    "dmFsIj4tNi4yNSUgKGQpPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkV4cGlyeSAoRFRFKSI+PHNwYW4gY2xhc3M9InNmcy12"
    "YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4yNiBGZWIgMjAyNzwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+NjQgRFRF"
    "IChkKTwvc3Bhbj48L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iQ29udHJhY3RzIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+MjEs"
    "NDUwPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJWZW51ZSI+PHNwYW4gY2xhc3M9InNmcy12YWwiPlNQWSBv"
    "cHRpb25zIChsaXN0ZWQvRkxFWCBub3Qgc3RhdGVkIGluIGZpbGUpPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVs"
    "PSJTdGF0dXMiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW91dCI+T3V0c2lkZSB3aW5kb3c8L3NwYW4+"
    "PHNwYW4gY2xhc3M9InNmcy1zdWIiPig2NCBEVEUgKGQpICZndDsgMzApPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIg"
    "ZGF0YS1sYWJlbD0iSG9sZGluZ3MgRGF0ZSAmYW1wOyBTb3VyY2UiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0i"
    "c2ZzLW5vd3JhcCI+MjQgRGVjIDIwMjY8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPkpQTW9yZ2FuIEFNIGRhaWx5IGhvbGRp"
    "bmdzIFhMU1ggKENVU0lQIDQ2NjU0UTcyNCk8L3NwYW4+PC9zcGFuPjwvdGQ+PC90cj48dHIgY2xhc3M9IiI+PHRkIGNsYXNzPSJs"
    "IiBkYXRhLWxhYmVsPSJGdW5kIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PGI+SEVMTzwvYj48L3NwYW4+PC90ZD48dGQgY2xhc3M9"
    "ImwiIGRhdGEtbGFiZWw9IkxlZyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPlNob3J0IFB1dDwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxh"
    "YmVsPSJTdHJpa2UgKFNQWCAvIFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj41LDg3MyAoZCkgPHNwYW4gY2xhc3M9InNm"
    "cy1zdWIiPlNQWSA1ODU8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSBvcHRpb24g4oaSIFNQWCBlcS48L3NwYW4+PC9z"
    "cGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkRpc3RhbmNlIHZzIFNwb3QiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj4tMjAuOTclIChk"
    "KTwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJFeHBpcnkgKERURSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFz"
    "cz0ic2ZzLW5vd3JhcCI+MjYgRmViIDIwMjc8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPjY0IERURSAoZCk8L3NwYW4+PC9z"
    "cGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkNvbnRyYWN0cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjIxLDQ1MDwvc3Bhbj48L3Rk"
    "Pjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iVmVudWUiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5TUFkgb3B0aW9ucyAobGlzdGVk"
    "L0ZMRVggbm90IHN0YXRlZCBpbiBmaWxlKTwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iU3RhdHVzIj48c3Bh"
    "biBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1vdXQiPk91dHNpZGUgd2luZG93PC9zcGFuPjxzcGFuIGNsYXNzPSJz"
    "ZnMtc3ViIj4oc3RyaWtlIG91dHNpZGUg4oiSMTAlLys2JTsgNjQgRFRFIChkKSAmZ3Q7IDMwKTwvc3Bhbj48L3NwYW4+PC90ZD48"
    "dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkhvbGRpbmdzIERhdGUgJmFtcDsgU291cmNlIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+"
    "PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjI0IERlYyAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj5KUE1vcmdhbiBB"
    "TSBkYWlseSBob2xkaW5ncyBYTFNYIChDVVNJUCA0NjY1NFE3MjQpPC9zcGFuPjwvc3Bhbj48L3RkPjwvdHI+PHRyIGNsYXNzPSIi"
    "Pjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iRnVuZCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxiPkpIRVFYPC9iPjwvc3Bhbj48"
    "L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+U2hvcnQgQ2FsbDwvc3Bhbj48"
    "L3RkPjx0ZCBkYXRhLWxhYmVsPSJTdHJpa2UgKFNQWCAvIFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj44LDA2MDxzcGFu"
    "IGNsYXNzPSJzZnMtc3ViIj5TUFggKEVTIE1vbnRoLUVuZCBmdXR1cmVzIG9wdGlvbnMpPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBk"
    "YXRhLWxhYmVsPSJEaXN0YW5jZSB2cyBTcG90Ij48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+KzguNDclIChkKTwvc3Bhbj48L3RkPjx0"
    "ZCBkYXRhLWxhYmVsPSJFeHBpcnkgKERURSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+"
    "MzEgRGVjIDIwMjY8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPjcgRFRFIChkKTwvc3Bhbj48L3NwYW4+PC90ZD48dGQgZGF0"
    "YS1sYWJlbD0iQ29udHJhY3RzIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+MjMsMjQxPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBk"
    "YXRhLWxhYmVsPSJWZW51ZSI+PHNwYW4gY2xhc3M9InNmcy12YWwiPkVTIE1vbnRoLUVuZCBmdXR1cmVzIG9wdGlvbnM8L3NwYW4+"
    "PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IlN0YXR1cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJz"
    "ZnMtb3V0Ij5PdXRzaWRlIHdpbmRvdzwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+KHN0cmlrZSBvdXRzaWRlIOKIkjEwJS8r"
    "NiUpPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iSG9sZGluZ3MgRGF0ZSAmYW1wOyBTb3VyY2Ui"
    "PjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+MjQgRGVjIDIwMjY8L3NwYW4+PHNwYW4gY2xh"
    "c3M9InNmcy1zdWIiPkVTIE1vbnRoLUVuZCBmdXR1cmVzIG9wdGlvbnMgT0kgaW5mZXJyZWQgKHByZS1OLVBPUlQpOiBAVGFpbFRo"
    "YXRXYWdzRG9nIHBvc3QgMjcgRGVjIDIwMjYsIG5leHRTaWduYWxzLmNvbSBncmFwaGljcywgbGlzdGVkIEVTIGZ1dHVyZXMgb3B0"
    "aW9ucywgcHJlbGltaW5hcnk8L3NwYW4+PC9zcGFuPjwvdGQ+PC90cj48dHIgY2xhc3M9InNmcy1yb3ctaW4iPjx0ZCBjbGFzcz0i"
    "bCIgZGF0YS1sYWJlbD0iRnVuZCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxiPkpIRVFYPC9iPjwvc3Bhbj48L3RkPjx0ZCBjbGFz"
    "cz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+TG9uZyBQdXQ8L3NwYW4+PC90ZD48dGQgZGF0YS1s"
    "YWJlbD0iU3RyaWtlIChTUFggLyBTUFgtZXEpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+NywyNDU8c3BhbiBjbGFzcz0ic2ZzLXN1"
    "YiI+U1BYIChFUyBNb250aC1FbmQgZnV0dXJlcyBvcHRpb25zKTwvc3Bhbj48L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iRGlz"
    "dGFuY2UgdnMgU3BvdCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPi0yLjUwJSAoZCk8L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0i"
    "RXhwaXJ5IChEVEUpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjMxIERlYyAyMDI2PC9z"
    "cGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj43IERURSAoZCk8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkNvbnRy"
    "YWN0cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjIzLDI0Njwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iVmVu"
    "dWUiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5FUyBNb250aC1FbmQgZnV0dXJlcyBvcHRpb25zPC9zcGFuPjwvdGQ+PHRkIGNsYXNz"
    "PSJsIiBkYXRhLWxhYmVsPSJTdGF0dXMiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLWluIj5JTiBXSU5E"
    "T1c8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJIb2xkaW5ncyBEYXRlICZhbXA7IFNvdXJjZSI+"
    "PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4yNCBEZWMgMjAyNjwvc3Bhbj48c3BhbiBjbGFz"
    "cz0ic2ZzLXN1YiI+RVMgTW9udGgtRW5kIGZ1dHVyZXMgb3B0aW9ucyBPSSBpbmZlcnJlZCAocHJlLU4tUE9SVCk6IEBUYWlsVGhh"
    "dFdhZ3NEb2cgcG9zdCAyNyBEZWMgMjAyNiwgbmV4dFNpZ25hbHMuY29tIGdyYXBoaWNzLCBsaXN0ZWQgRVMgZnV0dXJlcyBvcHRp"
    "b25zLCBwcmVsaW1pbmFyeTwvc3Bhbj48L3NwYW4+PC90ZD48L3RyPjx0ciBjbGFzcz0iIj48dGQgY2xhc3M9ImwiIGRhdGEtbGFi"
    "ZWw9IkZ1bmQiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48Yj5KSEVRWDwvYj48L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEt"
    "bGFiZWw9IkxlZyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPlNob3J0IFB1dDwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJTdHJp"
    "a2UgKFNQWCAvIFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj42LDExMDxzcGFuIGNsYXNzPSJzZnMtc3ViIj5TUFggKEVT"
    "IE1vbnRoLUVuZCBmdXR1cmVzIG9wdGlvbnMpPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJEaXN0YW5jZSB2cyBT"
    "cG90Ij48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+LTE3Ljc4JSAoZCk8L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iRXhwaXJ5IChE"
    "VEUpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjMxIERlYyAyMDI2PC9zcGFuPjxzcGFu"
    "IGNsYXNzPSJzZnMtc3ViIj43IERURSAoZCk8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkNvbnRyYWN0cyI+PHNw"
    "YW4gY2xhc3M9InNmcy12YWwiPjIzLDI0MTwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iVmVudWUiPjxzcGFu"
    "IGNsYXNzPSJzZnMtdmFsIj5FUyBNb250aC1FbmQgZnV0dXJlcyBvcHRpb25zPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRh"
    "LWxhYmVsPSJTdGF0dXMiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW91dCI+T3V0c2lkZSB3aW5kb3c8"
    "L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPihzdHJpa2Ugb3V0c2lkZSDiiJIxMCUvKzYlKTwvc3Bhbj48L3NwYW4+PC90ZD48"
    "dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkhvbGRpbmdzIERhdGUgJmFtcDsgU291cmNlIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+"
    "PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjI0IERlYyAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj5FUyBNb250aC1F"
    "bmQgZnV0dXJlcyBvcHRpb25zIE9JIGluZmVycmVkIChwcmUtTi1QT1JUKTogQFRhaWxUaGF0V2Fnc0RvZyBwb3N0IDI3IERlYyAy"
    "MDI2LCBuZXh0U2lnbmFscy5jb20gZ3JhcGhpY3MsIGxpc3RlZCBFUyBmdXR1cmVzIG9wdGlvbnMsIHByZWxpbWluYXJ5PC9zcGFu"
    "Pjwvc3Bhbj48L3RkPjwvdHI+PHRyIGNsYXNzPSJzZnMtcm93LWluIj48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkZ1bmQiPjxz"
    "cGFuIGNsYXNzPSJzZnMtdmFsIj48Yj5QSkFOPC9iPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48"
    "c3BhbiBjbGFzcz0ic2ZzLXZhbCI+U2hvcnQgQ2FsbCAoRkxFWCk8L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iU3RyaWtlIChT"
    "UFggLyBTUFgtZXEpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+Nyw2ODggKGQpIDxzcGFuIGNsYXNzPSJzZnMtc3ViIj5TUFkgNzY1"
    "Ljg2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj5TUFkgRkxFWCDihpIgU1BYIGVxLjwvc3Bhbj48L3NwYW4+PC90ZD48dGQg"
    "ZGF0YS1sYWJlbD0iRGlzdGFuY2UgdnMgU3BvdCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPiszLjQ2JSAoZCk8L3NwYW4+PC90ZD48"
    "dGQgZGF0YS1sYWJlbD0iRXhwaXJ5IChEVEUpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAi"
    "PjMxIERlYyAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj43IERURSAoZCk8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRh"
    "dGEtbGFiZWw9IkNvbnRyYWN0cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjE5LDg5Mjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIg"
    "ZGF0YS1sYWJlbD0iVmVudWUiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5DYm9lIEZMRVggU1BZPC9zcGFuPjwvdGQ+PHRkIGNsYXNz"
    "PSJsIiBkYXRhLWxhYmVsPSJTdGF0dXMiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLWluIj5JTiBXSU5E"
    "T1c8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJIb2xkaW5ncyBEYXRlICZhbXA7IFNvdXJjZSI+"
    "PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4zMSBKdWwgMjAyNjwvc3Bhbj48c3BhbiBjbGFz"
    "cz0ic2ZzLXN1YiI+U0VDIEZvcm0gTi1QT1JULCBwZXJpb2QgMjAyNi0wNy0zMSwgYWNjZXNzaW9uIDAwMDA4OTQxODktMjYtMDI4"
    "MzU0IChkYWlseSBob2xkaW5ncyBDU1YgdW5hdmFpbGFibGUpPC9zcGFuPjwvc3Bhbj48L3RkPjwvdHI+PHRyIGNsYXNzPSJzZnMt"
    "cm93LWluIj48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkZ1bmQiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48Yj5QSkFOPC9iPjwv"
    "c3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+TG9uZyBQdXQgKEZM"
    "RVgpPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IlN0cmlrZSAoU1BYIC8gU1BYLWVxKSI+PHNwYW4gY2xhc3M9InNmcy12YWwi"
    "PjYsODQ2IChkKSA8c3BhbiBjbGFzcz0ic2ZzLXN1YiI+U1BZIDY4MS45Mjwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+U1BZ"
    "IEZMRVgg4oaSIFNQWCBlcS48L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkRpc3RhbmNlIHZzIFNwb3QiPjxzcGFu"
    "IGNsYXNzPSJzZnMtdmFsIj4tNy44OCUgKGQpPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkV4cGlyeSAoRFRFKSI+PHNwYW4g"
    "Y2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4zMSBEZWMgMjAyNjwvc3Bhbj48c3BhbiBjbGFzcz0ic2Zz"
    "LXN1YiI+NyBEVEUgKGQpPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJDb250cmFjdHMiPjxzcGFuIGNsYXNzPSJz"
    "ZnMtdmFsIj4xOSw4OTI8L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IlZlbnVlIj48c3BhbiBjbGFzcz0ic2Zz"
    "LXZhbCI+Q2JvZSBGTEVYIFNQWTwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iU3RhdHVzIj48c3BhbiBjbGFz"
    "cz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1pbiI+SU4gV0lORE9XPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIg"
    "ZGF0YS1sYWJlbD0iSG9sZGluZ3MgRGF0ZSAmYW1wOyBTb3VyY2UiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0i"
    "c2ZzLW5vd3JhcCI+MzEgSnVsIDIwMjY8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPlNFQyBGb3JtIE4tUE9SVCwgcGVyaW9k"
    "IDIwMjYtMDctMzEsIGFjY2Vzc2lvbiAwMDAwODk0MTg5LTI2LTAyODM1NCAoZGFpbHkgaG9sZGluZ3MgQ1NWIHVuYXZhaWxhYmxl"
    "KTwvc3Bhbj48L3NwYW4+PC90ZD48L3RyPjx0ciBjbGFzcz0iIj48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkZ1bmQiPjxzcGFu"
    "IGNsYXNzPSJzZnMtdmFsIj48Yj5QSkFOPC9iPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48c3Bh"
    "biBjbGFzcz0ic2ZzLXZhbCI+U2hvcnQgUHV0IChGTEVYKTwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJTdHJpa2UgKFNQWCAv"
    "IFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj41LDgxOSAoZCkgPHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSA1NzkuNjM8"
    "L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWSBGTEVYIOKGkiBTUFggZXEuPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRh"
    "LWxhYmVsPSJEaXN0YW5jZSB2cyBTcG90Ij48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+LTIxLjcwJSAoZCk8L3NwYW4+PC90ZD48dGQg"
    "ZGF0YS1sYWJlbD0iRXhwaXJ5IChEVEUpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjMx"
    "IERlYyAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj43IERURSAoZCk8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEt"
    "bGFiZWw9IkNvbnRyYWN0cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjE5LDg5Mjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0"
    "YS1sYWJlbD0iVmVudWUiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5DYm9lIEZMRVggU1BZPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJs"
    "IiBkYXRhLWxhYmVsPSJTdGF0dXMiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW91dCI+T3V0c2lkZSB3"
    "aW5kb3c8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPihzdHJpa2Ugb3V0c2lkZSDiiJIxMCUvKzYlKTwvc3Bhbj48L3NwYW4+"
    "PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkhvbGRpbmdzIERhdGUgJmFtcDsgU291cmNlIj48c3BhbiBjbGFzcz0ic2Zz"
    "LXZhbCI+PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjMxIEp1bCAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj5TRUMg"
    "Rm9ybSBOLVBPUlQsIHBlcmlvZCAyMDI2LTA3LTMxLCBhY2Nlc3Npb24gMDAwMDg5NDE4OS0yNi0wMjgzNTQgKGRhaWx5IGhvbGRp"
    "bmdzIENTViB1bmF2YWlsYWJsZSk8L3NwYW4+PC9zcGFuPjwvdGQ+PC90cj48dHIgY2xhc3M9IiI+PHRkIGNsYXNzPSJsIiBkYXRh"
    "LWxhYmVsPSJGdW5kIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PGI+UEpBTjwvYj48L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRh"
    "dGEtbGFiZWw9IkxlZyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPkxvbmcgQ2FsbCAoRkxFWCk8L3NwYW4+PC90ZD48dGQgZGF0YS1s"
    "YWJlbD0iU3RyaWtlIChTUFggLyBTUFgtZXEpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+NjggKGQpIDxzcGFuIGNsYXNzPSJzZnMt"
    "c3ViIj5TUFkgNi44Mjwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+U1BZIEZMRVgg4oaSIFNQWCBlcS48L3NwYW4+PC9zcGFu"
    "PjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkRpc3RhbmNlIHZzIFNwb3QiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj4tOTkuMDglIChkKTwv"
    "c3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJFeHBpcnkgKERURSkiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0i"
    "c2ZzLW5vd3JhcCI+MzEgRGVjIDIwMjY8L3NwYW4+PHNwYW4gY2xhc3M9InNmcy1zdWIiPjcgRFRFIChkKTwvc3Bhbj48L3NwYW4+"
    "PC90ZD48dGQgZGF0YS1sYWJlbD0iQ29udHJhY3RzIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+MTksODkyPC9zcGFuPjwvdGQ+PHRk"
    "IGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJWZW51ZSI+PHNwYW4gY2xhc3M9InNmcy12YWwiPkNib2UgRkxFWCBTUFk8L3NwYW4+PC90"
    "ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IlN0YXR1cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMt"
    "b3V0Ij5PdXRzaWRlIHdpbmRvdzwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+KHN0cmlrZSBvdXRzaWRlIOKIkjEwJS8rNiUp"
    "PC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iSG9sZGluZ3MgRGF0ZSAmYW1wOyBTb3VyY2UiPjxz"
    "cGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+MzEgSnVsIDIwMjY8L3NwYW4+PHNwYW4gY2xhc3M9"
    "InNmcy1zdWIiPlNFQyBGb3JtIE4tUE9SVCwgcGVyaW9kIDIwMjYtMDctMzEsIGFjY2Vzc2lvbiAwMDAwODk0MTg5LTI2LTAyODM1"
    "NCAoZGFpbHkgaG9sZGluZ3MgQ1NWIHVuYXZhaWxhYmxlKTwvc3Bhbj48L3NwYW4+PC90ZD48L3RyPjx0ciBjbGFzcz0ic2ZzLXJv"
    "dy1pbiI+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJGdW5kIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PGI+U1BZSTwvYj48L3Nw"
    "YW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkxlZyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPlNob3J0IENhbGw8L3Nw"
    "YW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iU3RyaWtlIChTUFggLyBTUFgtZXEpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+Nyw2MDA8"
    "c3BhbiBjbGFzcz0ic2ZzLXN1YiI+U1BYPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJEaXN0YW5jZSB2cyBTcG90"
    "Ij48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+KzIuMjglIChkKTwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJFeHBpcnkgKERURSki"
    "PjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+MTUgSmFuIDIwMjc8L3NwYW4+PHNwYW4gY2xh"
    "c3M9InNmcy1zdWIiPjIyIERURSAoZCk8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkNvbnRyYWN0cyI+PHNwYW4g"
    "Y2xhc3M9InNmcy12YWwiPjUsNTg2PC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJWZW51ZSI+PHNwYW4gY2xh"
    "c3M9InNmcy12YWwiPkNib2UgU1BYPC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVsPSJTdGF0dXMiPjxzcGFuIGNs"
    "YXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLWluIj5JTiBXSU5ET1c8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJs"
    "IiBkYXRhLWxhYmVsPSJIb2xkaW5ncyBEYXRlICZhbXA7IFNvdXJjZSI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNz"
    "PSJzZnMtbm93cmFwIj4yOCBEZWMgMjAyNjwvc3Bhbj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+TkVPUyBkYWlseSBob2xkaW5ncyBD"
    "U1Y8L3NwYW4+PC9zcGFuPjwvdGQ+PC90cj48dHIgY2xhc3M9InNmcy1yb3ctaW4iPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0i"
    "RnVuZCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxiPlNQWUk8L2I+PC9zcGFuPjwvdGQ+PHRkIGNsYXNzPSJsIiBkYXRhLWxhYmVs"
    "PSJMZWciPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5TaG9ydCBDYWxsPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IlN0cmlrZSAo"
    "U1BYIC8gU1BYLWVxKSI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjcsNTAwPHNwYW4gY2xhc3M9InNmcy1zdWIiPlNQWDwvc3Bhbj48"
    "L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iRGlzdGFuY2UgdnMgU3BvdCI+PHNwYW4gY2xhc3M9InNmcy12YWwiPiswLjkzJSAo"
    "ZCk8L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iRXhwaXJ5IChEVEUpIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xh"
    "c3M9InNmcy1ub3dyYXAiPjE1IEphbiAyMDI3PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj4yMiBEVEUgKGQpPC9zcGFuPjwv"
    "c3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJDb250cmFjdHMiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj41LDU4Njwvc3Bhbj48L3Rk"
    "Pjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iVmVudWUiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj5DYm9lIFNQWDwvc3Bhbj48L3Rk"
    "Pjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iU3RhdHVzIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+PHNwYW4gY2xhc3M9InNmcy1p"
    "biI+SU4gV0lORE9XPC9zcGFuPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iSG9sZGluZ3MgRGF0ZSAmYW1w"
    "OyBTb3VyY2UiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48c3BhbiBjbGFzcz0ic2ZzLW5vd3JhcCI+MjggRGVjIDIwMjY8L3NwYW4+"
    "PHNwYW4gY2xhc3M9InNmcy1zdWIiPk5FT1MgZGFpbHkgaG9sZGluZ3MgQ1NWPC9zcGFuPjwvc3Bhbj48L3RkPjwvdHI+PHRyIGNs"
    "YXNzPSJzZnMtcm93LWluIj48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkZ1bmQiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj48Yj5Y"
    "WUxEPC9iPjwvc3Bhbj48L3RkPjx0ZCBjbGFzcz0ibCIgZGF0YS1sYWJlbD0iTGVnIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+U2hv"
    "cnQgQ2FsbDwvc3Bhbj48L3RkPjx0ZCBkYXRhLWxhYmVsPSJTdHJpa2UgKFNQWCAvIFNQWC1lcSkiPjxzcGFuIGNsYXNzPSJzZnMt"
    "dmFsIj43LDI4MDxzcGFuIGNsYXNzPSJzZnMtc3ViIj5TUFg8L3NwYW4+PC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkRpc3Rh"
    "bmNlIHZzIFNwb3QiPjxzcGFuIGNsYXNzPSJzZnMtdmFsIj4tMi4wMyUgKGQpPC9zcGFuPjwvdGQ+PHRkIGRhdGEtbGFiZWw9IkV4"
    "cGlyeSAoRFRFKSI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtbm93cmFwIj4xNSBKYW4gMjAyNzwvc3Bh"
    "bj48c3BhbiBjbGFzcz0ic2ZzLXN1YiI+MjIgRFRFIChkKTwvc3Bhbj48L3NwYW4+PC90ZD48dGQgZGF0YS1sYWJlbD0iQ29udHJh"
    "Y3RzIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+NCw2MDE8L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IlZlbnVl"
    "Ij48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+Q2JvZSBTUFg8L3NwYW4+PC90ZD48dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IlN0YXR1"
    "cyI+PHNwYW4gY2xhc3M9InNmcy12YWwiPjxzcGFuIGNsYXNzPSJzZnMtaW4iPklOIFdJTkRPVzwvc3Bhbj48L3NwYW4+PC90ZD48"
    "dGQgY2xhc3M9ImwiIGRhdGEtbGFiZWw9IkhvbGRpbmdzIERhdGUgJmFtcDsgU291cmNlIj48c3BhbiBjbGFzcz0ic2ZzLXZhbCI+"
    "PHNwYW4gY2xhc3M9InNmcy1ub3dyYXAiPjI0IERlYyAyMDI2PC9zcGFuPjxzcGFuIGNsYXNzPSJzZnMtc3ViIj5HbG9iYWwgWCBk"
    "YWlseSBob2xkaW5ncyBDU1Y8L3NwYW4+PC9zcGFuPjwvdGQ+PC90cj48L3Rib2R5PgogICAgPC90YWJsZT48L2Rpdj4KICAgIDxw"
    "IGNsYXNzPSJjYXAgc2ZzLW5vdGUiPkVTIE1vbnRoLUVuZCBmdXR1cmVzIG9wdGlvbnMgYW5kIFNQWSBGTEVYIGxlZ3MgYXJlIHBs"
    "b3R0ZWQgYXMgbGV2ZWwgbWFya2VycyBvbmx5IGFuZCBhcmUgbm90IGFkZGVkIHRvIHRoZSBDYm9lIFNQWCBkZWFsZXItZ2FtbWEg"
    "Y3VydmU7IG11dHVhbC1mdW5kIEpIRVFYIGxlZ3MgcmVmbGVjdCBFUyBNb250aC1FbmQgZnV0dXJlcyBvcHRpb25zIE9JIGluZmVy"
    "ZW5jZSB1bnRpbCBGb3JtIE4tUE9SVCBpcyBmaWxlZC48L3A+CiAgICA8cCBjbGFzcz0iY2FwIHNmcy1ub3RlIj5CQUxUOiBjdXJy"
    "ZW50IHN0cmlrZXMgdW5hdmFpbGFibGUuIERhaWx5IGhvbGRpbmdzIGNvdWxkIG5vdCBiZSBmZXRjaGVkIChpbm5vdmF0b3JldGZz"
    "LmNvbSByZWRpcmVjdHMgdG8gaXRzIG5ldyBhc3NldC1tYW5hZ2VyIHNpdGUsIHdob3NlIHBhZ2UgZG9lcyBub3QgZXhwb3NlIGhv"
    "bGRpbmdzIHRvIGEgcGxhaW4gZG93bmxvYWQpLiBUaGUgbGF0ZXN0IHB1YmxpYyBTRUMgTi1QT1JUIChob2xkaW5ncyBhcyBvZiAz"
    "MSBKdWwgMjAyNikgbGlzdHMgb25seSBsZWdzIHRoYXQgZXhwaXJlZCAzMCBTZXAgMjAyNiwgc28gbm8gQkFMVCBzdHJpa2UgaXMg"
    "c2hvd24uPC9wPgogICAgPHAgY2xhc3M9ImNhcCBzZnMtbm90ZSI+UEpBTiBsZWdzIGNvbWUgZnJvbSBpdHMgU0VDIE4tUE9SVCBo"
    "b2xkaW5ncyBhcyBvZiAzMSBKdWwgMjAyNiAoZmlsZWQgMjggU2VwIDIwMjYpLCBub3QgYSBkYWlseSBmaWxlOyB0aGV5IGV4cGly"
    "ZSAzMSBEZWMgMjAyNi4gU1BZSSBob2xkaW5ncyBhcmUgZGF0ZWQgMjggRGVjIDIwMjYgYXMgcHVibGlzaGVkIGJ5IE5FT1MuIEpI"
    "RVFYIGxhdGVzdCBTRUMgTi1QT1JUIChwZXJpb2QgMzAgU2VwIDIwMjYsIGZpbGVkIDMwIE5vdiAyMDI2KSBzaG93cyB0aGUgcHJp"
    "b3IgY29sbGFyLCB3aGljaCBleHBpcmVkIDMwIFNlcCAyMDI2IChzaG9ydCA3LDg5MCBjYWxsIC8gbG9uZyA3LDA5MCBwdXQgLyBz"
    "aG9ydCA1LDk5MCBwdXQsIDIzLDI4NyBjb250cmFjdHMpOyB0aGUgY3VycmVudCAzMSBEZWMgbGVncyBhcmUgdGhlIEVTIE1vbnRo"
    "LUVuZCBmdXR1cmVzIG9wdGlvbnMgT0kgaW5mZXJlbmNlIGFib3ZlLjwvcD4KICA8L2Rpdj4="
)
_OVERLAY_B64 = (
    "PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA3NjAgMTE0MiIgcm9sZT0iaW1nIiBh"
    "cmlhLWxhYmVsPSJTUFggbGV2ZWxzIG1hcCB3aXRoIHN0cmF0ZWd5LWZ1bmQgc3RyaWtlcyIgY2xhc3M9InN2Z2NoYXJ0IiBpZD0i"
    "bGV2ZWxzLW1hcC1vdmVybGF5Ij48dGV4dCB4PSIxNiIgeT0iMjIiIGZvbnQtc2l6ZT0iMTUiIGZvbnQtd2VpZ2h0PSI3MDAiIGZp"
    "bGw9IiMwZjE3MmEiPlNQWCBMZXZlbHMgTWFwIMK3IGNsb3NlIFRodSAyNCBEZWMgMjAyNjwvdGV4dD48dGV4dCB4PSI3NDQiIHk9"
    "IjIyIiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNmQyOGQ5Ij5BeGlzIHdpZGVuZWQgdG8gdGhlIGxv"
    "b2tvdXQgd2luZG93IOKIkjEwJS8rNiUgKDYsNjg44oCTNyw4NzcpPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjEw"
    "NzYuMCIgeTI9IjEwNzYuMCIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9IjEwODAuMCIgZm9udC1zaXplPSIxMSIg"
    "dGV4dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+Niw3MDA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iMTAz"
    "Mi45IiB5Mj0iMTAzMi45IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iMTAzNi45IiBmb250LXNpemU9IjExIiB0"
    "ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj42LDc1MDwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSI5ODku"
    "OCIgeTI9Ijk4OS44IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iOTkzLjgiIGZvbnQtc2l6ZT0iMTEiIHRleHQt"
    "YW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0OGIiPjYsODAwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9Ijk0Ni43IiB5"
    "Mj0iOTQ2LjciIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9IjY0IiB5PSI5NTAuNyIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNo"
    "b3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+Niw4NTA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iOTAzLjYiIHkyPSI5"
    "MDMuNiIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9IjkwNy42IiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0i"
    "ZW5kIiBmaWxsPSIjNjQ3NDhiIj42LDkwMDwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSI4NjAuNSIgeTI9Ijg2MC41"
    "IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iODY0LjUiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQi"
    "IGZpbGw9IiM2NDc0OGIiPjYsOTUwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjgxNy40IiB5Mj0iODE3LjQiIHN0"
    "cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9IjY0IiB5PSI4MjEuNCIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmls"
    "bD0iIzY0NzQ4YiI+NywwMDA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iNzc0LjMiIHkyPSI3NzQuMyIgc3Ryb2tl"
    "PSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9Ijc3OC4zIiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIj"
    "NjQ3NDhiIj43LDA1MDwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSI3MzEuMiIgeTI9IjczMS4yIiBzdHJva2U9IiNl"
    "ZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iNzM1LjIiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0"
    "OGIiPjcsMTAwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjY4OC4xIiB5Mj0iNjg4LjEiIHN0cm9rZT0iI2VlZjFm"
    "NSIvPjx0ZXh0IHg9IjY0IiB5PSI2OTIuMSIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+"
    "NywxNTA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iNjQ1LjAiIHkyPSI2NDUuMCIgc3Ryb2tlPSIjZWVmMWY1Ii8+"
    "PHRleHQgeD0iNjQiIHk9IjY0OS4wIiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDIw"
    "MDwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSI2MDEuOSIgeTI9IjYwMS45IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4"
    "dCB4PSI2NCIgeT0iNjA1LjkiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0OGIiPjcsMjUwPC90"
    "ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjU1OC44IiB5Mj0iNTU4LjgiIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9"
    "IjY0IiB5PSI1NjIuOCIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+NywzMDA8L3RleHQ+"
    "PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iNTE1LjciIHkyPSI1MTUuNyIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQi"
    "IHk9IjUxOS43IiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDM1MDwvdGV4dD48bGlu"
    "ZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSI0NzIuNiIgeTI9IjQ3Mi42IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0i"
    "NDc2LjYiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0OGIiPjcsNDAwPC90ZXh0PjxsaW5lIHgx"
    "PSI3MCIgeDI9Ijc0NCIgeTE9IjQyOS41IiB5Mj0iNDI5LjUiIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9IjY0IiB5PSI0MzMu"
    "NSIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+Nyw0NTA8L3RleHQ+PGxpbmUgeDE9Ijcw"
    "IiB4Mj0iNzQ0IiB5MT0iMzg2LjQiIHkyPSIzODYuNCIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9IjM5MC40IiBm"
    "b250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDUwMDwvdGV4dD48bGluZSB4MT0iNzAiIHgy"
    "PSI3NDQiIHkxPSIzNDMuMyIgeTI9IjM0My4zIiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iMzQ3LjMiIGZvbnQt"
    "c2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0OGIiPjcsNTUwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0"
    "NCIgeTE9IjMwMC4yIiB5Mj0iMzAwLjIiIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9IjY0IiB5PSIzMDQuMiIgZm9udC1zaXpl"
    "PSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+Nyw2MDA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5"
    "MT0iMjU3LjEiIHkyPSIyNTcuMSIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9IjI2MS4xIiBmb250LXNpemU9IjEx"
    "IiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDY1MDwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSIy"
    "MTQuMCIgeTI9IjIxNC4wIiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iMjE4LjAiIGZvbnQtc2l6ZT0iMTEiIHRl"
    "eHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0OGIiPjcsNzAwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjE3MC45"
    "IiB5Mj0iMTcwLjkiIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9IjY0IiB5PSIxNzQuOSIgZm9udC1zaXplPSIxMSIgdGV4dC1h"
    "bmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+Nyw3NTA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iMTI3LjgiIHky"
    "PSIxMjcuOCIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9IjEzMS44IiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hv"
    "cj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDgwMDwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSI4NC43IiB5Mj0iODQu"
    "NyIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9Ijg4LjciIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQi"
    "IGZpbGw9IiM2NDc0OGIiPjcsODUwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjQxLjYiIHkyPSI0MS42IiBzdHJv"
    "a2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iNDUuNiIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmlsbD0i"
    "IzY0NzQ4YiI+Nyw5MDA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iNjEuNiIgeTI9IjYxLjYiIHN0cm9rZT0iIzZk"
    "MjhkOSIgc3Ryb2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDQiIG9wYWNpdHk9IjAuNyIvPjx0ZXh0IHg9Ijc0MCIg"
    "eT0iNTcuNiIgZm9udC1zaXplPSIxMC41IiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNmQyOGQ5Ij5sb29rb3V0ICs2JSA3LDg3"
    "NzwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSIxMDg2LjUiIHkyPSIxMDg2LjUiIHN0cm9rZT0iIzZkMjhkOSIgc3Ry"
    "b2tlLXdpZHRoPSIxIiBzdHJva2UtZGFzaGFycmF5PSIyIDQiIG9wYWNpdHk9IjAuNyIvPjx0ZXh0IHg9Ijc0MCIgeT0iMTA4Mi41"
    "IiBmb250LXNpemU9IjEwLjUiIHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2ZDI4ZDkiPmxvb2tvdXQg4oiSMTAlIDYsNjg4PC90"
    "ZXh0PjxyZWN0IHg9IjcwIiB5PSIzOTAuMSIgd2lkdGg9IjY3NCIgaGVpZ2h0PSIxMTEuOCIgZmlsbD0iI2RiZWFmZSIgb3BhY2l0"
    "eT0iMC40NSIvPjx0ZXh0IHg9Ijc0MCIgeT0iNDk1LjkiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiMx"
    "ZDRlZDgiIHN0cm9rZT0iI2ZmZmZmZiIgc3Ryb2tlLXdpZHRoPSIzIiBwYWludC1vcmRlcj0ic3Ryb2tlIj4yMDI2LTEyLTMxIDUw"
    "JSBiYW5kIDcsMzY24oCTNyw0OTY8L3RleHQ+PGxpbmUgeDE9IjI1MCIgeDI9IjI1MCIgeTE9IjM2LjAiIHkyPSIxMTEyLjEiIHN0"
    "cm9rZT0iIzk0YTNiOCIgc3Ryb2tlLXdpZHRoPSIxLjUiLz48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSIyMjQuMiIgeTI9IjIy"
    "NC4yIiBzdHJva2U9IiM2ZDI4ZDkiIHN0cm9rZS13aWR0aD0iMS40IiBzdHJva2UtZGFzaGFycmF5PSI3IDQiLz48cGF0aCBkPSJN"
    "IDI0MywyMTguMiBMIDI1NywyMjQuMiBMIDI0MywyMzAuMiBaIiBmaWxsPSIjNmQyOGQ5IiBzdHJva2U9IiNmZmYiIHN0cm9rZS13"
    "aWR0aD0iMSIvPjxwb2x5bGluZSBwb2ludHM9Ijc0NCwyMjQuMiA1NDAsMjI0LjIgNTQ1LDIyNC4yIiBmaWxsPSJub25lIiBzdHJv"
    "a2U9IiM2ZDI4ZDkiIHN0cm9rZS13aWR0aD0iMSIvPjx0ZXh0IHg9IjU0OCIgeT0iMjI4LjIiIGZvbnQtc2l6ZT0iMTIiIGZvbnQt"
    "d2VpZ2h0PSI3MDAiIHRleHQtYW5jaG9yPSJzdGFydCIgZmlsbD0iIzZkMjhkOSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lk"
    "dGg9IjQiIHBhaW50LW9yZGVyPSJzdHJva2UiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjcsNjg4IMK3IFBKQU4gU0MgwrcgMzEg"
    "RGVjPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjMwMC4yIiB5Mj0iMzAwLjIiIHN0cm9rZT0iIzZkMjhkOSIgc3Ry"
    "b2tlLXdpZHRoPSIxLjQiIHN0cm9rZS1kYXNoYXJyYXk9IjcgNCIvPjxwYXRoIGQ9Ik0gMjQzLDI5NC4yIEwgMjU3LDMwMC4yIEwg"
    "MjQzLDMwNi4yIFoiIGZpbGw9IiM2ZDI4ZDkiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxIi8+PHBvbHlsaW5lIHBvaW50"
    "cz0iNzQ0LDMwMC4yIDU0MCwzMDAuMiA1NDUsMzAwLjIiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzZkMjhkOSIgc3Ryb2tlLXdpZHRo"
    "PSIxIi8+PHRleHQgeD0iNTQ4IiB5PSIzMDQuMiIgZm9udC1zaXplPSIxMiIgZm9udC13ZWlnaHQ9IjcwMCIgdGV4dC1hbmNob3I9"
    "InN0YXJ0IiBmaWxsPSIjNmQyOGQ5IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS13aWR0aD0iNCIgcGFpbnQtb3JkZXI9InN0cm9r"
    "ZSIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+Nyw2MDAgwrcgU1BZSSBTQyDCtyAxNSBKYW48L3RleHQ+PGxpbmUgeDE9IjcwIiB4"
    "Mj0iNzQ0IiB5MT0iMzg2LjQiIHkyPSIzODYuNCIgc3Ryb2tlPSIjNmQyOGQ5IiBzdHJva2Utd2lkdGg9IjEuNCIgc3Ryb2tlLWRh"
    "c2hhcnJheT0iNyA0Ii8+PHBhdGggZD0iTSAyNDMsMzgwLjQgTCAyNTcsMzg2LjQgTCAyNDMsMzkyLjQgWiIgZmlsbD0iIzZkMjhk"
    "OSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjEiLz48cG9seWxpbmUgcG9pbnRzPSI3NDQsMzg2LjQgNTQwLDM4Ni40IDU0"
    "NSwzODYuNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjNmQyOGQ5IiBzdHJva2Utd2lkdGg9IjEiLz48dGV4dCB4PSI1NDgiIHk9IjM5"
    "MC40IiBmb250LXNpemU9IjEyIiBmb250LXdlaWdodD0iNzAwIiB0ZXh0LWFuY2hvcj0ic3RhcnQiIGZpbGw9IiM2ZDI4ZDkiIHN0"
    "cm9rZT0iI2ZmZmZmZiIgc3Ryb2tlLXdpZHRoPSI0IiBwYWludC1vcmRlcj0ic3Ryb2tlIiBzdHJva2UtbGluZWpvaW49InJvdW5k"
    "Ij43LDUwMCDCtyBTUFlJIFNDIMK3IDE1IEphbjwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSI1NzYuMSIgeTI9IjU3"
    "Ni4xIiBzdHJva2U9IiM2ZDI4ZDkiIHN0cm9rZS13aWR0aD0iMS40IiBzdHJva2UtZGFzaGFycmF5PSI3IDQiLz48cGF0aCBkPSJN"
    "IDI0Myw1NzAuMSBMIDI1Nyw1NzYuMSBMIDI0Myw1ODIuMSBaIiBmaWxsPSIjNmQyOGQ5IiBzdHJva2U9IiNmZmYiIHN0cm9rZS13"
    "aWR0aD0iMSIvPjxwb2x5bGluZSBwb2ludHM9Ijc0NCw1NzYuMSA1NDAsNTc1LjQgNTQ1LDU3NS40IiBmaWxsPSJub25lIiBzdHJv"
    "a2U9IiM2ZDI4ZDkiIHN0cm9rZS13aWR0aD0iMSIvPjx0ZXh0IHg9IjU0OCIgeT0iNTc5LjQiIGZvbnQtc2l6ZT0iMTIiIGZvbnQt"
    "d2VpZ2h0PSI3MDAiIHRleHQtYW5jaG9yPSJzdGFydCIgZmlsbD0iIzZkMjhkOSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lk"
    "dGg9IjQiIHBhaW50LW9yZGVyPSJzdHJva2UiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjcsMjgwIMK3IFhZTEQgU0MgwrcgMTUg"
    "SmFuPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjU5NS4wIiB5Mj0iNTk1LjAiIHN0cm9rZT0iIzZkMjhkOSIgc3Ry"
    "b2tlLXdpZHRoPSIxLjQiIHN0cm9rZS1kYXNoYXJyYXk9IjcgNCIvPjxwYXRoIGQ9Ik0gMjQzLDU4OS4wIEwgMjU3LDU5NS4wIEwg"
    "MjQzLDYwMS4wIFoiIGZpbGw9IiM2ZDI4ZDkiIHN0cm9rZT0iI2ZmZiIgc3Ryb2tlLXdpZHRoPSIxIi8+PHBvbHlsaW5lIHBvaW50"
    "cz0iNzQ0LDU5NS4wIDU0MCw1OTIuNCA1NDUsNTkyLjQiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzZkMjhkOSIgc3Ryb2tlLXdpZHRo"
    "PSIxIi8+PHRleHQgeD0iNTQ4IiB5PSI1OTYuNCIgZm9udC1zaXplPSIxMiIgZm9udC13ZWlnaHQ9IjcwMCIgdGV4dC1hbmNob3I9"
    "InN0YXJ0IiBmaWxsPSIjNmQyOGQ5IiBzdHJva2U9IiNmZmZmZmYiIHN0cm9rZS13aWR0aD0iNCIgcGFpbnQtb3JkZXI9InN0cm9r"
    "ZSIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+NywyNTggwrcgSEVMTyBMUCDCtyAzMSBEZWM8L3RleHQ+PGxpbmUgeDE9IjcwIiB4"
    "Mj0iNzQ0IiB5MT0iNjA2LjIiIHkyPSI2MDYuMiIgc3Ryb2tlPSIjNmQyOGQ5IiBzdHJva2Utd2lkdGg9IjEuNCIgc3Ryb2tlLWRh"
    "c2hhcnJheT0iNyA0Ii8+PHBhdGggZD0iTSAyNDMsNjAwLjIgTCAyNTcsNjA2LjIgTCAyNDMsNjEyLjIgWiIgZmlsbD0iIzZkMjhk"
    "OSIgc3Ryb2tlPSIjZmZmIiBzdHJva2Utd2lkdGg9IjEiLz48cG9seWxpbmUgcG9pbnRzPSI3NDQsNjA2LjIgNTQwLDYwOS40IDU0"
    "NSw2MDkuNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjNmQyOGQ5IiBzdHJva2Utd2lkdGg9IjEiLz48dGV4dCB4PSI3NTIiIHk9IjYx"
    "My40IiBmb250LXNpemU9IjEyIiBmb250LXdlaWdodD0iNzAwIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNmQyOGQ5IiBzdHJv"
    "a2U9IiNmZmZmZmYiIHN0cm9rZS13aWR0aD0iNCIgcGFpbnQtb3JkZXI9InN0cm9rZSIgc3Ryb2tlLWxpbmVqb2luPSJyb3VuZCI+"
    "NywyNDUgwrcgSkhFUVggTFAgKEVTIE1vbnRoLUVuZCBmdXR1cmVzIG9wdGlvbnMpIMK3IDMxIERlYzwvdGV4dD48bGluZSB4MT0i"
    "NzAiIHgyPSI3NDQiIHkxPSI5NTAuNSIgeTI9Ijk1MC41IiBzdHJva2U9IiM2ZDI4ZDkiIHN0cm9rZS13aWR0aD0iMS40IiBzdHJv"
    "a2UtZGFzaGFycmF5PSI3IDQiLz48cGF0aCBkPSJNIDI0Myw5NDQuNSBMIDI1Nyw5NTAuNSBMIDI0Myw5NTYuNSBaIiBmaWxsPSIj"
    "NmQyOGQ5IiBzdHJva2U9IiNmZmYiIHN0cm9rZS13aWR0aD0iMSIvPjxwb2x5bGluZSBwb2ludHM9Ijc0NCw5NTAuNSA1NDAsOTUw"
    "LjUgNTQ1LDk1MC41IiBmaWxsPSJub25lIiBzdHJva2U9IiM2ZDI4ZDkiIHN0cm9rZS13aWR0aD0iMSIvPjx0ZXh0IHg9IjU0OCIg"
    "eT0iOTU0LjUiIGZvbnQtc2l6ZT0iMTIiIGZvbnQtd2VpZ2h0PSI3MDAiIHRleHQtYW5jaG9yPSJzdGFydCIgZmlsbD0iIzZkMjhk"
    "OSIgc3Ryb2tlPSIjZmZmZmZmIiBzdHJva2Utd2lkdGg9IjQiIHBhaW50LW9yZGVyPSJzdHJva2UiIHN0cm9rZS1saW5lam9pbj0i"
    "cm91bmQiPjYsODQ2IMK3IFBKQU4gTFAgwrcgMzEgRGVjPC90ZXh0PjxsaW5lIHgxPSIyMzYiIHgyPSIyNjQiIHkxPSIzMDAuMiIg"
    "eTI9IjMwMC4yIiBzdHJva2U9IiMyZThiNWEiIHN0cm9rZS13aWR0aD0iMyIvPjxjaXJjbGUgY3g9IjI1MCIgY3k9IjMwMC4yIiBy"
    "PSI0LjUiIGZpbGw9IiMyZThiNWEiLz48cG9seWxpbmUgcG9pbnRzPSIyNTYsMzAwLjIgMjg0LDMwMC4yIDI5NCwzMDAuMiIgZmls"
    "bD0ibm9uZSIgc3Ryb2tlPSIjMmU4YjVhIiBzdHJva2Utd2lkdGg9IjEiLz48dGV4dCB4PSIzMDAiIHk9IjMwNC4yIiBmb250LXNp"
    "emU9IjEyLjUiIGZvbnQtd2VpZ2h0PSI2MDAiIGZpbGw9IiMyZThiNWEiPjcsNjAwIMK3ICMyIGNhbGwgd2FsbCAobmV0ICs1LjEy"
    "Qik8L3RleHQ+PGxpbmUgeDE9IjIzNiIgeDI9IjI2NCIgeTE9IjM4Ni40IiB5Mj0iMzg2LjQiIHN0cm9rZT0iIzJlOGI1YSIgc3Ry"
    "b2tlLXdpZHRoPSIzIi8+PGNpcmNsZSBjeD0iMjUwIiBjeT0iMzg2LjQiIHI9IjQuNSIgZmlsbD0iIzJlOGI1YSIvPjxwb2x5bGlu"
    "ZSBwb2ludHM9IjI1NiwzODYuNCAyODQsMzg2LjQgMjk0LDM4Ni40IiBmaWxsPSJub25lIiBzdHJva2U9IiMyZThiNWEiIHN0cm9r"
    "ZS13aWR0aD0iMSIvPjx0ZXh0IHg9IjMwMCIgeT0iMzkwLjQiIGZvbnQtc2l6ZT0iMTIuNSIgZm9udC13ZWlnaHQ9IjYwMCIgZmls"
    "bD0iIzJlOGI1YSI+Nyw1MDAgwrcgIzEgY2FsbCB3YWxsIChuZXQgKzcuMDhCKTwvdGV4dD48bGluZSB4MT0iMjM2IiB4Mj0iMjY0"
    "IiB5MT0iNDI5LjUiIHkyPSI0MjkuNSIgc3Ryb2tlPSIjMmU4YjVhIiBzdHJva2Utd2lkdGg9IjMiLz48Y2lyY2xlIGN4PSIyNTAi"
    "IGN5PSI0MjkuNSIgcj0iNC41IiBmaWxsPSIjMmU4YjVhIi8+PHBvbHlsaW5lIHBvaW50cz0iMjU2LDQyOS41IDI4NCw0MjEuMyAy"
    "OTQsNDIxLjMiIGZpbGw9Im5vbmUiIHN0cm9rZT0iIzJlOGI1YSIgc3Ryb2tlLXdpZHRoPSIxIi8+PHRleHQgeD0iMzAwIiB5PSI0"
    "MjUuMyIgZm9udC1zaXplPSIxMi41IiBmb250LXdlaWdodD0iNjAwIiBmaWxsPSIjMmU4YjVhIj43LDQ1MCDCtyBuZXh0LWV4cGly"
    "eSBjYWxsIHdhbGw8L3RleHQ+PGxpbmUgeDE9IjIzNiIgeDI9IjI2NCIgeTE9IjQ0Ni4wIiB5Mj0iNDQ2LjAiIHN0cm9rZT0iIzE0"
    "MzA1YSIgc3Ryb2tlLXdpZHRoPSIzIi8+PGNpcmNsZSBjeD0iMjUwIiBjeT0iNDQ2LjAiIHI9IjQuNSIgZmlsbD0iIzE0MzA1YSIv"
    "Pjxwb2x5bGluZSBwb2ludHM9IjI1Niw0NDYuMCAyODQsNDQ1LjMgMjk0LDQ0NS4zIiBmaWxsPSJub25lIiBzdHJva2U9IiMxNDMw"
    "NWEiIHN0cm9rZS13aWR0aD0iMSIvPjx0ZXh0IHg9IjMwMCIgeT0iNDQ5LjMiIGZvbnQtc2l6ZT0iMTIuNSIgZm9udC13ZWlnaHQ9"
    "IjYwMCIgZmlsbD0iIzE0MzA1YSI+Nyw0MzAuOTMgwrcgU1BYIGNsb3NlIFRodSAyNCBEZWMgMjAyNjwvdGV4dD48bGluZSB4MT0i"
    "MjM2IiB4Mj0iMjY0IiB5MT0iNDcyLjYiIHkyPSI0NzIuNiIgc3Ryb2tlPSIjYzQ1MTRjIiBzdHJva2Utd2lkdGg9IjMiLz48Y2ly"
    "Y2xlIGN4PSIyNTAiIGN5PSI0NzIuNiIgcj0iNC41IiBmaWxsPSIjYzQ1MTRjIi8+PHBvbHlsaW5lIHBvaW50cz0iMjU2LDQ3Mi42"
    "IDI4NCw0NjkuMyAyOTQsNDY5LjMiIGZpbGw9Im5vbmUiIHN0cm9rZT0iI2M0NTE0YyIgc3Ryb2tlLXdpZHRoPSIxIi8+PHRleHQg"
    "eD0iMzAwIiB5PSI0NzMuMyIgZm9udC1zaXplPSIxMi41IiBmb250LXdlaWdodD0iNjAwIiBmaWxsPSIjYzQ1MTRjIj43LDQwMCDC"
    "tyBuZXh0LWV4cGlyeSBwdXQgd2FsbDwvdGV4dD48bGluZSB4MT0iMjM2IiB4Mj0iMjY0IiB5MT0iNTA2LjIiIHkyPSI1MDYuMiIg"
    "c3Ryb2tlPSIjYTk3NDFhIiBzdHJva2Utd2lkdGg9IjMiLz48Y2lyY2xlIGN4PSIyNTAiIGN5PSI1MDYuMiIgcj0iNC41IiBmaWxs"
    "PSIjYTk3NDFhIi8+PHBvbHlsaW5lIHBvaW50cz0iMjU2LDUwNi4yIDI4NCw0OTMuMyAyOTQsNDkzLjMiIGZpbGw9Im5vbmUiIHN0"
    "cm9rZT0iI2E5NzQxYSIgc3Ryb2tlLXdpZHRoPSIxIi8+PHRleHQgeD0iMzAwIiB5PSI0OTcuMyIgZm9udC1zaXplPSIxMi41IiBm"
    "b250LXdlaWdodD0iNjAwIiBmaWxsPSIjYTk3NDFhIj43LDM2MSDCtyBhbGwtZXhwaXJ5IGZsaXA8L3RleHQ+PGxpbmUgeDE9IjIz"
    "NiIgeDI9IjI2NCIgeTE9IjUxMC4xIiB5Mj0iNTEwLjEiIHN0cm9rZT0iIzdjM2FlZCIgc3Ryb2tlLXdpZHRoPSIzIi8+PGNpcmNs"
    "ZSBjeD0iMjUwIiBjeT0iNTEwLjEiIHI9IjQuNSIgZmlsbD0iIzdjM2FlZCIvPjxwb2x5bGluZSBwb2ludHM9IjI1Niw1MTAuMSAy"
    "ODQsNTE3LjMgMjk0LDUxNy4zIiBmaWxsPSJub25lIiBzdHJva2U9IiM3YzNhZWQiIHN0cm9rZS13aWR0aD0iMSIvPjx0ZXh0IHg9"
    "IjMwMCIgeT0iNTIxLjMiIGZvbnQtc2l6ZT0iMTIuNSIgZm9udC13ZWlnaHQ9IjYwMCIgZmlsbD0iIzdjM2FlZCI+NywzNTYgwrcg"
    "4omkOTBEVEUgZnVsbC1ib2FyZCBmbGlwPC90ZXh0PjxsaW5lIHgxPSIyMzYiIHgyPSIyNjQiIHkxPSI1MjkuNyIgeTI9IjUyOS43"
    "IiBzdHJva2U9IiNhOTc0MWEiIHN0cm9rZS13aWR0aD0iMyIvPjxjaXJjbGUgY3g9IjI1MCIgY3k9IjUyOS43IiByPSI0LjUiIGZp"
    "bGw9IiNhOTc0MWEiLz48cG9seWxpbmUgcG9pbnRzPSIyNTYsNTI5LjcgMjg0LDU0MS4zIDI5NCw1NDEuMyIgZmlsbD0ibm9uZSIg"
    "c3Ryb2tlPSIjYTk3NDFhIiBzdHJva2Utd2lkdGg9IjEiLz48dGV4dCB4PSIzMDAiIHk9IjU0NS4zIiBmb250LXNpemU9IjEyLjUi"
    "IGZvbnQtd2VpZ2h0PSI2MDAiIGZpbGw9IiNhOTc0MWEiPjcsMzM0IMK3IG5leHQtZXhwaXJ5IGdhbW1hIGZsaXA8L3RleHQ+PGxp"
    "bmUgeDE9IjIzNiIgeDI9IjI2NCIgeTE9IjU1OC44IiB5Mj0iNTU4LjgiIHN0cm9rZT0iI2M0NTE0YyIgc3Ryb2tlLXdpZHRoPSIz"
    "Ii8+PGNpcmNsZSBjeD0iMjUwIiBjeT0iNTU4LjgiIHI9IjQuNSIgZmlsbD0iI2M0NTE0YyIvPjxwb2x5bGluZSBwb2ludHM9IjI1"
    "Niw1NTguOCAyODQsNTY1LjMgMjk0LDU2NS4zIiBmaWxsPSJub25lIiBzdHJva2U9IiNjNDUxNGMiIHN0cm9rZS13aWR0aD0iMSIv"
    "Pjx0ZXh0IHg9IjMwMCIgeT0iNTY5LjMiIGZvbnQtc2l6ZT0iMTIuNSIgZm9udC13ZWlnaHQ9IjYwMCIgZmlsbD0iI2M0NTE0YyI+"
    "NywzMDAgwrcgcHV0IHNoZWxmIChuZXQgLTMuMDJCKTwvdGV4dD48bGluZSB4MT0iMjM2IiB4Mj0iMjY0IiB5MT0iNjQ1LjAiIHky"
    "PSI2NDUuMCIgc3Ryb2tlPSIjYzQ1MTRjIiBzdHJva2Utd2lkdGg9IjMiLz48Y2lyY2xlIGN4PSIyNTAiIGN5PSI2NDUuMCIgcj0i"
    "NC41IiBmaWxsPSIjYzQ1MTRjIi8+PHBvbHlsaW5lIHBvaW50cz0iMjU2LDY0NS4wIDI4NCw2NDUuMCAyOTQsNjQ1LjAiIGZpbGw9"
    "Im5vbmUiIHN0cm9rZT0iI2M0NTE0YyIgc3Ryb2tlLXdpZHRoPSIxIi8+PHRleHQgeD0iMzAwIiB5PSI2NDkuMCIgZm9udC1zaXpl"
    "PSIxMi41IiBmb250LXdlaWdodD0iNjAwIiBmaWxsPSIjYzQ1MTRjIj43LDIwMCDCtyBwdXQgc2hlbGYgKG5ldCAtMi44OEIpPC90"
    "ZXh0PjxsaW5lIHgxPSIyMzYiIHgyPSIyNjQiIHkxPSI4MTcuNCIgeTI9IjgxNy40IiBzdHJva2U9IiNjNDUxNGMiIHN0cm9rZS13"
    "aWR0aD0iMyIvPjxjaXJjbGUgY3g9IjI1MCIgY3k9IjgxNy40IiByPSI0LjUiIGZpbGw9IiNjNDUxNGMiLz48cG9seWxpbmUgcG9p"
    "bnRzPSIyNTYsODE3LjQgMjg0LDgxNy40IDI5NCw4MTcuNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjYzQ1MTRjIiBzdHJva2Utd2lk"
    "dGg9IjEiLz48dGV4dCB4PSIzMDAiIHk9IjgyMS40IiBmb250LXNpemU9IjEyLjUiIGZvbnQtd2VpZ2h0PSI2MDAiIGZpbGw9IiNj"
    "NDUxNGMiPjcsMDAwIMK3IHB1dCBzaGVsZiAobmV0IC0zLjU2Qik8L3RleHQ+PC9zdmc+"
)
_BASE_B64 = (
    "PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCA3NjAgNjYwIiByb2xlPSJpbWciIGFy"
    "aWEtbGFiZWw9IlNQWCBsZXZlbHMgbWFwIiBjbGFzcz0ic3ZnY2hhcnQiPjx0ZXh0IHg9IjE2IiB5PSIyMiIgZm9udC1zaXplPSIx"
    "NSIgZm9udC13ZWlnaHQ9IjcwMCIgZmlsbD0iIzBmMTcyYSI+U1BYIExldmVscyBNYXAgwrcgY2xvc2UgVGh1IDI0IERlYyAyMDI2"
    "PC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjU5MS42IiB5Mj0iNTkxLjYiIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0"
    "IHg9IjY0IiB5PSI1OTUuNiIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+NywwMDA8L3Rl"
    "eHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iNTQ4LjUiIHkyPSI1NDguNSIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0i"
    "NjQiIHk9IjU1Mi41IiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDA1MDwvdGV4dD48"
    "bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSI1MDUuNCIgeTI9IjUwNS40IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIg"
    "eT0iNTA5LjQiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0OGIiPjcsMTAwPC90ZXh0PjxsaW5l"
    "IHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjQ2Mi4zIiB5Mj0iNDYyLjMiIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9IjY0IiB5PSI0"
    "NjYuMyIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+NywxNTA8L3RleHQ+PGxpbmUgeDE9"
    "IjcwIiB4Mj0iNzQ0IiB5MT0iNDE5LjIiIHkyPSI0MTkuMiIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9IjQyMy4y"
    "IiBmb250LXNpemU9IjExIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDIwMDwvdGV4dD48bGluZSB4MT0iNzAi"
    "IHgyPSI3NDQiIHkxPSIzNzYuMSIgeTI9IjM3Ni4xIiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iMzgwLjEiIGZv"
    "bnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0OGIiPjcsMjUwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9"
    "Ijc0NCIgeTE9IjMzMy4wIiB5Mj0iMzMzLjAiIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9IjY0IiB5PSIzMzcuMCIgZm9udC1z"
    "aXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+NywzMDA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0"
    "IiB5MT0iMjg5LjkiIHkyPSIyODkuOSIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9IjI5My45IiBmb250LXNpemU9"
    "IjExIiB0ZXh0LWFuY2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDM1MDwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkx"
    "PSIyNDYuOCIgeTI9IjI0Ni44IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iMjUwLjgiIGZvbnQtc2l6ZT0iMTEi"
    "IHRleHQtYW5jaG9yPSJlbmQiIGZpbGw9IiM2NDc0OGIiPjcsNDAwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9IjIw"
    "My43IiB5Mj0iMjAzLjciIHN0cm9rZT0iI2VlZjFmNSIvPjx0ZXh0IHg9IjY0IiB5PSIyMDcuNyIgZm9udC1zaXplPSIxMSIgdGV4"
    "dC1hbmNob3I9ImVuZCIgZmlsbD0iIzY0NzQ4YiI+Nyw0NTA8L3RleHQ+PGxpbmUgeDE9IjcwIiB4Mj0iNzQ0IiB5MT0iMTYwLjYi"
    "IHkyPSIxNjAuNiIgc3Ryb2tlPSIjZWVmMWY1Ii8+PHRleHQgeD0iNjQiIHk9IjE2NC42IiBmb250LXNpemU9IjExIiB0ZXh0LWFu"
    "Y2hvcj0iZW5kIiBmaWxsPSIjNjQ3NDhiIj43LDUwMDwvdGV4dD48bGluZSB4MT0iNzAiIHgyPSI3NDQiIHkxPSIxMTcuNSIgeTI9"
    "IjExNy41IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iMTIxLjUiIGZvbnQtc2l6ZT0iMTEiIHRleHQtYW5jaG9y"
    "PSJlbmQiIGZpbGw9IiM2NDc0OGIiPjcsNTUwPC90ZXh0PjxsaW5lIHgxPSI3MCIgeDI9Ijc0NCIgeTE9Ijc0LjQiIHkyPSI3NC40"
    "IiBzdHJva2U9IiNlZWYxZjUiLz48dGV4dCB4PSI2NCIgeT0iNzguNCIgZm9udC1zaXplPSIxMSIgdGV4dC1hbmNob3I9ImVuZCIg"
    "ZmlsbD0iIzY0NzQ4YiI+Nyw2MDA8L3RleHQ+PHJlY3QgeD0iNzAiIHk9IjE2NC4zIiB3aWR0aD0iNjc0IiBoZWlnaHQ9IjExMS44"
    "IiBmaWxsPSIjZGJlYWZlIiBvcGFjaXR5PSIwLjQ1Ii8+PHRleHQgeD0iNzQwIiB5PSIxNzguMyIgZm9udC1zaXplPSIxMSIgdGV4"
    "dC1hbmNob3I9ImVuZCIgZmlsbD0iIzFkNGVkOCI+MjAyNi0xMi0zMSA1MCUgYmFuZCA3LDM2NuKAkzcsNDk2PC90ZXh0PjxsaW5l"
    "IHgxPSIyNTAiIHgyPSIyNTAiIHkxPSIzNiIgeTI9IjYzMCIgc3Ryb2tlPSIjOTRhM2I4IiBzdHJva2Utd2lkdGg9IjEuNSIvPjxs"
    "aW5lIHgxPSIyMzYiIHgyPSIyNjQiIHkxPSIxNjAuNiIgeTI9IjE2MC42IiBzdHJva2U9IiMyZThiNWEiIHN0cm9rZS13aWR0aD0i"
    "MyIvPjxjaXJjbGUgY3g9IjI1MCIgY3k9IjE2MC42IiByPSI0LjUiIGZpbGw9IiMyZThiNWEiLz48cG9seWxpbmUgcG9pbnRzPSIy"
    "NTYsMTYwLjYgMjg0LDE2MC42IDI5NCwxNjAuNiIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjMmU4YjVhIiBzdHJva2Utd2lkdGg9IjEi"
    "Lz48dGV4dCB4PSIzMDAiIHk9IjE2NC42IiBmb250LXNpemU9IjEyLjUiIGZvbnQtd2VpZ2h0PSI2MDAiIGZpbGw9IiMyZThiNWEi"
    "PjcsNTAwIMK3ICMxIGNhbGwgd2FsbCAobmV0ICs3LjA4Qik8L3RleHQ+PGxpbmUgeDE9IjIzNiIgeDI9IjI2NCIgeTE9Ijc0LjQi"
    "IHkyPSI3NC40IiBzdHJva2U9IiMyZThiNWEiIHN0cm9rZS13aWR0aD0iMyIvPjxjaXJjbGUgY3g9IjI1MCIgY3k9Ijc0LjQiIHI9"
    "IjQuNSIgZmlsbD0iIzJlOGI1YSIvPjxwb2x5bGluZSBwb2ludHM9IjI1Niw3NC40IDI4NCw3NC40IDI5NCw3NC40IiBmaWxsPSJu"
    "b25lIiBzdHJva2U9IiMyZThiNWEiIHN0cm9rZS13aWR0aD0iMSIvPjx0ZXh0IHg9IjMwMCIgeT0iNzguNCIgZm9udC1zaXplPSIx"
    "Mi41IiBmb250LXdlaWdodD0iNjAwIiBmaWxsPSIjMmU4YjVhIj43LDYwMCDCtyAjMiBjYWxsIHdhbGwgKG5ldCArNS4xMkIpPC90"
    "ZXh0PjxsaW5lIHgxPSIyMzYiIHgyPSIyNjQiIHkxPSIyMDMuNyIgeTI9IjIwMy43IiBzdHJva2U9IiMyZThiNWEiIHN0cm9rZS13"
    "aWR0aD0iMyIvPjxjaXJjbGUgY3g9IjI1MCIgY3k9IjIwMy43IiByPSI0LjUiIGZpbGw9IiMyZThiNWEiLz48cG9seWxpbmUgcG9p"
    "bnRzPSIyNTYsMjAzLjcgMjg0LDE5NS41IDI5NCwxOTUuNSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjMmU4YjVhIiBzdHJva2Utd2lk"
    "dGg9IjEiLz48dGV4dCB4PSIzMDAiIHk9IjE5OS41IiBmb250LXNpemU9IjEyLjUiIGZvbnQtd2VpZ2h0PSI2MDAiIGZpbGw9IiMy"
    "ZThiNWEiPjcsNDUwIMK3IG5leHQtZXhwaXJ5IGNhbGwgd2FsbDwvdGV4dD48bGluZSB4MT0iMjM2IiB4Mj0iMjY0IiB5MT0iMjIw"
    "LjIiIHkyPSIyMjAuMiIgc3Ryb2tlPSIjMTQzMDVhIiBzdHJva2Utd2lkdGg9IjMiLz48Y2lyY2xlIGN4PSIyNTAiIGN5PSIyMjAu"
    "MiIgcj0iNC41IiBmaWxsPSIjMTQzMDVhIi8+PHBvbHlsaW5lIHBvaW50cz0iMjU2LDIyMC4yIDI4NCwyMTkuNSAyOTQsMjE5LjUi"
    "IGZpbGw9Im5vbmUiIHN0cm9rZT0iIzE0MzA1YSIgc3Ryb2tlLXdpZHRoPSIxIi8+PHRleHQgeD0iMzAwIiB5PSIyMjMuNSIgZm9u"
    "dC1zaXplPSIxMi41IiBmb250LXdlaWdodD0iNjAwIiBmaWxsPSIjMTQzMDVhIj43LDQzMC45MyDCtyBTUFggY2xvc2UgVGh1IDI0"
    "IERlYyAyMDI2PC90ZXh0PjxsaW5lIHgxPSIyMzYiIHgyPSIyNjQiIHkxPSIyNDYuOCIgeTI9IjI0Ni44IiBzdHJva2U9IiNjNDUx"
    "NGMiIHN0cm9rZS13aWR0aD0iMyIvPjxjaXJjbGUgY3g9IjI1MCIgY3k9IjI0Ni44IiByPSI0LjUiIGZpbGw9IiNjNDUxNGMiLz48"
    "cG9seWxpbmUgcG9pbnRzPSIyNTYsMjQ2LjggMjg0LDI0My41IDI5NCwyNDMuNSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjYzQ1MTRj"
    "IiBzdHJva2Utd2lkdGg9IjEiLz48dGV4dCB4PSIzMDAiIHk9IjI0Ny41IiBmb250LXNpemU9IjEyLjUiIGZvbnQtd2VpZ2h0PSI2"
    "MDAiIGZpbGw9IiNjNDUxNGMiPjcsNDAwIMK3IG5leHQtZXhwaXJ5IHB1dCB3YWxsPC90ZXh0PjxsaW5lIHgxPSIyMzYiIHgyPSIy"
    "NjQiIHkxPSIzMDMuOSIgeTI9IjMwMy45IiBzdHJva2U9IiNhOTc0MWEiIHN0cm9rZS13aWR0aD0iMyIvPjxjaXJjbGUgY3g9IjI1"
    "MCIgY3k9IjMwMy45IiByPSI0LjUiIGZpbGw9IiNhOTc0MWEiLz48cG9seWxpbmUgcG9pbnRzPSIyNTYsMzAzLjkgMjg0LDMxNS41"
    "IDI5NCwzMTUuNSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjYTk3NDFhIiBzdHJva2Utd2lkdGg9IjEiLz48dGV4dCB4PSIzMDAiIHk9"
    "IjMxOS41IiBmb250LXNpemU9IjEyLjUiIGZvbnQtd2VpZ2h0PSI2MDAiIGZpbGw9IiNhOTc0MWEiPjcsMzM0IMK3IG5leHQtZXhw"
    "aXJ5IGdhbW1hIGZsaXA8L3RleHQ+PGxpbmUgeDE9IjIzNiIgeDI9IjI2NCIgeTE9IjI4MC40IiB5Mj0iMjgwLjQiIHN0cm9rZT0i"
    "I2E5NzQxYSIgc3Ryb2tlLXdpZHRoPSIzIi8+PGNpcmNsZSBjeD0iMjUwIiBjeT0iMjgwLjQiIHI9IjQuNSIgZmlsbD0iI2E5NzQx"
    "YSIvPjxwb2x5bGluZSBwb2ludHM9IjI1NiwyODAuNCAyODQsMjY3LjUgMjk0LDI2Ny41IiBmaWxsPSJub25lIiBzdHJva2U9IiNh"
    "OTc0MWEiIHN0cm9rZS13aWR0aD0iMSIvPjx0ZXh0IHg9IjMwMCIgeT0iMjcxLjUiIGZvbnQtc2l6ZT0iMTIuNSIgZm9udC13ZWln"
    "aHQ9IjYwMCIgZmlsbD0iI2E5NzQxYSI+NywzNjEgwrcgYWxsLWV4cGlyeSBmbGlwPC90ZXh0PjxsaW5lIHgxPSIyMzYiIHgyPSIy"
    "NjQiIHkxPSIyODQuMyIgeTI9IjI4NC4zIiBzdHJva2U9IiM3YzNhZWQiIHN0cm9rZS13aWR0aD0iMyIvPjxjaXJjbGUgY3g9IjI1"
    "MCIgY3k9IjI4NC4zIiByPSI0LjUiIGZpbGw9IiM3YzNhZWQiLz48cG9seWxpbmUgcG9pbnRzPSIyNTYsMjg0LjMgMjg0LDI5MS41"
    "IDI5NCwyOTEuNSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjN2MzYWVkIiBzdHJva2Utd2lkdGg9IjEiLz48dGV4dCB4PSIzMDAiIHk9"
    "IjI5NS41IiBmb250LXNpemU9IjEyLjUiIGZvbnQtd2VpZ2h0PSI2MDAiIGZpbGw9IiM3YzNhZWQiPjcsMzU2IMK3IOKJpDkwRFRF"
    "IGZ1bGwtYm9hcmQgZmxpcDwvdGV4dD48bGluZSB4MT0iMjM2IiB4Mj0iMjY0IiB5MT0iNTkxLjYiIHkyPSI1OTEuNiIgc3Ryb2tl"
    "PSIjYzQ1MTRjIiBzdHJva2Utd2lkdGg9IjMiLz48Y2lyY2xlIGN4PSIyNTAiIGN5PSI1OTEuNiIgcj0iNC41IiBmaWxsPSIjYzQ1"
    "MTRjIi8+PHBvbHlsaW5lIHBvaW50cz0iMjU2LDU5MS42IDI4NCw1OTEuNiAyOTQsNTkxLjYiIGZpbGw9Im5vbmUiIHN0cm9rZT0i"
    "I2M0NTE0YyIgc3Ryb2tlLXdpZHRoPSIxIi8+PHRleHQgeD0iMzAwIiB5PSI1OTUuNiIgZm9udC1zaXplPSIxMi41IiBmb250LXdl"
    "aWdodD0iNjAwIiBmaWxsPSIjYzQ1MTRjIj43LDAwMCDCtyBwdXQgc2hlbGYgKG5ldCAtMy41NkIpPC90ZXh0PjxsaW5lIHgxPSIy"
    "MzYiIHgyPSIyNjQiIHkxPSIzMzMuMCIgeTI9IjMzMy4wIiBzdHJva2U9IiNjNDUxNGMiIHN0cm9rZS13aWR0aD0iMyIvPjxjaXJj"
    "bGUgY3g9IjI1MCIgY3k9IjMzMy4wIiByPSI0LjUiIGZpbGw9IiNjNDUxNGMiLz48cG9seWxpbmUgcG9pbnRzPSIyNTYsMzMzLjAg"
    "Mjg0LDMzOS41IDI5NCwzMzkuNSIgZmlsbD0ibm9uZSIgc3Ryb2tlPSIjYzQ1MTRjIiBzdHJva2Utd2lkdGg9IjEiLz48dGV4dCB4"
    "PSIzMDAiIHk9IjM0My41IiBmb250LXNpemU9IjEyLjUiIGZvbnQtd2VpZ2h0PSI2MDAiIGZpbGw9IiNjNDUxNGMiPjcsMzAwIMK3"
    "IHB1dCBzaGVsZiAobmV0IC0zLjAyQik8L3RleHQ+PGxpbmUgeDE9IjIzNiIgeDI9IjI2NCIgeTE9IjQxOS4yIiB5Mj0iNDE5LjIi"
    "IHN0cm9rZT0iI2M0NTE0YyIgc3Ryb2tlLXdpZHRoPSIzIi8+PGNpcmNsZSBjeD0iMjUwIiBjeT0iNDE5LjIiIHI9IjQuNSIgZmls"
    "bD0iI2M0NTE0YyIvPjxwb2x5bGluZSBwb2ludHM9IjI1Niw0MTkuMiAyODQsNDE5LjIgMjk0LDQxOS4yIiBmaWxsPSJub25lIiBz"
    "dHJva2U9IiNjNDUxNGMiIHN0cm9rZS13aWR0aD0iMSIvPjx0ZXh0IHg9IjMwMCIgeT0iNDIzLjIiIGZvbnQtc2l6ZT0iMTIuNSIg"
    "Zm9udC13ZWlnaHQ9IjYwMCIgZmlsbD0iI2M0NTE0YyI+NywyMDAgwrcgcHV0IHNoZWxmIChuZXQgLTIuODhCKTwvdGV4dD48L3N2"
    "Zz4="
)


def _b64_text(blob: str) -> str:
    return base64.b64decode(blob.encode("ascii")).decode("utf-8")


SFS_CSS_FALLBACK = _b64_text(_SFS_CSS_B64)
TAIL_ODDS_FALLBACK = _b64_text(_TAIL_B64)
SFS_CARD_FALLBACK = _b64_text(_SFS_CARD_B64)
OVERLAY_FALLBACK = _b64_text(_OVERLAY_B64)
BASE_LEVELS_MAP = _b64_text(_BASE_B64)
# Inserted by the page template between the nav CSS and the explainer CSS, matching the live page.
SFS_CSS_BLOCK = SFS_CSS_FALLBACK

_TAIL_RE = re.compile(r"<!-- tail-odds-1y:start -->.*?<!-- tail-odds-1y:end -->\n?", re.S)
_SFS_CSS_RE = re.compile(r"<style>\n\.sfs-card\{margin-top:12px\}.*?</style>\n", re.S)
_BASE_SVG_RE = re.compile(r'<svg[^>]*aria-label="SPX levels map"[^>]*>.*?</svg>', re.S)
_OVERLAY_SVG_RE = re.compile(r'<svg[^>]*id="levels-map-overlay"[^>]*>.*?</svg>', re.S)
_SFS_CARD_START = '<div class="card sfs-card" id="strategy-fund-strikes">'
_METHOD_ANCHOR = '<div class="sec-head"><h2>Methodology &amp; Public-Data Caveats</h2></div>'
_LEVELS_CAP = "Levels to Watch: close, reference spot, gamma flips, call walls, put shelves"

_GRID_RE = re.compile(r'<text x="64" y="([\d.]+)" font-size="11" text-anchor="end" fill="#64748b">([\d,]+)</text>')
_MARK_RE = re.compile(
    r'<line x1="236" x2="264" y1="([\d.]+)" y2="[\d.]+" stroke="(#[0-9a-f]+)" stroke-width="3"/>'
    r'<circle cx="250" cy="[\d.]+" r="4.5" fill="#[0-9a-f]+"/>'
    r'<polyline points="256,([\d.]+) 284,([\d.]+) 294,[\d.]+" fill="none" stroke="#[0-9a-f]+" stroke-width="1"/>'
    r'<text x="300" y="([\d.]+)" font-size="12.5" font-weight="600" fill="#[0-9a-f]+">([^<]*)</text>'
)
_BAND_RE = re.compile(r'<rect x="70" y="([\d.]+)" width="[\d.]+" height="([\d.]+)" fill="#dbeafe" opacity="0.45"/>')
_FUND_LINE_RE = re.compile(
    r'<line x1="70" x2="[\d.]+" y1="([\d.]+)" y2="[\d.]+" stroke="#6d28d9" stroke-width="1.4" stroke-dasharray="7 4"/>'
)
_FUND_TEXT_RE = re.compile(
    r'<text x="([\d.]+)" y="([\d.]+)" font-size="12" font-weight="700" text-anchor="(start|end)" fill="#6d28d9"[^>]*>([^<]*)</text>'
)


def _extract_sfs_card(page: str) -> str | None:
    i = page.find(_SFS_CARD_START)
    if i < 0:
        return None
    # The card ends at its own closing div, immediately before the next chart card.
    j = page.find("\n    <div class=\"card chart-card\">", i)
    if j < 0:
        return None
    card = page[i:j].rstrip("\n")
    if not card.endswith("</div>"):
        return None
    return card


def _axis_from_ticks(svg: str):
    ticks = [(float(y), float(t.replace(",", ""))) for y, t in _GRID_RE.findall(svg)]
    if len(ticks) < 2:
        raise ValueError("levels map grid ticks not found")
    (y_a, v_a), (y_b, v_b) = ticks[0], ticks[1]
    scale = (y_a - y_b) / (v_b - v_a)
    vb = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg)
    width, height = float(vb.group(1)), float(vb.group(2))
    top, bot = 36.0, 30.0
    hi = v_a + (y_a - top) / scale
    lo = v_a - (height - bot - y_a) / scale
    return width, height, top, bot, scale, lo, hi


def _parse_funds(overlay: str):
    width, height, top, bot, scale, lo, hi = _axis_from_ticks(overlay)
    funds = []
    for m in _FUND_LINE_RE.finditer(overlay):
        y = float(m.group(1))
        tm = _FUND_TEXT_RE.search(overlay[m.end():])
        if not tm:
            raise ValueError("fund label missing")
        yl = float(tm.group(2)) - 4.0
        txt = html_mod.unescape(tm.group(4))
        strike = float(txt.split("·")[0].strip().replace(",", ""))
        funds.append({"v": strike, "txt": txt, "off": yl - y, "anchor": tm.group(3), "x": tm.group(1)})
    win = re.search(r"lookout window −10%/\+6% \(([\d,]+)–([\d,]+)\)", overlay)
    if not win or not funds:
        raise ValueError("lookout window or fund markers missing")
    return funds, float(win.group(1).replace(",", "")), float(win.group(2).replace(",", ""))


def _relax_labels(items, gap, top, bot, iters=400):
    for _ in range(iters):
        items.sort(key=lambda a: a["yl"])
        moved = False
        for i in range(1, len(items)):
            a, b = items[i - 1], items[i]
            if b["yl"] - a["yl"] < gap:
                push = (gap - (b["yl"] - a["yl"])) / 2
                a["yl"] -= push
                b["yl"] += push
                moved = True
        if items and items[0]["yl"] < top:
            items[0]["yl"] = top
            moved = True
        if items and items[-1]["yl"] > bot:
            items[-1]["yl"] = bot
            moved = True
        if not moved:
            break


def _rebuild_overlay(base_svg: str, overlay_svg: str) -> str:
    """Redraw the preserved strategy-fund strikes on a newly rendered levels map."""
    funds, win_lo, win_hi = _parse_funds(overlay_svg)
    width, height, top, bot, scale, lo0, hi0 = _axis_from_ticks(base_svg)
    levels = []
    for mm in _MARK_RE.finditer(base_svg):
        y_mark, col, _y0, _y_lead, y_txt, txt = mm.groups()
        val = hi0 - (float(y_mark) - top) / scale
        levels.append({"v": val, "col": col, "txt": html_mod.unescape(txt),
                       "off": float(y_txt) - 4 - float(y_mark)})
    spot = None
    for lv in levels:
        if "SPX close" in lv["txt"]:
            spot = float(lv["txt"].split("·")[0].strip().replace(",", ""))
            break
    if spot is None:
        spot = win_lo / 0.90
    lo = min(lo0, win_lo) - 0.004 * spot
    hi = max(hi0, win_hi) + 0.004 * spot
    ph0 = height - top - bot
    px_per_pt = ph0 / (hi0 - lo0)
    ph = (hi - lo) * px_per_pt
    height_n = top + ph + bot

    def y_of(v):
        return top + (hi - v) / (hi - lo) * ph

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height_n:.0f}" role="img" aria-label="SPX levels map with strategy-fund strikes" class="svgchart" id="levels-map-overlay">']
    o.append(re.search(r'<text x="16" y="22"[^>]*>[^<]*</text>', base_svg).group(0))
    o.append(f'<text x="{width-16:.0f}" y="22" font-size="11" text-anchor="end" fill="#6d28d9">Axis widened to the lookout window −10%/+6% ({win_lo:,.0f}–{win_hi:,.0f})</text>')
    tick = 50
    y0 = (int(lo / tick) + 1) * tick
    while y0 <= hi:
        o.append(f'<line x1="70" x2="{width-16:.0f}" y1="{y_of(y0):.1f}" y2="{y_of(y0):.1f}" stroke="#eef1f5"/><text x="64" y="{y_of(y0)+4:.1f}" font-size="11" text-anchor="end" fill="#64748b">{y0:,.0f}</text>')
        y0 += tick
    for wv, lab in ((win_hi, "lookout +6%"), (win_lo, "lookout −10%")):
        o.append(f'<line x1="70" x2="{width-16:.0f}" y1="{y_of(wv):.1f}" y2="{y_of(wv):.1f}" stroke="#6d28d9" stroke-width="1" stroke-dasharray="2 4" opacity="0.7"/>')
        o.append(f'<text x="{width-20:.0f}" y="{y_of(wv)-4:.1f}" font-size="10.5" text-anchor="end" fill="#6d28d9">{lab} {wv:,.0f}</text>')
    band = _BAND_RE.search(base_svg)
    if band is None:
        raise ValueError("50% band not found on levels map")
    b1 = hi0 - (float(band.group(1)) - top) / scale
    b0 = b1 - float(band.group(2)) / scale
    o.append(f'<rect x="70" y="{y_of(b1):.1f}" width="{width-86:.0f}" height="{max(0.5, y_of(b0)-y_of(b1)):.1f}" fill="#dbeafe" opacity="0.45"/>')
    btxt_m = re.search(r'<text x="740" y="[\d.]+" font-size="11" text-anchor="end" fill="#1d4ed8"[^>]*>([^<]*)</text>', base_svg)
    if btxt_m is None:
        raise ValueError("50% band label not found on levels map")
    o.append(f'<text x="{width-20:.0f}" y="{y_of(b0)-6:.1f}" font-size="11" text-anchor="end" fill="#1d4ed8" stroke="#ffffff" stroke-width="3" paint-order="stroke">{btxt_m.group(1)}</text>')
    ax = 250
    o.append(f'<line x1="{ax}" x2="{ax}" y1="{top}" y2="{top+ph:.1f}" stroke="#94a3b8" stroke-width="1.5"/>')

    fund_labels = []
    for fnd in funds:
        fund_labels.append({"v": fnd["v"], "txt": fnd["txt"], "y": y_of(fnd["v"]),
                            "yl": y_of(fnd["v"]) + fnd["off"], "anchor": fnd["anchor"], "x": fnd["x"]})
    level_labels = [{"v": lv["v"], "txt": lv["txt"], "col": lv["col"], "y": y_of(lv["v"]),
                     "yl": y_of(lv["v"]) + lv["off"]} for lv in levels]
    _relax_labels(level_labels, 17.0, top + 8, top + ph - 4)
    _relax_labels(fund_labels, 17.0, top + 8, top + ph - 4)

    fu, fx = "#6d28d9", 548
    for fnd in fund_labels:
        y, yl = fnd["y"], fnd["yl"]
        o.append(f'<line x1="70" x2="{width-16:.0f}" y1="{y:.1f}" y2="{y:.1f}" stroke="{fu}" stroke-width="1.4" stroke-dasharray="7 4"/>')
        o.append(f'<path d="M {ax-7},{y-6:.1f} L {ax+7},{y:.1f} L {ax-7},{y+6:.1f} Z" fill="{fu}" stroke="#fff" stroke-width="1"/>')
        o.append(f'<polyline points="{width-16:.0f},{y:.1f} {fx-8:.0f},{yl:.1f} {fx-3:.0f},{yl:.1f}" fill="none" stroke="{fu}" stroke-width="1"/>')
        o.append(f'<text x="{fnd["x"]}" y="{yl+4:.1f}" font-size="12" font-weight="700" text-anchor="{fnd["anchor"]}" fill="{fu}" stroke="#ffffff" stroke-width="4" paint-order="stroke" stroke-linejoin="round">{html_mod.escape(fnd["txt"])}</text>')
    for e in level_labels:
        y, yl, col = e["y"], e["yl"], e["col"]
        o.append(f'<line x1="{ax-14}" x2="{ax+14}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="3"/>')
        o.append(f'<circle cx="{ax}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
        o.append(f'<polyline points="{ax+6},{y:.1f} {ax+34},{yl:.1f} {ax+44},{yl:.1f}" fill="none" stroke="{col}" stroke-width="1"/>')
        o.append(f'<text x="{ax+50}" y="{yl+4:.1f}" font-size="12.5" font-weight="600" fill="{col}">{html_mod.escape(e["txt"])}</text>')
    o.append("</svg>")
    return "".join(o)



def _order_head_styles(page: str, css: str) -> str:
    """Live head order: nav CSS, Strategy-Fund Strikes CSS, explainer CSS."""
    nav_m = re.search(r"<style>#sitenav.*?</style>\n", page, re.S)
    exp_m = re.search(r"<style>\n/\* How to read this GEX page.*?</style>\n", page, re.S)
    if not nav_m or not exp_m or css not in page:
        return page
    blocks = [nav_m.group(0), css, exp_m.group(0)]
    # Remove the three blocks, then reinsert them in live order at the earliest original position.
    spans = sorted([(nav_m.start(), nav_m.end()), (page.find(css), page.find(css) + len(css)), (exp_m.start(), exp_m.end())])
    if len({a for a, _ in spans}) != 3:
        return page
    insert_at = spans[0][0]
    out = []
    cursor = 0
    for a, b in spans:
        out.append(page[cursor:a])
        cursor = b
    out.append(page[cursor:])
    stripped = "".join(out)
    return stripped[:insert_at] + "".join(blocks) + stripped[insert_at:]


def preserve_html_additions(page: str, prev_html: str) -> str:
    """Keep the 27 Dec HTML-only additions on a freshly rendered SPX GEX page."""
    prev_html = prev_html or ""
    nav_now = re.search(r'<nav id="sitenav".*?</nav>', page, re.S)
    if nav_now and '/inflation-nowcast/regimes/' not in nav_now.group(0):
        fixed = nav_now.group(0).replace('</nav>', '<a href="/inflation-nowcast/regimes/">Regimes</a></nav>', 1)
        page = page[:nav_now.start()] + fixed + page[nav_now.end():]
        nav_now = re.search(r'<nav id="sitenav".*?</nav>', page, re.S)
    if nav_now and '/inflation-nowcast/fair-value/' not in nav_now.group(0):
        fixed = nav_now.group(0).replace('</nav>', '<a href="/inflation-nowcast/fair-value/">Fair Value</a><a href="/inflation-nowcast/cb-diffusion/">CB Diffusion</a></nav>', 1)
        page = page[:nav_now.start()] + fixed + page[nav_now.end():]
    nav_now = re.search(r'<nav id="sitenav".*?</nav>', page, re.S)
    if nav_now and '/inflation-nowcast/cb-diffusion/' not in nav_now.group(0):
        fixed = nav_now.group(0).replace('</nav>', '<a href="/inflation-nowcast/cb-diffusion/">CB Diffusion</a></nav>', 1)
        page = page[:nav_now.start()] + fixed + page[nav_now.end():]

    # Strategy-Fund Strikes CSS: keep the live block and its position (after nav CSS, before explainer CSS).
    css_m = _SFS_CSS_RE.search(prev_html)
    css = css_m.group(0) if css_m else SFS_CSS_FALLBACK
    if ".sfs-card{margin-top:12px}" not in page:
        page = page.replace(SFS_CSS_FALLBACK, css, 1) if SFS_CSS_FALLBACK in page else page.replace("</head>", css + "</head>", 1)
    elif css != SFS_CSS_FALLBACK and SFS_CSS_FALLBACK in page:
        page = page.replace(SFS_CSS_FALLBACK, css, 1)
    page = _order_head_styles(page, css)

    # 1-Year Tail Odds: carry the marked block forward; it is a saved snapshot, not recomputed here.
    tail_m = _TAIL_RE.search(prev_html)
    tail = tail_m.group(0) if tail_m else TAIL_ODDS_FALLBACK
    if not tail.endswith("\n"):
        tail += "\n"
    if "<!-- tail-odds-1y:start -->" not in page:
        anchor = page.find(_METHOD_ANCHOR)
        if anchor < 0:
            raise SystemExit("Cannot preserve 1-Year Tail Odds: methodology anchor missing")
        line_start = page.rfind("\n", 0, anchor) + 1
        prefix = page[:line_start]
        # The published page has one blank line before the tail block and one after it.
        if prefix.endswith("\n\n\n"):
            prefix = prefix[:-1]
        page = prefix + tail + ("" if tail.endswith("\n") else "\n") + "\n" + page[line_start:]

    # Strategy-Fund Strikes table.
    card = _extract_sfs_card(prev_html) or SFS_CARD_FALLBACK
    if 'id="strategy-fund-strikes"' not in page:
        cap = page.find(_LEVELS_CAP)
        if cap < 0:
            raise SystemExit("Cannot preserve Strategy-Fund Strikes: levels-map caption missing")
        end_card = page.find("</div>", cap)
        if end_card < 0:
            raise SystemExit("Cannot preserve Strategy-Fund Strikes: levels-map card end missing")
        insert_at = end_card + len("</div>")
        page = page[:insert_at] + "\n\n  " + card + page[insert_at:]

    # Levels-map overlay.
    prev_overlay_m = _OVERLAY_SVG_RE.search(prev_html)
    prev_overlay = prev_overlay_m.group(0) if prev_overlay_m else OVERLAY_FALLBACK
    base_m = _BASE_SVG_RE.search(page)
    if base_m is None:
        if _OVERLAY_SVG_RE.search(page) is None:
            raise SystemExit("Cannot preserve strategy-fund overlay: levels map missing")
    else:
        base_svg = base_m.group(0)
        if base_svg == BASE_LEVELS_MAP:
            overlay = prev_overlay
        else:
            try:
                overlay = _rebuild_overlay(base_svg, prev_overlay)
            except Exception as exc:
                print(f"strategy-fund overlay redraw failed ({type(exc).__name__}: {exc}); keeping the published overlay")
                overlay = prev_overlay
        page = page[:base_m.start()] + overlay + page[base_m.end():]
    return page


# ------------------------------------------------------------------ outputs / main
PUBLISHED = ("spx_gex_summary.json", "spx_gex_by_strike.csv", "spx_gex_by_expiry.csv", "index.html")
OBSOLETE = ("spx_gex_levels_map.png", "spx_gex_profile_and_expiry.png")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def write_outputs(res, frames, out_dir: Path):
    spx_df = frames["spx"]
    g = strike_table(spx_df)
    pd.DataFrame({"strike": g.index.values, "call_gex_m": g["call"].values / 1e6, "put_gex_m": g["put"].values / 1e6,
                  "net_gex_m": g["net"].values / 1e6, "call_oi": g["call_oi"].values, "put_oi": g["put_oi"].values,
                  "total_oi": g["total_oi"].values}).to_csv(out_dir / "spx_gex_by_strike.csv", index=False)
    rows = []
    for ed, d in spx_df.groupby("expiry_date"):
        c = d[d.type == "call"]; p = d[d.type == "put"]
        rows.append({"expiry_date": ed, "call_gex_m": c.gex.sum() / 1e6, "put_gex_m": p.gex.sum() / 1e6,
                     "net_gex_m": d.gex.sum() / 1e6, "call_oi": c.openInterest.sum(), "put_oi": p.openInterest.sum(),
                     "total_oi": d.openInterest.sum(), "contracts": len(d), "dte_cal": int(d.dte_cal.iloc[0])})
    pd.DataFrame(rows).to_csv(out_dir / "spx_gex_by_expiry.csv", index=False)
    prev_html = ""
    prev_path = out_dir / "index.html"
    if prev_path.exists():
        prev_html = prev_path.read_text(encoding="utf-8")
    page = preserve_html_additions(render_page(res, frames), prev_html)
    prev_path.write_text(page, encoding="utf-8")
    summary = dict(res)
    summary["schema"] = "spx-gex integrated v2 (Core Judgement, 0DTE, liquidity-scaled, Nasdaq-100)"
    (out_dir / "spx_gex_summary.json").write_text(json.dumps(clean(summary), indent=2, default=float), encoding="utf-8")
    for name in OBSOLETE:
        p = out_dir / name
        if p.exists():
            p.unlink()
            print(f"removed obsolete {name}")


def sanity_checks(out_dir: Path, res):
    for name in PUBLISHED:
        if not (out_dir / name).exists():
            raise SystemExit(f"Sanity check failed: missing {name}")
    spx = res["spx"]
    if not (1000 <= spx["close"] <= 20000):
        raise SystemExit(f"Sanity check failed: SPX close {spx['close']}")
    for k in ("flip_all", "flip_le90"):
        v = spx[k]
        if v is None or not (1000 <= v <= 20000):
            raise SystemExit(f"Sanity check failed: {k} {v}")
    h = (out_dir / "index.html").read_text(encoding="utf-8")
    for needle in ('id="sitenav"', "Core Judgement", "Regime Overview", "Daily Interpretation", "Levels to Watch",
                   "Expiry Roll-Off", "Most Important Levels", "Data status and sources: caveats", "How long or short gamma is the market?", "SPX Probability Cone",
                   "How to read this GEX page", "gex-explainer:start",
                   '/inflation-nowcast/regimes/">Regimes</a>', '/inflation-nowcast/fair-value/">Fair Value</a>',
                   "1-Year SPX Option-Implied Tail Odds",
                   "tail-odds-1y:start", "strategy-fund-strikes", "levels-map-overlay"):
        if needle not in h:
            raise SystemExit(f"Sanity check failed: index.html missing {needle!r}")
    nav = re.search(r'<nav id="sitenav".*?</nav>', h, re.S).group(0)
    if len(re.findall(r"<a ", nav)) != 14:
        raise SystemExit("Sanity check failed: sitenav link count")
    if len(re.findall(r"<svg", h)) != 7 + h.count('class="cg-svg') + h.count('class="gx-mini"'):
        raise SystemExit("Sanity check failed: expected 7 inline SVGs")
    txt = re.sub(r"<[^>]+>", " ", h)
    for bad in ("NaN", "None", "undefined"):
        if re.search(r"\b" + bad + r"\b", txt):
            raise SystemExit(f"Sanity check failed: {bad} in rendered HTML")
    h_ext = h.replace('href="https://squeezemetrics.com/monitor/dix"', 'href="#sqm"')  # attribution link allowed
    if re.search(r'(?:src|href)\s*=\s*["\']\s*(?:https?:)?//', h_ext, re.I) or re.search(r"<(?:link|img)\b", h, re.I):
        raise SystemExit("Sanity check failed: external resource reference")
    print("Sanity checks passed.")


def resolve_out_dir(out_dir: str) -> Path:
    p = Path(out_dir)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description="SPX GEX integrated refresh")
    ap.add_argument("--out-dir", default="spx-gex", help="Output folder (relative paths resolve against the repo root)")
    ap.add_argument("--work-dir", default="", help="Intermediate folder (default: temp dir outside the repo)")
    args = ap.parse_args(argv)
    out_dir = resolve_out_dir(args.out_dir)
    work = Path(args.work_dir) if args.work_dir else Path(tempfile.mkdtemp(prefix="spx_gex_work_"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"out-dir={out_dir}\nwork-dir={work}")
    res, frames = build_all(work)
    for tag in frames:
        ch = res[tag]["chain"]
        raw = pd.read_csv(work / f"{tag}_options_raw.csv")
        ch["total_oi_nonzero"] = float(pd.to_numeric(raw.openInterest, errors="coerce").fillna(0).clip(lower=0).sum())
    write_outputs(res, frames, out_dir)
    sanity_checks(out_dir, res)
    s = res["spx"]
    print(json.dumps({"mode": res["mode"], "spx_close": s["close"], "indicated": s["indicated"], "flip_0dte": s["flip_0dte"],
                      "flip_le90": s["flip_le90"], "flip_all": s["flip_all"], "qqq_indicated": res["qqq"]["indicated"],
                      "qqq_flip": res["qqq"]["flip_all"]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

