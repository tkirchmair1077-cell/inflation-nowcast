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
SITENAV = '<nav id="sitenav" aria-label="Pages"><a href="/inflation-nowcast/">Nowcasts</a><a href="/inflation-nowcast/staff/">Staff</a><a href="/inflation-nowcast/staff-fed/">Fed</a><a href="/inflation-nowcast/staff-ecb/">ECB</a><a href="/inflation-nowcast/staff-snb/">SNB</a><a href="/inflation-nowcast/consumer-health/">Consumer Health</a><a href="/inflation-nowcast/ai-token/">AI / Token</a><a href="/inflation-nowcast/fear-greed/">Fear &amp; Greed</a><a href="/inflation-nowcast/labour/">Labour</a><a href="/inflation-nowcast/spx-gex/" class="active" aria-current="page">SPX GEX</a><a href="/inflation-nowcast/fx-1m/">FX 1M Setup</a></nav>'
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
<style>{GEX_EXPLAINER_CSS}</style>
<style>{NAV_CSS}</style>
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
    (out_dir / "index.html").write_text(render_page(res, frames), encoding="utf-8")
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
                   "How to read this GEX page", "gex-explainer:start"):
        if needle not in h:
            raise SystemExit(f"Sanity check failed: index.html missing {needle!r}")
    nav = re.search(r'<nav id="sitenav".*?</nav>', h, re.S).group(0)
    if len(re.findall(r"<a ", nav)) != 11:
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

