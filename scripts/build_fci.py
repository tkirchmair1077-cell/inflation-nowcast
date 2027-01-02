#!/usr/bin/env python3
"""Build the /fci/ Financial Conditions page (internal use only).

Approved by Thomas on 28 Dec 2026: the original 5-input construction (VIX, MOVE,
DXY, US HY OAS, US IG OAS), relabelled "Financial Conditions", without the
10-day "Improving" flag, plus Fed/repo plumbing as a separate diagnostic table
(not a trading gate). Internal use only, so the exact inputs (Yahoo Finance
^MOVE and DX-Y.NYB, FRED ICE BofA OAS) are shown.

Formula (same as stage1_signals.py of the 28 Dec 2026 out-of-sample backtest):
  z_i(t)   = -(x_i(t) - mean_252(t)) / std_252(t)      (pandas rolling std, ddof=1)
  raw(t)   = mean of the 5 inverted z-scores (all 5 required)
  FCI(t)   = EMA(raw, span=4, adjust=False)
  Supportive >= +0.50 | Neutral [-0.50, +0.50) | Tight [-1.50, -0.50) | Stressed < -1.50

Usage: python3 scripts/build_fci.py [--root REPO_ROOT]
Writes fci/index.html and fci/data/fci.json. Live fetches retry with backoff.
The first FRED or ALFRED connect/read timeout marks that host down for the rest
of the run. A 6-minute fetch budget then carries remaining inputs forward as
stale. If FRED_API_KEY is set, api.stlouisfed.org is tried as a separate host.
VIX falls back from FRED/ALFRED to Yahoo ^VIX and the Cboe daily CSV. MOVE and
DXY already come from Yahoo. When FRED is unavailable, HY/IG OAS keep their
last committed history (series_cache, or the committed OAS history snapshot if
the cache is absent), carry the last level forward across every later business
day, and recompute the 252-day z-scores and the 4-day EMA on each of those days.
Weights stay fixed at 1/5. The FCI is recomputed whenever at least 3 of the 5
inputs are fresh; that publication is not marked stale, and carried inputs get a
partial-carry label. Plumbing rows keep their last values with a stale label
when FRED is down. The whole payload is republished as stale only if fewer than
3 inputs are fresh, and that payload records this run's fresh_inputs and
carried_share.
Values are never invented. The process exits non-zero only when no usable
payload can be built.
Standard library + requests, pandas, numpy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from urllib.parse import urlparse, urlunparse, parse_qsl, urlencode
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

NY = ZoneInfo("America/New_York")
ZRH = ZoneInfo("Europe/Zurich")
UA = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) inflation-nowcast fci builder"}
WINDOW = 252
MAX_FFILL_BDAYS = 3
CHART_DAYS = 504  # about 2 years of US trading days
MAX_STALE_BDAYS = 5  # a required daily input older than this (vs latest completed SPY day) is flagged stale

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_ALT = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={sid}"
FRED_API = "https://api.stlouisfed.org/fred/series/observations"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=5y&interval=1d"
CBOE_VIX = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
CONNECT_TIMEOUT = 8
READ_TIMEOUT = 25
FRED_READ_TIMEOUT = 20
HTTP_TRIES = 4
FRED_TRIES = 5
CACHE_START = "2022-06-01"
FETCH_BUDGET_S = 6 * 60
FRED_HOSTS = {
    "fred.stlouisfed.org": "FRED",
    "alfred.stlouisfed.org": "ALFRED",
    "api.stlouisfed.org": "FRED API",
}

_fetch_t0: float | None = None
_host_down: dict[str, bool] = {h: False for h in FRED_HOSTS}
_timings: list[dict] = []


class BuildError(RuntimeError):
    pass


def redact_secrets(value) -> str:
    """Strip FRED API keys from any string before it is logged or stored."""
    s = "" if value is None else str(value)
    s = re.sub(r"(?i)(api_key=)[^&\s'\"\\]+", r"\1***", s)
    key = (os.environ.get("FRED_API_KEY") or "").strip()
    if key:
        s = s.replace(key, "***")
    return s


def log(*a):
    print(*(redact_secrets(x) for x in a), flush=True)


def start_fetch_clock() -> None:
    global _fetch_t0
    _fetch_t0 = time.monotonic()
    _timings.clear()
    for h in _host_down:
        _host_down[h] = False


def fetch_elapsed() -> float:
    return 0.0 if _fetch_t0 is None else time.monotonic() - _fetch_t0


def budget_exceeded() -> bool:
    return fetch_elapsed() >= FETCH_BUDGET_S


def redact_url(url: str) -> str:
    parts = urlparse(url)
    q = [(k, "***" if k.lower() == "api_key" else v) for k, v in parse_qsl(parts.query, keep_blank_values=True)]
    return redact_secrets(urlunparse(parts._replace(query=urlencode(q))))


def host_of(url: str) -> str:
    return urlparse(url).hostname or url


def is_timeout_error(err) -> bool:
    name = type(err).__name__ if not isinstance(err, str) else ""
    msg = str(err)
    return (
        "Timeout" in name
        or "Timeout" in msg
        or "timed out" in msg.lower()
        or "ConnectTimeout" in msg
        or "ReadTimeout" in msg
    )


def mark_host_down(host: str, reason: str) -> None:
    if host in _host_down and not _host_down[host]:
        _host_down[host] = True
        log(f"  circuit breaker: {FRED_HOSTS.get(host, host)} host {host} marked down after {reason}; skipping it for remaining series")


def record_timing(source: str, host: str, seconds: float, status: str) -> None:
    status = redact_secrets(status)
    row = {"source": source, "host": host, "seconds": round(seconds, 3), "status": status}
    _timings.append(row)
    log(f"  timing {source} [{host}]: {seconds:.2f}s {status}")


def get(url: str, tries: int = HTTP_TRIES, timeout: tuple[float, float] | float = (CONNECT_TIMEOUT, READ_TIMEOUT),
        source: str | None = None) -> requests.Response:
    host = host_of(url)
    label = source or redact_url(url)
    if _host_down.get(host):
        record_timing(label, host, 0.0, "skipped_host_down")
        raise BuildError(f"fetch skipped for {redact_url(url)}: {host} marked down")
    if budget_exceeded():
        record_timing(label, host, 0.0, "skipped_budget")
        raise BuildError(f"fetch skipped for {redact_url(url)}: fetch budget {FETCH_BUDGET_S}s exceeded")
    last = None
    t_all = time.monotonic()
    for i in range(tries):
        if _host_down.get(host):
            break
        remaining = FETCH_BUDGET_S - fetch_elapsed()
        if remaining <= 0.05:
            last = f"fetch budget {FETCH_BUDGET_S}s exceeded"
            break
        # One overall per-request deadline: connect + read cannot exceed the remaining budget.
        if isinstance(timeout, tuple):
            connect_to = min(float(timeout[0]), remaining)
            read_to = min(float(timeout[1]), max(0.05, remaining - connect_to))
            this_timeout = (connect_to, read_to)
        else:
            this_timeout = min(float(timeout), remaining)
        t0 = time.monotonic()
        try:
            r = requests.get(url, headers=UA, timeout=this_timeout)
            dt_s = time.monotonic() - t0
            if r.status_code == 200 and r.content:
                record_timing(label, host, time.monotonic() - t_all, f"ok_try_{i + 1}")
                return r
            last = f"HTTP {r.status_code}"
            record_timing(label, host, dt_s, last)
        except Exception as e:  # network error
            dt_s = time.monotonic() - t0
            last = redact_secrets(f"{type(e).__name__}: {e}")
            record_timing(label, host, dt_s, last)
            if is_timeout_error(e) and host in FRED_HOSTS:
                mark_host_down(host, last)
                raise BuildError(redact_secrets(f"fetch failed for {redact_url(url)}: {last}"))
        if i + 1 < tries and not _host_down.get(host) and not budget_exceeded():
            delay = min(16.0, 2.0 * (2 ** i), max(0.0, FETCH_BUDGET_S - fetch_elapsed()))
            if delay > 0:
                log(f"  fetch retry {i + 1}/{tries} after {last}; sleeping {delay:.0f}s")
                time.sleep(delay)
    last = redact_secrets(last)
    record_timing(label, host, time.monotonic() - t_all, f"failed: {last}")
    raise BuildError(redact_secrets(f"fetch failed for {redact_url(url)}: {last}"))


def parse_fred_csv(text: str, sid: str) -> pd.Series:
    d = pd.read_csv(io.StringIO(text))
    if d.shape[1] < 2:
        raise BuildError(f"FRED {sid}: unexpected CSV shape {d.shape}")
    s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(d.iloc[:, 0]))
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if s.empty:
        raise BuildError(f"FRED {sid}: no numeric observations")
    return s


def parse_fred_api(payload: dict, sid: str) -> pd.Series:
    obs = payload.get("observations") or []
    if not obs:
        raise BuildError(f"FRED API {sid}: no observations")
    idx, vals = [], []
    for row in obs:
        v = row.get("value")
        if v in (None, ".", ""):
            continue
        idx.append(row.get("date"))
        vals.append(v)
    s = pd.Series(pd.to_numeric(vals, errors="coerce"), index=pd.to_datetime(idx))
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if s.empty:
        raise BuildError(f"FRED API {sid}: no numeric observations")
    return s


def fred_api_key() -> str:
    return (os.environ.get("FRED_API_KEY") or "").strip()


def fred(sid: str) -> pd.Series:
    timeout = (CONNECT_TIMEOUT, FRED_READ_TIMEOUT)
    errors = []
    key = fred_api_key()
    if key and not _host_down.get("api.stlouisfed.org") and not budget_exceeded():
        url = f"{FRED_API}?series_id={sid}&api_key={key}&file_type=json"
        try:
            r = get(url, tries=FRED_TRIES, timeout=timeout, source=f"FRED API {sid}")
            return parse_fred_api(r.json(), sid)
        except Exception as e:
            err = redact_secrets(e)
            errors.append(err)
            log(f"  FRED API {sid}: failed ({err})")
    elif not key:
        log(f"  FRED API {sid}: skipped (FRED_API_KEY is not set; api.stlouisfed.org would be a separate host)")
    if not _host_down.get("fred.stlouisfed.org") and not budget_exceeded():
        try:
            r = get(FRED.format(sid=sid), tries=FRED_TRIES, timeout=timeout, source=f"FRED {sid}")
            return parse_fred_csv(r.text, sid)
        except BuildError as e1:
            err = redact_secrets(e1)
            errors.append(err)
            log(f"  FRED {sid}: primary failed ({err}); trying ALFRED mirror")
    else:
        reason = "host down" if _host_down.get("fred.stlouisfed.org") else "fetch budget exceeded"
        errors.append(f"FRED skipped ({reason})")
        log(f"  FRED {sid}: skipped ({reason})")
        record_timing(f"FRED {sid}", "fred.stlouisfed.org", 0.0, f"skipped_{reason.replace(' ', '_')}")
    if not _host_down.get("alfred.stlouisfed.org") and not budget_exceeded():
        r = get(FRED_ALT.format(sid=sid), tries=FRED_TRIES, timeout=timeout, source=f"ALFRED {sid}")
        return parse_fred_csv(r.text, sid)
    reason = "host down" if _host_down.get("alfred.stlouisfed.org") else "fetch budget exceeded"
    errors.append(f"ALFRED skipped ({reason})")
    log(f"  ALFRED {sid}: skipped ({reason})")
    record_timing(f"ALFRED {sid}", "alfred.stlouisfed.org", 0.0, f"skipped_{reason.replace(' ', '_')}")
    raise BuildError(redact_secrets(f"FRED {sid}: all hosts unavailable: " + "; ".join(errors)))


def cboe_vix(now_ny: dt.datetime) -> pd.Series:
    """Official Cboe VIX daily history; CLOSE is the cash-session close."""
    r = get(CBOE_VIX, tries=HTTP_TRIES, timeout=(CONNECT_TIMEOUT, READ_TIMEOUT), source="Cboe VIX")
    d = pd.read_csv(io.StringIO(r.text))
    cols = {c.upper(): c for c in d.columns}
    if "DATE" not in cols or "CLOSE" not in cols:
        raise BuildError(f"Cboe VIX: unexpected columns {list(d.columns)}")
    s = pd.Series(pd.to_numeric(d[cols["CLOSE"]], errors="coerce").values,
                  index=pd.to_datetime(d[cols["DATE"]], format="%m/%d/%Y", errors="coerce"))
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    today_ny = pd.Timestamp(now_ny.date())
    if len(s) and s.index[-1] == today_ny and (now_ny.hour, now_ny.minute) < (16, 15):
        s = s.iloc[:-1]
    s = s[s.index <= today_ny]
    if s.empty:
        raise BuildError("Cboe VIX: no numeric CLOSE observations")
    return s


def series_to_cache(s: pd.Series) -> dict:
    s = s.dropna().sort_index()
    s = s[s.index >= CACHE_START]
    return {"dates": [dstr(t) for t in s.index], "values": [float(v) for v in s.values]}


def series_from_oas_history(root: Path, key: str) -> pd.Series | None:
    """Committed HY/IG history used only when live FRED and series_cache are both missing."""
    path = root / "fci" / "data" / "oas_history.json"
    if not path.exists():
        return None
    try:
        block = json.loads(path.read_text(encoding="utf-8")).get(key)
    except Exception:
        return None
    if not block or not block.get("dates") or not block.get("values"):
        return None
    s = pd.Series(block["values"], index=pd.to_datetime(block["dates"]), dtype="float64").dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return None if s.empty else s


def series_from_cache(prev: dict | None, key: str) -> pd.Series | None:
    if not prev:
        return None
    block = ((prev.get("series_cache") or {}).get(key)
             or (prev.get("meta") or {}).get("series_cache", {}).get(key))
    if not block or not block.get("dates") or not block.get("values"):
        return None
    s = pd.Series(block["values"], index=pd.to_datetime(block["dates"]), dtype="float64").dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    return None if s.empty else s


def load_previous(root: Path) -> dict | None:
    path = root / "fci" / "data" / "fci.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        log(f"  previous fci.json unreadable ({type(e).__name__}: {e})")
        return None


def yahoo(sym: str, now_ny: dt.datetime) -> tuple[pd.Series, list[str]]:
    """Daily closes in the exchange's own time zone; drops bars of sessions not yet closed."""
    j = get(YAHOO.format(sym=requests.utils.quote(sym)), source=f"Yahoo {sym}").json()
    res = (j.get("chart") or {}).get("result") or []
    if not res:
        raise BuildError(f"Yahoo {sym}: empty chart result")
    res = res[0]
    tz = ZoneInfo(res["meta"].get("exchangeTimezoneName") or "America/New_York")
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(tz)
    close = res["indicators"]["quote"][0]["close"]
    s = pd.Series(close, index=pd.DatetimeIndex([pd.Timestamp(t.date()) for t in ts]), dtype="float64").dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    dropped = []
    # A daily bar dated today (New York) is partial until the US cash close 16:00 ET (+15 min buffer).
    today_ny = pd.Timestamp(now_ny.date())
    if len(s) and s.index[-1] == today_ny and (now_ny.hour, now_ny.minute) < (16, 15):
        dropped.append(str(s.index[-1].date()))
        s = s.iloc[:-1]
    # Bars dated after today (shouldn't happen) are dropped as well.
    fut = s.index > today_ny
    if fut.any():
        dropped += [str(x.date()) for x in s.index[fut]]
        s = s[~fut]
    if s.empty:
        raise BuildError(f"Yahoo {sym}: no completed daily bars")
    return s, dropped


def bdays_between(a: pd.Timestamp, b: pd.Timestamp) -> int:
    """US business days from a to b (b later => positive), ignoring exchange holidays."""
    if b <= a:
        return 0
    return int(np.busday_count(a.date(), b.date()))


def align(series: pd.Series, cal: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
    """Place observations on the calendar (an observation on a non-calendar day moves to the next
    calendar day), forward-fill at most MAX_FFILL_BDAYS calendar rows, and track the source
    observation date of each filled value."""
    s = series.dropna().sort_index()
    pos = np.searchsorted(cal.values, s.index.values, side="left")
    ok = pos < len(cal)
    vals = pd.Series(s.values[ok], index=cal[pos[ok]])
    src = pd.Series(s.index[ok], index=cal[pos[ok]])
    vals = vals[~vals.index.duplicated(keep="last")]
    src = src[~src.index.duplicated(keep="last")]
    vals = vals.reindex(cal)
    src = src.reindex(cal)
    filled = vals.ffill(limit=MAX_FFILL_BDAYS)
    src_f = src.ffill(limit=MAX_FFILL_BDAYS)
    return filled, src_f


def roll_z(x: pd.Series, w: int = WINDOW) -> tuple[pd.Series, pd.Series, pd.Series]:
    m = x.rolling(w, min_periods=w).mean()
    sd = x.rolling(w, min_periods=w).std()  # ddof=1, as in the backtest
    return (x - m) / sd, m, sd


def regime(v: float) -> str:
    if v >= 0.5:
        return "Supportive"
    if v >= -0.5:
        return "Neutral"
    if v >= -1.5:
        return "Tight"
    return "Stressed"


def r(x, n=4):
    if x is None:
        return None
    x = float(x)
    if math.isnan(x):
        return None
    return round(x, n)


def dstr(t) -> str | None:
    return None if t is None or pd.isna(t) else str(pd.Timestamp(t).date())


def last_obs_change(s: pd.Series, k: int) -> float | None:
    s = s.dropna()
    if len(s) <= k:
        return None
    return float(s.iloc[-1] - s.iloc[-1 - k])


# ---------------------------------------------------------------- plumbing
def plumbing(fr: dict[str, pd.Series]) -> list[dict]:
    walcl, tga, rrp, res = fr["WALCL"], fr["WTREGEN"], fr["RRPONTSYD"], fr["WRESBAL"]
    # H.4.1 Wednesday levels; RRPONTSYD is daily (USD bn), H.4.1 series are USD mn.
    wk = walcl.index.intersection(tga.index)
    rrp_on_wk = rrp.reindex(rrp.index.union(wk)).sort_index().ffill().reindex(wk)
    nl = (walcl.reindex(wk) - tga.reindex(wk)) / 1000.0 - rrp_on_wk
    nl = nl.dropna()
    rows = []

    def wk_row(name, s_bn, ids, note, horizons):
        last = s_bn.index[-1]
        row = {"name": name, "series": ids, "value": r(s_bn.iloc[-1], 1), "unit": "USD bn",
               "date": dstr(last), "changes": {}, "note": note}
        for h in horizons:
            row["changes"][f"{h}w"] = r(s_bn.iloc[-1] - s_bn.iloc[-1 - h], 1) if len(s_bn) > h else None
        return row

    rows.append(wk_row("Fed Net Liquidity (WALCL - WTREGEN - RRP)", nl,
                       ["WALCL", "WTREGEN", "RRPONTSYD"],
                       f"H.4.1 Wednesday levels; RRPONTSYD on {dstr(rrp_on_wk.dropna().index[-1])} = {rrp_on_wk.dropna().iloc[-1]:.3f} USD bn. H.4.1 is released Thursday afternoon.",
                       [4, 13]))
    rows.append(wk_row("Treasury General Account (TGA)", tga / 1000.0, ["WTREGEN"],
                       "H.4.1 Wednesday level, released Thursday afternoon.", [4]))
    rows.append(wk_row("Bank Reserves", res / 1000.0, ["WRESBAL"],
                       "H.4.1 Wednesday level, released Thursday afternoon.", [4]))

    sofr, iorb = fr["SOFR"], fr["IORB"]
    common = sofr.index.intersection(iorb.index)
    spr = (sofr.reindex(common) - iorb.reindex(common)) * 100.0
    rows.append({"name": "SOFR - IORB spread", "series": ["SOFR", "IORB"], "value": r(spr.iloc[-1], 1),
                 "unit": "bp", "date": dstr(spr.index[-1]),
                 "changes": {"5d avg": r(spr.iloc[-5:].mean(), 1)},
                 "note": f"SOFR {sofr.loc[spr.index[-1]]:.2f}% minus IORB {iorb.loc[spr.index[-1]]:.2f}%. SOFR is published next business day ~08:00 ET (H.15).",
                 "components": {"SOFR": r(sofr.loc[spr.index[-1]], 2), "SOFR_date": dstr(sofr.index[-1]),
                                "IORB": r(iorb.loc[spr.index[-1]], 2), "IORB_date": dstr(iorb.index[-1])}})
    real = fr["DFII10"]
    rows.append({"name": "10Y US real yield (TIPS)", "series": ["DFII10"], "value": r(real.iloc[-1], 2),
                 "unit": "%", "date": dstr(real.index[-1]),
                 "changes": {"21 obs": r((real.iloc[-1] - real.iloc[-22]) * 100.0, 0) if len(real) > 21 else None},
                 "note": "H.15 daily; FRED usually posts it the next business day."})
    return rows


# ---------------------------------------------------------------- main build
FRED_IDS = ["VIXCLS", "BAMLH0A0HYM2", "BAMLC0A0CM", "WALCL", "WTREGEN", "RRPONTSYD", "WRESBAL", "SOFR", "IORB", "DFII10"]
YAHOO_SYMS = ["SPY", "^MOVE", "DX-Y.NYB", "^VIX"]
CACHE_KEYS = {
    "SPY": "SPY", "^MOVE": "MOVE", "DX-Y.NYB": "DXY", "^VIX": "VIX_YAHOO",
    "VIXCLS": "VIXCLS", "BAMLH0A0HYM2": "HY", "BAMLC0A0CM": "IG",
    "WALCL": "WALCL", "WTREGEN": "WTREGEN", "RRPONTSYD": "RRPONTSYD",
    "WRESBAL": "WRESBAL", "SOFR": "SOFR", "IORB": "IORB", "DFII10": "DFII10",
    "VIX_CBOE": "VIX_CBOE",
}


def carry_previous_payload(prev: dict, now_utc: dt.datetime, now_zh: dt.datetime, reasons: list[str],
                          fresh_inputs: int | None = None, carried_share: float | None = None) -> dict:
    """Republish the last committed readings with their original dates and stale flags."""
    payload = json.loads(json.dumps(prev))
    payload["built_at_zurich"] = now_zh.strftime("%Y-%m-%d %H:%M")
    payload["built_at_utc"] = now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    payload["stale"] = True
    if fresh_inputs is None:
        fresh_inputs = 0
    if carried_share is None:
        carried_share = (5 - fresh_inputs) / 5.0
    payload["fresh_inputs"] = int(fresh_inputs)
    payload["carried_share"] = round(float(carried_share), 3)
    payload["partial_carry"] = False
    payload["stale_reason"] = (
        ("; ".join(reasons) if reasons else "live sources unavailable; last committed values carried forward")
        + f"; fresh inputs {int(fresh_inputs)}/5; carried share {round(float(carried_share), 3)}"
    )
    stale_inputs = []
    for c in payload.get("components") or []:
        c["stale"] = True
        c["carried_forward"] = True
        c["fresh"] = False
        stale_inputs.append(c.get("key") or c.get("label"))
        src = c.get("source") or "last committed value"
        if "carried forward" not in src:
            c["source"] = f"{src} (carried forward, stale)"
    payload["stale_inputs"] = stale_inputs
    for q in payload.get("plumbing") or []:
        q["stale"] = True
        q["carried_forward"] = True
    meta = payload.setdefault("meta", {})
    sources = meta.setdefault("sources", {})
    for c in payload.get("components") or []:
        sources[c["key"]] = {
            "source": c.get("source"),
            "obs_date": c.get("obs_date") or c.get("raw_last_date"),
            "stale": True,
            "carried_forward": True,
            "fresh": False,
            "level": c.get("level"),
        }
    meta["any_stale"] = True
    meta["carried_forward_payload"] = True
    meta["host_down"] = dict(_host_down)
    meta["timings"] = list(_timings)
    meta["fetch_elapsed_s"] = round(fetch_elapsed(), 3)
    meta["fred_api_key_present"] = bool(fred_api_key())
    return payload


def build(root: Path) -> dict:
    now_utc = dt.datetime.now(dt.timezone.utc)
    now_ny = now_utc.astimezone(NY)
    now_zh = now_utc.astimezone(ZRH)
    log(f"FCI build started {now_zh:%Y-%m-%d %H:%M} Europe/Zurich ({now_ny:%H:%M} New York)")
    prev = load_previous(root)
    start_fetch_clock()
    if fred_api_key():
        log("  FRED_API_KEY is set; api.stlouisfed.org will be tried before CSV hosts")
    else:
        log("  FRED_API_KEY is not set; api.stlouisfed.org will not be tried. A repo secret of that name would add a separate FRED host.")

    cache_out = {}
    # Fetch Yahoo/Cboe first so MOVE, DXY and VIX are not blocked behind FRED timeouts.
    yh, yh_meta, dropped = {}, {}, {}
    for sym in YAHOO_SYMS:
        live = None
        err = None
        drop = []
        try:
            live, drop = yahoo(sym, now_ny)
            log(f"  Yahoo {sym}: {len(live)} obs, last completed {dstr(live.index[-1])} = {live.iloc[-1]:.4f}"
                + (f" (dropped partial {', '.join(drop)})" if drop else ""))
        except Exception as e:
            err = redact_secrets(e)
            log(f"  Yahoo {sym}: live fetch failed ({err})")
        cached = series_from_cache(prev, CACHE_KEYS[sym])
        if live is not None:
            yh[sym] = live
            dropped[sym] = drop
            yh_meta[sym] = {"source": f"Yahoo Finance {sym}", "url": YAHOO.format(sym=requests.utils.quote(sym)),
                            "stale": False, "carried_forward": False, "fresh": True, "error": None}
            cache_out[CACHE_KEYS[sym]] = series_to_cache(live)
        elif cached is not None:
            yh[sym] = cached
            dropped[sym] = []
            yh_meta[sym] = {"source": f"last committed Yahoo Finance {sym}", "url": None,
                            "stale": True, "carried_forward": True, "fresh": False, "error": err}
            cache_out[CACHE_KEYS[sym]] = series_to_cache(cached)
            log(f"  Yahoo {sym}: carrying forward last committed series, last {dstr(cached.index[-1])} = {cached.iloc[-1]}")
        else:
            yh_meta[sym] = {"source": None, "stale": True, "carried_forward": False, "fresh": False, "error": err}

    vix_cboe = None
    vix_cboe_err = None
    try:
        vix_cboe = cboe_vix(now_ny)
        log(f"  Cboe VIX: {len(vix_cboe)} obs, last {dstr(vix_cboe.index[-1])} = {vix_cboe.iloc[-1]}")
        cache_out["VIX_CBOE"] = series_to_cache(vix_cboe)
    except Exception as e:
        vix_cboe_err = redact_secrets(e)
        log(f"  Cboe VIX: live fetch failed ({vix_cboe_err})")
        cached_cboe = series_from_cache(prev, "VIX_CBOE")
        if cached_cboe is not None:
            vix_cboe = cached_cboe
            cache_out["VIX_CBOE"] = series_to_cache(cached_cboe)

    fr, fr_meta = {}, {}
    for sid in FRED_IDS:
        live = None
        err = None
        try:
            live = fred(sid)
            log(f"  FRED {sid}: {len(live)} obs, last {dstr(live.index[-1])} = {live.iloc[-1]}")
        except Exception as e:
            err = redact_secrets(e)
            log(f"  FRED {sid}: live fetch failed ({err})")
        cached = series_from_cache(prev, CACHE_KEYS[sid])
        if live is not None:
            fr[sid] = live
            fr_meta[sid] = {"source": f"FRED {sid}", "url": FRED.format(sid=sid), "stale": False,
                            "carried_forward": False, "fresh": True, "error": None}
            cache_out[CACHE_KEYS[sid]] = series_to_cache(live)
        elif cached is not None:
            fr[sid] = cached
            fr_meta[sid] = {"source": f"last committed FRED {sid}", "url": None, "stale": True,
                            "carried_forward": True, "fresh": False, "error": err}
            cache_out[CACHE_KEYS[sid]] = series_to_cache(cached)
            log(f"  FRED {sid}: carrying forward last committed series, last {dstr(cached.index[-1])} = {cached.iloc[-1]}")
        else:
            fr_meta[sid] = {"source": None, "url": FRED.format(sid=sid), "stale": True,
                            "carried_forward": False, "fresh": False, "error": err}
        if budget_exceeded():
            log(f"  fetch budget {FETCH_BUDGET_S}s exceeded after FRED {sid}; remaining FRED series will be carried stale")
    log(f"  fetch phase elapsed {fetch_elapsed():.1f}s; host_down={ {h: _host_down[h] for h in _host_down} }")

    if "SPY" not in yh:
        if prev and prev.get("score") is not None:
            log("  SPY calendar unavailable; republishing last committed payload as stale")
            return carry_previous_payload(prev, now_utc, now_zh, ["SPY calendar: " + (yh_meta["SPY"].get("error") or "unavailable")])
        raise BuildError("core build cannot produce anything: SPY calendar missing and no committed payload")

    cal = yh["SPY"].index
    cal = cal[cal >= "2022-06-01"]
    if len(cal) == 0:
        if prev and prev.get("score") is not None:
            return carry_previous_payload(prev, now_utc, now_zh, ["SPY calendar empty after 2022-06-01"])
        raise BuildError("core build cannot produce anything: empty SPY calendar")
    latest_day = cal[-1]

    vix_candidates = []
    if "VIXCLS" in fr:
        src = "FRED VIXCLS" if not fr_meta["VIXCLS"]["carried_forward"] else "last committed FRED VIXCLS"
        vix_candidates.append((fr["VIXCLS"], src, FRED.format(sid="VIXCLS"), fr_meta["VIXCLS"]))
    if "^VIX" in yh:
        src = "Yahoo Finance ^VIX" if not yh_meta["^VIX"]["carried_forward"] else "last committed Yahoo Finance ^VIX"
        vix_candidates.append((yh["^VIX"], src, YAHOO.format(sym="%5EVIX"), yh_meta["^VIX"]))
    if vix_cboe is not None:
        carried = vix_cboe_err is not None
        src = "Cboe VIX_History CLOSE" if not carried else "last committed Cboe VIX_History CLOSE"
        vix_candidates.append((vix_cboe, src, CBOE_VIX, {
            "source": src, "url": None if carried else CBOE_VIX, "stale": carried,
            "carried_forward": carried, "fresh": not carried, "error": vix_cboe_err,
        }))

    live_vix = [(s, src, url, meta) for s, src, url, meta in vix_candidates if meta.get("fresh")]
    pool = live_vix or vix_candidates
    chosen = None
    for s, src, url, meta in pool:
        if chosen is None or s.index[-1] > chosen[0].index[-1]:
            chosen = (s, src, url, meta)
        elif chosen is not None and s.index[-1] == chosen[0].index[-1]:
            # Tie: keep the earlier candidate (FRED, then Yahoo, then Cboe).
            pass
    if chosen is None:
        if prev and prev.get("components"):
            log("  VIX unavailable from every source; republishing last committed payload as stale")
            return carry_previous_payload(prev, now_utc, now_zh, ["VIX: all live sources failed and no cached series"])
        raise BuildError("core build cannot produce anything: VIX missing and no committed payload")

    vix, vix_src, vix_url, vix_meta = chosen
    if vix_src.startswith("Yahoo Finance ^VIX") and "VIXCLS" in fr and not fr_meta["VIXCLS"]["carried_forward"] and yh["^VIX"].index[-1] > fr["VIXCLS"].index[-1]:
        vix_src = "Yahoo Finance ^VIX (fresher than FRED VIXCLS)"
    vixcls_live = "VIXCLS" in fr and not fr_meta.get("VIXCLS", {}).get("carried_forward")
    if vix_src.startswith("Cboe VIX_History CLOSE") and not vixcls_live:
        vix_src = "Cboe VIX_History CLOSE (FRED/ALFRED VIXCLS unavailable)"
    cache_out["VIX"] = series_to_cache(vix)

    def prev_component(key):
        if not prev:
            return None
        for c in prev.get("components") or []:
            if c.get("key") == key:
                return c
        return None

    def carried_series_from_prev(key, label):
        c = prev_component(key)
        if not c or c.get("level") is None or not (c.get("obs_date") or c.get("raw_last_date")):
            return None
        dt_obs = pd.Timestamp(c.get("raw_last_date") or c.get("obs_date"))
        log(f"  {label}: carrying forward last committed value {c['level']} on {dstr(dt_obs)}")
        return pd.Series([float(c["level"])], index=pd.DatetimeIndex([dt_obs]))

    move = yh.get("^MOVE")
    dxy = yh.get("DX-Y.NYB")
    hy = fr.get("BAMLH0A0HYM2")
    ig = fr.get("BAMLC0A0CM")
    def carried_history(key, label, sid):
        """Full last-committed HY/IG history, truncated to the published observation."""
        pc = prev_component(key)
        hist = series_from_cache(prev, key)
        origin = "series_cache"
        if hist is None or len(hist.dropna()) < WINDOW:
            hist = series_from_oas_history(root, key)
            origin = "oas_history snapshot"
        if hist is not None and pc and pc.get("level") is not None and (pc.get("obs_date") or pc.get("raw_last_date")):
            last_dt = pd.Timestamp(pc.get("raw_last_date") or pc.get("obs_date"))
            hist = hist[hist.index <= last_dt]
            if len(hist) and abs(float(hist.iloc[-1]) - float(pc["level"])) <= 0.011 and len(hist.dropna()) >= WINDOW:
                log(f"  {label}: carrying forward {origin} through {dstr(hist.index[-1])} = {float(hist.iloc[-1])}")
                return hist
            log(f"  {label}: {origin} does not match the last committed observation; not using it")
        return carried_series_from_prev(key, label)

    if hy is None:
        hy = carried_history("HY", "HY", "BAMLH0A0HYM2")
        if hy is not None:
            fr["BAMLH0A0HYM2"] = hy
            fr_meta["BAMLH0A0HYM2"] = {"source": "last committed FRED BAMLH0A0HYM2", "url": None, "stale": True,
                                       "carried_forward": True, "fresh": False,
                                       "error": (fr_meta.get("BAMLH0A0HYM2") or {}).get("error")}
            cache_out["HY"] = series_to_cache(hy)
    if ig is None:
        ig = carried_history("IG", "IG", "BAMLC0A0CM")
        if ig is not None:
            fr["BAMLC0A0CM"] = ig
            fr_meta["BAMLC0A0CM"] = {"source": "last committed FRED BAMLC0A0CM", "url": None, "stale": True,
                                     "carried_forward": True, "fresh": False,
                                     "error": (fr_meta.get("BAMLC0A0CM") or {}).get("error")}
            cache_out["IG"] = series_to_cache(ig)

    missing_inputs = [name for name, s in [("MOVE", move), ("DXY", dxy), ("HY", hy), ("IG", ig)] if s is None]
    if missing_inputs:
        if prev and prev.get("score") is not None:
            log(f"  missing {missing_inputs} with no committed values; republishing last committed payload as stale")
            return carry_previous_payload(prev, now_utc, now_zh, [f"missing inputs: {missing_inputs}"])
        raise BuildError("core build cannot produce anything: missing " + ", ".join(missing_inputs))

    inputs = [
        ("VIX", "VIX", vix, vix_src, "index", vix_meta),
        ("MOVE", "MOVE", move, yh_meta.get("^MOVE", {}).get("source") or "Yahoo Finance ^MOVE", "index",
         yh_meta.get("^MOVE") or {"stale": True, "carried_forward": True, "fresh": False}),
        ("DXY", "US dollar index (DXY)", dxy, yh_meta.get("DX-Y.NYB", {}).get("source") or "Yahoo Finance DX-Y.NYB", "index",
         yh_meta.get("DX-Y.NYB") or {"stale": True, "carried_forward": True, "fresh": False}),
        ("HY", "US HY OAS", hy, (fr_meta.get("BAMLH0A0HYM2") or {}).get("source") or "FRED BAMLH0A0HYM2 (ICE BofA US High Yield OAS)", "%",
         fr_meta.get("BAMLH0A0HYM2") or {"stale": True, "carried_forward": True, "fresh": False}),
        ("IG", "US IG OAS", ig, (fr_meta.get("BAMLC0A0CM") or {}).get("source") or "FRED BAMLC0A0CM (ICE BofA US Corporate IG OAS)", "%",
         fr_meta.get("BAMLC0A0CM") or {"stale": True, "carried_forward": True, "fresh": False}),
    ]
    # Keep the published HY/IG source labels when the live FRED series was used.
    if fr_meta.get("BAMLH0A0HYM2", {}).get("fresh"):
        inputs[3] = ("HY", "US HY OAS", hy, "FRED BAMLH0A0HYM2 (ICE BofA US High Yield OAS)", "%", fr_meta["BAMLH0A0HYM2"])
    elif fr_meta.get("BAMLH0A0HYM2", {}).get("carried_forward"):
        inputs[3] = ("HY", "US HY OAS", hy, "last committed FRED BAMLH0A0HYM2 (ICE BofA US High Yield OAS)", "%", fr_meta["BAMLH0A0HYM2"])
    if fr_meta.get("BAMLC0A0CM", {}).get("fresh"):
        inputs[4] = ("IG", "US IG OAS", ig, "FRED BAMLC0A0CM (ICE BofA US Corporate IG OAS)", "%", fr_meta["BAMLC0A0CM"])
    elif fr_meta.get("BAMLC0A0CM", {}).get("carried_forward"):
        inputs[4] = ("IG", "US IG OAS", ig, "last committed FRED BAMLC0A0CM (ICE BofA US Corporate IG OAS)", "%", fr_meta["BAMLC0A0CM"])
    if yh_meta.get("^MOVE", {}).get("fresh"):
        inputs[1] = ("MOVE", "MOVE", move, "Yahoo Finance ^MOVE", "index", yh_meta["^MOVE"])
    if yh_meta.get("DX-Y.NYB", {}).get("fresh"):
        inputs[2] = ("DXY", "US dollar index (DXY)", dxy, "Yahoo Finance DX-Y.NYB", "index", yh_meta["DX-Y.NYB"])

    stale_notes = []
    input_flags = {}
    for key, label, s, src, unit, meta in inputs:
        age = bdays_between(s.index[-1], latest_day)
        carried = bool(meta.get("carried_forward"))
        too_old = age > MAX_STALE_BDAYS
        stale_flag = carried or too_old
        input_flags[key] = {"stale": stale_flag, "carried_forward": carried, "age_bdays": age, "too_old": too_old}
        if stale_flag:
            stale_notes.append(f"{label} ({src}) last {dstr(s.index[-1])}, {age} business days before {dstr(latest_day)}"
                               + (" (carried forward)" if carried else ""))
            log(f"  stale input: {stale_notes[-1]}")

    fresh_n = sum(1 for key, *_rest in inputs if not input_flags[key]["stale"] and not input_flags[key]["carried_forward"])
    carried_n = sum(1 for key, *_rest in inputs if input_flags[key]["carried_forward"] or input_flags[key]["stale"])
    carried_share = carried_n / 5.0
    log(f"  fresh inputs {fresh_n}/5; carried/stale {carried_n}/5 ({carried_share:.0%})")
    if fresh_n < 3:
        if prev and prev.get("score") is not None:
            log("  fewer than 3 fresh inputs; republishing last committed payload as stale")
            return carry_previous_payload(prev, now_utc, now_zh, stale_notes or ["fewer than 3 of 5 inputs are fresh"],
                                          fresh_inputs=fresh_n, carried_share=carried_share)
        raise BuildError("core build cannot produce anything: fewer than 3 fresh inputs and no committed payload")

    def align_carried(series: pd.Series, cal: pd.DatetimeIndex) -> tuple[pd.Series, pd.Series]:
        """Carry a stale series forward to the latest calendar day; keep the original observation date."""
        filled, src = align(series, cal)
        s = series.dropna().sort_index()
        if s.empty:
            return filled, src
        last_val = float(s.iloc[-1])
        last_dt = s.index[-1]
        filled = filled.copy()
        src = src.copy()
        filled.loc[filled.index >= last_dt] = filled.loc[filled.index >= last_dt].fillna(last_val)
        src.loc[src.index >= last_dt] = src.loc[src.index >= last_dt].fillna(last_dt)
        # Also fill calendar days after the last observation even if align() left them empty.
        after = filled.index > last_dt
        filled.loc[after] = filled.loc[after].fillna(last_val)
        src.loc[after] = src.loc[after].fillna(last_dt)
        return filled, src

    A, SRC, Z, M = {}, {}, {}, {}
    history_ok = True
    for key, label, s, src, unit, meta in inputs:
        if input_flags[key]["carried_forward"] and len(s.dropna()) < WINDOW:
            history_ok = False
            continue
        if input_flags[key]["carried_forward"]:
            A[key], SRC[key] = align_carried(s, cal)
        else:
            A[key], SRC[key] = align(s, cal)
        z, m, sd = roll_z(A[key])
        Z[key] = -z
        M[key] = m
        if pd.isna(Z[key].iloc[-1]):
            history_ok = False

    ragged = not history_ok
    if ragged:
        log("  HY/IG history unavailable; carrying HY/IG forward and computing the EMA on every business day, fixed 1/5 weights")
        # Fresh market inputs still have full history; compute their z-scores on the SPY calendar.
        for key, label, s, src, unit, meta in inputs:
            if key in Z:
                continue
            if len(s.dropna()) < WINDOW:
                continue
            A[key], SRC[key] = align(s, cal)
            z, m, sd = roll_z(A[key])
            Z[key] = -z
            M[key] = m
        prev_asof = pd.Timestamp(prev["as_of"]) if prev and prev.get("as_of") else None
        days = [d for d in cal if d <= latest_day and (prev_asof is None or d > prev_asof)]
        if not days:
            days = [latest_day]
        alpha = 2.0 / (4.0 + 1.0)
        ema = float(prev["score"]) if prev and prev.get("score") is not None else None
        # Same-day rebuild: continue from the previous chart point so the EMA is not applied twice.
        if prev and prev.get("as_of") == dstr(latest_day) and prev.get("chart") and len(prev["chart"].get("fci") or []) >= 2:
            ema = float(prev["chart"]["fci"][-2])
            days = [latest_day]
        raw_map, fci_map, z_rows = {}, {}, []
        last_z, last_m = {}, {}
        for tday in days:
            z_now, m_now = {}, {}
            for key, label, s, src, unit, meta in inputs:
                if key in Z and tday in Z[key].index and not pd.isna(Z[key].loc[tday]):
                    z_now[key] = float(Z[key].loc[tday])
                    m_now[key] = float(M[key].loc[tday]) if tday in M[key].index and not pd.isna(M[key].loc[tday]) else None
                else:
                    pc = prev_component(key)
                    if not pc or pc.get("z_inverted") is None:
                        if prev and prev.get("score") is not None:
                            return carry_previous_payload(prev, now_utc, now_zh, [f"{label}: no live history and no committed z-score"],
                                                          fresh_inputs=fresh_n, carried_share=carried_share)
                        raise BuildError(f"core build cannot produce anything: {label} z-score unavailable")
                    z_now[key] = float(pc["z_inverted"])
                    m_now[key] = pc.get("mean_252")
            raw_v = float(sum(z_now[k] for k in ("VIX", "MOVE", "DXY", "HY", "IG")) / 5.0)
            ema = raw_v if ema is None else (alpha * raw_v + (1.0 - alpha) * ema)
            raw_map[tday] = raw_v
            fci_map[tday] = ema
            z_rows.append(z_now)
            last_z, last_m = z_now, m_now
            log(f"  ragged day {dstr(tday)}: raw {raw_v:.3f} EMA {ema:.3f}")
        raw = pd.Series(raw_map)
        fci = pd.Series(fci_map)
        valid = fci
        t_last = valid.index[-1]
        ZZ = pd.DataFrame([last_z], index=[t_last])
        for key, mv in last_m.items():
            M[key] = pd.Series({t_last: mv})
            if key not in A:
                pc = prev_component(key)
                A[key] = pd.Series({t_last: float(pc["level"])})
                SRC[key] = pd.Series({t_last: pd.Timestamp(pc.get("raw_last_date") or pc.get("obs_date"))})
    else:
        ZZ = pd.DataFrame(Z)
        raw = ZZ.mean(axis=1, skipna=False)
        fci = raw.ewm(span=4, adjust=False).mean()
        fci[raw.isna()] = np.nan
        valid = fci.dropna()
        if valid.empty:
            if prev and prev.get("score") is not None:
                log("  FCI could not be recomputed; republishing last committed payload as stale")
                return carry_previous_payload(prev, now_utc, now_zh, stale_notes or ["FCI history empty after alignment"])
            raise BuildError("core build cannot produce anything: no dates with all 5 inputs")

    t = valid.index[-1]
    if (not ragged) and t != latest_day:
        log(f"  latest SPY day {dstr(latest_day)} lacks a complete 5-input print; using last complete day {dstr(t)}")
        stale_notes.append(f"as-of held at last complete day {dstr(t)} because {dstr(latest_day)} lacked all 5 inputs")

    score = float(valid.loc[t])
    reg = regime(score)

    def chg(k):
        if len(valid) > k:
            return r(float(valid.iloc[-1] - valid.iloc[-1 - k]), 3)
        if ragged and prev and prev.get("chart") and prev["chart"].get("fci"):
            hist = [float(v) for v in prev["chart"]["fci"] if v is not None]
            # Append only days after the previous chart so a 1-day change covers one business day.
            prev_dates = prev["chart"].get("dates") or []
            for dt_i, val in valid.items():
                if dstr(dt_i) not in prev_dates:
                    hist.append(float(val))
            if len(hist) > k:
                return r(hist[-1] - hist[-1 - k], 3)
        return None

    comps = []
    source_meta = {}
    for key, label, s, src, unit, meta in inputs:
        raw_s = s.dropna()
        obs_date = SRC[key].loc[t] if t in SRC[key].index else raw_s.index[-1]
        flags = input_flags[key]
        # If the observation used on day t is older than t, it is filled by the 3-day rule.
        filled = bool(pd.Timestamp(obs_date) != t) if not pd.isna(obs_date) else None
        # Carried-forward values keep their original observation date and are never labelled fresh.
        level_date = raw_s.index[-1] if flags["carried_forward"] else obs_date
        level = float(raw_s.iloc[-1]) if flags["carried_forward"] else (None if pd.isna(A[key].loc[t]) else float(A[key].loc[t]))
        if flags["carried_forward"]:
            filled = False
        pc = prev_component(key) if flags["carried_forward"] else None
        comps.append({
            "key": key, "label": label, "source": src, "unit": unit,
            "level": r(level, 3),
            "obs_date": dstr(level_date if flags["carried_forward"] else obs_date),
            "filled": filled,
            "raw_last_date": dstr(raw_s.index[-1]),
            "chg_1obs": r(last_obs_change(raw_s, 1), 3) if pc is None else pc.get("chg_1obs"),
            "chg_5obs": r(last_obs_change(raw_s, 5), 3) if pc is None else pc.get("chg_5obs"),
            "mean_252": r(M[key].loc[t], 3) if key in M and t in M[key].index and M[key].loc[t] is not None else (pc.get("mean_252") if pc else None),
            "z_inverted": r(ZZ[key].loc[t], 3) if t in ZZ[key].index else (pc.get("z_inverted") if pc else None),
            "stale": bool(flags["stale"]),
            "carried_forward": bool(flags["carried_forward"]),
            "fresh": (not flags["stale"]) and (not filled),
            "weight": 0.2,
        })
        source_meta[key] = {
            "source": src,
            "url": None if flags["carried_forward"] else (vix_url if key == "VIX" else meta.get("url")),
            "obs_date": dstr(raw_s.index[-1]),
            "stale": bool(flags["stale"]),
            "carried_forward": bool(flags["carried_forward"]),
            "fresh": (not flags["stale"]) and (not bool(filled) or flags["carried_forward"]),
            "fetch_error": meta.get("error"),
        }

    interp = {
        "Supportive": "Conditions are loose versus the past year: volatility and credit spreads are low relative to their 252-day averages.",
        "Neutral": "Conditions are close to their one-year average: no clear easing or tightening signal.",
        "Tight": "Conditions are tighter than their one-year average. In the 2018-2026 out-of-sample test this state carried negative next-day SPY returns and elevated volatility.",
        "Stressed": "Conditions are stressed versus the past year. Volatility in this state was very high, and it was often followed by sharp rebounds.",
    }[reg]

    if ragged and prev and prev.get("chart"):
        chart_payload = json.loads(json.dumps(prev["chart"]))
        chart_payload.setdefault("regime", [])
        chart_payload.setdefault("spy", [])
        for dt_i, val in valid.items():
            ds = dstr(dt_i)
            if ds in chart_payload.get("dates", []):
                continue
            chart_payload["dates"].append(ds)
            chart_payload["fci"].append(r(float(val), 3))
            spy_last = yh["SPY"].reindex([dt_i])
            chart_payload["spy"].append(r(spy_last.iloc[-1], 2) if len(spy_last) and not pd.isna(spy_last.iloc[-1]) else None)
            chart_payload["regime"].append(regime(float(val)))
        counts = prev.get("chart_regime_counts") or {}
        history_start = prev.get("history_start")
        prev_regime = regime(float(valid.iloc[-2])) if len(valid) > 1 else prev.get("regime")
    else:
        chart = valid.index[-CHART_DAYS:] if len(valid) > CHART_DAYS else valid.index
        spy = yh["SPY"].reindex(chart)
        regimes = pd.Series([regime(v) for v in valid.values], index=valid.index)
        counts = regimes.reindex(chart).value_counts().to_dict()
        chart_payload = {
            "dates": [dstr(d) for d in chart],
            "fci": [r(v, 3) for v in valid.reindex(chart).values],
            "spy": [r(v, 2) for v in spy.values],
            "regime": list(regimes.reindex(chart).values),
        }
        history_start = dstr(valid.index[0])
        prev_regime = regime(float(valid.iloc[-2])) if len(valid) > 1 else None

    plumbing_rows = None
    plumbing_stale = False
    needed_plumb = ["WALCL", "WTREGEN", "RRPONTSYD", "WRESBAL", "SOFR", "IORB", "DFII10"]
    if all(sid in fr for sid in needed_plumb):
        try:
            plumbing_rows = plumbing(fr)
            plumbing_stale = any(fr_meta[sid].get("carried_forward") or fr_meta[sid].get("stale") for sid in needed_plumb)
        except Exception as e:
            log(f"  plumbing rebuild failed ({redact_secrets(e)})")
            plumbing_rows = None
    if plumbing_rows is None:
        if prev and prev.get("plumbing"):
            plumbing_rows = json.loads(json.dumps(prev["plumbing"]))
            plumbing_stale = True
            log("  plumbing: carrying forward last committed diagnostic rows")
        else:
            plumbing_rows = []
            plumbing_stale = True
    if plumbing_stale:
        for q in plumbing_rows:
            q["stale"] = True
            q["carried_forward"] = True

    # With 3 or more fresh inputs the published FCI is current; carried HY/IG are labelled partial, not stale.
    any_stale = fresh_n < 3
    partial_carry = (not any_stale) and carried_n > 0
    payload = {
        "title": "Financial Conditions",
        "internal_use_only": True,
        "built_at_zurich": now_zh.strftime("%Y-%m-%d %H:%M"),
        "built_at_utc": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "as_of": dstr(t),
        "calendar_last_completed_spy_day": dstr(latest_day),
        "dropped_partial_bars": {k: v for k, v in dropped.items() if v},
        "score": r(score, 3),
        "raw_score": r(raw.loc[t], 3),
        "regime": reg,
        "change_1d": chg(1),
        "change_5d": chg(5),
        "change_21d": chg(21),
        "prev_regime": prev_regime,
        "interpretation": interp,
        "thresholds": {"Supportive": ">= +0.50", "Neutral": "[-0.50, +0.50)", "Tight": "[-1.50, -0.50)", "Stressed": "< -1.50"},
        "components": comps,
        "plumbing": plumbing_rows,
        "history_start": history_start,
        "chart": chart_payload,
        "chart_regime_counts": {k: int(v) for k, v in counts.items()},
        "stale": any_stale,
        "partial_carry": partial_carry,
        "stale_inputs": [c["key"] for c in comps if c["stale"]],
        "carried_share": r(carried_share, 3),
        "fresh_inputs": fresh_n,
        "stale_reason": (("; ".join(stale_notes) + f"; carried share {carried_n}/5") if stale_notes else None),
        "method": {
            "window": WINDOW, "ema_span": 4, "max_ffill_bdays": MAX_FFILL_BDAYS,
            "inputs": [c["source"] for c in comps],
            "improving_flag": "excluded",
            "plumbing_role": "separate diagnostic, not a trading gate",
        },
        "meta": {
            "any_stale": any_stale,
            "sources": source_meta,
            "fred": {sid: fr_meta[sid] for sid in FRED_IDS},
            "yahoo": yh_meta,
            "cboe_vix": {"url": CBOE_VIX, "ok": vix_cboe is not None and vix_cboe_err is None, "error": vix_cboe_err,
                         "last": dstr(vix_cboe.index[-1]) if vix_cboe is not None else None},
            "timeouts": {"connect_s": CONNECT_TIMEOUT, "read_s": READ_TIMEOUT, "fred_read_s": FRED_READ_TIMEOUT,
                         "tries": HTTP_TRIES, "fred_tries": FRED_TRIES, "fetch_budget_s": FETCH_BUDGET_S},
            "host_down": dict(_host_down),
            "timings": list(_timings),
            "fetch_elapsed_s": round(fetch_elapsed(), 3),
            "fred_api_key_present": bool(fred_api_key()),
        },
        "series_cache": cache_out,
    }
    return payload


# ---------------------------------------------------------------- HTML
NAV = ('<nav id="sitenav" aria-label="Pages"><a href="/inflation-nowcast/">Nowcasts</a><a href="/inflation-nowcast/staff/">Staff</a>'
       '<a href="/inflation-nowcast/staff-fed/">Fed</a><a href="/inflation-nowcast/staff-ecb/">ECB</a><a href="/inflation-nowcast/staff-snb/">SNB</a>'
       '<a href="/inflation-nowcast/consumer-health/">Consumer Health</a><a href="/inflation-nowcast/ai-token/">AI / Token</a>'
       '<a href="/inflation-nowcast/fear-greed/">Fear &amp; Greed</a><a href="/inflation-nowcast/labour/">Labour</a>'
       '<a href="/inflation-nowcast/spx-gex/">SPX GEX</a><a href="/inflation-nowcast/fx-1m/">FX 1M Setup</a>'
       '<a href="/inflation-nowcast/regimes/">Regimes</a><a href="/inflation-nowcast/policy-error/">Policy Error</a>'
       '<a href="/inflation-nowcast/fci/" class="active" aria-current="page">Financial Conditions</a><a href="/inflation-nowcast/fair-value/">Fair Value</a><a href="/inflation-nowcast/cb-diffusion/">CB Diffusion</a></nav>')

REG_COLOR = {"Supportive": "#15803d", "Neutral": "#475569", "Tight": "#b45309", "Stressed": "#b91c1c"}
REG_BG = {"Supportive": "#dcfce7", "Neutral": "#e2e8f0", "Tight": "#fef3c7", "Stressed": "#fee2e2"}


def f(x, n=2, sign=False):
    if x is None:
        return "n/a"
    s = f"{x:+.{n}f}" if sign else f"{x:.{n}f}"
    return s.replace("-", "\u2212")


def e(s):
    return html.escape(str(s), quote=True)


def render(p: dict) -> str:
    reg = p["regime"]
    comp_rows = []
    comp_cards = []
    for c in p["components"]:
        z = c["z_inverted"]
        # bar: centre 50%, full width = |z| 3
        zc = 0.0 if z is None else max(-3.0, min(3.0, z))
        w = abs(zc) / 3.0 * 50.0
        left = 50.0 if zc >= 0 else 50.0 - w
        col = "#15803d" if zc >= 0 else "#b91c1c"
        bar = (f'<div class="zbar" title="inverted z {f(z)}"><div class="zmid"></div>'
               f'<div class="zfill" style="left:{left:.1f}%;width:{w:.1f}%;background:{col}"></div></div>')
        dec = 2 if c["key"] != "IG" else 2
        filled = ' <span class="fill">filled</span>' if c["filled"] else ""
        if c.get("carried_forward") and not p.get("stale"):
            stale = ' <span class="fill">carried</span>'
        elif c.get("stale") or c.get("carried_forward"):
            stale = ' <span class="stale">stale</span>'
        else:
            stale = ""
        comp_rows.append(
            f'<tr><td class="l"><b>{e(c["label"])}</b></td>'
            f'<td>{f(c["level"], dec)}</td><td>{f(c["chg_1obs"], dec, True)}</td><td>{f(c["chg_5obs"], dec, True)}</td>'
            f'<td>{f(c["mean_252"], dec)}</td><td class="z">{f(z, 2, True)}</td><td class="zb">{bar}</td>'
            f'<td class="l src">{e(c["source"])}</td><td>{e(c["obs_date"])}{filled}{stale}</td></tr>')
        comp_cards.append(
            f'<div class="mcard"><div class="mhead"><b>{e(c["label"])}</b><span class="z">inverted z {f(z, 2, True)}</span></div>'
            f'{bar}'
            f'<dl><dt>Latest</dt><dd>{f(c["level"], 2)}</dd><dt>1 obs chg</dt><dd>{f(c["chg_1obs"], 2, True)}</dd>'
            f'<dt>5 obs chg</dt><dd>{f(c["chg_5obs"], 2, True)}</dd><dt>252d mean</dt><dd>{f(c["mean_252"], 2)}</dd>'
            f'<dt>Observation date</dt><dd>{e(c["obs_date"])}{filled}{stale}</dd></dl>'
            f'<div class="msrc">{e(c["source"])}</div></div>')

    pl_rows = []
    pl_cards = []
    for q in p["plumbing"]:
        ch = q["changes"]
        if "4w" in ch:
            ctxt = f'4w {f(ch.get("4w"), 1, True)} bn' + (f' · 13w {f(ch.get("13w"), 1, True)} bn' if "13w" in ch else "")
        elif "5d avg" in ch:
            ctxt = f'5d avg {f(ch.get("5d avg"), 1, True)} bp'
        else:
            ctxt = f'21-obs change {f(ch.get("21 obs"), 0, True)} bp'
        unit = q["unit"]
        val = f(q["value"], 2 if unit == "%" else 1)
        pstale = ' <span class="stale">stale</span>' if q.get("stale") or q.get("carried_forward") else ""
        pl_rows.append(f'<tr><td class="l"><b>{e(q["name"])}</b></td><td>{val} {e(unit)}</td><td class="l">{ctxt}</td>'
                       f'<td class="l src">{e(", ".join(q["series"]))}</td><td>{e(q["date"])}{pstale}</td><td class="l note">{e(q["note"])}</td></tr>')
        pl_cards.append(
            f'<div class="mcard"><div class="mhead"><b>{e(q["name"])}</b><span>{val} {e(unit)}</span></div>'
            f'<dl><dt>Change</dt><dd>{ctxt}</dd><dt>Observation date</dt><dd>{e(q["date"])}{pstale}</dd>'
            f'<dt>FRED series</dt><dd>{e(", ".join(q["series"]))}</dd></dl>'
            f'<div class="msrc">{e(q["note"])}</div></div>')

    data_json = json.dumps(p, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    obs_line = " · ".join(f'{e(c["label"])} {e(c["obs_date"])}' for c in p["components"])
    partial = ""
    if p.get("dropped_partial_bars"):
        syms = ", ".join(sorted(p["dropped_partial_bars"]))
        partial = f" Intraday bars for the current US session ({e(syms)}) are excluded until the US close."
    stale_banner = ""
    if p.get("stale"):
        bits = []
        for c in p.get("components") or []:
            if c.get("stale") or c.get("carried_forward"):
                bits.append(f'{c["label"]} last observation {c.get("obs_date") or "n/a"} ({c.get("source")})')
        detail = "; ".join(bits) if bits else (p.get("stale_reason") or "one or more inputs were carried forward")
        share = p.get("carried_share")
        share_txt = ""
        if share is not None:
            share_txt = f" Carried-forward share: {share:.0%} of the 5 inputs; weights stay 1/5 with no rescaling."
        stale_banner = (f'<div class="staleban"><b>Stale data.</b> One or more inputs are not fresh. '
                        f'Carried-forward values keep their original observation dates and are not presented as new prints.{share_txt} {e(detail)}</div>')
    elif p.get("partial_carry") or (p.get("carried_share") or 0) > 0:
        bits = []
        for c in p.get("components") or []:
            if c.get("carried_forward") or c.get("stale"):
                bits.append(f'{c["label"]} {c.get("obs_date") or "n/a"}')
        share = p.get("carried_share") or 0
        stale_banner = (f'<div class="partialban"><b>Partial carry.</b> {e(", ".join(bits) or "some inputs")} '
                        f'were carried forward ({share:.0%} of 5 inputs). Weights stay 1/5 with no rescaling. '
                        f'The FCI itself is current because at least 3 inputs are fresh.</div>')

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<link rel="icon" href="data:,">
<title>Financial Conditions (internal use only)</title>
<style>
:root{{--bg:#f6f7fb;--card:#fff;--ink:#0f172a;--muted:#475569;--line:#e2e8f0}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.45 system-ui,-apple-system,Segoe UI,sans-serif}}
#sitenav{{position:sticky;top:0;z-index:9999;display:flex;flex-wrap:nowrap;align-items:center;gap:6px;height:44px;box-sizing:border-box;padding:0 12px;overflow-x:auto;scrollbar-width:none;background:rgba(15,23,42,.96);backdrop-filter:blur(4px);border-bottom:1px solid #334155;font:600 13px/1.2 system-ui,-apple-system,Segoe UI,sans-serif}}
#sitenav a{{color:#e2e8f0;text-decoration:none;white-space:nowrap;flex:0 0 auto;padding:5px 12px;border-radius:999px;border:1px solid #475569}}
#sitenav a:hover{{background:#1e293b}}
#sitenav a.active{{background:#e2e8f0;color:#0f172a;border-color:#e2e8f0}}
main{{max-width:1120px;margin:0 auto;padding:18px 16px 40px}}
.titlerow{{display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin:8px 0 4px}}
h1{{font-size:26px;margin:0}}
h2{{font-size:18px;margin:0 0 8px}}
.badge{{display:inline-block;background:#7c2d12;color:#fff;font-weight:750;font-size:12px;letter-spacing:.04em;text-transform:uppercase;padding:4px 10px;border-radius:999px}}
.internal{{background:#fff7ed;border:1px solid #fdba74;color:#7c2d12;border-radius:10px;padding:8px 12px;font-size:13px;margin:6px 0 12px}}
.sub{{color:var(--muted);margin:0 0 14px}}
.kpis{{display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:10px}}
.kpi{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px;min-width:0}}
.kpi .lbl{{font-size:12px;color:var(--muted);font-weight:650}}
.kpi .val{{font-size:24px;font-weight:750;margin-top:4px}}
.kpi .note{{font-size:12px;color:var(--muted);margin-top:2px}}
.regbadge{{display:inline-block;padding:3px 12px;border-radius:999px;font-weight:750;font-size:20px;background:{REG_BG[reg]};color:{REG_COLOR[reg]}}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px;margin-top:14px}}
.interp{{margin-top:12px;background:var(--card);border:1px solid var(--line);border-left:5px solid {REG_COLOR[reg]};border-radius:12px;padding:12px 16px}}
.toggles{{display:flex;flex-wrap:wrap;gap:8px;margin:6px 0 8px;align-items:center}}
.toggles label{{border:1px solid var(--line);border-radius:999px;padding:4px 10px;font-size:13px;background:#f8fafc;cursor:pointer}}
#chart{{width:100%;height:auto;display:block}}
.legend{{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--muted);margin-top:4px}}
.legend span i{{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:4px;vertical-align:-2px}}
.tip{{position:fixed;pointer-events:none;background:#0f172a;color:#fff;padding:6px 8px;border-radius:8px;font-size:12px;display:none;z-index:20;max-width:260px}}
.tblwrap{{overflow-x:auto;-webkit-overflow-scrolling:touch;max-width:100%}}
table{{width:100%;border-collapse:collapse;font-size:13px}}
th,td{{padding:6px 6px;border-bottom:1px solid var(--line);text-align:right;vertical-align:middle;white-space:nowrap}}
th.l,td.l{{text-align:left}}
td.src,td.note{{white-space:normal;font-size:12px;color:var(--muted)}}
td.note{{min-width:220px}}
td.z{{font-weight:700}}
.zb{{min-width:120px}}
.zbar{{position:relative;height:12px;background:#f1f5f9;border-radius:6px;min-width:110px}}
.zmid{{position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#94a3b8}}
.zfill{{position:absolute;top:2px;bottom:2px;border-radius:4px}}
.fill{{font-size:10px;color:#b45309;border:1px solid #fcd34d;border-radius:4px;padding:0 3px}}
.stale{{font-size:10px;color:#9f1239;border:1px solid #fda4af;border-radius:4px;padding:0 3px;font-weight:700}}
.staleban{{background:#fff1f2;border:1px solid #fda4af;color:#9f1239;border-radius:10px;padding:8px 12px;font-size:13px;margin:6px 0 12px}}
.partialban{{background:#fffbeb;border:1px solid #fcd34d;color:#92400e;border-radius:10px;padding:8px 12px;font-size:13px;margin:6px 0 12px}}
.sep{{border:1px dashed #94a3b8;background:#f8fafc}}
details.card summary{{cursor:pointer;font-weight:700;font-size:17px}}
details.card ul{{padding-left:20px;margin:8px 0}}
details.card li{{margin:5px 0}}
.foot{{color:var(--muted);font-size:12px;margin-top:14px}}
.mob{{display:none}}
.mcard{{border:1px solid var(--line);border-radius:10px;padding:10px 12px;margin-top:8px;background:#fff}}
.mhead{{display:flex;justify-content:space-between;gap:8px;align-items:baseline;margin-bottom:6px}}
.mhead span{{font-weight:700;white-space:nowrap}}
.mcard dl{{display:grid;grid-template-columns:minmax(0,1fr) auto;gap:2px 10px;margin:6px 0 4px;font-size:13px}}
.mcard dt{{color:var(--muted)}}
.mcard dd{{margin:0;text-align:right;font-variant-numeric:tabular-nums}}
.msrc{{font-size:12px;color:var(--muted)}}
@media (max-width:800px){{
  .kpis{{grid-template-columns:repeat(2,minmax(0,1fr))}}
  h1{{font-size:22px}}
  .desk{{display:none}}
  .mob{{display:block}}
}}
</style>
</head>
<body>
{NAV}
<main>
  <div class="titlerow"><h1>Financial Conditions</h1><span class="badge">Internal use only</span></div>
  <div class="internal"><b>Internal use only.</b> This page shows the exact 5-input construction with Yahoo Finance (^MOVE, DX-Y.NYB) and ICE BofA credit spreads via FRED. Not for redistribution.</div>
  {stale_banner}
  <p class="sub">Five market inputs (VIX, MOVE, US dollar index, US high-yield and investment-grade credit spreads), each scored against its own past year and combined with equal weights. Higher = looser, more supportive conditions; lower = tighter, more stressed conditions. Latest completed US trading day: <b>{e(p["as_of"])}</b>. Built {e(p["built_at_zurich"])} Zurich time.</p>

  <section class="kpis" aria-label="Headline readings">
    <div class="kpi"><div class="lbl">FCI score (4-day EMA)</div><div class="val">{f(p["score"], 2, True)}</div><div class="note">Unsmoothed average {f(p["raw_score"], 2, True)}</div></div>
    <div class="kpi"><div class="lbl">Regime</div><div class="val"><span class="regbadge">{e(reg)}</span></div><div class="note">Previous day: {e(p["prev_regime"])}</div></div>
    <div class="kpi"><div class="lbl">1-day change</div><div class="val">{f(p["change_1d"], 2, True)}</div><div class="note">Score points</div></div>
    <div class="kpi"><div class="lbl">5-day change</div><div class="val">{f(p["change_5d"], 2, True)}</div><div class="note">Score points</div></div>
    <div class="kpi"><div class="lbl">21-day change</div><div class="val">{f(p["change_21d"], 2, True)}</div><div class="note">As of {e(p["as_of"])}</div></div>
  </section>

  <div class="interp"><b>{e(reg)}.</b> {e(p["interpretation"])} Out-of-sample testing (2018–2026) showed the main value of this indicator is <b>drawdown control</b> in Tight and Stressed regimes, not forecasting the direction of returns: forward returns were not monotone, and Stressed readings were often followed by sharp rebounds.</div>

  <section class="card">
    <h2>Financial Conditions index</h2>
    <div class="toggles"><label><input type="checkbox" id="spyToggle"> Show SPY (right axis)</label><span class="note" style="font-size:12px;color:var(--muted)">Shaded bands: regime zones. History from {e(p["chart"]["dates"][0])} to {e(p["as_of"])}.</span></div>
    <svg id="chart" viewBox="0 0 1040 420" role="img" aria-label="Financial Conditions index with regime bands"></svg>
    <div class="legend"><span><i style="background:#dcfce7"></i>Supportive ≥ +0.50</span><span><i style="background:#f1f5f9"></i>Neutral −0.50 to +0.50</span><span><i style="background:#fef3c7"></i>Tight −1.50 to −0.50</span><span><i style="background:#fee2e2"></i>Stressed &lt; −1.50</span><span><i style="background:#1d4ed8"></i>FCI (4-day EMA)</span><span><i style="background:#64748b"></i>SPY</span></div>
    <div class="tip" id="tip"></div>
  </section>

  <section class="card">
    <h2>Five inputs</h2>
    <p class="sub" style="margin-bottom:8px">Inverted 252-day z-score: positive = looser than the past year's average, negative = tighter. Bar scale −3 to +3. Changes are versus the previous and the fifth previous observation of each series. Latest observation dates: {obs_line}.</p>
    <div class="tblwrap desk"><table>
      <thead><tr><th class="l">Input</th><th>Latest</th><th>1 obs chg</th><th>5 obs chg</th><th>252d mean</th><th>Inverted z</th><th>z bar</th><th class="l">Source</th><th>Observation date</th></tr></thead>
      <tbody>{"".join(comp_rows)}</tbody>
    </table></div>
    <div class="mob">{"".join(comp_cards)}</div>
  </section>

  <section class="card sep">
    <h2>Fed &amp; Repo Plumbing Diagnostic (Separate — Not a Trading Gate)</h2>
    <p class="sub" style="margin-bottom:8px">Context on Fed balance-sheet liquidity and repo funding only. Out-of-sample testing showed that plumbing gates do not improve equity or bond timing, so these readings do not change the regime above.</p>
    <div class="tblwrap desk"><table>
      <thead><tr><th class="l">Diagnostic</th><th>Latest</th><th class="l">Change</th><th class="l">FRED series</th><th>Observation date</th><th class="l">Publication note</th></tr></thead>
      <tbody>{"".join(pl_rows)}</tbody>
    </table></div>
    <div class="mob">{"".join(pl_cards)}</div>
  </section>

  <details class="card">
    <summary>Methodology and honest caveats</summary>
    <ul>
      <li><b>Formula.</b> For each of the five inputs, inverted causal 252-trading-day rolling z-score z = −(x − mean₂₅₂) / std₂₅₂ (sample standard deviation). The composite is the equal-weight average of the five inverted z-scores and is smoothed with a 4-day EMA (span 4, adjust=False). Inputs are aligned on completed US equity trading days (SPY calendar); a missing input is carried forward for at most 3 trading days, and all five are required.</li>
      <li><b>Inputs.</b> VIX (FRED VIXCLS, Yahoo Finance ^VIX if fresher), MOVE (Yahoo Finance ^MOVE), US dollar index (Yahoo Finance DX-Y.NYB), US high-yield OAS (FRED BAMLH0A0HYM2, ICE BofA US High Yield Index OAS) and US investment-grade OAS (FRED BAMLC0A0CM, ICE BofA US Corporate Index OAS). FRED carries only a rolling three-year window of the ICE BofA OAS series, which is enough for live 252-day z-scores and about two years of chart history.</li>
      <li><b>Regimes.</b> Supportive ≥ +0.50; Neutral −0.50 to below +0.50; Tight −1.50 to below −0.50; Stressed below −1.50.</li>
      <li><b>No "Improving" flag.</b> The 10-day rise of at least +0.15 flag was dropped because it failed out of sample: in Tight or Stressed states, flagged days were followed by a +0.83% mean 21-day SPY return versus +1.45% on unflagged days.</li>
      <li><b>Plumbing kept separate.</b> Fed/repo plumbing gates did not improve equity or bond timing out of sample (they barely moved Sharpe, left max drawdown unchanged and did not fire in March 2020), so plumbing is shown only as a diagnostic.</li>
      <li><b>What the backtest covered.</b> The 2018–2026 out-of-sample test used the same formula with credit proxies (Baa spread and a duration-hedged HYG stress measure) because ICE OAS history is not available before late 2023. In that test the overlay raised SPY Sharpe from 0.64 (buy and hold) to 0.75 and cut max drawdown from −33.7% to −21.9%, but the 90% bootstrap interval for the Sharpe edge included zero. The exact OAS version shown here has not been backtested separately.</li>
      <li><b>Use.</b> Treat the regime as a risk and drawdown gauge, not as a return forecast or a standalone trading signal. Data are latest vintage and can be revised.</li>
      <li><b>Sources (internal use only).</b> Federal Reserve Bank of St. Louis FRED; ICE BofA indices via FRED; Yahoo Finance; Cboe VIX daily history as a VIX fallback. Built {e(p["built_at_zurich"])} Zurich time.{partial}</li>
    </ul>
  </details>
  <p class="foot">Internal use only · Financial Conditions · data file: <a href="data/fci.json">fci/data/fci.json</a></p>
</main>
<script id="fci-data" type="application/json">{data_json}</script>
<script>
(function(){{
  var D = JSON.parse(document.getElementById('fci-data').textContent);
  var C = D.chart, svg = document.getElementById('chart'), tip = document.getElementById('tip');
  var NS = 'http://www.w3.org/2000/svg';
  function el(n, a, parent){{ var x = document.createElementNS(NS, n); for (var k in a) x.setAttribute(k, a[k]); (parent || svg).appendChild(x); return x; }}
  var showSpy = false;
  function draw(){{
    while (svg.firstChild) svg.removeChild(svg.firstChild);
    var cw = svg.clientWidth || 1040;
    var mob = cw < 600;
    var W = mob ? 440 : 1040, H = mob ? 330 : 420, L = mob ? 50 : 52, R = showSpy ? (mob ? 50 : 64) : (mob ? 12 : 20), T = 14, B = 40;
    var FS = mob ? 15 : 12;
    svg.setAttribute('viewBox', '0 0 ' + W + ' ' + H);
    var n = C.dates.length;
    var vals = C.fci.filter(function(v){{ return v !== null; }});
    var ymin = Math.min(-2.0, Math.min.apply(null, vals) - 0.25), ymax = Math.max(1.2, Math.max.apply(null, vals) + 0.25);
    function X(i){{ return L + (n <= 1 ? 0 : i * (W - L - R) / (n - 1)); }}
    function Y(v){{ return T + (ymax - v) * (H - T - B) / (ymax - ymin); }}
    var bands = [['Supportive', 0.5, ymax, '#dcfce7'], ['Neutral', -0.5, 0.5, '#f8fafc'], ['Tight', -1.5, -0.5, '#fef3c7'], ['Stressed', ymin, -1.5, '#fee2e2']];
    bands.forEach(function(b){{
      var y1 = Y(Math.min(b[2], ymax)), y2 = Y(Math.max(b[1], ymin));
      if (y2 > y1) el('rect', {{x: L, y: y1, width: W - L - R, height: y2 - y1, fill: b[3]}});
    }});
    var step = (ymax - ymin) > 4 ? 1 : 0.5;
    for (var v = Math.ceil(ymin / step) * step; v <= ymax + 1e-9; v += step){{
      var yy = Y(v);
      el('line', {{x1: L, x2: W - R, y1: yy, y2: yy, stroke: '#e2e8f0', 'stroke-width': 1}});
      var tx = el('text', {{x: L - 8, y: yy + 4, 'text-anchor': 'end', 'font-size': FS, fill: '#475569'}});
      tx.textContent = (v > 0 ? '+' : v < 0 ? '\u2212' : '') + Math.abs(v).toFixed(1);
    }}
    [0.5, -0.5, -1.5].forEach(function(v){{
      el('line', {{x1: L, x2: W - R, y1: Y(v), y2: Y(v), stroke: '#94a3b8', 'stroke-dasharray': '4 4'}});
    }});
    var lastM = '', lastX = -1e9, gap = mob ? 78 : 70;
    var cand = [];
    for (var i = 0; i < n; i++){{
      var mkey = C.dates[i].slice(0, 7);
      if (mkey !== lastM){{
        lastM = mkey;
        var mo = parseInt(C.dates[i].slice(5, 7), 10);
        if (mob ? (mo === 1 || mo === 7) : (mo === 1 || mo === 4 || mo === 7 || mo === 10)) cand.push(i);
      }}
    }}
    if (!cand.length || cand[0] !== 0) {{
      if (!cand.length || X(cand[0]) - X(0) >= gap) cand.unshift(0); else cand[0] = 0;
    }}
    cand.forEach(function(i){{
      if (X(i) - lastX < gap) return;
      if (X(n - 1) - X(i) < gap * 0.6 && i !== n - 1) return;
      lastX = X(i);
      var t = el('text', {{x: X(i), y: H - B + 20, 'text-anchor': 'middle', 'font-size': FS, fill: '#475569'}});
      t.textContent = C.dates[i].slice(0, 7);
    }});
    if (showSpy){{
      var sp = C.spy.filter(function(v){{ return v !== null; }});
      var smin = Math.min.apply(null, sp), smax = Math.max.apply(null, sp);
      var pad = (smax - smin) * 0.05 || 1; smin -= pad; smax += pad;
      function YS(v){{ return T + (smax - v) * (H - T - B) / (smax - smin); }}
      var ds = '';
      for (var j = 0; j < n; j++){{ if (C.spy[j] === null) continue; ds += (ds ? 'L' : 'M') + X(j).toFixed(1) + ',' + YS(C.spy[j]).toFixed(1); }}
      el('path', {{d: ds, fill: 'none', stroke: '#64748b', 'stroke-width': 1.6, 'stroke-dasharray': '5 3'}});
      for (var q = 0; q <= 4; q++){{
        var sv = smin + (smax - smin) * q / 4;
        var st = el('text', {{x: W - R + 8, y: YS(sv) + 4, 'font-size': FS, fill: '#64748b'}});
        st.textContent = sv.toFixed(0);
      }}
    }}
    var d = '';
    for (var k = 0; k < n; k++){{ if (C.fci[k] === null) continue; d += (d ? 'L' : 'M') + X(k).toFixed(1) + ',' + Y(C.fci[k]).toFixed(1); }}
    el('path', {{d: d, fill: 'none', stroke: '#1d4ed8', 'stroke-width': 2.2}});
    el('circle', {{cx: X(n - 1), cy: Y(C.fci[n - 1]), r: 4.5, fill: '#1d4ed8', stroke: '#fff', 'stroke-width': 1.5}});
    var guide = el('line', {{x1: 0, x2: 0, y1: T, y2: H - B, stroke: '#0f172a', 'stroke-width': 1, opacity: 0}});
    var hit = el('rect', {{x: L, y: T, width: W - L - R, height: H - T - B, fill: 'transparent'}});
    function move(ev){{
      var pt = svg.getBoundingClientRect();
      var cx = (ev.touches ? ev.touches[0].clientX : ev.clientX), cy = (ev.touches ? ev.touches[0].clientY : ev.clientY);
      var sx = (cx - pt.left) * W / pt.width;
      var i = Math.round((sx - L) * (n - 1) / (W - L - R));
      i = Math.max(0, Math.min(n - 1, i));
      guide.setAttribute('x1', X(i)); guide.setAttribute('x2', X(i)); guide.setAttribute('opacity', 0.5);
      var txt = C.dates[i] + ' · FCI ' + (C.fci[i] >= 0 ? '+' : '\u2212') + Math.abs(C.fci[i]).toFixed(2) + ' · ' + C.regime[i];
      if (showSpy && C.spy[i] !== null) txt += ' · SPY ' + C.spy[i].toFixed(2);
      tip.textContent = txt; tip.style.display = 'block';
      tip.style.left = Math.min(window.innerWidth - 270, cx + 12) + 'px'; tip.style.top = (cy + 14) + 'px';
    }}
    function leave(){{ tip.style.display = 'none'; guide.setAttribute('opacity', 0); }}
    hit.addEventListener('mousemove', move); hit.addEventListener('mouseleave', leave);
    hit.addEventListener('touchstart', move, {{passive: true}}); hit.addEventListener('touchmove', move, {{passive: true}});
  }}
  document.getElementById('spyToggle').addEventListener('change', function(ev){{ showSpy = ev.target.checked; draw(); }});
  draw();
  var rt; window.addEventListener('resize', function(){{ clearTimeout(rt); rt = setTimeout(draw, 120); }});
}})();
</script>
</body>
</html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="repository root (default: current directory)")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    try:
        payload = build(root)
        page = render(payload)
    except BuildError as ex:
        print(redact_secrets(f"ERROR: {ex}"), file=sys.stderr)
        return 2
    out = root / "fci"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "fci.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "index.html").write_text(page, encoding="utf-8")
    stale_note = " STALE" if payload.get("stale") else ""
    log(f"FCI {payload['score']:+.3f} {payload['regime']} as of {payload['as_of']}{stale_note}")
    for c in payload["components"]:
        flags = []
        if c.get("stale"):
            flags.append("stale")
        if c.get("carried_forward"):
            flags.append("carried_forward")
        extra = f" [{', '.join(flags)}]" if flags else ""
        log(f"  {c['label']}: {c['level']} z {c['z_inverted']} obs {c['obs_date']} src={c['source']}{extra}")
    for q in payload["plumbing"]:
        log(f"  {q['name']}: {q['value']} {q['unit']} {q['date']} {q['changes']}")
    log(f"wrote {out / 'index.html'} and {out / 'data' / 'fci.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
