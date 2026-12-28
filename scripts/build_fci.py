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
Writes fci/index.html and fci/data/fci.json. Exits non-zero (and writes nothing)
if a required series cannot be fetched, is stale, or the latest date lacks an input.
Standard library + requests, pandas, numpy.
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import io
import json
import math
import sys
import time
from pathlib import Path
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
MAX_STALE_BDAYS = 5  # a required daily input older than this (vs latest completed SPY day) fails the build

FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
FRED_ALT = "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id={sid}"
YAHOO = "https://query1.finance.yahoo.com/v8/finance/chart/{sym}?range=5y&interval=1d"


class BuildError(RuntimeError):
    pass


def log(*a):
    print(*a, flush=True)


def get(url: str, tries: int = 3) -> requests.Response:
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, headers=UA, timeout=60)
            if r.status_code == 200 and r.content:
                return r
            last = f"HTTP {r.status_code}"
        except Exception as e:  # network error
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 + 3 * i)
    raise BuildError(f"fetch failed for {url}: {last}")


def fred(sid: str) -> pd.Series:
    try:
        r = get(FRED.format(sid=sid))
    except BuildError as e1:
        log(f"  FRED {sid}: primary failed ({e1}); trying ALFRED mirror")
        r = get(FRED_ALT.format(sid=sid))
    d = pd.read_csv(io.StringIO(r.text))
    if d.shape[1] < 2:
        raise BuildError(f"FRED {sid}: unexpected CSV shape {d.shape}")
    s = pd.Series(pd.to_numeric(d.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(d.iloc[:, 0]))
    s = s.dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if s.empty:
        raise BuildError(f"FRED {sid}: no numeric observations")
    return s


def yahoo(sym: str, now_ny: dt.datetime) -> tuple[pd.Series, list[str]]:
    """Daily closes in the exchange's own time zone; drops bars of sessions not yet closed."""
    j = get(YAHOO.format(sym=requests.utils.quote(sym))).json()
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
def build(root: Path) -> dict:
    now_utc = dt.datetime.now(dt.timezone.utc)
    now_ny = now_utc.astimezone(NY)
    now_zh = now_utc.astimezone(ZRH)
    log(f"FCI build started {now_zh:%Y-%m-%d %H:%M} Europe/Zurich ({now_ny:%H:%M} New York)")

    fr = {}
    for sid in ["VIXCLS", "BAMLH0A0HYM2", "BAMLC0A0CM", "WALCL", "WTREGEN", "RRPONTSYD", "WRESBAL", "SOFR", "IORB", "DFII10"]:
        fr[sid] = fred(sid)
        log(f"  FRED {sid}: {len(fr[sid])} obs, last {dstr(fr[sid].index[-1])} = {fr[sid].iloc[-1]}")
    yh = {}
    dropped = {}
    for sym in ["SPY", "^MOVE", "DX-Y.NYB", "^VIX"]:
        yh[sym], dropped[sym] = yahoo(sym, now_ny)
        log(f"  Yahoo {sym}: {len(yh[sym])} obs, last completed {dstr(yh[sym].index[-1])} = {yh[sym].iloc[-1]:.4f}"
            + (f" (dropped partial {', '.join(dropped[sym])})" if dropped[sym] else ""))

    cal = yh["SPY"].index
    cal = cal[cal >= "2022-06-01"]
    latest_day = cal[-1]

    # VIX: FRED VIXCLS, or Yahoo ^VIX if its last completed close is fresher.
    vix_fred, vix_yh = fr["VIXCLS"], yh["^VIX"]
    if vix_yh.index[-1] > vix_fred.index[-1]:
        vix, vix_src = vix_yh, "Yahoo Finance ^VIX (fresher than FRED VIXCLS)"
    else:
        vix, vix_src = vix_fred, "FRED VIXCLS"

    inputs = [
        ("VIX", "VIX", vix, vix_src, "index"),
        ("MOVE", "MOVE", yh["^MOVE"], "Yahoo Finance ^MOVE", "index"),
        ("DXY", "US dollar index (DXY)", yh["DX-Y.NYB"], "Yahoo Finance DX-Y.NYB", "index"),
        ("HY", "US HY OAS", fr["BAMLH0A0HYM2"], "FRED BAMLH0A0HYM2 (ICE BofA US High Yield OAS)", "%"),
        ("IG", "US IG OAS", fr["BAMLC0A0CM"], "FRED BAMLC0A0CM (ICE BofA US Corporate IG OAS)", "%"),
    ]

    stale = []
    for key, label, s, src, unit in inputs:
        age = bdays_between(s.index[-1], latest_day)
        if age > MAX_STALE_BDAYS:
            stale.append(f"{label} ({src}) last {dstr(s.index[-1])}, {age} business days before {dstr(latest_day)}")
    if stale:
        raise BuildError("stale required input(s): " + "; ".join(stale))

    A, SRC, Z, M = {}, {}, {}, {}
    for key, label, s, src, unit in inputs:
        A[key], SRC[key] = align(s, cal)
        z, m, sd = roll_z(A[key])
        Z[key] = -z
        M[key] = m
    X = pd.DataFrame(A)
    ZZ = pd.DataFrame(Z)
    raw = ZZ.mean(axis=1, skipna=False)
    fci = raw.ewm(span=4, adjust=False).mean()
    fci[raw.isna()] = np.nan

    if pd.isna(fci.iloc[-1]):
        missing = [k for k in ZZ.columns if pd.isna(ZZ[k].iloc[-1])]
        raise BuildError(f"latest calendar day {dstr(latest_day)} lacks all 5 inputs (missing/unfilled: {missing})")

    valid = fci.dropna()
    t = valid.index[-1]
    score = float(valid.iloc[-1])
    reg = regime(score)

    def chg(k):
        return r(valid.iloc[-1] - valid.iloc[-1 - k], 3) if len(valid) > k else None

    comps = []
    for key, label, s, src, unit in inputs:
        raw_s = s.dropna()
        obs_date = SRC[key].loc[t]
        comps.append({
            "key": key, "label": label, "source": src, "unit": unit,
            "level": r(A[key].loc[t], 3),
            "obs_date": dstr(obs_date),
            "filled": bool(pd.Timestamp(obs_date) != t) if not pd.isna(obs_date) else None,
            "raw_last_date": dstr(raw_s.index[-1]),
            "chg_1obs": r(last_obs_change(raw_s, 1), 3),
            "chg_5obs": r(last_obs_change(raw_s, 5), 3),
            "mean_252": r(M[key].loc[t], 3),
            "z_inverted": r(ZZ[key].loc[t], 3),
        })

    # interpretation
    obs_dates = sorted({c["obs_date"] for c in comps})
    interp = {
        "Supportive": "Conditions are loose versus the past year: volatility and credit spreads are low relative to their 252-day averages.",
        "Neutral": "Conditions are close to their one-year average: no clear easing or tightening signal.",
        "Tight": "Conditions are tighter than their one-year average. In the 2018-2026 out-of-sample test this state carried negative next-day SPY returns and elevated volatility.",
        "Stressed": "Conditions are stressed versus the past year. Volatility in this state was very high, and it was often followed by sharp rebounds.",
    }[reg]

    chart = valid.index[valid.index >= valid.index[-1] - pd.Timedelta(days=int(CHART_DAYS * 1.5))]
    chart = valid.index[-CHART_DAYS:] if len(valid) > CHART_DAYS else valid.index
    spy = yh["SPY"].reindex(chart)
    regimes = pd.Series([regime(v) for v in valid.values], index=valid.index)
    # regime history counts over the chart window
    counts = regimes.reindex(chart).value_counts().to_dict()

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
        "prev_regime": regime(float(valid.iloc[-2])) if len(valid) > 1 else None,
        "interpretation": interp,
        "thresholds": {"Supportive": ">= +0.50", "Neutral": "[-0.50, +0.50)", "Tight": "[-1.50, -0.50)", "Stressed": "< -1.50"},
        "components": comps,
        "plumbing": plumbing(fr),
        "history_start": dstr(valid.index[0]),
        "chart": {
            "dates": [dstr(d) for d in chart],
            "fci": [r(v, 3) for v in valid.reindex(chart).values],
            "spy": [r(v, 2) for v in spy.values],
            "regime": list(regimes.reindex(chart).values),
        },
        "chart_regime_counts": {k: int(v) for k, v in counts.items()},
        "method": {
            "window": WINDOW, "ema_span": 4, "max_ffill_bdays": MAX_FFILL_BDAYS,
            "inputs": [c["source"] for c in comps],
            "improving_flag": "excluded",
            "plumbing_role": "separate diagnostic, not a trading gate",
        },
    }
    return payload


# ---------------------------------------------------------------- HTML
NAV = ('<nav id="sitenav" aria-label="Pages"><a href="/inflation-nowcast/">Nowcasts</a><a href="/inflation-nowcast/staff/">Staff</a>'
       '<a href="/inflation-nowcast/staff-fed/">Fed</a><a href="/inflation-nowcast/staff-ecb/">ECB</a><a href="/inflation-nowcast/staff-snb/">SNB</a>'
       '<a href="/inflation-nowcast/consumer-health/">Consumer Health</a><a href="/inflation-nowcast/ai-token/">AI / Token</a>'
       '<a href="/inflation-nowcast/fear-greed/">Fear &amp; Greed</a><a href="/inflation-nowcast/labour/">Labour</a>'
       '<a href="/inflation-nowcast/spx-gex/">SPX GEX</a><a href="/inflation-nowcast/fx-1m/">FX 1M Setup</a>'
       '<a href="/inflation-nowcast/regimes/">Regimes</a><a href="/inflation-nowcast/policy-error/">Policy Error</a>'
       '<a href="/inflation-nowcast/fci/" class="active" aria-current="page">Financial Conditions</a></nav>')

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
        comp_rows.append(
            f'<tr><td class="l"><b>{e(c["label"])}</b></td>'
            f'<td>{f(c["level"], dec)}</td><td>{f(c["chg_1obs"], dec, True)}</td><td>{f(c["chg_5obs"], dec, True)}</td>'
            f'<td>{f(c["mean_252"], dec)}</td><td class="z">{f(z, 2, True)}</td><td class="zb">{bar}</td>'
            f'<td class="l src">{e(c["source"])}</td><td>{e(c["obs_date"])}{filled}</td></tr>')
        comp_cards.append(
            f'<div class="mcard"><div class="mhead"><b>{e(c["label"])}</b><span class="z">inverted z {f(z, 2, True)}</span></div>'
            f'{bar}'
            f'<dl><dt>Latest</dt><dd>{f(c["level"], 2)}</dd><dt>1 obs chg</dt><dd>{f(c["chg_1obs"], 2, True)}</dd>'
            f'<dt>5 obs chg</dt><dd>{f(c["chg_5obs"], 2, True)}</dd><dt>252d mean</dt><dd>{f(c["mean_252"], 2)}</dd>'
            f'<dt>Observation date</dt><dd>{e(c["obs_date"])}{filled}</dd></dl>'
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
        pl_rows.append(f'<tr><td class="l"><b>{e(q["name"])}</b></td><td>{val} {e(unit)}</td><td class="l">{ctxt}</td>'
                       f'<td class="l src">{e(", ".join(q["series"]))}</td><td>{e(q["date"])}</td><td class="l note">{e(q["note"])}</td></tr>')
        pl_cards.append(
            f'<div class="mcard"><div class="mhead"><b>{e(q["name"])}</b><span>{val} {e(unit)}</span></div>'
            f'<dl><dt>Change</dt><dd>{ctxt}</dd><dt>Observation date</dt><dd>{e(q["date"])}</dd>'
            f'<dt>FRED series</dt><dd>{e(", ".join(q["series"]))}</dd></dl>'
            f'<div class="msrc">{e(q["note"])}</div></div>')

    data_json = json.dumps(p, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
    obs_line = " · ".join(f'{e(c["label"])} {e(c["obs_date"])}' for c in p["components"])
    partial = ""
    if p["dropped_partial_bars"]:
        syms = ", ".join(sorted(p["dropped_partial_bars"]))
        partial = f" Intraday bars for the current US session ({e(syms)}) are excluded until the US close."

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
      <li><b>Sources (internal use only).</b> Federal Reserve Bank of St. Louis FRED; ICE BofA indices via FRED; Yahoo Finance. Built {e(p["built_at_zurich"])} Zurich time.{partial}</li>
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
        print(f"ERROR: {ex}", file=sys.stderr)
        return 2
    out = root / "fci"
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "data" / "fci.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "index.html").write_text(page, encoding="utf-8")
    log(f"FCI {payload['score']:+.3f} {payload['regime']} as of {payload['as_of']}")
    for c in payload["components"]:
        log(f"  {c['label']}: {c['level']} z {c['z_inverted']} obs {c['obs_date']}")
    for q in payload["plumbing"]:
        log(f"  {q['name']}: {q['value']} {q['unit']} {q['date']} {q['changes']}")
    log(f"wrote {out / 'index.html'} and {out / 'data' / 'fci.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
