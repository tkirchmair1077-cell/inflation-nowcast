#!/usr/bin/env python3
"""'How long or short gamma is the market?' box for the SPX GEX page (gamma-only variant A, staged 23 Dec 2026).

Used by run_daily.py; regenerates on every daily run. No probability-cone code.

Gamma history
  SqueezeMetrics free daily DIX/GEX file (column gex). Only derived values are published
  (percentiles, multiple of the one-year median, statistics of next-day moves), with attribution.
  If the file cannot be fetched, the last good derived reading is shown with its data date; if none
  is stored, the box says the comparison is unavailable and gives the valuation date.
  If our own all-expiry gamma flip is missing, side (b) says so with the valuation date and the
  rest of the page still builds.
"""

import datetime as dt
import html as html_mod
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

SQM_URL = "https://squeezemetrics.com/monitor/static/DIX.csv"
SQM_PAGE = "https://squeezemetrics.com/monitor/dix"
PROBS = {"p10": 0.10, "p15": 0.15, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p85": 0.85, "p90": 0.90,
         "s_lo": 0.15865, "s_hi": 0.84135}
BANDS = {"50": ("p25", "p75"), "70": ("p15", "p85"), "80": ("p10", "p90")}


def _esc(s):
    return html_mod.escape(str(s))


def _fmt(x, d=0):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    return f"{x:,.{d}f}"


def _day(d):
    return pd.Timestamp(d).strftime("%d %b")



# =============================================================== gamma history (SqueezeMetrics)
def fetch_sqm(http_get, UA):
    txt = http_get(SQM_URL, headers=UA, tries=3).text
    if "<html" in txt[:300].lower():
        raise RuntimeError("SqueezeMetrics CSV returned HTML")
    d = pd.read_csv(io.StringIO(txt))
    if not {"date", "price", "gex"}.issubset(d.columns):
        raise RuntimeError("SqueezeMetrics CSV columns unexpected")
    d["date"] = pd.to_datetime(d["date"]).dt.date.astype(str)
    d = d.dropna(subset=["gex", "price"]).drop_duplicates("date", keep="last").sort_values("date").reset_index(drop=True)
    if len(d) < 800:
        raise RuntimeError("SqueezeMetrics CSV too short")
    return d


def _pct_rank(window: np.ndarray, x: float) -> float:
    n = len(window)
    return float((np.sum(window < x) + 0.5 * (np.sum(window == x) - 1)) / (n - 1) * 100.0)


def gamma_history_stats(d: pd.DataFrame, val_date: dt.date):
    d = d[d.date <= val_date.isoformat()].reset_index(drop=True)
    g = d.gex.values.astype(float)
    p = d.price.values.astype(float)
    n = len(d)
    if n < 800:
        raise RuntimeError("SqueezeMetrics history too short up to valuation date")
    last = n - 1
    today = float(g[last])
    w1 = g[-252:]
    pct1 = _pct_rank(w1, today)
    pct3 = _pct_rank(g[-756:], today) if n >= 756 else None
    pctall = _pct_rank(g, today)
    med1 = float(np.median(w1))
    mult = today / med1 if med1 else None
    below0_1y = float((w1 < 0).mean() * 100)
    # trailing-252 percentile series, no lookahead
    pct = np.full(n, np.nan)
    for t in range(251, n):
        pct[t] = _pct_rank(g[t - 251:t + 1], g[t])
    absn = np.full(n, np.nan)
    absn[:-1] = np.abs(p[1:] / p[:-1] - 1) * 100
    lr = np.full(n, np.nan)
    lr[1:] = np.log(p[1:] / p[:-1])
    rv = np.full(n, np.nan)
    for t in range(20, n):
        rv[t] = np.std(lr[t - 19:t + 1], ddof=1) * math.sqrt(252) * 100
    df = pd.DataFrame({"date": d.date, "pct": pct, "absn": absn, "rv20": rv, "neg": g < 0})
    df["fifth"] = np.minimum(np.floor(df.pct / 20.0), 4)
    base = df[df.pct.notna() & df.absn.notna()].copy()

    def tab(sub):
        rows = []
        for k in range(5):
            s = sub[sub.fifth == k]
            rows.append({"bucket": f"Q{k+1}", "n": int(len(s)), "mean_abs": float(s.absn.mean()),
                         "share_gt1": float((s.absn > 1).mean() * 100)})
        s = sub[sub.neg]
        rows.append({"bucket": "GEX < 0", "n": int(len(s)), "mean_abs": float(s.absn.mean()),
                     "share_gt1": float((s.absn > 1).mean() * 100)})
        rows.append({"bucket": "All days", "n": int(len(sub)), "mean_abs": float(sub.absn.mean()),
                     "share_gt1": float((sub.absn > 1).mean() * 100)})
        return rows

    def control(sub):
        sub = sub.copy()
        X2 = np.column_stack([np.ones(len(sub))] + [(sub.fifth == k).astype(float).values for k in range(1, 5)])
        b2 = np.linalg.lstsq(X2, sub.absn.values, rcond=None)[0]
        X = np.column_stack([X2, sub.rv20.values, sub.rv20.values ** 2])
        b = np.linalg.lstsq(X, sub.absn.values, rcond=None)[0]
        sub["rvd"] = pd.qcut(sub.rv20, 10, labels=False, duplicates="drop")
        adj = sub.absn - sub.groupby("rvd").absn.transform("mean")
        adjb = (sub.absn > 1).astype(float) - sub.assign(bb=(sub.absn > 1).astype(float)).groupby("rvd").bb.transform("mean")
        raw_gap = float(sub[sub.fifth == 0].absn.mean() - sub[sub.fifth == 4].absn.mean())
        ctrl_gap = float(-(b[4]))
        return {"raw_q5_minus_q1": float(b2[4]), "controlled_q5_minus_q1": float(b[4]),
                "raw_gap_q1_minus_q5": raw_gap, "controlled_gap_q1_minus_q5": ctrl_gap,
                "share_of_gap_remaining": ctrl_gap / raw_gap if raw_gap else None,
                "decile_adj_dev_by_fifth": [float(adj[sub.fifth == k].mean()) for k in range(5)],
                "decile_adj_share_dev_by_fifth_pp": [float(adjb[sub.fifth == k].mean() * 100) for k in range(5)],
                "neg_raw": float(sub[sub.neg].absn.mean()), "neg_decile_adj_dev": float(adj[sub.neg].mean()),
                "corr_pct_rv20": float(np.corrcoef(sub.pct, sub.rv20)[0, 1])}

    sub22 = base[base.date >= "2022-01-01"]
    return {"source": "SqueezeMetrics daily DIX/GEX file", "url": SQM_URL,
            "data_date": str(d.date.iloc[-1]), "first_date": str(d.date.iloc[0]), "n_days": int(n),
            "pct_1y": pct1, "pct_3y": pct3, "pct_all": pctall, "mult_1y_median": mult,
            "today_negative": bool(today < 0), "share_below_zero_1y": below0_1y,
            "pctl_window_1y": [str(d.date.iloc[-252]), str(d.date.iloc[-1])],
            "table_full": tab(base), "table_2022": tab(sub22),
            "sample_full": [str(base.date.iloc[0]), str(base.date.iloc[-1]), int(len(base))],
            "sample_2022": [str(sub22.date.iloc[0]), str(sub22.date.iloc[-1]), int(len(sub22))],
            "control_full": control(base), "control_2022": control(sub22)}


def load_gamma_history(http_get, UA, val_date: dt.date, cache_paths):
    """Fetch SqueezeMetrics; on failure fall back to the last good derived stats (with their date)."""
    err = None
    try:
        d = fetch_sqm(http_get, UA)
        st = gamma_history_stats(d, val_date)
        st["fallback"] = False
        st["stale_vs_val_date"] = st["data_date"] != val_date.isoformat()
        for cp in cache_paths[:1]:
            try:
                Path(cp).parent.mkdir(parents=True, exist_ok=True)
                Path(cp).write_text(json.dumps(st, indent=1), encoding="utf-8")
            except Exception:
                pass
        return st
    except Exception as e:
        err = str(e)
    for cp in cache_paths:
        try:
            p = Path(cp)
            if not p.exists():
                continue
            j = json.loads(p.read_text(encoding="utf-8"))
            st = j.get("gamma_history") if "gamma_history" in j else j
            if st and st.get("data_date"):
                st = dict(st)
                st["fallback"] = True
                st["fallback_error"] = err
                return st
        except Exception:
            continue
    return {"unavailable": True, "error": err, "val_date": val_date.isoformat()}


# =============================================================== verdict
# Fixed thresholds (documented on the page):
#  (a) history: SqueezeMetrics GEX < 0 -> "short gamma". Otherwise long gamma, graded by the
#      trailing-252-day percentile: <10 deeply / 10-30 well / 30-45 somewhat below normal;
#      45-55 near normal; 55-70 somewhat / 70-90 well / >90 far above normal.
#  (b) switch: valuation close vs our all-expiry gamma flip, distance in units of the 1-day
#      implied move (m): |m| < 0.25 -> "at the switch"; 0.25-1 -> moderately; > 1 clearly
#      long (above) or short (below).
def _hist_phrase(st):
    if st.get("today_negative"):
        return "short", "short gamma by its own history (SqueezeMetrics GEX below zero)"
    pc = st["pct_1y"]
    if pc < 10:
        deg = "deeply below"
    elif pc < 30:
        deg = "well below"
    elif pc < 45:
        deg = "somewhat below"
    elif pc <= 55:
        deg = "near"
    elif pc <= 70:
        deg = "somewhat above"
    elif pc <= 90:
        deg = "well above"
    else:
        deg = "far above"
    lvl = "near its normal level" if deg == "near" else f"{deg} normal"
    strength = "Lightly long" if pc < 30 else ("Moderately long" if pc < 45 else "Long")
    return "long", f"{strength} gamma, {lvl} for the past year"


def _switch_state(close, flip, sig1):
    dist = close - flip
    m = dist / sig1 if sig1 else float("nan")
    if abs(m) < 0.25:
        return "at", m, dist
    side = "long" if dist > 0 else "short"
    return side, m, dist


def verdict_sentence(st, close, flip, sig1):
    if flip is None:
        if st is None or st.get("unavailable"):
            return "Both marks are unavailable today: the SqueezeMetrics history and our gamma flip are missing.", "unknown", "unknown"
        h_side, h_phrase = _hist_phrase(st)
        return (f"{h_phrase[0].upper() + h_phrase[1:]}; our own gamma flip is unavailable today, "
                f"so only the history comparison is shown."), h_side, "unknown"
    s_side, m, dist = _switch_state(close, flip, sig1)
    flip_txt = f"{_fmt(flip)}"
    pos = "above" if dist > 0 else "below"
    if st is None or st.get("unavailable"):
        sw = {"at": f"SPX is at our gamma flip ({flip_txt})",
              "long": f"Long gamma by our gamma flip: the close is {abs(dist):,.0f} points {pos} {flip_txt}",
              "short": f"Short gamma by our gamma flip: the close is {abs(dist):,.0f} points {pos} {flip_txt}"}[s_side]
        return sw + "; the history comparison is unavailable today.", "unknown", s_side
    h_side, h_phrase = _hist_phrase(st)
    if s_side == "at":
        return (f"{h_phrase[0].upper() + h_phrase[1:]}; by our own measure SPX sits at the gamma flip "
                f"({flip_txt}), where the regime can switch."), h_side, s_side
    if s_side == h_side:
        agree = "long" if s_side == "long" else "short"
        return (f"{h_phrase[0].upper() + h_phrase[1:]}, and {agree} gamma by our own gamma flip too "
                f"(close {abs(dist):,.0f} points {pos} {flip_txt})."), h_side, s_side
    sw = f"{s_side} gamma by our own gamma flip (close {abs(dist):,.0f} points {pos} {flip_txt})"
    return (f"{h_phrase[0].upper() + h_phrase[1:]}, but {sw}: the two marks disagree."), h_side, s_side



# =============================================================== rendering
GAMMA_CSS = """
.gamma-card{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:16px 18px;box-shadow:var(--shadow)}
.cg-svg{display:block;width:100%;height:auto}
.cg-m{display:none}
.gv{font-size:17px;font-weight:700;margin:0 0 12px;line-height:1.35}
.gmarks{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
.gmark{border:1px solid var(--border);border-radius:12px;padding:12px 14px;background:var(--surface-2)}
.gmark h3{margin:0 0 6px;font-size:14px}
.gmark p{margin:4px 0;font-size:13px}
.gkv{display:grid;grid-template-columns:1fr auto;gap:2px 10px;font-size:12.5px;margin-top:6px}
.gkv span:nth-child(even){text-align:right;font-weight:600}
.gsub{font-size:14px;margin:16px 0 6px}
.mtitle{font-size:12.5px;margin:10px 0 4px}
table.mtab{width:100%}
table.mtab td.l,table.mtab th.l{white-space:normal}
@media (max-width:640px){table.mtab th,table.mtab td{padding:6px 5px;font-size:12px} table.mtab th{font-size:10px}}
.gamma-card a{color:var(--accent)}
table.gtab td.l,table.gtab th.l{white-space:normal}
.gtab-note{font-size:12px;color:var(--text-2);margin:6px 0 0}
@media (max-width:640px){.cg-d{display:none}.cg-m{display:block}.gmarks{grid-template-columns:minmax(0,1fr)}.gamma-card{padding:12px 12px}.gv{font-size:15.5px}}
"""


def gauge_svg(st, mobile=False):
    W, H = (360, 118) if mobile else (520, 118)
    L, Rr = 14, 14
    pw = W - L - Rr
    y = 52
    X = lambda p: L + pw * max(0.0, min(100.0, p)) / 100.0
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="Percentile of gamma exposure in the last 252 trading days" class="cg-svg {"cg-m" if mobile else "cg-d"}">']
    cols = ["#f3c6c3", "#f6dcc0", "#ece7c8", "#d6e8cf", "#bfe0cc"]
    for i in range(5):
        o.append(f'<rect x="{L + pw*i/5:.1f}" y="{y-11}" width="{pw/5+0.5:.1f}" height="22" fill="{cols[i]}"/>')
    for p in (0, 20, 40, 60, 80, 100):
        o.append(f'<text x="{X(p):.1f}" y="{y+28}" font-size="11" text-anchor="{"start" if p == 0 else ("end" if p == 100 else "middle")}" fill="#64748b">{p}</text>')
    xm = X(50)
    o.append(f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{y-18}" y2="{y+11}" stroke="#334155" stroke-width="1.5"/><text x="{xm:.1f}" y="{y-23}" font-size="11" text-anchor="middle" fill="#334155">median (50)</text>')
    pc = st["pct_1y"]
    xt = X(pc)
    o.append(f'<path d="M{xt-7:.1f},{y-20} L{xt+7:.1f},{y-20} L{xt:.1f},{y-9} Z" fill="#14305a"/>')
    o.append(f'<line x1="{xt:.1f}" x2="{xt:.1f}" y1="{y-11}" y2="{y+11}" stroke="#14305a" stroke-width="3"/>')
    anchor = "start" if pc < 15 else ("end" if pc > 85 else "middle")
    o.append(f'<text x="{xt:.1f}" y="{y+46}" font-size="12.5" font-weight="700" text-anchor="{anchor}" fill="#14305a">Today: {pc:.0f}th percentile</text>')
    o.append(f'<text x="{L}" y="{H-4}" font-size="10.5" fill="#64748b">Lower gamma ← percentile of the last 252 trading days → higher gamma</text>')
    o.append("</svg>")
    return "".join(o)


def switch_svg(close, flip, sig1, mobile=False):
    W, H = (360, 118) if mobile else (520, 118)
    L, Rr = 14, 14
    pw = W - L - Rr
    y = 56
    span = max(2.0 * sig1, abs(close - flip) * 1.3)
    X = lambda v: L + pw * (v - (flip - span)) / (2 * span)
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="SPX close against our gamma flip" class="cg-svg {"cg-m" if mobile else "cg-d"}">']
    xf = X(flip)
    o.append(f'<rect x="{L}" y="{y-11}" width="{xf-L:.1f}" height="22" fill="#f3c6c3"/>')
    o.append(f'<rect x="{xf:.1f}" y="{y-11}" width="{L+pw-xf:.1f}" height="22" fill="#bfe0cc"/>')
    for s in (-1, 1):
        xv = X(flip + s * sig1)
        o.append(f'<line x1="{xv:.1f}" x2="{xv:.1f}" y1="{y-11}" y2="{y+11}" stroke="#94a3b8" stroke-dasharray="2 2"/>')
        o.append(f'<text x="{xv:.1f}" y="{y+27}" font-size="10.5" text-anchor="middle" fill="#64748b">{"−" if s < 0 else "+"}1-day move</text>')
    o.append(f'<line x1="{xf:.1f}" x2="{xf:.1f}" y1="{y-20}" y2="{y+12}" stroke="#a9741a" stroke-width="2.5"/>')
    o.append(f'<text x="{xf:.1f}" y="{y-25}" font-size="11.5" font-weight="700" text-anchor="middle" fill="#a9741a">Gamma flip {_fmt(flip)}</text>')
    xc = X(close)
    o.append(f'<circle cx="{xc:.1f}" cy="{y:.1f}" r="6" fill="#14305a" stroke="#fff" stroke-width="1.5"/>')
    anchor = "middle"
    o.append(f'<text x="{xc:.1f}" y="{y+46}" font-size="12.5" font-weight="700" text-anchor="{anchor}" fill="#14305a">Close {_fmt(close,2)}</text>')
    o.append(f'<text x="{L}" y="{H-4}" font-size="10.5" fill="#64748b">Short gamma (below flip)</text><text x="{L+pw}" y="{H-4}" font-size="10.5" text-anchor="end" fill="#64748b">Long gamma (above flip)</text>')
    o.append("</svg>")
    return "".join(o)


def _bucket_label(b):
    return {"Q1": "Lowest fifth (0–20)", "Q2": "Second fifth (20–40)", "Q3": "Middle fifth (40–60)",
            "Q4": "Fourth fifth (60–80)", "Q5": "Highest fifth (80–100)", "GEX < 0": "Days with GEX below zero",
            "All days": "All days"}.get(b, b)


def mobile_hist_tables(st):
    out = []
    sf, s2 = st["sample_full"], st["sample_2022"]
    for key, title in (("table_full", f"Since {sf[0][:4]} ({_day(sf[0])} {sf[0][:4]} – {_day(sf[1])} {sf[1][:4]})"),
                       ("table_2022", f"2022 onwards (to {_day(s2[1])} {s2[1][:4]})")):
        trs = ""
        for r in st[key]:
            trs += (f'<tr><td class="l">{_bucket_label(r["bucket"])}</td><td>{r["mean_abs"]:.2f}%</td>'
                    f'<td>{r["share_gt1"]:.0f}%</td><td>{r["n"]:,}</td></tr>')
        out.append(f'<div class="mtitle"><b>{title}</b></div><table class="gtab mtab"><tr><th class="l">Gamma percentile</th>'
                   f'<th>Avg |next-day move|</th><th>Days &gt; 1%</th><th>Days</th></tr>{trs}</table>')
    return "".join(out)


def gamma_section(gh, spx, flip_extra=None):
    close = float(spx["close"])
    flip = spx.get("flip_all")
    flip = float(flip) if flip is not None and math.isfinite(float(flip)) else None
    sig1 = float(spx["sigma1_pts"]) if spx.get("sigma1_pts") is not None else float("nan")
    net = float(spx["net_gex_all_b"])
    vd = _esc(spx.get("close_date", ""))
    st = gh if gh and not gh.get("unavailable") else None
    sentence, h_side, s_side = verdict_sentence(st, close, flip, sig1)
    if flip is not None:
        dist = close - flip
        m = dist / sig1 if sig1 else float("nan")
    # (a)
    if st:
        fb = ""
        if st.get("fallback"):
            fb = f' <b>SqueezeMetrics could not be fetched today; showing the last good reading, data date {_esc(st["data_date"])}.</b>'
        elif st.get("stale_vs_val_date"):
            fb = f' <b>Latest SqueezeMetrics date {_esc(st["data_date"])} (valuation close {spx["close_date"]}).</b>'
        a_html = f"""
      <h3>(a) Against its own history</h3>
      <p>Where today's market-wide gamma estimate from SqueezeMetrics sits among the last 252 trading days. Higher = more long gamma, which tends to dampen moves.{fb}</p>
      {gauge_svg(st, False)}{gauge_svg(st, True)}
      <div class="gkv"><span>Percentile, last 252 trading days</span><span>{st["pct_1y"]:.0f}th</span>
      <span>Today vs one-year median</span><span>{st["mult_1y_median"]:.2f}×</span>
      <span>Percentile, last 3 years</span><span>{st["pct_3y"]:.0f}th</span>
      <span>Percentile since {_day(st["first_date"])} {st["first_date"][:4]}</span><span>{st["pct_all"]:.0f}th</span>
      <span>Days below zero, last 252</span><span>{st["share_below_zero_1y"]:.0f}%</span></div>
      <p class="gtab-note">Data date {_esc(st["data_date"])}. Only derived values are shown. Source: <a href="{SQM_PAGE}">SqueezeMetrics DIX/GEX</a> (free daily file), derived by us.</p>"""
    else:
        gvd = _esc((gh or {}).get("val_date") or spx.get("close_date", ""))
        a_html = (f'<h3>(a) Against its own history</h3><p>The SqueezeMetrics history comparison is unavailable '
                  f'for the valuation close {gvd} (fetch failed and no last good reading was stored).</p>')
    if flip is None:
        b_html = (f'<h3>(b) Distance to the switch</h3><p>Our all-expiry gamma flip could not be computed '
                  f'for the valuation close {vd}, so this comparison is unavailable today.</p>')
    else:
        b_html = f"""
      <h3>(b) Distance to the switch</h3>
      <p>Our own gamma flip is the SPX level where our dealer-gamma estimate changes sign. Above it, hedging tends to dampen moves (long gamma); below it, to amplify them (short gamma).</p>
      {switch_svg(close, flip, sig1, False)}{switch_svg(close, flip, sig1, True)}
      <div class="gkv"><span>Close {_esc(spx["close_date"])} vs all-expiry flip</span><span>{dist:+,.0f} pts · {dist/flip*100:+.2f}%</span>
      <span>Distance in 1-day implied moves (±{_fmt(sig1)} pts)</span><span>{m:+.2f}×</span>
      <span>Our net GEX at the close, all expiries</span><span>{net:+.1f}B per 1%</span>
      <span>≤90DTE flip · next-expiry flip</span><span>{_fmt(spx.get("flip_le90"))} · {_fmt(spx.get("flip_0dte"))}</span></div>
      <p class="gtab-note">Our GEX uses a different method (naive open-interest sign, public Cboe chain), so its size is not comparable with the SqueezeMetrics figure or its history.</p>"""
    # history table
    t_html = ""
    if st:
        full = {r["bucket"]: r for r in st["table_full"]}
        s22 = {r["bucket"]: r for r in st["table_2022"]}
        rows = ""
        for b in ("Q1", "Q2", "Q3", "Q4", "Q5", "GEX < 0", "All days"):
            f_, g_ = full[b], s22[b]
            rows += (f'<tr><td class="l">{_bucket_label(b)}</td><td>{f_["mean_abs"]:.2f}%</td><td>{f_["share_gt1"]:.0f}%</td><td>{f_["n"]:,}</td>'
                     f'<td>{g_["mean_abs"]:.2f}%</td><td>{g_["share_gt1"]:.0f}%</td><td>{g_["n"]:,}</td></tr>')
        cf, c2 = st["control_full"], st["control_2022"]
        sf, s2 = st["sample_full"], st["sample_2022"]
        t_html = f"""
    <h3 class="gsub">What this has meant</h3>
    <p style="font-size:13px;margin:4px 0 8px">Each day is ranked by its trailing-252-day percentile (using only data up to that day). Then we look at how far SPX moved the next day, up or down.</p>
    <div class="tblwrap cg-d"><table class="gtab">
      <tr><th class="l" rowspan="2">Gamma percentile, fifth</th><th colspan="3">Since {sf[0][:4]} ({_day(sf[0])} {sf[0][:4]} – {_day(sf[1])} {sf[1][:4]})</th><th colspan="3">2022 onwards (to {_day(s2[1])} {s2[1][:4]})</th></tr>
      <tr><th>Avg |next-day move|</th><th>Days &gt; 1%</th><th>Days</th><th>Avg |next-day move|</th><th>Days &gt; 1%</th><th>Days</th></tr>
      {rows}
    </table></div>
    <div class="cg-m">{mobile_hist_tables(st)}</div>
    <p class="gtab-note"><b>This is about the size of moves, not their direction.</b> Part of the pattern reflects volatility clustering: low-gamma days tend to be days when volatility is already high. Controlling for trailing 20-day realized volatility, the gap between the lowest and highest fifth shrinks from {cf["raw_gap_q1_minus_q5"]:.2f} to {cf["controlled_gap_q1_minus_q5"]:.2f} percentage points since {sf[0][:4]} (about {cf["share_of_gap_remaining"]*100:.0f}% remains) and from {c2["raw_gap_q1_minus_q5"]:.2f} to {c2["controlled_gap_q1_minus_q5"]:.2f} points since 2022 (about {c2["share_of_gap_remaining"]*100:.0f}% remains). So most, but not all, of the difference survives the volatility control.</p>"""
    thresholds = ("Verdict rules: (a) SqueezeMetrics GEX below zero = short gamma; otherwise long gamma, graded by the 252-day percentile: "
                  "below 10 deeply, 10–30 well, 30–45 somewhat below normal; 45–55 near normal; 55–70 somewhat, 70–90 well, above 90 far above normal. "
                  "(b) Close vs our all-expiry flip, in 1-day implied moves: within ±0.25 = at the switch; 0.25–1 moderately, above 1 clearly long (above) or short (below). "
                  "If (a) and (b) put the market on different sides, the sentence says they disagree.")
    return f"""
  <div class="sec-head" id="gamma-box"><h2>How long or short gamma is the market?</h2><span class="hint">Two comparison marks · (d)</span></div>
  <div class="gamma-card">
    <p class="gv">{_esc(sentence)}</p>
    <p style="font-size:13px;margin:0 0 10px">Long gamma means option dealers' hedging tends to lean against price moves and dampen them; short gamma means hedging tends to push with moves and amplify them. The two marks below can disagree, so both are shown.</p>
    <div class="gmarks"><div class="gmark">{a_html}</div><div class="gmark">{b_html}</div></div>
    {t_html}
    <p class="gtab-note">{thresholds}</p>
  </div>
"""

