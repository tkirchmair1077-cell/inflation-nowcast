#!/usr/bin/env python3
"""Render fair-value/index.html from lean committed CSVs. Inline SVG, no JS."""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

NAV = (
    '<nav id="sitenav" aria-label="Pages">'
    '<a href="/inflation-nowcast/">Nowcasts</a>'
    '<a href="/inflation-nowcast/staff/">Staff</a>'
    '<a href="/inflation-nowcast/staff-fed/">Fed</a>'
    '<a href="/inflation-nowcast/staff-ecb/">ECB</a>'
    '<a href="/inflation-nowcast/staff-snb/">SNB</a>'
    '<a href="/inflation-nowcast/consumer-health/">Consumer Health</a>'
    '<a href="/inflation-nowcast/ai-token/">AI / Token</a>'
    '<a href="/inflation-nowcast/fear-greed/">Fear &amp; Greed</a>'
    '<a href="/inflation-nowcast/labour/">Labour</a>'
    '<a href="/inflation-nowcast/spx-gex/">SPX GEX</a>'
    '<a href="/inflation-nowcast/fx-1m/">FX 1M Setup</a>'
    '<a href="/inflation-nowcast/regimes/">Regimes</a>'
    '<a href="/inflation-nowcast/fair-value/" class="active" aria-current="page">Fair Value</a>'
    '<a href="/inflation-nowcast/cb-diffusion/">CB Diffusion</a>'
    "</nav>"
)


def esc(x) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def fmt_pct(x, d=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    return f"{float(x):.{d}f}%"


def fmt_bp(x):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    v = float(x)
    sign = "+" if v > 0 else ("−" if v < 0 else "")
    return f"{sign}{abs(v):.0f} bp"


def band_label(g, sigma):
    if not np.isfinite(g) or not np.isfinite(sigma) or sigma <= 0:
        return "no band"
    if g >= 2 * sigma:
        return "above +2σ"
    if g >= sigma:
        return "above +1σ"
    if g <= -2 * sigma:
        return "below −2σ"
    if g <= -sigma:
        return "below −1σ"
    return "inside ±1σ"


def _scale(vals, pad=0.08):
    arr = np.asarray([v for v in vals if v is not None and np.isfinite(v)], float)
    lo, hi = float(arr.min()), float(arr.max())
    span = max(hi - lo, 0.2)
    return lo - pad * span, hi + pad * span


def svg_yield_fv(daily, monthly, title, ylab_daily):
    W, H = 720, 280
    L, R, T, B = 48, 16, 28, 36
    daily = daily.dropna()
    monthly = monthly[monthly.FV.notna()]
    xs = list(daily.index) + list(monthly.index)
    t0, t1 = min(xs), max(xs)
    span = max((t1 - t0).days, 1)
    band = monthly[monthly.sigma.notna()]
    yvals = list(daily.values) + list(monthly.y) + list(monthly.FV)
    if len(band):
        yvals += list(band.FV - 2 * band.sigma) + list(band.FV + 2 * band.sigma)
    ymin, ymax = _scale(yvals)
    def X(t):
        return L + (pd.Timestamp(t) - t0).days / span * (W - L - R)
    def Y(v):
        return T + (ymax - v) / (ymax - ymin) * (H - T - B)

    def poly(series, color, width, dash=""):
        pts = []
        for t, v in series.items():
            if pd.isna(v):
                continue
            pts.append(f"{X(t):.1f},{Y(float(v)):.1f}")
        if len(pts) < 2:
            return ""
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        return f'<polyline fill="none" stroke="{color}" stroke-width="{width}"{dash_attr} points="{" ".join(pts)}"/>'

    def band_poly(lo, hi, fill, opacity):
        if len(band) < 2:
            return ""
        up = [f"{X(t):.1f},{Y(float(v)):.1f}" for t, v in hi.items()]
        dn = [f"{X(t):.1f},{Y(float(v)):.1f}" for t, v in lo.items()][::-1]
        return f'<polygon fill="{fill}" fill-opacity="{opacity}" points="{" ".join(up + dn)}"/>'

    parts = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{L}" y="18" font-size="13" font-weight="650" fill="#14305a">{esc(title)}</text>',
    ]
    # y ticks
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        y = Y(v)
        parts.append(f'<line x1="{L}" x2="{W-R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e8ecf2"/>')
        parts.append(f'<text x="{L-6}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#8391a6">{v:.1f}</text>')
    if len(band):
        parts.append(band_poly(band.FV - 2 * band.sigma, band.FV + 2 * band.sigma, "#2f5d9e", 0.10))
        parts.append(band_poly(band.FV - band.sigma, band.FV + band.sigma, "#2f5d9e", 0.22))
    # holdout marker
    h = pd.Timestamp("2024-01-01")
    if t0 < h < t1:
        parts.append(f'<line x1="{X(h):.1f}" x2="{X(h):.1f}" y1="{T}" y2="{H-B}" stroke="#94a3b8" stroke-dasharray="4 3"/>')
        parts.append(f'<text x="{X(h)+4:.1f}" y="{T+12}" font-size="10" fill="#64748b">holdout →</text>')
    parts.append(poly(monthly.FV, "#2f5d9e", 1.8))
    parts.append(poly(daily, "#0f1c30", 1.3))
    # x ticks: years
    years = range(t0.year, t1.year + 1, 2)
    for yr in years:
        tt = pd.Timestamp(year=yr, month=1, day=1)
        if tt < t0 or tt > t1:
            continue
        parts.append(f'<text x="{X(tt):.1f}" y="{H-12}" text-anchor="middle" font-size="10" fill="#8391a6">{yr}</text>')
    parts.append(f'<text x="12" y="{H/2:.0f}" transform="rotate(-90 12 {H/2:.0f})" font-size="10" fill="#8391a6">percent</text>')
    parts.append("</svg>")
    legend = (
        f'<p class="legend"><span class="k y"></span>{esc(ylab_daily)}'
        '<span class="k fv"></span>Fair value (d) (month-end, carried forward)'
        '<span class="k b1"></span>±1σ (d)<span class="k b2"></span>±2σ (d)</p>'
    )
    return "\n".join(parts) + legend


def svg_decomp(monthly, title):
    W, H = 720, 240
    L, R, T, B = 48, 16, 28, 36
    m = monthly[monthly.E.notna()]
    t0, t1 = m.index.min(), m.index.max()
    span = max((t1 - t0).days, 1)
    ymin, ymax = _scale(list(m.E) + list(m.TP) + list(m.y))
    def X(t):
        return L + (pd.Timestamp(t) - t0).days / span * (W - L - R)
    def Y(v):
        return T + (ymax - v) / (ymax - ymin) * (H - T - B)
    def poly(series, color, width):
        pts = [f"{X(t):.1f},{Y(float(v)):.1f}" for t, v in series.items() if pd.notna(v)]
        return f'<polyline fill="none" stroke="{color}" stroke-width="{width}" points="{" ".join(pts)}"/>'
    parts = [
        f'<svg class="chart" viewBox="0 0 {W} {H}" role="img" aria-label="{esc(title)}">',
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="#fff"/>',
        f'<text x="{L}" y="18" font-size="13" font-weight="650" fill="#14305a">{esc(title)}</text>',
    ]
    for i in range(5):
        v = ymin + (ymax - ymin) * i / 4
        y = Y(v)
        parts.append(f'<line x1="{L}" x2="{W-R}" y1="{y:.1f}" y2="{y:.1f}" stroke="#e8ecf2"/>')
        parts.append(f'<text x="{L-6}" y="{y+4:.1f}" text-anchor="end" font-size="10" fill="#8391a6">{v:.1f}</text>')
    parts.append(poly(m.y, "#0f1c30", 1.3))
    parts.append(poly(m.E, "#2f5d9e", 1.6))
    parts.append(poly(m.TP, "#c4514c", 1.6))
    years = range(t0.year, t1.year + 1, 2)
    for yr in years:
        tt = pd.Timestamp(year=yr, month=1, day=1)
        if tt < t0 or tt > t1:
            continue
        parts.append(f'<text x="{X(tt):.1f}" y="{H-12}" text-anchor="middle" font-size="10" fill="#8391a6">{yr}</text>')
    parts.append("</svg>")
    legend = (
        '<p class="legend"><span class="k y"></span>Fitted 10Y (d)'
        '<span class="k fv"></span>Expected short-rate path (d)'
        '<span class="k tp"></span>Term premium (d)</p>'
    )
    return "\n".join(parts) + legend


def tiles(label, y, y_asof, y_note, fv, fv_asof, gap_bp, pos, sigma, secondary):
    sec = "".join(f'<p class="secondary">{esc(line)}</p>' for line in secondary)
    return f"""
<section class="mkt">
  <h2>{esc(label)}</h2>
  <div class="kpis">
    <div class="kpi"><span class="l">Yield</span><span class="v">{fmt_pct(y)}</span><span class="s">{esc(y_note)} · as of {esc(y_asof)}</span></div>
    <div class="kpi"><span class="l">Fair value (d)</span><span class="v">{fmt_pct(fv)} (d)</span><span class="s">as of {esc(fv_asof)}</span></div>
    <div class="kpi"><span class="l">Gap (yield − FV) (d)</span><span class="v">{fmt_bp(gap_bp)} (d)</span><span class="s">model yield minus FV (d)</span></div>
    <div class="kpi"><span class="l">Band position (d)</span><span class="v" style="font-size:18px">{esc(pos)} (d)</span><span class="s">σ (d) = {sigma:.2f}; sd of previous 60 OOS residuals</span></div>
  </div>
  {sec}
</section>"""


def table_monthly(F, n=18):
    rows = []
    tail = F.tail(n)
    for t, r in tail.iterrows():
        sig = "" if not np.isfinite(r.sigma) else f"{r.sigma:.2f}"
        rows.append(
            "<tr>"
            f"<td class='l'>{t.date()}</td>"
            f"<td>{r.y:.2f}</td><td>{r.FV:.2f}</td><td>{(r.y-r.FV)*100:.0f}</td>"
            f"<td>{sig}</td><td class='l'>{esc(r.breach or '–')}</td>"
            f"<td>{r.E:.2f}</td><td>{r.TP:.2f}</td>"
            "</tr>"
        )
    return (
        '<div class="tblwrap"><table><thead><tr>'
        "<th class='l'>Origin</th><th>Yield</th><th>FV (d)</th><th>Gap bp (d)</th>"
        "<th>σ (d)</th><th class='l'>±1σ (d)</th><th>E path (d)</th><th>TP (d)</th>"
        "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div>"
    )


def render():
    status = {}
    sp = DATA / "status.json"
    if sp.exists():
        status = json.loads(sp.read_text())
    us = pd.read_csv(DATA / "fv_monthly_US.csv", parse_dates=["origin"]).set_index("origin")
    de = pd.read_csv(DATA / "fv_monthly_DE.csv", parse_dates=["origin"]).set_index("origin")
    us_d = pd.read_csv(DATA / "daily_us_yields.csv", parse_dates=["date"]).set_index("date")
    de_d = pd.read_csv(DATA / "daily_de_yields.csv", parse_dates=["date"]).set_index("date")

    us_last = us.iloc[-1]
    de_last = de.iloc[-1]
    us_y_daily = us_d["ACMY10"].dropna()
    de_y_daily = de_d["R10XX"].dropna()
    dgs = us_d["DGS10"].dropna() if "DGS10" in us_d.columns else pd.Series(dtype=float)

    # Headline yield is the model yield used by FV, so the tile matches the table.
    us_yield = float(us_last.y)
    us_yield_asof = str(us.index[-1].date())
    de_yield = float(de_last.y)
    de_yield_asof = str(de.index[-1].date())
    dgs_last = float(dgs.iloc[-1]) if len(dgs) else None
    dgs_asof = str(dgs.index[-1].date()) if len(dgs) else "–"
    us_daily_last = float(us_y_daily.iloc[-1])
    us_daily_asof = str(us_y_daily.index[-1].date())
    de_r10 = float(de_y_daily.iloc[-1])
    de_r10_asof = str(de_y_daily.index[-1].date())

    us_gap = (us_yield - float(us_last.FV)) * 100
    de_gap = (de_yield - float(de_last.FV)) * 100
    us_g_for_band = float(us_last.G)
    de_g_for_band = float(de_last.G)

    stale = status.get("stale") or []
    stale_html = ""
    if stale or status.get("any_stale"):
        stale_html = (
            f'<p class="stale">Some inputs are stale. Last good data kept. '
            f'Stale sources: {esc(", ".join(stale) if stale else "see status")}. '
            f'Page as-of {esc(status.get("page_asof", us_yield_asof))}.</p>'
        )

    us_chart = svg_yield_fv(
        us_y_daily[us_y_daily.index >= us.index.min()],
        us,
        "UST 10Y: daily ACM fitted yield vs fair value (d)",
        "Daily ACMY10",
    )
    de_chart = svg_yield_fv(
        de_y_daily[de_y_daily.index >= de.index.min()],
        de,
        "Bund 10Y: daily Bundesbank 10Y zero vs fair value (d)",
        "Daily R10XX",
    )
    us_dec = svg_decomp(us, "UST 10Y decomposition (d): expected short-rate path vs term premium")
    de_dec = svg_decomp(de, "Bund 10Y decomposition (d): expected short-rate path vs term premium")

    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="robots" content="noindex">
<title>10Y fair value · UST and Bund</title>
<meta name="description" content="Internal context chart: US 10Y and Bund 10Y yield versus fair value with rolling bands. Not a trading signal.">
<style>
:root{{--bg:#f5f7fa;--surface:#fff;--border:#e2e7ee;--text:#0f1c30;--text-2:#56657c;--text-3:#8391a6;--navy:#14305a;--accent:#2f5d9e;--amber-bg:#fdf2d9;--amber:#a9741a}}
*{{box-sizing:border-box}}
html{{-webkit-text-size-adjust:100%}}
body{{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",sans-serif}}
#sitenav{{position:sticky;top:0;z-index:9999;display:flex;flex-wrap:nowrap;align-items:center;gap:6px;height:44px;box-sizing:border-box;padding:0 12px;overflow-x:auto;scrollbar-width:none;background:rgba(15,23,42,.96);backdrop-filter:blur(4px);border-bottom:1px solid #334155;font:600 13px/1.2 system-ui,-apple-system,Segoe UI,sans-serif}}
#sitenav a{{color:#e2e8f0;text-decoration:none;white-space:nowrap;flex:0 0 auto;padding:5px 12px;border-radius:999px;border:1px solid #475569}}
#sitenav a:hover{{background:#1e293b}}
#sitenav a.active{{background:#e2e8f0;color:#0f172a;border-color:#e2e8f0}}
main{{max-width:1120px;margin:0 auto;padding:16px 16px 48px}}
h1{{font-size:24px;margin:8px 0 6px}}
h2{{font-size:17px;margin:22px 0 10px}}
.banner{{background:#7c2d12;color:#fff;font-weight:750;letter-spacing:.03em;padding:10px 12px;border-radius:10px;margin:8px 0}}
.note{{background:var(--amber-bg);border:1px solid #f0d48a;color:#7c4a12;border-radius:10px;padding:10px 12px;margin:8px 0 12px}}
.stale{{background:#fee2e2;border:1px solid #fecaca;color:#991b1b;border-radius:10px;padding:10px 12px}}
.sub{{color:var(--text-2);margin:0 0 12px}}
.kpis{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px}}
.kpi{{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:12px}}
.kpi .l{{display:block;font-size:11px;letter-spacing:.05em;text-transform:uppercase;color:var(--text-3);font-weight:650}}
.kpi .v{{display:block;font-size:24px;font-weight:700;margin-top:4px}}
.kpi .s{{display:block;font-size:12px;color:var(--text-2);margin-top:3px}}
.card{{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:12px;margin:10px 0}}
.chart{{display:block;width:100%;height:auto}}
.legend{{font-size:12px;color:var(--text-2);margin:6px 0 0}}
.legend .k{{display:inline-block;width:14px;height:8px;margin:0 4px 0 10px;vertical-align:middle;border-radius:2px}}
.legend .k.y{{background:#0f1c30;margin-left:0}}
.legend .k.fv{{background:#2f5d9e}}
.legend .k.b1{{background:#2f5d9e;opacity:.35}}
.legend .k.b2{{background:#2f5d9e;opacity:.15}}
.legend .k.tp{{background:#c4514c}}
.tblwrap{{overflow-x:auto;-webkit-overflow-scrolling:touch;max-width:100%}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}
th,td{{padding:7px 8px;border-bottom:1px solid #e8ecf2;text-align:right;white-space:nowrap}}
th{{font-size:10.5px;letter-spacing:.04em;text-transform:uppercase;color:var(--text-3)}}
th.l,td.l{{text-align:left}}
.secondary{{margin:8px 0 0;font-size:12.5px;color:var(--text-2)}}
.method{{font-size:13px;color:var(--text-2)}}
.method p{{margin:0 0 8px}}
@media (max-width:900px){{.kpis{{grid-template-columns:repeat(2,minmax(0,1fr))}}}}
@media (max-width:420px){{
  .kpis{{grid-template-columns:minmax(0,1fr)}}
  h1{{font-size:20px}}
  .kpi .v{{font-size:22px}}
  main{{padding:12px 12px 40px}}
}}
</style>
</head>
<body>
{NAV}
<main>
<p class="banner">Internal - context only, not a trading signal.</p>
<p class="note">The Phase 1 out-of-sample test (31 Dec 2026) failed its kill gates K3/K6, so the bands carry no tested mean-reversion signal.</p>
{stale_html}
<h1>UST 10Y and Bund 10Y fair value</h1>
<p class="sub">Yield versus fair value with ±1σ / ±2σ bands. OOS month-end origins from 2010-02. Daily yield lines update on each weekday refresh; FV and bands refresh when new driver or curve data arrive. Monthly drivers carry forward. Page built {esc(status.get("built_utc", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")))}.</p>

{tiles("UST 10Y", us_yield, us_yield_asof, "ACM fitted 10Y, continuously compounded", float(us_last.FV), str(us.index[-1].date()), us_gap, band_label(us_g_for_band, float(us_last.sigma)), float(us_last.sigma), [f"Daily ACMY10 close {fmt_pct(us_daily_last)} as of {us_daily_asof}, same continuously compounded convention.", f"FRED DGS10 close {fmt_pct(dgs_last)} as of {dgs_asof}, par-yield convention, not comparable to FV."])}
<div class="card">{us_chart}</div>
<div class="card">{us_dec}</div>
{table_monthly(us)}

{tiles("Bund 10Y", de_yield, de_yield_asof, "recursive ACM fitted 10Y, continuously compounded", float(de_last.FV), str(de.index[-1].date()), de_gap, band_label(de_g_for_band, float(de_last.sigma)), float(de_last.sigma), [f"Bundesbank R10XX close, annual-discrete convention, not comparable to FV: {fmt_pct(de_r10)} as of {de_r10_asof}."])}
<div class="card">{de_chart}</div>
<div class="card">{de_dec}</div>
{table_monthly(de)}

<section class="method card">
<h2>Method note</h2>
<p>Fair value (d) is the ACM expected short-rate path (d) plus a normal term premium (d). The normal term premium is an expanding OLS fit on four drivers: inflation-forecast dispersion, debt/GDP, a supply proxy, and 63-day realised 10Y volatility. Bands (d) are FV ± k·σ, k = 1 and 2, where σ (d) is the sample standard deviation of the previous 60 out-of-sample residuals. US decomposition (d) uses the NY Fed ACM file (revised history, pseudo-real-time). Bund decomposition (d) is our recursive ACM on the Bundesbank Svensson curve (real-time). No driver, window or threshold was changed from the sealed Phase 1 spec. Values marked (d) are derived.</p>
<p>The US decomposition history is revised (pseudo-real-time). ACM term premia: Federal Reserve Bank of New York. GSW curve and DGS10: Federal Reserve Board / FRED. Bund curve and yields: Deutsche Bundesbank. US SPF dispersion: Federal Reserve Bank of Philadelphia. EA SPF and Eurosystem assets: ECB. US debt vintages: ALFRED, Federal Reserve Bank of St. Louis. Debt and GDP: Eurostat. Marketable debt and bill share: US Treasury. These data do not represent official estimates of those institutions. Shown without endorsement.</p>
</section>
</main>
</body>
</html>
"""
    (ROOT / "index.html").write_text(page, encoding="utf-8")
    print("wrote", ROOT / "index.html", "bytes", (ROOT / "index.html").stat().st_size)


if __name__ == "__main__":
    render()
