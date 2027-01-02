#!/usr/bin/env python3
"""Render the public SPX GEX static page from published JSON/CSV tables.

Daily interpretation is 100% deterministic Python from spx_gex_summary.json.
No LLM calls.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def fmt_num(value, digits=2, signed=False):
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "–"
    number = float(value)
    text = f"{abs(number):,.{digits}f}"
    if signed:
        if number > 0:
            return "+" + text
        if number < 0:
            return "−" + text
        return text
    if number < 0:
        return "−" + text
    return text


def fmt_pts(value, digits=2):
    return fmt_num(value, digits=digits)


def fmt_day(iso: str) -> str:
    if not iso:
        return "–"
    day = dt.date.fromisoformat(str(iso)[:10])
    return day.strftime("%a %-d %b %Y") if hasattr(day, "strftime") else str(iso)


def fmt_asof(summary) -> str:
    as_of = summary["as_of"]
    val = as_of.get("val_date", "")
    pull = as_of.get("pull_utc", "")
    bits = []
    if val:
        bits.append(f"session close {fmt_day(val)}")
    if pull:
        try:
            stamp = dt.datetime.fromisoformat(pull.replace("Z", "+00:00"))
            bits.append(stamp.strftime("%d %b %Y %H:%M UTC"))
        except ValueError:
            bits.append(str(pull))
    return " · ".join(bits) if bits else "–"


def cache_buster(summary) -> str:
    pull = summary.get("as_of", {}).get("pull_utc") or ""
    digits = "".join(ch for ch in pull if ch.isdigit())
    if digits:
        return digits[:14]
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d%H%M%S")


def session_ohlc(as_of):
    def pick(name):
        if as_of.get(f"session_{name}") is not None:
            return float(as_of[f"session_{name}"])
        key = f"fri_18dec_{name}"
        if as_of.get(key) is not None:
            return float(as_of[key])
        return None

    return {name: pick(name) for name in ("open", "high", "low", "close")}


def flip_value(summary, *keys):
    flips = summary.get("flips") or {}
    for key in keys:
        node = flips.get(key) or {}
        value = node.get("primary_flip")
        if value is not None:
            return float(value)
    return None


def gex_bucket(summary, *keys):
    buckets = summary.get("spot_gex") or {}
    for key in keys:
        if key in buckets:
            return buckets[key]
    return {}


def implied(summary):
    return summary.get("horizon_implied_ranges") or summary.get("dec31_implied_ranges") or {}


def next_expiry_date(summary, expiry_rows):
    as_of = summary.get("as_of") or {}
    if as_of.get("next_expiry"):
        return str(as_of["next_expiry"])
    if expiry_rows:
        return str(expiry_rows[0].get("expiry_date") or "")
    return ""


def next_expiry_label(expiry_date, val_date=None):
    if not expiry_date:
        return "Next expiry"
    if val_date:
        try:
            dte = (
                dt.date.fromisoformat(str(expiry_date)[:10])
                - dt.date.fromisoformat(str(val_date)[:10])
            ).days
        except ValueError:
            dte = None
        if dte == 0:
            return f"0DTE ({expiry_date})"
    return f"Next expiry ({expiry_date})"


def source_sentence_html(summary) -> str:
    as_of = summary.get("as_of") or {}
    options_source = esc(as_of.get("options_source") or "public ^SPX options chain")
    ohlc_source = esc(as_of.get("ohlc_source") or "public ^SPX daily OHLC")
    return (
        f"{options_source} (all listed expirations), {ohlc_source}, "
        "and FRED <code>DTB3</code> as the risk-free rate. "
        "Dividend yield is an explicit 1.25% assumption."
    )


def coverage_counts(summary, expiry_rows):
    counts = summary.get("counts") or {}
    nonzero = counts.get("contracts_nonzero_oi")
    unsolved = counts.get("iv_unsolved_skipped")
    solved = counts.get("contracts_solved")
    if solved is None:
        solved = ((summary.get("spot_gex") or {}).get("all_expiry") or {}).get("contracts")
    if solved is None and nonzero is not None and unsolved is not None:
        solved = int(nonzero) - int(unsolved)
    if unsolved is None and nonzero is not None and solved is not None:
        unsolved = int(nonzero) - int(solved)
    fetched = counts.get("expirations_fetched")
    if fetched is None:
        fetched = counts.get("expirations_total")
    active = counts.get("expirations_nonzero_oi")
    if active is None:
        active = len(expiry_rows)
    return {
        "solved": solved,
        "nonzero": nonzero,
        "unsolved": unsolved,
        "fetched": fetched,
        "active": active,
    }


def d_mark():
    return ' <span class="d">(d)</span>'


def load_csv(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def fnum(row, key):
    try:
        return float(row[key])
    except (KeyError, TypeError, ValueError):
        return None


def near_call_walls(summary, spot, n=2):
    rows = list(summary.get("top_call_walls_near_net") or [])
    picked = [r for r in rows if float(r["strike"]) > spot][:n]
    if len(picked) < n:
        for row in summary.get("top_call_walls_above_spot") or []:
            strike = float(row["strike"])
            if strike > spot and all(abs(strike - float(p["strike"])) > 1 for p in picked):
                picked.append(row)
            if len(picked) >= n:
                break
    return picked[:n]


def near_put_walls(summary, spot, n=3):
    picked = []
    for row in summary.get("top_put_walls_by_net_gex") or []:
        strike = float(row["strike"])
        if strike < spot:
            picked.append(row)
        if len(picked) >= n:
            break
    return picked[:n]


def classify_regime(spot, flip, net_gex_b):
    if spot is None or flip is None or net_gex_b is None:
        return "Near Flip", "amber", "Regime could not be classified from the published snapshot."
    dist_pct = abs(spot - flip) / spot * 100.0
    if dist_pct <= 0.75:
        return (
            "Near Flip",
            "amber",
            f"Spot is {fmt_pts(spot)} versus the all-expiry gamma flip (d) at {fmt_pts(flip)} "
            f"({dist_pct:.2f}% away). Dealer hedging can switch quickly around this pivot.",
        )
    if spot > flip and net_gex_b > 0:
        return (
            "Long Gamma",
            "green",
            f"Spot {fmt_pts(spot)} sits above the all-expiry flip (d) {fmt_pts(flip)} with "
            f"positive ≤90DTE net GEX (d) of {fmt_num(net_gex_b, 2, signed=True)}B per 1% move. "
            "The OI proxy implies dealers tend to fade extensions while this cushion holds.",
        )
    return (
        "Short Gamma",
        "red",
        f"Spot {fmt_pts(spot)} is on the short-gamma side of the all-expiry flip (d) {fmt_pts(flip)} "
        f"and/or ≤90DTE net GEX (d) is {fmt_num(net_gex_b, 2, signed=True)}B per 1% move. "
        "The OI proxy implies hedging can amplify directional moves.",
    )


def interpretation_bullets(summary, strike_rows, expiry_rows):
    as_of = summary["as_of"]
    spot = float(as_of["spot"])
    flip = flip_value(summary, "all_expiry")
    flip_90 = flip_value(summary, "le_90dte")
    flip_0 = flip_value(summary, "next_expiry", "mon_0dte")
    net_90 = float(gex_bucket(summary, "le_90dte").get("net_gex_b") or 0.0)
    net_all = float(gex_bucket(summary, "all_expiry").get("net_gex_b") or 0.0)
    net_post = float(gex_bucket(summary, "post_dec31").get("net_gex_b") or 0.0)
    calls = near_call_walls(summary, spot, 2)
    puts = near_put_walls(summary, spot, 3)
    ranges = implied(summary)
    horizon = ranges.get("expiry") or as_of.get("horizon_expiry") or as_of.get("year_end") or ""
    if not horizon and as_of.get("val_date"):
        horizon = f"{str(as_of['val_date'])[:4]}-12-31"

    if len(calls) >= 2:
        c1, c2 = calls[0], calls[1]
        upside = (
            f"Upside cap: the #1 near-spot call wall is {fmt_pts(c1['strike'], 0)} "
            f"(net GEX (d) {fmt_num(c1['net_gex_m'], 0, signed=True)}M) and the #2 call wall is "
            f"{fmt_pts(c2['strike'], 0)} (net GEX (d) {fmt_num(c2['net_gex_m'], 0, signed=True)}M). "
            "A long-gamma tape typically stalls into those strikes unless the walls roll off."
        )
    elif len(calls) == 1:
        c1 = calls[0]
        upside = (
            f"Upside cap: the leading near-spot call wall is {fmt_pts(c1['strike'], 0)} "
            f"(net GEX (d) {fmt_num(c1['net_gex_m'], 0, signed=True)}M)."
        )
    else:
        upside = "Upside cap: no near-spot call wall stood out in the published strike table."

    put_bits = []
    if flip is not None:
        put_bits.append(f"all-expiry flip (d) {fmt_pts(flip)}")
    if flip_90 is not None:
        put_bits.append(f"≤90DTE flip (d) {fmt_pts(flip_90)}")
    if puts:
        shelves = ", ".join(
            f"{fmt_pts(p['strike'], 0)} (net (d) {fmt_num(p['net_gex_m'], 0, signed=True)}M)" for p in puts
        )
        put_bits.append(f"put shelves at {shelves}")
    downside = (
        "Downside pivot: "
        + ("; ".join(put_bits) if put_bits else "flip and put-shelf levels were unavailable")
        + ". A break of the flip with fading positive GEX is the usual hand-off from pinning to trend."
    )

    next_exp = as_of.get("next_expiry")
    if not next_exp and expiry_rows:
        next_exp = expiry_rows[0].get("expiry_date")
    next_label = next_expiry_label(next_exp, as_of.get("val_date"))
    next_row = next((r for r in expiry_rows if r.get("expiry_date") == next_exp), None)
    later = [r for r in expiry_rows if next_exp and r.get("expiry_date") > next_exp][:3]
    opex = None
    for row in expiry_rows:
        day = row.get("expiry_date") or ""
        if day.endswith("-15") or day[8:10] in {"15", "16", "17", "18", "19", "20", "21"}:
            if next_exp and day > next_exp:
                opex = row
                break
    cushion = (
        f"Expiry cushion: ≤90DTE net GEX (d) is {fmt_num(net_90, 2, signed=True)}B versus "
        f"{fmt_num(net_all, 2, signed=True)}B all-expiry (d) and {fmt_num(net_post, 2, signed=True)}B after year-end (d). "
    )
    if next_row:
        cushion += (
            f"The {next_label} carries {fmt_num(fnum(next_row, 'net_gex_m') / 1000.0, 2, signed=True)}B (d) "
            f"({int(float(next_row.get('dte_cal') or 0))} calendar days). "
        )
    if flip_0 is not None:
        cushion += (
            f"That {next_label} flip (d) sits at {fmt_pts(flip_0)}. "
        )
    if opex:
        cushion += (
            f"Upcoming OPEX {opex['expiry_date']} still holds "
            f"{fmt_num(fnum(opex, 'net_gex_m') / 1000.0, 2, signed=True)}B (d); "
            "as those contracts expire, the pin can decay even if spot is unchanged."
        )
    elif later:
        cushion += (
            "Later expiries "
            + ", ".join(r["expiry_date"] for r in later)
            + " are the next roll-off checkpoints."
        )

    band = (ranges.get("skew_adjusted_rn") or {}).get("50%") or (ranges.get("normal_symmetric") or {}).get("50%")
    straddle = ranges.get("atm_straddle")
    iv = ranges.get("iv_atm_avg")
    sigma = ranges.get("one_sigma_pts")
    if band and straddle is not None and iv is not None and sigma is not None:
        implied_txt = (
            f"Implied range (d): the {fmt_day(horizon) if horizon else 'horizon'} ATM straddle is {fmt_pts(straddle)} "
            f"with ATM IV {iv * 100:.1f}% (d) and a 1-sigma move of ±{fmt_pts(sigma, 0)} points (d). "
            f"The skew-adjusted 50% risk-neutral band is {fmt_pts(band['low'])}–{fmt_pts(band['high'])} (d)."
        )
    else:
        implied_txt = "Implied range: the published snapshot did not include a complete ATM straddle block."

    return [upside, downside, cushion.strip(), implied_txt]


def levels_table_rows(summary, strike_rows, expiry_rows=None):
    as_of = summary["as_of"]
    spot = float(as_of["spot"])
    next_label = next_expiry_label(
        next_expiry_date(summary, expiry_rows or []),
        as_of.get("val_date"),
    )
    wanted = []

    def add(strike, role):
        if strike is None:
            return
        strike = float(strike)
        if any(abs(strike - s) < 0.1 for s, _ in wanted):
            return
        wanted.append((strike, role))

    for i, row in enumerate(near_call_walls(summary, spot, 2), start=1):
        add(row["strike"], f"#{i} Call Wall")
    add(spot, "SPX Spot")
    add(flip_value(summary, "all_expiry"), "All-Expiry Flip (d)")
    add(flip_value(summary, "le_90dte"), "≤90DTE Flip (d)")
    add(flip_value(summary, "next_expiry", "mon_0dte"), f"{next_label} Flip (d)")
    for i, row in enumerate(near_put_walls(summary, spot, 3), start=1):
        add(row["strike"], "Vol Trigger / Put Wall" if i == 1 else f"Put Shelf #{i}")

    by_strike = {}
    for row in strike_rows:
        by_strike[round(float(row["strike"]), 4)] = row

    def lookup(strike):
        key = round(float(strike), 4)
        if key in by_strike:
            return by_strike[key]
        # Nearest listed strike for interpolated flip levels.
        nearest = min(by_strike, key=lambda k: abs(k - strike))
        return by_strike[nearest]

    out = []
    for strike, role in sorted(wanted, key=lambda x: -x[0]):
        src = lookup(strike)
        listed = float(src["strike"])
        note = role if abs(listed - strike) < 0.6 else f"{role} (nearest listed {fmt_pts(listed, 0)})"
        out.append(
            {
                "level": strike,
                "role": note,
                "call_gex_m": fnum(src, "call_gex_m"),
                "put_gex_m": fnum(src, "put_gex_m"),
                "net_gex_m": fnum(src, "net_gex_m"),
                "call_oi": fnum(src, "call_oi"),
                "put_oi": fnum(src, "put_oi"),
            }
        )
    return out


def render_html(summary, strike_rows, expiry_rows) -> str:
    as_of = summary["as_of"]
    spot = float(as_of["spot"])
    ohlc = session_ohlc(as_of)
    flip_all = flip_value(summary, "all_expiry")
    flip_90 = flip_value(summary, "le_90dte")
    flip_0 = flip_value(summary, "next_expiry", "mon_0dte")
    net_90 = gex_bucket(summary, "le_90dte").get("net_gex_b")
    net_all = gex_bucket(summary, "all_expiry").get("net_gex_b")
    net_post = gex_bucket(summary, "post_dec31").get("net_gex_b")
    ranges = implied(summary)
    iv = ranges.get("iv_atm_avg")
    sigma = ranges.get("one_sigma_pts")
    band50 = (ranges.get("skew_adjusted_rn") or {}).get("50%") or (ranges.get("normal_symmetric") or {}).get("50%")
    regime, tone, regime_text = classify_regime(spot, flip_all, net_90)
    bullets = interpretation_bullets(summary, strike_rows, expiry_rows)
    v = cache_buster(summary)
    asof_txt = fmt_asof(summary)
    horizon = ranges.get("expiry") or as_of.get("horizon_expiry") or as_of.get("year_end") or ""
    if not horizon and as_of.get("val_date"):
        horizon = f"{str(as_of['val_date'])[:4]}-12-31"
    counts = summary.get("counts") or {}
    coverage = coverage_counts(summary, expiry_rows)
    next_exp = next_expiry_date(summary, expiry_rows)
    next_label = next_expiry_label(next_exp, as_of.get("val_date"))

    kpi_flip_sub = []
    if flip_90 is not None:
        kpi_flip_sub.append(f"≤90DTE {fmt_pts(flip_90)} (d)")
    if flip_0 is not None:
        kpi_flip_sub.append(f"{next_label} {fmt_pts(flip_0)} (d)")
    kpi_gex_sub = []
    if net_all is not None:
        kpi_gex_sub.append(f"All-exp {fmt_num(net_all, 2, signed=True)}B (d)")
    if net_post is not None:
        kpi_gex_sub.append(f"Post-EOY {fmt_num(net_post, 2, signed=True)}B (d)")
    kpi_iv_sub = []
    if iv is not None:
        kpi_iv_sub.append(f"ATM IV {iv * 100:.1f}% (d)")
    if band50:
        kpi_iv_sub.append(
            f"50% band {fmt_pts(band50['low'], 0)}–{fmt_pts(band50['high'], 0)} (d)"
        )

    levels = levels_table_rows(summary, strike_rows, expiry_rows)
    level_rows_html = "\n".join(
        "<tr>"
        f"<td class='l'>{esc(fmt_pts(row['level']))}</td>"
        f"<td class='l'>{esc(row['role'])}</td>"
        f"<td>{esc(fmt_num(row['call_gex_m'], 0, signed=True))}</td>"
        f"<td>{esc(fmt_num(row['put_gex_m'], 0, signed=True))}</td>"
        f"<td>{esc(fmt_num(row['net_gex_m'], 0, signed=True))}</td>"
        f"<td>{esc(fmt_num(row['call_oi'], 0))}</td>"
        f"<td>{esc(fmt_num(row['put_oi'], 0))}</td>"
        "</tr>"
        for row in levels
    )

    expiry_html = "\n".join(
        "<tr>"
        f"<td class='l'>{esc(row.get('expiry_date'))}</td>"
        f"<td>{esc(row.get('dte_cal'))}</td>"
        f"<td>{esc(fmt_num(fnum(row, 'call_gex_m') / 1000.0, 2, signed=True))}</td>"
        f"<td>{esc(fmt_num(fnum(row, 'put_gex_m') / 1000.0, 2, signed=True))}</td>"
        f"<td>{esc(fmt_num(fnum(row, 'net_gex_m') / 1000.0, 2, signed=True))}</td>"
        f"<td>{esc(fmt_num(fnum(row, 'total_oi'), 0))}</td>"
        f"<td>{esc(row.get('contracts'))}</td>"
        "</tr>"
        for row in expiry_rows
    )

    bullets_html = "\n".join(f"<li>{esc(text)}</li>" for text in bullets)
    session_line = ""
    if ohlc["low"] is not None and ohlc["high"] is not None:
        session_line = f"Session range {fmt_pts(ohlc['low'])} – {fmt_pts(ohlc['high'])}"

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SPX Dealer GEX · public options snapshot</title>
<meta name="color-scheme" content="light dark">
<meta name="description" content="Public-data SPX dealer gamma exposure map from public SPX options and FRED DTB3. Research only.">
<style>
:root{{
  --bg:#f5f7fa; --surface:#ffffff; --surface-2:#f9fafc; --border:#e2e7ee; --border-strong:#cfd7e2;
  --text:#0f1c30; --text-2:#56657c; --text-3:#8391a6; --grid:#e8ecf2;
  --navy:#14305a; --navy-ink:#ffffff; --accent:#2f5d9e;
  --green:#2e8b5a; --green-bg:#e7f4ec; --red:#c4514c; --red-bg:#fbebea; --amber:#a9741a; --amber-bg:#fdf2d9; --neutral-bg:#eef1f5;
  --shadow:0 1px 2px rgba(15,28,48,.04);
  --font:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
}}
html[data-theme="dark"]{{
  --bg:#0a111e; --surface:#111a2b; --surface-2:#0e1626; --border:#223149; --border-strong:#2f4262;
  --text:#e5ebf4; --text-2:#9aabc3; --text-3:#6f819b; --grid:#1d2a40;
  --navy:#3d6cb3; --navy-ink:#ffffff; --accent:#7ba5e6;
  --green:#4cc08a; --green-bg:#12301f; --red:#ec7b76; --red-bg:#3a1a1a; --amber:#e3b25a; --amber-bg:#33280f; --neutral-bg:#18233a;
  --shadow:none;
}}
*{{box-sizing:border-box}}
html{{-webkit-text-size-adjust:100%;scroll-padding-top:84px}}
body{{margin:0;background:var(--bg);color:var(--text);font-family:var(--font);font-size:14px;line-height:1.5;font-variant-numeric:tabular-nums;-webkit-font-smoothing:antialiased}}
.wrap{{max-width:1180px;margin:0 auto;padding:0 28px}}
header.top{{position:sticky;top:44px;z-index:20;background:var(--surface);border-bottom:1px solid var(--border)}}
.top-inner{{display:flex;align-items:center;gap:20px;padding:14px 28px;max-width:1180px;margin:0 auto;flex-wrap:wrap}}
.brand{{flex:1 1 260px;min-width:200px}}
.brand h1{{margin:0;font-size:22px;font-weight:650;letter-spacing:-.01em}}
.brand .sub{{color:var(--text-2);font-size:12.5px;margin-top:2px}}
.meta{{display:flex;align-items:center;gap:18px;flex-wrap:wrap;color:var(--text-2);font-size:12.5px}}
.meta .lbl{{display:block;font-size:10.5px;letter-spacing:.06em;text-transform:uppercase;color:var(--text-3)}}
.meta .val{{color:var(--text);font-weight:550}}
.btn-ghost{{background:transparent;border:1px solid var(--border-strong);color:var(--text);border-radius:8px;padding:6px 10px;font:inherit;font-size:12.5px;cursor:pointer;margin-left:auto}}
.btn-ghost:hover{{background:var(--surface-2)}}
.back{{display:inline-block;margin:16px 0 0;color:var(--accent);font-weight:600;text-decoration:none}}
.back:hover{{text-decoration:underline}}
main{{padding:8px 0 48px}}
.sec-head{{display:flex;align-items:baseline;justify-content:space-between;gap:12px;margin:28px 0 12px;flex-wrap:wrap}}
.sec-head h2{{margin:0;font-size:16px;font-weight:650;letter-spacing:-.01em}}
.sec-head .hint{{color:var(--text-3);font-size:12px}}
.card{{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:18px 20px;box-shadow:var(--shadow)}}
.kpis{{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:12px}}
.kpi{{background:var(--surface);border:1px solid var(--border);border-radius:12px;padding:14px 16px;box-shadow:var(--shadow)}}
.kpi .l{{display:block;font-size:10.5px;letter-spacing:.05em;text-transform:uppercase;color:var(--text-3);font-weight:600}}
.kpi .v{{display:block;font-size:26px;font-weight:650;margin-top:4px;letter-spacing:-.02em}}
.kpi .s{{display:block;font-size:12px;color:var(--text-2);margin-top:4px;line-height:1.4}}
.callout{{border-radius:12px;padding:14px 16px;border:1px solid var(--border);margin:0 0 12px}}
.callout.green{{background:var(--green-bg);border-color:transparent;color:var(--text)}}
.callout.amber{{background:var(--amber-bg);border-color:transparent}}
.callout.red{{background:var(--red-bg);border-color:transparent}}
.callout b{{display:block;font-size:15px;margin-bottom:4px}}
.callout.green b{{color:var(--green)}} .callout.amber b{{color:var(--amber)}} .callout.red b{{color:var(--red)}}
.bullets{{margin:0;padding-left:18px}}
.bullets li{{margin:0 0 8px;line-height:1.55}}
.charts{{display:grid;grid-template-columns:minmax(0,1fr);gap:16px}}
.chart-card img{{display:block;width:100%;height:auto;border-radius:8px;border:1px solid var(--border);background:#fff}}
.cap{{font-size:12px;color:var(--text-2);margin:8px 0 0}}
.seg{{display:inline-flex;border:1px solid var(--border-strong);border-radius:8px;overflow:hidden;background:var(--surface)}}
.seg button{{background:transparent;border:0;padding:7px 13px;font:inherit;font-size:12.5px;color:var(--text-2);font-weight:550;border-right:1px solid var(--border);cursor:pointer}}
.seg button:last-child{{border-right:0}}
.seg button.active{{background:var(--navy);color:var(--navy-ink)}}
.tblwrap{{overflow-x:auto;-webkit-overflow-scrolling:touch}}
table{{width:100%;border-collapse:collapse;font-size:12.5px}}
th,td{{padding:8px 10px;border-bottom:1px solid var(--grid);text-align:right;white-space:nowrap}}
th{{font-size:10.5px;letter-spacing:.05em;text-transform:uppercase;color:var(--text-3);font-weight:600;border-bottom:1px solid var(--border-strong)}}
th.l,td.l{{text-align:left}}
.hidden{{display:none}}
.caveat{{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:16px 20px;box-shadow:var(--shadow)}}
.caveat h2{{margin:0 0 8px;font-size:15px}}
.caveat ul{{margin:0;padding:0 0 0 18px}}
.caveat li{{margin:0 0 6px;font-size:12.5px;line-height:1.5}}
.fine{{margin:10px 0 0;font-size:11.5px;color:var(--text-3)}}
.d{{font-size:11px;font-weight:650;color:var(--text-3);margin-left:2px}}
.legend-d{{margin:10px 0 0;font-size:12px;color:var(--text-2)}}
@media (max-width:900px){{
  .kpis{{grid-template-columns:repeat(2,minmax(0,1fr))}}
  .wrap,.top-inner{{padding-left:16px;padding-right:16px}}
}}
@media (max-width:560px){{
  .kpis{{grid-template-columns:minmax(0,1fr)}}
  .kpi .v{{font-size:22px}}
  .brand h1{{font-size:19px}}
  header.top{{position:static}}
  .top-inner{{padding:10px 16px;gap:10px}}
  .brand .sub{{display:none}}
  .meta{{gap:10px;width:100%}}
  .btn-ghost{{margin-left:0}}
}}
</style>
<style>#sitenav{{position:sticky;top:0;z-index:9999;display:flex;flex-wrap:nowrap;align-items:center;gap:6px;height:44px;box-sizing:border-box;padding:0 12px;overflow-x:auto;scrollbar-width:none;background:rgba(15,23,42,.96);backdrop-filter:blur(4px);border-bottom:1px solid #334155;font:600 13px/1.2 system-ui,-apple-system,Segoe UI,sans-serif}}#sitenav a{{color:#e2e8f0;text-decoration:none;white-space:nowrap;flex:0 0 auto;padding:5px 12px;border-radius:999px;border:1px solid #475569}}#sitenav a:hover{{background:#1e293b}}#sitenav a.active{{background:#e2e8f0;color:#0f172a;border-color:#e2e8f0}}</style>
</head>
<body>
<nav id="sitenav" aria-label="Pages"><a href="/inflation-nowcast/">Nowcasts</a><a href="/inflation-nowcast/staff/">Staff</a><a href="/inflation-nowcast/staff-fed/">Fed</a><a href="/inflation-nowcast/staff-ecb/">ECB</a><a href="/inflation-nowcast/staff-snb/">SNB</a><a href="/inflation-nowcast/consumer-health/">Consumer Health</a><a href="/inflation-nowcast/ai-token/">AI / Token</a><a href="/inflation-nowcast/fear-greed/">Fear &amp; Greed</a><a href="/inflation-nowcast/labour/">Labour</a><a href="/inflation-nowcast/spx-gex/" class="active" aria-current="page">SPX GEX</a><a href="/inflation-nowcast/fx-1m/">FX 1M Setup</a><a href="/inflation-nowcast/fair-value/">Fair Value</a><a href="/inflation-nowcast/cb-diffusion/">CB Diffusion</a></nav>
<header class="top">
  <div class="top-inner">
    <div class="brand">
      <h1>SPX Dealer GEX</h1>
      <div class="sub">Public-data gamma exposure, flip levels, and expiry roll-off · research only</div>
    </div>
    <div class="meta">
      <div><span class="lbl">As of</span><span class="val">{esc(asof_txt)}</span></div>
      <div><span class="lbl">Valuation date</span><span class="val">{esc(as_of.get("val_date"))}</span></div>
    </div>
    <button class="btn-ghost" id="themeBtn" type="button" aria-label="Toggle dark mode">◐ Theme</button>
  </div>
</header>
<main class="wrap">
  <a class="back" href="../index.html">&larr; Back to the main hub</a>

  <div class="sec-head"><h2>Regime Overview</h2><span class="hint">{esc(session_line)}</span></div>
  <div class="kpis">
    <div class="kpi"><span class="l">SPX Spot</span><span class="v">{esc(fmt_pts(spot))}</span><span class="s">{esc(fmt_day(as_of.get("val_date")))} close</span></div>
    <div class="kpi"><span class="l">All-Expiry Flip</span><span class="v">{esc(fmt_pts(flip_all) if flip_all is not None else "–")}{d_mark()}</span><span class="s">{esc(" · ".join(kpi_flip_sub) or "–")}</span></div>
    <div class="kpi"><span class="l">Net GEX / 1% (≤90DTE)</span><span class="v">{esc(fmt_num(net_90, 2, signed=True))}B{d_mark()}</span><span class="s">{esc(" · ".join(kpi_gex_sub) or "–")}</span></div>
    <div class="kpi"><span class="l">Implied 1-Sigma Move</span><span class="v">±{esc(fmt_pts(sigma, 0) if sigma is not None else "–")}{d_mark()}</span><span class="s">{esc(" · ".join(kpi_iv_sub) or "–")}</span></div>
  </div>
  <p class="legend-d">(d) = derived from public option chain</p>

  <div class="sec-head"><h2>Daily Interpretation</h2><span class="hint">Deterministic rules from the published summary · no model text generation</span></div>
  <div class="card">
    <div class="callout {esc(tone)}"><b>{esc(regime)}</b> {esc(regime_text)}</div>
    <ul class="bullets">
      {bullets_html}
    </ul>
  </div>

  <div class="sec-head"><h2>Charts</h2><span class="hint">PNG snapshots · cache-busted with the build timestamp</span></div>
  <div class="charts">
    <div class="card chart-card">
      <a href="spx_gex_levels_map.png?v={esc(v)}" target="_blank" rel="noopener">
        <img src="spx_gex_levels_map.png?v={esc(v)}" alt="SPX dealer GEX levels map with call walls, put shelves, gamma flip, and implied ranges" width="1840" height="2208">
      </a>
      <p class="cap">Levels map: spot, session range, gamma flips, call walls, put shelves, and the horizon implied-range bands. Tap the chart to open the full-size image.</p>
    </div>
    <div class="card chart-card">
      <a href="spx_gex_profile_and_expiry.png?v={esc(v)}" target="_blank" rel="noopener">
        <img src="spx_gex_profile_and_expiry.png?v={esc(v)}" alt="SPX net dealer GEX profile across spot and net GEX by expiration" width="1950" height="1710" loading="lazy">
      </a>
      <p class="cap">Gamma profile across spot and net GEX by expiration, including the next-expiry and year-end roll-off curves. Tap the chart to open the full-size image.</p>
    </div>
  </div>

  <div class="sec-head">
    <h2>Tables</h2>
    <div class="seg" role="tablist" aria-label="GEX tables">
      <button type="button" class="active" data-tab="levels" role="tab" aria-selected="true">Levels to Watch</button>
      <button type="button" data-tab="expiry" role="tab" aria-selected="false">Expiry Roll-Off</button>
    </div>
  </div>
  <div class="card">
    <div id="tab-levels" class="tblwrap">
      <table>
        <thead><tr><th class="l">Level</th><th class="l">Role</th><th>Call GEX $M (d)</th><th>Put GEX $M (d)</th><th>Net GEX $M (d)</th><th>Call OI</th><th>Put OI</th></tr></thead>
        <tbody>
          {level_rows_html}
        </tbody>
      </table>
      <p class="cap">Strike GEX is the published all-expiry aggregate. Flip levels that fall between listed strikes show the nearest listed strike’s GEX.</p>
    </div>
    <div id="tab-expiry" class="tblwrap hidden">
      <table>
        <thead><tr><th class="l">Expiry</th><th>DTE</th><th>Call GEX $B (d)</th><th>Put GEX $B (d)</th><th>Net GEX $B (d)</th><th>Total OI</th><th>Contracts</th></tr></thead>
        <tbody>
          {expiry_html}
        </tbody>
      </table>
      <p class="cap">Net GEX by expiration in USD billions per 1% SPX move. Large quarterly expiries can include multi-leg institutional open interest.</p>
    </div>
  </div>

  <div class="sec-head"><h2>Methodology &amp; Public-Data Caveats</h2></div>
  <footer class="caveat">
    <ul>
      <li><b>Sources.</b> {source_sentence_html(summary)}</li>
      <li><b>Gamma and GEX.</b> Implied volatility is solved with Black-Scholes (mid when both sides quote, otherwise last price). European contracts whose stale in-the-money last price violates intrinsic use same-expiry, same-strike put-call parity IV. Dealer GEX is the standard open-interest sign proxy: calls positive, puts negative, dollars per 1% SPX move.</li>
      <li><b>OI-proxy limits.</b> Open interest does not identify the dealer versus customer side. Multi-leg institutional spreads can place large call and put open interest on the same far strikes, so naive signs can inflate gross and net GEX. Treat walls as a public-data map, not a positioning tape.</li>
      <li><b>Flips and ranges.</b> The gamma flip is the sticky-strike spot where net GEX crosses zero. Implied ranges use the horizon expiry ATM straddle, ATM IV, and a skew-adjusted risk-neutral band from the OTM smile. Horizon for this snapshot: {esc(horizon or "n/a")}.</li>
      <li><b>Automation.</b> A weekday GitHub Actions job runs after the US cash close, rebuilds the published files in this folder, and commits only when <code>spx-gex/</code> changed. Research output, not investment advice.</li>
      <li><b>Coverage.</b> This snapshot solved {esc(fmt_num(coverage["solved"], 0))} of {esc(fmt_num(coverage["nonzero"], 0))} non-zero-OI contracts ({esc(fmt_num(coverage["unsolved"], 0))} unsolved) across {esc(fmt_num(coverage["fetched"], 0))} expirations fetched ({esc(fmt_num(coverage["active"], 0))} with non-zero OI). Unsolved contracts are skipped.</li>
    </ul>
    <p class="fine">(d) = derived from public option chain. Published files: spx_gex_summary.json, spx_gex_by_strike.csv, spx_gex_by_expiry.csv, and the two PNG charts. Large contract-level intermediates are not stored in the repository.</p>
  </footer>
</main>
<script>
(function(){{
  var root=document.documentElement;
  var btn=document.getElementById('themeBtn');
  try{{
    var saved=localStorage.getItem('nowcast-theme');
    if(saved) root.setAttribute('data-theme', saved);
  }}catch(e){{}}
  btn.addEventListener('click', function(){{
    var next=root.getAttribute('data-theme')==='dark'?'light':'dark';
    root.setAttribute('data-theme', next);
    try{{localStorage.setItem('nowcast-theme', next)}}catch(e){{}}
  }});
  document.querySelectorAll('.seg button').forEach(function(b){{
    b.addEventListener('click', function(){{
      document.querySelectorAll('.seg button').forEach(function(x){{
        x.classList.toggle('active', x===b);
        x.setAttribute('aria-selected', x===b ? 'true' : 'false');
      }});
      document.getElementById('tab-levels').classList.toggle('hidden', b.dataset.tab!=='levels');
      document.getElementById('tab-expiry').classList.toggle('hidden', b.dataset.tab!=='expiry');
    }});
  }});
}})();
</script>
</body>
</html>
"""


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Render spx-gex/index.html from published tables")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "spx-gex"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    summary = json.loads((out_dir / "spx_gex_summary.json").read_text(encoding="utf-8"))
    strike_rows = load_csv(out_dir / "spx_gex_by_strike.csv")
    expiry_rows = load_csv(out_dir / "spx_gex_by_expiry.csv")
    html_text = render_html(summary, strike_rows, expiry_rows)
    path = out_dir / "index.html"
    path.write_text(html_text, encoding="utf-8")
    print(f"Wrote {path} ({path.stat().st_size} bytes)")
    return path


if __name__ == "__main__":
    main()
