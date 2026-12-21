#!/usr/bin/env python3
"""Generate the two published SPX GEX PNG charts."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
    }
)


def file_info(path: Path):
    data = path.read_bytes()
    with Image.open(path) as im:
        width, height = im.size
    return {
        "path": str(path),
        "bytes": len(data),
        "width": width,
        "height": height,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def session_field(as_of, name):
    if f"session_{name}" in as_of:
        return float(as_of[f"session_{name}"])
    key = f"fri_18dec_{name}"
    if key in as_of:
        return float(as_of[key])
    return float(as_of["spot"])


def flip_of(summary, *keys):
    flips = summary.get("flips") or {}
    for key in keys:
        node = flips.get(key) or {}
        value = node.get("primary_flip")
        if value is not None:
            return float(value)
    return None


def implied_ranges(summary):
    return summary.get("horizon_implied_ranges") or summary.get("dec31_implied_ranges") or {}


def fmt_gex(val_m):
    if abs(val_m) >= 1000:
        return f"{val_m / 1000:+.2f}B"
    return f"{val_m:+.0f}M"


def fmt_day(iso):
    year, month, day = iso.split("-")
    months = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
    return f"{int(day)} {months[int(month) - 1]} {year}"


def next_expiry_phrase(val_date, next_exp):
    if not next_exp:
        return "Next expiry"
    try:
        dte = (dt.date.fromisoformat(str(next_exp)[:10]) - dt.date.fromisoformat(str(val_date)[:10])).days
    except ValueError:
        dte = None
    if dte == 0:
        return f"0DTE ({next_exp})"
    return f"Next expiry ({next_exp})"


def options_source_label(summary):
    as_of = summary.get("as_of") or {}
    return as_of.get("options_source") or "public ^SPX options"


def repel_y(ys, min_gap, y_lo, y_hi):
    order = np.argsort(ys)
    adj = np.array(ys, dtype=float)[order]
    for _ in range(40):
        moved = False
        for i in range(1, len(adj)):
            if adj[i] - adj[i - 1] < min_gap:
                mid = 0.5 * (adj[i] + adj[i - 1])
                adj[i - 1] = mid - 0.5 * min_gap
                adj[i] = mid + 0.5 * min_gap
                moved = True
        adj = np.clip(adj, y_lo, y_hi)
        if not moved:
            break
    out = np.empty_like(adj)
    out[order] = adj
    return out


def near_call_walls(summary, spot, n=2):
    rows = summary.get("top_call_walls_near_net") or summary.get("top_call_walls_above_spot") or []
    picked = []
    for row in rows:
        strike = float(row["strike"])
        if strike > spot and strike <= spot * 1.06:
            picked.append(row)
        if len(picked) >= n:
            break
    if len(picked) < n:
        extra = summary.get("top_call_walls_above_spot") or []
        for row in extra:
            strike = float(row["strike"])
            if strike > spot and all(abs(strike - float(p["strike"])) > 1 for p in picked):
                picked.append(row)
            if len(picked) >= n:
                break
    return picked[:n]


def near_put_walls(summary, spot, n=3):
    rows = summary.get("top_put_walls_by_net_gex") or []
    picked = []
    for row in rows:
        strike = float(row["strike"])
        if strike < spot and strike >= spot * 0.90:
            picked.append(row)
        if len(picked) >= n:
            break
    return picked[:n]


def make_levels_map(summary, strike_df, out_dir: Path):
    as_of = summary["as_of"]
    spot = float(as_of["spot"])
    sess_hi = session_field(as_of, "high")
    sess_lo = session_field(as_of, "low")
    val_date = as_of["val_date"]
    flip_all = flip_of(summary, "all_expiry")
    flip_90 = flip_of(summary, "le_90dte")
    flip_0dte = flip_of(summary, "next_expiry", "mon_0dte")
    net_all = summary["spot_gex"]["all_expiry"]["net_gex_b"]
    net_90 = summary["spot_gex"]["le_90dte"]["net_gex_b"]
    ranges = implied_ranges(summary)
    skew = ranges.get("skew_adjusted_rn") or ranges.get("normal_symmetric") or {}
    horizon = ranges.get("expiry") or as_of.get("horizon_expiry") or as_of.get("year_end") or val_date
    next_exp = as_of.get("next_expiry") or ""

    y_min = float(np.floor((spot * 0.925) / 10.0) * 10)
    y_max = float(np.ceil((spot * 1.045) / 10.0) * 10)
    if skew:
        y_min = min(y_min, float(skew.get("80%", {}).get("low", y_min)) - 20)
        y_max = max(y_max, float(skew.get("80%", {}).get("high", y_max)) + 20)

    fig, ax = plt.subplots(figsize=(11.5, 13.8), dpi=160)
    fig.patch.set_facecolor("#F8FAFC")
    ax.set_facecolor("#FFFFFF")
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(0.0, 1.0)

    step = 50 if (y_max - y_min) < 1200 else 100
    start = int(np.ceil(y_min / step) * step)
    for y in range(start, int(y_max) + 1, step):
        ax.axhline(y, color="#E2E8F0", lw=0.7, zorder=1)
        ax.text(0.365, y, f"{y:,}", va="center", ha="right", fontsize=10, color="#64748B")

    ax.axhspan(sess_lo, sess_hi, xmin=0.375, xmax=0.985, color="#DBEAFE", alpha=0.45, zorder=1)
    ax.text(
        0.388,
        0.5 * (sess_lo + sess_hi),
        f"{fmt_day(val_date)} Range\n{sess_lo:,.2f} – {sess_hi:,.2f}",
        fontsize=9.3,
        color="#1D4ED8",
        fontweight="bold",
        va="center",
        ha="left",
        bbox=dict(boxstyle="round,pad=0.28", fc="#EFF6FF", ec="#93C5FD", lw=0.8),
        zorder=4,
    )

    one_sigma = ranges.get("one_sigma_pts")
    sigma_txt = f" · 1σ ±{one_sigma:.0f}" if one_sigma is not None else ""
    ax.text(
        0.165,
        y_max - 12,
        f"{fmt_day(horizon)} Implied Ranges\n(Skew-Adj. RN{sigma_txt})",
        ha="center",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", fc="#F1F5F9", ec="#CBD5E1", lw=0.9),
    )

    range_specs = []
    if skew:
        range_specs = [
            ("80%", skew["80%"]["low"], skew["80%"]["high"], 0.055, "#94A3B8", "#F1F5F9"),
            ("70%", skew["70%"]["low"], skew["70%"]["high"], 0.165, "#475569", "#E2E8F0"),
            ("50%", skew["50%"]["low"], skew["50%"]["high"], 0.275, "#0F172A", "#CBD5E1"),
        ]
    for label, lo, hi, x_pos, col, fill in range_specs:
        rect = patches.FancyBboxPatch(
            (x_pos - 0.036, lo),
            0.072,
            hi - lo,
            boxstyle="round,pad=0.002,rounding_size=0.008",
            facecolor=fill,
            edgecolor=col,
            linewidth=1.3,
            alpha=0.85,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(x_pos, hi + 7, f"{hi:,.0f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=col)
        ax.text(x_pos, lo - 8, f"{lo:,.0f}", ha="center", va="top", fontsize=9.5, fontweight="bold", color=col)
        ax.text(x_pos, 0.5 * (lo + hi), f"{label}\nBand", ha="center", va="center", fontsize=9.5, fontweight="bold", color=col)

    ax.axvline(0.375, color="#94A3B8", lw=1.2, zorder=3)

    levels = []
    call_walls = near_call_walls(summary, spot, 2)
    for idx, row in enumerate(reversed(call_walls), start=1):
        strike = float(row["strike"])
        rank = len(call_walls) - idx + 1
        levels.append(
            (
                strike,
                f"{strike:,.0f} · #{rank} Call Wall (Call {fmt_gex(row['call_gex_m'])} | Net {fmt_gex(row['net_gex_m'])})",
                "#047857" if rank == 2 else "#065F46",
                "-",
                2.0 if rank == 2 else 2.6,
                "#ECFDF5" if rank == 2 else "#D1FAE5",
                "#10B981" if rank == 2 else "#059669",
            )
        )

    levels.append((sess_hi, f"{sess_hi:,.2f} · {fmt_day(val_date)} High", "#1D4ED8", ":", 1.3, "#EFF6FF", "#60A5FA"))
    levels.append((spot, f"{spot:,.2f} · SPX SPOT ({fmt_day(val_date)} Close)", "#1E40AF", "-", 2.8, "#DBEAFE", "#2563EB"))

    put_walls = near_put_walls(summary, spot, 4)
    for i, row in enumerate(put_walls):
        strike = float(row["strike"])
        label = "Vol Trigger / Put Wall" if i == 0 else f"Put Wall #{i + 1}"
        levels.append(
            (
                strike,
                f"{strike:,.0f} · {label} (Put {fmt_gex(row['put_gex_m'])} | Net {fmt_gex(row['net_gex_m'])})",
                "#B91C1C",
                "--" if i else "-",
                1.8,
                "#FEF2F2",
                "#EF4444",
            )
        )

    if flip_all is not None:
        flip90_txt = f"≤90DTE: {flip_90:,.0f}" if flip_90 is not None else "≤90DTE: n/a"
        levels.append(
            (
                flip_all,
                f"{flip_all:,.0f} · All-Expiry Gamma Flip ({flip90_txt})",
                "#B45309",
                "--",
                2.4,
                "#FEF3C7",
                "#D97706",
            )
        )
    levels.append((sess_lo, f"{sess_lo:,.2f} · {fmt_day(val_date)} Low", "#1D4ED8", ":", 1.3, "#EFF6FF", "#60A5FA"))
    if flip_0dte is not None:
        nxt = next_expiry_phrase(val_date, next_exp)
        levels.append(
            (
                flip_0dte,
                f"{flip_0dte:,.0f} · {nxt} Flip",
                "#C2410C",
                "-.",
                2.0,
                "#FFEDD5",
                "#EA580C",
            )
        )

    # Keep labels inside the plotted window.
    levels = [lv for lv in levels if y_min <= lv[0] <= y_max]
    ys_exact = [lv[0] for lv in levels]
    ys_label = repel_y(ys_exact, min_gap=max(28.0, (y_max - y_min) / 28.0), y_lo=y_min + 22, y_hi=y_max - 22)

    for (price, text, col, ls, lw, bg, edge), y_lbl in zip(levels, ys_label):
        ax.plot([0.375, 0.545], [price, price], color=col, linestyle=ls, linewidth=lw, zorder=4)
        ax.scatter([0.545], [price], color=col, s=26, zorder=5)
        ax.plot([0.545, 0.578], [price, y_lbl], color=col, linewidth=1.0, alpha=0.8, zorder=3)
        ax.text(
            0.583,
            y_lbl,
            text,
            va="center",
            ha="left",
            fontsize=9.8,
            fontweight="bold" if lw >= 2.2 else "normal",
            color=col,
            bbox=dict(boxstyle="round,pad=0.32", facecolor=bg, edgecolor=edge, linewidth=1.1),
            zorder=6,
        )

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ["top", "right", "bottom", "left"]:
        ax.spines[spine].set_visible(False)

    fig.suptitle(
        f"SPX Dealer GEX & Levels Map  ·  As of {fmt_day(val_date)}",
        fontsize=17,
        fontweight="bold",
        color="#0F172A",
        y=0.974,
    )
    straddle = ranges.get("atm_straddle")
    iv_atm = ranges.get("iv_atm_avg")
    straddle_txt = ""
    if straddle is not None and iv_atm is not None and one_sigma is not None:
        straddle_txt = (
            f"  |  {fmt_day(horizon)} ATM Straddle: USD {straddle:.2f} "
            f"(IV {iv_atm * 100:.1f}%, 1σ ±{one_sigma:.0f})"
        )
    ax.set_title(
        f"Spot: {spot:,.2f} ({fmt_day(val_date)} Close)  |  "
        f"Net GEX/1%: {net_all:+.2f}B All-Exp ({net_90:+.2f}B ≤90 DTE)"
        f"{straddle_txt}",
        fontsize=10.4,
        color="#334155",
        pad=12,
    )

    counts = summary.get("counts") or {}
    pull_utc = as_of.get("pull_utc", "")
    footer = (
        "Far OTM strikes can carry large gross call and put GEX from multi-leg institutional spreads; "
        "the naive OI sign still assigns + to calls and − to puts.\n"
        f"Source: {options_source_label(summary)} ({counts.get('expirations_fetched', '?')} exp, "
        f"{counts.get('contracts_nonzero_oi', '?')} non-zero OI contracts; pulled {pull_utc}).\n"
        f"FRED DTB3 {as_of.get('dtb3_rate_pct')}% ({as_of.get('dtb3_date')}), q=1.25% assumed. "
        "Standard OI dealer-sign proxy (+Calls / −Puts), not a customer/dealer flow tape. Derived."
    )
    fig.text(0.5, 0.010, footer, ha="center", va="bottom", fontsize=8.3, color="#475569", linespacing=1.35)

    plt.tight_layout(rect=[0.01, 0.055, 0.99, 0.954])
    out_path = out_dir / "spx_gex_levels_map.png"
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return file_info(out_path)


def make_profile_and_expiry(summary, grid_df, exp_df, out_dir: Path):
    as_of = summary["as_of"]
    spot = float(as_of["spot"])
    val_date = as_of["val_date"]
    flip_all = flip_of(summary, "all_expiry")
    flip_p0 = flip_of(summary, "post_mon_0dte")
    flip_p31 = flip_of(summary, "post_dec31")
    next_exp = as_of.get("next_expiry") or ""
    year_end = as_of.get("year_end") or f"{val_date[:4]}-12-31"

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.0, 11.4), dpi=150, gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.patch.set_facecolor("#F8FAFC")

    ax1.set_facecolor("#FFFFFF")
    x = grid_df["spot"].to_numpy()
    y_all = grid_df["all_expiry"].to_numpy()
    y_p0 = grid_df["post_mon_0dte"].to_numpy() if "post_mon_0dte" in grid_df.columns else y_all
    y_p31 = grid_df["post_dec31"].to_numpy() if "post_dec31" in grid_df.columns else y_all

    ax1.fill_between(x, 0, y_all, where=(y_all >= 0), color="#10B981", alpha=0.14, interpolate=True)
    ax1.fill_between(x, 0, y_all, where=(y_all < 0), color="#EF4444", alpha=0.14, interpolate=True)

    flip_all_txt = f"{flip_all:,.0f}" if flip_all is not None else "n/a"
    flip_p0_txt = f"{flip_p0:,.0f}" if flip_p0 is not None else "n/a"
    flip_p31_txt = f"{flip_p31:,.0f}" if flip_p31 is not None else "n/a"
    ax1.plot(
        x,
        y_all,
        color="#0F172A",
        lw=2.6,
        label=f"All-Expiry (Flip {flip_all_txt} · Spot {summary['spot_gex']['all_expiry']['net_gex_b']:+.2f}B)",
    )
    post0_gex = summary["spot_gex"].get("post_mon_0dte", {}).get("net_gex_b", 0.0)
    post31_gex = summary["spot_gex"].get("post_dec31", {}).get("net_gex_b", 0.0)
    ax1.plot(
        x,
        y_p0,
        color="#2563EB",
        lw=2.0,
        ls="--",
        label=f"Post next expiry (>{next_exp or 'next'}; Flip {flip_p0_txt} · Spot {post0_gex:+.2f}B)",
    )
    ax1.plot(
        x,
        y_p31,
        color="#7C3AED",
        lw=2.0,
        ls="-.",
        label=f"Post year-end roll-off (>{year_end}; Flip {flip_p31_txt} · Spot {post31_gex:+.2f}B)",
    )

    ax1.axhline(0.0, color="#475569", lw=1.2)
    ax1.axvline(spot, color="#2563EB", lw=1.8, ls=":")
    if flip_all is not None:
        ax1.scatter([flip_all], [0.0], color="#D97706", s=75, zorder=6, edgecolor="#0F172A", lw=1.0)

    y_top = max(float(np.nanmax(y_all)), float(np.nanmax(y_p0)))
    y_bot = min(float(np.nanmin(y_all)), float(np.nanmin(y_p0)))
    ax1.annotate(
        f"SPX Spot\n{spot:,.2f}",
        xy=(spot, y_top * 0.85 if y_top else 0),
        xytext=(spot + 45, y_top * 0.85 if y_top else 0),
        fontsize=10,
        fontweight="bold",
        color="#1E40AF",
        va="center",
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.2),
        bbox=dict(boxstyle="round,pad=0.28", fc="#DBEAFE", ec="#2563EB", lw=0.9),
    )
    if flip_all is not None:
        ax1.annotate(
            f"All-Expiry Flip\n{flip_all:,.0f}",
            xy=(flip_all, 0.0),
            xytext=(flip_all - 185, y_bot * 0.35 if y_bot else -1),
            fontsize=10,
            fontweight="bold",
            color="#B45309",
            va="center",
            arrowprops=dict(arrowstyle="->", color="#D97706", lw=1.3),
            bbox=dict(boxstyle="round,pad=0.28", fc="#FEF3C7", ec="#D97706", lw=0.9),
        )

    ax1.set_title(
        "Panel 1 — Net Dealer GEX Profile Across SPX Spot Levels (−8% to +5%, Sticky-Strike IV)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax1.set_xlabel("SPX Spot Level", fontsize=11, color="#334155")
    ax1.set_ylabel("Net GEX (USD B per 1% SPX Move)", fontsize=11, color="#334155")
    ax1.grid(True, color="#E2E8F0", lw=0.7)
    ax1.legend(loc="upper left", fontsize=9.8, frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1")
    ax1.set_xlim(x.min(), x.max())
    ax1.tick_params(labelsize=10)

    ax2.set_facecolor("#FFFFFF")
    cutoff = (pd.Timestamp(val_date) + pd.Timedelta(days=120)).strftime("%Y-%m-%d")
    sub_exp = exp_df[exp_df["expiry_date"] <= cutoff].copy().reset_index(drop=True)
    if sub_exp.empty:
        sub_exp = exp_df.copy().reset_index(drop=True)
    sub_exp["net_gex_b"] = sub_exp["net_gex_m"] / 1000.0
    sub_exp["call_gex_b"] = sub_exp["call_gex_m"] / 1000.0
    sub_exp["put_gex_b"] = sub_exp["put_gex_m"] / 1000.0
    sub_exp["label"] = pd.to_datetime(sub_exp["expiry_date"]).dt.strftime("%b %d")

    idx = np.arange(len(sub_exp))
    vals = sub_exp["net_gex_b"].to_numpy()
    colors = ["#059669" if v >= 0 else "#DC2626" for v in vals]
    ax2.bar(idx, vals, color=colors, width=0.72, edgecolor="#1E293B", linewidth=0.5, alpha=0.9, zorder=3)
    ax2.axhline(0.0, color="#475569", lw=1.1, zorder=2)

    key_dates = set()
    if next_exp:
        key_dates.add(next_exp)
    horizon = (implied_ranges(summary) or {}).get("expiry")
    if horizon:
        key_dates.add(horizon)
    # Next two monthly-style expiries: third Friday-ish by largest |net| after next expiry.
    ranked = sub_exp.reindex(sub_exp["net_gex_m"].abs().sort_values(ascending=False).index)
    for expiry in ranked["expiry_date"].head(4):
        key_dates.add(expiry)

    for i, row in sub_exp.iterrows():
        expiry = row["expiry_date"]
        if expiry not in key_dates:
            continue
        value = row["net_gex_b"]
        tag = expiry[5:]
        if expiry == next_exp:
            tag = next_expiry_phrase(val_date, next_exp)
        elif expiry == horizon:
            tag = "Horizon"
        txt = f"{tag}\n{value:+.2f}B"
        if value >= 0:
            y_txt, va = value + 0.65, "bottom"
        else:
            y_txt, va = value - 0.65, "top"
        ax2.annotate(
            txt,
            xy=(i, value),
            xytext=(i, y_txt),
            ha="center",
            va=va,
            fontsize=8.8,
            fontweight="bold",
            color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F8FAFC", ec="#94A3B8", lw=0.8),
            zorder=5,
        )

    ax2.set_xticks(idx)
    ax2.set_xticklabels(sub_exp["label"], rotation=55, ha="right", fontsize=8.8)
    pad = max(2.5, 0.15 * (float(vals.max()) - float(vals.min()) + 1))
    ax2.set_ylim(float(vals.min()) - pad, float(vals.max()) + pad)
    total_exp = int(summary.get("counts", {}).get("expirations_total") or len(exp_df))
    ax2.set_title(
        f"Panel 2 — Net Dealer GEX by Expiration ({len(sub_exp)} near-term expiries shown; {total_exp} total in chain)",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
        pad=10,
    )
    ax2.set_ylabel("Net GEX (USD B per 1% SPX Move)", fontsize=11, color="#334155")
    ax2.grid(True, axis="y", color="#E2E8F0", lw=0.7, zorder=1)
    ax2.tick_params(axis="y", labelsize=10)

    fig.suptitle(
        f"SPX Dealer Gamma Profile & Expiration Roll-Off  ·  As of {fmt_day(val_date)} Close (Spot {spot:,.2f})",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
        y=0.98,
    )
    footer = (
        "Large quarterly expiries can include multi-leg institutional call-spread open interest; "
        "the naive OI sign assigns + to both call legs and can inflate Net GEX.\n"
        f"Source: {options_source_label(summary)} (pulled {as_of.get('pull_utc', '')}), "
        f"FRED DTB3 {as_of.get('dtb3_rate_pct')}% ({as_of.get('dtb3_date')}), q=1.25% assumed. "
        "Standard OI dealer-sign proxy (+Calls/−Puts). Derived."
    )
    fig.text(0.5, 0.008, footer, ha="center", va="bottom", fontsize=8.5, color="#475569", linespacing=1.35)

    plt.tight_layout(rect=[0.01, 0.045, 0.99, 0.955])
    out_path = out_dir / "spx_gex_profile_and_expiry.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return file_info(out_path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Plot published SPX GEX charts")
    parser.add_argument("--work-dir", default=os.environ.get("SPX_GEX_WORK_DIR", ""))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "spx-gex"))
    return parser.parse_args(argv)


def resolve_work_dir(work_dir: str) -> Path:
    path = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / "spx_gex_work"
    return path


def main(argv=None):
    args = parse_args(argv)
    work_dir = resolve_work_dir(args.work_dir)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((out_dir / "spx_gex_summary.json").read_text(encoding="utf-8"))
    strike_df = pd.read_csv(out_dir / "spx_gex_by_strike.csv")
    exp_df = pd.read_csv(out_dir / "spx_gex_by_expiry.csv")
    grid_path = work_dir / "spx_gex_profile_grid.csv"
    if not grid_path.exists():
        raise FileNotFoundError(f"Missing profile grid in work dir: {grid_path}")
    grid_df = pd.read_csv(grid_path)

    info1 = make_levels_map(summary, strike_df, out_dir)
    info2 = make_profile_and_expiry(summary, grid_df, exp_df, out_dir)
    print(json.dumps({"levels_map": info1, "profile_and_expiry": info2}, indent=2))
    return info1, info2


if __name__ == "__main__":
    main()
