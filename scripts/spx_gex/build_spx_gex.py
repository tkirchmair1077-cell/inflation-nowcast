#!/usr/bin/env python3
"""SPX public-data GEX and levels engine.

Reads intermediates from --work-dir and writes the small published tables
(summary JSON, by-strike CSV, by-expiry CSV) to --out-dir. Large contract-level
files stay in --work-dir and must never be committed.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

DIV_YIELD_Q = 0.0125  # 1.25% assumed S&P 500 dividend yield

NYSE_HOLIDAYS = {
    dt.date(2026, 12, 25),
    dt.date(2027, 1, 1), dt.date(2027, 1, 18), dt.date(2027, 2, 15),
    dt.date(2027, 3, 26), dt.date(2027, 5, 31), dt.date(2027, 6, 18),
    dt.date(2027, 7, 5), dt.date(2027, 9, 6), dt.date(2027, 11, 25),
    dt.date(2027, 12, 24),
    dt.date(2028, 1, 17), dt.date(2028, 2, 21), dt.date(2028, 4, 14),
    dt.date(2028, 5, 29), dt.date(2028, 6, 19), dt.date(2028, 7, 4),
    dt.date(2028, 9, 4), dt.date(2028, 11, 23), dt.date(2028, 12, 25),
    dt.date(2029, 1, 1), dt.date(2029, 1, 15), dt.date(2029, 2, 19),
    dt.date(2029, 3, 30), dt.date(2029, 5, 28), dt.date(2029, 6, 19),
    dt.date(2029, 7, 4), dt.date(2029, 9, 3), dt.date(2029, 11, 22),
    dt.date(2029, 12, 25),
    dt.date(2030, 1, 1), dt.date(2030, 1, 21), dt.date(2030, 2, 18),
    dt.date(2030, 4, 19), dt.date(2030, 5, 27), dt.date(2030, 6, 19),
    dt.date(2030, 7, 4), dt.date(2030, 9, 2), dt.date(2030, 11, 28),
    dt.date(2030, 12, 25),
    dt.date(2031, 1, 1), dt.date(2031, 1, 20), dt.date(2031, 2, 17),
    dt.date(2031, 4, 11), dt.date(2031, 5, 26), dt.date(2031, 6, 19),
    dt.date(2031, 7, 4), dt.date(2031, 9, 1), dt.date(2031, 11, 27),
    dt.date(2031, 12, 25),
}

REPO_ROOT = Path(__file__).resolve().parents[2]


def trading_days_between(start_exclusive: dt.date, end_inclusive: dt.date) -> int:
    if end_inclusive <= start_exclusive:
        return 1
    day = start_exclusive + dt.timedelta(days=1)
    count = 0
    while day <= end_inclusive:
        if day.weekday() < 5 and day not in NYSE_HOLIDAYS:
            count += 1
        day += dt.timedelta(days=1)
    return max(1, count)


def bs_price_scalar(spot, strike, tenor, rate, div, sigma, is_call):
    sqrt_t = np.sqrt(tenor)
    d1 = (np.log(spot / strike) + (rate - div + 0.5 * sigma * sigma) * tenor) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if is_call:
        return spot * np.exp(-div * tenor) * norm.cdf(d1) - strike * np.exp(-rate * tenor) * norm.cdf(d2)
    return strike * np.exp(-rate * tenor) * norm.cdf(-d2) - spot * np.exp(-div * tenor) * norm.cdf(-d1)


def bs_gamma_vec(spot, strike, tenor, rate, div, sigma):
    sqrt_t = np.sqrt(tenor)
    d1 = (np.log(spot / strike) + (rate - div + 0.5 * sigma * sigma) * tenor) / (sigma * sqrt_t)
    return np.exp(-div * tenor) * norm.pdf(d1) / (spot * sigma * sqrt_t)


def solve_iv_brentq(price, spot, strike, tenor, rate, div, is_call):
    if not np.isfinite(price) or price <= 0.0 or tenor <= 0.0:
        return np.nan, "nonpositive_price"
    disc_s = spot * np.exp(-div * tenor)
    disc_k = strike * np.exp(-rate * tenor)
    intrinsic = max(0.0, disc_s - disc_k) if is_call else max(0.0, disc_k - disc_s)
    if price <= intrinsic + 1e-6:
        return np.nan, "below_intrinsic"
    upper_bound = disc_s if is_call else disc_k
    if price >= upper_bound - 1e-6:
        return np.nan, "above_upper_bound"
    objective = lambda sig: bs_price_scalar(spot, strike, tenor, rate, div, sig, is_call) - price
    try:
        fa = objective(1e-4)
        fb = objective(5.0)
        if fa * fb > 0:
            return np.nan, "no_bracket"
        iv = brentq(objective, 1e-4, 5.0, xtol=1e-6, maxiter=100)
        return float(iv), "ok"
    except Exception:
        return np.nan, "solver_error"


def find_gamma_flip(s_grid, gex_curve):
    crossings = []
    for i in range(len(s_grid) - 1):
        y0, y1 = gex_curve[i], gex_curve[i + 1]
        if y0 == 0.0:
            crossings.append(float(s_grid[i]))
        elif (y0 < 0 and y1 > 0) or (y0 > 0 and y1 < 0):
            s_cross = s_grid[i] + (0.0 - y0) * (s_grid[i + 1] - s_grid[i]) / (y1 - y0)
            crossings.append(float(s_cross))
    return crossings


def compute_gex_curve(df_valid, s_grid, rate, div, t_col="T_td"):
    strike = df_valid["strike"].to_numpy(dtype=float)
    tenor = df_valid[t_col].to_numpy(dtype=float)
    sigma = df_valid["iv_used"].to_numpy(dtype=float)
    oi = df_valid["openInterest"].to_numpy(dtype=float)
    sign = np.where(df_valid["type"].to_numpy() == "call", 1.0, -1.0)
    net_gex_b = np.zeros(len(s_grid), dtype=float)
    for i, spot_val in enumerate(s_grid):
        gamma = bs_gamma_vec(spot_val, strike, tenor, rate, div, sigma)
        gex_dollars = sign * oi * gamma * (spot_val ** 2)
        net_gex_b[i] = np.nansum(gex_dollars) / 1e9
    return net_gex_b


def compute_skew_quantiles(expiry_df, spot, tenor, rate, div):
    """Risk-neutral CDF from the OTM smile via BS d2 (digital-put approximation)."""
    otm_puts = expiry_df[(expiry_df["type"] == "put") & (expiry_df["strike"] <= spot)].copy()
    otm_calls = expiry_df[(expiry_df["type"] == "call") & (expiry_df["strike"] > spot)].copy()
    smile = pd.concat([otm_puts, otm_calls], ignore_index=True).sort_values("strike")
    smile = smile.groupby("strike", as_index=False)["iv_used"].median()
    smile["iv_smooth"] = smile["iv_used"].rolling(3, center=True, min_periods=1).median()
    strikes = smile["strike"].to_numpy()
    sig = smile["iv_smooth"].to_numpy()
    d2 = (np.log(spot / strikes) + (rate - div - 0.5 * sig * sig) * tenor) / (sig * np.sqrt(tenor))
    cdf = np.maximum.accumulate(norm.cdf(-d2))
    out = {}
    for label, p_lo, p_hi in [
        ("50%", 0.25, 0.75),
        ("70%", 0.15, 0.85),
        ("80%", 0.10, 0.90),
        ("1sigma_68.3%", 0.15865, 0.84135),
    ]:
        out[label] = {
            "low": round(float(np.interp(p_lo, cdf, strikes)), 2),
            "high": round(float(np.interp(p_hi, cdf, strikes)), 2),
        }
    return out


def resolve_val_date(meta, override=None) -> dt.date:
    if override:
        return dt.date.fromisoformat(override)
    ohlc = meta.get("ohlc_last_5") or []
    if ohlc:
        return dt.date.fromisoformat(str(ohlc[-1]["date"]))
    ts = meta.get("spot_regularMarketTime")
    if ts:
        return dt.datetime.fromtimestamp(int(ts), tz=dt.timezone.utc).date()
    return dt.datetime.now(dt.timezone.utc).date()


def session_ohlc(meta, val_date: dt.date) -> dict:
    rows = meta.get("ohlc_last_5") or []
    match = None
    for row in rows:
        if str(row.get("date")) == str(val_date):
            match = row
    if match is None and rows:
        match = rows[-1]
    if match is None:
        spot = float(meta["spot_regularMarketPrice"])
        return {"open": spot, "high": spot, "low": spot, "close": spot}
    return {
        "open": float(match["open"]),
        "high": float(match["high"]),
        "low": float(match["low"]),
        "close": float(match["close"]),
    }


def pick_horizon_expiry(exp_dates, val_date: dt.date) -> str | None:
    year_end = dt.date(val_date.year, 12, 31)
    dated = [dt.date.fromisoformat(x) for x in exp_dates]
    on_or_before = [d for d in dated if val_date < d <= year_end]
    if on_or_before:
        target = min(on_or_before, key=lambda d: abs((d - year_end).days))
        # Prefer the last December expiry when one exists.
        december = [d for d in on_or_before if d.month == 12]
        if december:
            target = max(december)
        return target.isoformat()
    after = [d for d in dated if d > val_date]
    return after[0].isoformat() if after else (exp_dates[-1] if exp_dates else None)


def nearest_atm_strike(expiry_df, spot) -> float:
    strikes = sorted(expiry_df["strike"].unique())
    both = []
    for strike in strikes:
        types = set(expiry_df.loc[expiry_df["strike"] == strike, "type"])
        if "call" in types and "put" in types:
            both.append(float(strike))
    pool = both or [float(s) for s in strikes]
    return min(pool, key=lambda k: abs(k - spot))


def run_engine(df_raw, meta, work_dir: Path, out_dir: Path, q=DIV_YIELD_Q, val_date=None):
    spot = float(meta["spot_regularMarketPrice"])
    rate = float(meta["dtb3_rate_pct"]) / 100.0
    val_date = resolve_val_date(meta, val_date)
    ohlc = session_ohlc(meta, val_date)
    print(
        f"Running BS GEX engine: S={spot:.2f}, r={rate * 100:.2f}%, "
        f"q={q * 100:.2f}%, val_date={val_date}"
    )

    df = df_raw.copy()
    df["openInterest"] = pd.to_numeric(df["openInterest"], errors="coerce").fillna(0.0)
    df["bid"] = pd.to_numeric(df["bid"], errors="coerce").fillna(0.0)
    df["ask"] = pd.to_numeric(df["ask"], errors="coerce").fillna(0.0)
    df["lastPrice"] = pd.to_numeric(df["lastPrice"], errors="coerce").fillna(0.0)
    df["impliedVolatility"] = pd.to_numeric(df["impliedVolatility"], errors="coerce")
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")

    n_total = len(df)
    df = df[df["openInterest"] > 0].copy()
    n_nonzero_oi = len(df)

    exp_dates = sorted(df["expiry_date"].unique())
    t_td_map, t_cal_map, dte_cal_map = {}, {}, {}
    for exp_str in exp_dates:
        exp_day = dt.date.fromisoformat(exp_str)
        t_td_map[exp_str] = trading_days_between(val_date, exp_day) / 252.0
        cal_days = max(1, (exp_day - val_date).days)
        t_cal_map[exp_str] = cal_days / 365.0
        dte_cal_map[exp_str] = cal_days

    df["T_td"] = df["expiry_date"].map(t_td_map)
    df["T_cal"] = df["expiry_date"].map(t_cal_map)
    df["dte_cal"] = df["expiry_date"].map(dte_cal_map)

    iv_direct = np.full(len(df), np.nan, dtype=float)
    iv_source = []
    fail_reasons = {}

    has_mid = (df["bid"].to_numpy() > 0) & (df["ask"].to_numpy() > 0)
    mid_arr = 0.5 * (df["bid"].to_numpy() + df["ask"].to_numpy())
    last_arr = df["lastPrice"].to_numpy()
    k_arr = df["strike"].to_numpy()
    t_arr = df["T_td"].to_numpy()
    is_call_arr = df["type"].to_numpy() == "call"
    yh_iv_arr = df["impliedVolatility"].to_numpy()

    cnt_mid_brentq = 0
    cnt_last_brentq = 0
    cnt_yh_used = 0

    for i in range(len(df)):
        if has_mid[i]:
            iv, status = solve_iv_brentq(mid_arr[i], spot, k_arr[i], t_arr[i], rate, q, is_call_arr[i])
            if np.isfinite(iv):
                iv_direct[i] = iv
                iv_source.append("brentq_mid")
                cnt_mid_brentq += 1
                continue
        iv, status = solve_iv_brentq(last_arr[i], spot, k_arr[i], t_arr[i], rate, q, is_call_arr[i])
        if np.isfinite(iv):
            iv_direct[i] = iv
            iv_source.append("brentq_last")
            cnt_last_brentq += 1
        elif has_mid[i] and np.isfinite(yh_iv_arr[i]) and 0.01 < yh_iv_arr[i] < 4.0:
            iv_direct[i] = yh_iv_arr[i]
            iv_source.append("yahoo_iv_live_quote")
            cnt_yh_used += 1
        else:
            iv_source.append(f"unsolved:{status}")

    df["iv_direct"] = iv_direct
    df["iv_source"] = iv_source

    pcp_lookup = {}
    for _, row in df[df["iv_direct"].notna()].iterrows():
        pcp_lookup[(row["expiry_date"], row["strike"], row["type"])] = row["iv_direct"]

    iv_used = iv_direct.copy()
    iv_source_final = list(iv_source)
    cnt_pcp = 0
    cnt_unsolved = 0
    exp_arr = df["expiry_date"].to_numpy()
    type_arr = df["type"].to_numpy()

    for i in range(len(df)):
        if np.isnan(iv_used[i]):
            opp_type = "put" if type_arr[i] == "call" else "call"
            pcp_iv = pcp_lookup.get((exp_arr[i], k_arr[i], opp_type), np.nan)
            if np.isfinite(pcp_iv):
                iv_used[i] = pcp_iv
                iv_source_final[i] = "put_call_parity_iv"
                cnt_pcp += 1
            else:
                cnt_unsolved += 1
                reason = iv_source[i].split(":", 1)[-1]
                fail_reasons[reason] = fail_reasons.get(reason, 0) + 1

    df["iv_used"] = iv_used
    df["iv_source"] = iv_source_final

    iv_cal = np.full(len(df), np.nan, dtype=float)
    t_cal_arr = df["T_cal"].to_numpy()
    for i in range(len(df)):
        price_use = mid_arr[i] if has_mid[i] else last_arr[i]
        iv_c, _ = solve_iv_brentq(price_use, spot, k_arr[i], t_cal_arr[i], rate, q, is_call_arr[i])
        iv_cal[i] = iv_c
    df["iv_cal"] = iv_cal
    pcp_cal = {}
    for _, row in df[df["iv_cal"].notna()].iterrows():
        pcp_cal[(row["expiry_date"], row["strike"], row["type"])] = row["iv_cal"]
    for i in range(len(df)):
        if np.isnan(iv_cal[i]):
            opp = "put" if type_arr[i] == "call" else "call"
            iv_cal[i] = pcp_cal.get((exp_arr[i], k_arr[i], opp), np.nan)
    df["iv_cal"] = iv_cal

    unsolved_df = df[df["iv_used"].isna()]
    valid_df = df[df["iv_used"].notna()].copy()
    unsolved_near = unsolved_df[unsolved_df["strike"].between(spot * 0.95, spot * 1.05)]

    print(
        f"IV resolution: nz_oi={n_nonzero_oi}, brentq_mid={cnt_mid_brentq}, "
        f"brentq_last={cnt_last_brentq}, yahoo_live={cnt_yh_used}, "
        f"pcp_iv={cnt_pcp}, unsolved={cnt_unsolved}"
    )
    print(
        f"Unsolved near +/-5% spot: {len(unsolved_near)} contracts "
        f"(OI={unsolved_near['openInterest'].sum():.0f} / {df['openInterest'].sum():.0f})"
    )

    valid_df["gamma"] = bs_gamma_vec(
        spot,
        valid_df["strike"].to_numpy(),
        valid_df["T_td"].to_numpy(),
        rate,
        q,
        valid_df["iv_used"].to_numpy(),
    )
    sign_arr = np.where(valid_df["type"].to_numpy() == "call", 1.0, -1.0)
    valid_df["gex_dollars"] = (
        sign_arr * valid_df["openInterest"].to_numpy() * valid_df["gamma"].to_numpy() * (spot ** 2)
    )
    valid_df["gex_m"] = valid_df["gex_dollars"] / 1e6
    valid_df["gex_b"] = valid_df["gex_dollars"] / 1e9

    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(valid_df), size=min(500, len(valid_df)), replace=False)
    h = 0.5
    max_rel_err, max_abs_err = 0.0, 0.0
    checked_fd = 0
    for idx in sample_idx:
        row = valid_df.iloc[idx]
        if row["gamma"] < 1e-7:
            continue
        is_call = row["type"] == "call"
        p_up = bs_price_scalar(spot + h, row["strike"], row["T_td"], rate, q, row["iv_used"], is_call)
        p_0 = bs_price_scalar(spot, row["strike"], row["T_td"], rate, q, row["iv_used"], is_call)
        p_dn = bs_price_scalar(spot - h, row["strike"], row["T_td"], rate, q, row["iv_used"], is_call)
        gam_fd = (p_up - 2.0 * p_0 + p_dn) / (h * h)
        abs_err = abs(gam_fd - row["gamma"])
        rel_err = abs_err / row["gamma"]
        max_rel_err = max(max_rel_err, rel_err)
        max_abs_err = max(max_abs_err, abs_err)
        checked_fd += 1
    print(
        f"Reconciliation 1 (BS Gamma vs FD, h=0.5, n={checked_fd}): "
        f"max_abs_err={max_abs_err:.2e}, max_rel_err={max_rel_err:.2e}"
    )

    future_exps = [d for d in exp_dates if d > str(val_date)]
    next_expiry = future_exps[0] if future_exps else (exp_dates[0] if exp_dates else None)
    year_end = dt.date(val_date.year, 12, 31).isoformat()
    horizon_expiry = pick_horizon_expiry(exp_dates, val_date)

    buckets = {
        "all_expiry": valid_df,
        "le_90dte": valid_df[valid_df["dte_cal"] <= 90],
        "mon_0dte": valid_df[valid_df["expiry_date"] == next_expiry] if next_expiry else valid_df.iloc[0:0],
        "next_expiry": valid_df[valid_df["expiry_date"] == next_expiry] if next_expiry else valid_df.iloc[0:0],
        "post_mon_0dte": valid_df[valid_df["expiry_date"] > next_expiry] if next_expiry else valid_df,
        "post_dec31": valid_df[valid_df["expiry_date"] > year_end],
    }

    s_min = int(np.floor((spot * 0.92) / 5.0) * 5)
    s_max = int(np.ceil((spot * 1.05) / 5.0) * 5)
    s_grid = np.arange(s_min, s_max + 5, 5, dtype=float)

    curves, flips, spot_gex = {}, {}, {}
    for name, bucket_df in buckets.items():
        spot_gex[name] = {
            "net_gex_b": float(bucket_df["gex_b"].sum()) if len(bucket_df) else 0.0,
            "call_gex_b": float(bucket_df[bucket_df["type"] == "call"]["gex_b"].sum()) if len(bucket_df) else 0.0,
            "put_gex_b": float(bucket_df[bucket_df["type"] == "put"]["gex_b"].sum()) if len(bucket_df) else 0.0,
            "contracts": int(len(bucket_df)),
            "total_oi": int(bucket_df["openInterest"].sum()) if len(bucket_df) else 0,
        }
        if len(bucket_df) == 0:
            curves[name] = np.zeros(len(s_grid), dtype=float)
            flips[name] = {"primary_flip": None, "all_crossings": []}
            continue
        curve = compute_gex_curve(bucket_df, s_grid, rate, q, t_col="T_td")
        curves[name] = curve
        crossings = find_gamma_flip(s_grid, curve)
        primary = min(crossings, key=lambda x: abs(x - spot)) if crossings else None
        flips[name] = {"primary_flip": primary, "all_crossings": crossings}

    valid_cal = df[df["iv_cal"].notna()].copy()
    valid_cal["iv_used"] = valid_cal["iv_cal"]
    c_cal_all = compute_gex_curve(valid_cal, s_grid, rate, q, t_col="T_cal")
    cross_cal_all = find_gamma_flip(s_grid, c_cal_all)
    gam_cal = bs_gamma_vec(
        spot, valid_cal["strike"].to_numpy(), valid_cal["T_cal"].to_numpy(), rate, q, valid_cal["iv_cal"].to_numpy()
    )
    sign_cal = np.where(valid_cal["type"].to_numpy() == "call", 1.0, -1.0)
    net_gex_cal_b = float(
        np.nansum(sign_cal * valid_cal["openInterest"].to_numpy() * gam_cal * (spot ** 2)) / 1e9
    )

    valid_nopcp = df[df["iv_direct"].notna()].copy()
    valid_nopcp["iv_used"] = valid_nopcp["iv_direct"]
    c_nopcp = compute_gex_curve(valid_nopcp, s_grid, rate, q, t_col="T_td")
    cross_nopcp = find_gamma_flip(s_grid, c_nopcp)
    gam_nopcp = bs_gamma_vec(
        spot,
        valid_nopcp["strike"].to_numpy(),
        valid_nopcp["T_td"].to_numpy(),
        rate,
        q,
        valid_nopcp["iv_direct"].to_numpy(),
    )
    sign_nopcp = np.where(valid_nopcp["type"].to_numpy() == "call", 1.0, -1.0)
    net_gex_nopcp_b = float(
        np.nansum(sign_nopcp * valid_nopcp["openInterest"].to_numpy() * gam_nopcp * (spot ** 2)) / 1e9
    )

    le60 = valid_df[valid_df["dte_cal"] <= 60]
    c_le60 = compute_gex_curve(le60, s_grid, rate, q, t_col="T_td") if len(le60) else np.zeros(len(s_grid))
    cross_le60 = find_gamma_flip(s_grid, c_le60)
    net_gex_le60_b = float(le60["gex_b"].sum()) if len(le60) else 0.0

    exp_grp = valid_df.groupby("expiry_date").agg(
        call_gex_m=("gex_m", lambda x: x[valid_df.loc[x.index, "type"] == "call"].sum()),
        put_gex_m=("gex_m", lambda x: x[valid_df.loc[x.index, "type"] == "put"].sum()),
        net_gex_m=("gex_m", "sum"),
        call_oi=("openInterest", lambda x: x[valid_df.loc[x.index, "type"] == "call"].sum()),
        put_oi=("openInterest", lambda x: x[valid_df.loc[x.index, "type"] == "put"].sum()),
        total_oi=("openInterest", "sum"),
        contracts=("strike", "count"),
        dte_cal=("dte_cal", "first"),
    ).reset_index()

    strike_grp = valid_df.groupby("strike").agg(
        call_gex_m=("gex_m", lambda x: x[valid_df.loc[x.index, "type"] == "call"].sum()),
        put_gex_m=("gex_m", lambda x: x[valid_df.loc[x.index, "type"] == "put"].sum()),
        net_gex_m=("gex_m", "sum"),
        call_oi=("openInterest", lambda x: x[valid_df.loc[x.index, "type"] == "call"].sum()),
        put_oi=("openInterest", lambda x: x[valid_df.loc[x.index, "type"] == "put"].sum()),
        total_oi=("openInterest", "sum"),
    ).reset_index()

    tot_gex_m = float(valid_df["gex_m"].sum())
    exp_sum_diff = abs(float(exp_grp["net_gex_m"].sum()) - tot_gex_m)
    strike_sum_diff = abs(float(strike_grp["net_gex_m"].sum()) - tot_gex_m)
    print(f"Reconciliation 2 (sum per-expiry vs total): diff={exp_sum_diff:.2e} $M")
    print(f"Reconciliation 3 (sum per-strike vs total): diff={strike_sum_diff:.2e} $M")

    near_lo, near_hi = spot * 0.92, spot * 1.05
    near_strikes = strike_grp[strike_grp["strike"].between(near_lo, near_hi)]
    top_call_by_call_gex = strike_grp.sort_values("call_gex_m", ascending=False).head(8).to_dict(orient="records")
    top_call_above_spot = (
        strike_grp[strike_grp["strike"] > spot].sort_values("call_gex_m", ascending=False).head(8).to_dict(orient="records")
    )
    top_call_near_net = (
        near_strikes[near_strikes["strike"] >= spot].sort_values("net_gex_m", ascending=False).head(8).to_dict(orient="records")
    )
    top_put_by_put_gex = strike_grp.sort_values("put_gex_m", ascending=True).head(8).to_dict(orient="records")
    top_put_walls_by_net_gex = strike_grp.sort_values("net_gex_m", ascending=True).head(8).to_dict(orient="records")

    round_50 = round(spot / 50.0) * 50.0
    bench_strikes = [round_50 + delta for delta in (-200, -100, -50, 0, 50, 100, 200)]
    bench_strike_rows = (
        strike_grp[strike_grp["strike"].isin(bench_strikes)].sort_values("strike", ascending=False).to_dict(orient="records")
    )

    horizon_df = valid_df[valid_df["expiry_date"] == horizon_expiry].copy() if horizon_expiry else valid_df.iloc[0:0]
    if horizon_df.empty:
        raise RuntimeError("No contracts available for the implied-range horizon expiry")
    atm_k = nearest_atm_strike(horizon_df, spot)
    call_row = horizon_df[(horizon_df["strike"] == atm_k) & (horizon_df["type"] == "call")].iloc[0]
    put_row = horizon_df[(horizon_df["strike"] == atm_k) & (horizon_df["type"] == "put")].iloc[0]
    t_h_td = float(call_row["T_td"])
    t_h_cal = float(call_row["T_cal"])
    iv_call = float(call_row["iv_used"])
    iv_put = float(put_row["iv_used"])
    iv_atm = 0.5 * (iv_call + iv_put)
    straddle = float(call_row["lastPrice"] + put_row["lastPrice"])
    one_sigma_pts = spot * iv_atm * np.sqrt(t_h_td)
    straddle_85 = 0.85 * straddle

    def intervals_from_sigma(sig_pts, iv, tenor, drift_r_q=False):
        out = {}
        for pct, z in [("50%", norm.ppf(0.75)), ("70%", norm.ppf(0.85)), ("80%", norm.ppf(0.90)), ("1sigma_68.3%", 1.0)]:
            if not drift_r_q:
                lo, hi = spot - z * sig_pts, spot + z * sig_pts
            else:
                mu = (rate - q - 0.5 * iv * iv) * tenor
                lo = spot * np.exp(mu - z * iv * np.sqrt(tenor))
                hi = spot * np.exp(mu + z * iv * np.sqrt(tenor))
            out[pct] = {"low": round(float(lo), 2), "high": round(float(hi), 2)}
        return out

    skew_rn = compute_skew_quantiles(horizon_df, spot, t_h_td, rate, q)
    implied_ranges = {
        "expiry": horizon_expiry,
        "atm_strike": atm_k,
        "T_td": t_h_td,
        "T_td_days": round(t_h_td * 252),
        "T_cal": t_h_cal,
        "T_cal_days": round(t_h_cal * 365),
        "call_last": float(call_row["lastPrice"]),
        "put_last": float(put_row["lastPrice"]),
        "atm_straddle": round(straddle, 2),
        "straddle_085": round(straddle_85, 2),
        "iv_call": round(iv_call, 4),
        "iv_put": round(iv_put, 4),
        "iv_atm_avg": round(iv_atm, 4),
        "one_sigma_pts": round(float(one_sigma_pts), 2),
        "normal_symmetric": intervals_from_sigma(one_sigma_pts, iv_atm, t_h_td, drift_r_q=False),
        "lognormal_rn": intervals_from_sigma(one_sigma_pts, iv_atm, t_h_td, drift_r_q=True),
        "skew_adjusted_rn": skew_rn,
    }

    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    valid_df.to_csv(work_dir / "spx_contracts_gex.csv", index=False)
    exp_grp.to_csv(out_dir / "spx_gex_by_expiry.csv", index=False)
    strike_grp.to_csv(out_dir / "spx_gex_by_strike.csv", index=False)

    curves_df = pd.DataFrame({"spot": s_grid})
    for name, arr in curves.items():
        curves_df[name] = arr
    curves_df["all_expiry_Tcal"] = c_cal_all
    curves_df["all_expiry_no_pcp"] = c_nopcp
    curves_df["le_60dte"] = c_le60
    curves_df.to_csv(work_dir / "spx_gex_profile_grid.csv", index=False)

    as_of = {
        "spot": spot,
        "val_date": str(val_date),
        "session_open": ohlc["open"],
        "session_high": ohlc["high"],
        "session_low": ohlc["low"],
        "session_close": ohlc["close"],
        "dtb3_rate_pct": float(meta["dtb3_rate_pct"]),
        "dtb3_date": meta["dtb3_date"],
        "dtb3_source": meta["dtb3_source"],
        "options_source": meta.get("options_source"),
        "ohlc_source": meta.get("ohlc_source"),
        "div_yield_q_pct": q * 100.0,
        "pull_utc": meta["pull_utc"],
        "next_expiry": next_expiry,
        "year_end": year_end,
        "horizon_expiry": horizon_expiry,
    }
    # Keep the verified Dec 18 field names so the bundled snapshot still renders.
    if str(val_date) == "2026-12-18":
        as_of.update(
            {
                "fri_18dec_open": ohlc["open"],
                "fri_18dec_high": ohlc["high"],
                "fri_18dec_low": ohlc["low"],
                "fri_18dec_close": ohlc["close"],
            }
        )

    summary = {
        "as_of": as_of,
        "counts": {
            "expirations_fetched": meta["expirations_fetched"],
            "expirations_total": meta["expirations_total"],
            "contracts_total": n_total,
            "contracts_nonzero_oi": n_nonzero_oi,
            "contracts_solved": int(len(valid_df)),
            "expirations_nonzero_oi": int(exp_grp["expiry_date"].nunique()),
            "iv_brentq_mid": cnt_mid_brentq,
            "iv_brentq_last": cnt_last_brentq,
            "iv_yahoo_live": cnt_yh_used,
            "iv_put_call_parity": cnt_pcp,
            "iv_unsolved_skipped": cnt_unsolved,
            "iv_unsolved_reasons": fail_reasons,
            "iv_unsolved_near_spot_5pct": int(len(unsolved_near)),
            "iv_unsolved_near_spot_oi": float(unsolved_near["openInterest"].sum()),
            "total_oi_nonzero": float(df["openInterest"].sum()),
        },
        "spot_gex": spot_gex,
        "flips": flips,
        "sensitivities": {
            "calendar_days_T": {
                "all_expiry_net_gex_b": round(net_gex_cal_b, 4),
                "all_expiry_flip": min(cross_cal_all, key=lambda x: abs(x - spot)) if cross_cal_all else None,
            },
            "no_pcp_fallback": {
                "all_expiry_net_gex_b": round(net_gex_nopcp_b, 4),
                "all_expiry_flip": min(cross_nopcp, key=lambda x: abs(x - spot)) if cross_nopcp else None,
            },
            "le_60dte": {
                "net_gex_b": round(net_gex_le60_b, 4),
                "flip": min(cross_le60, key=lambda x: abs(x - spot)) if cross_le60 else None,
            },
        },
        "reconciliation": {
            "bs_gamma_vs_fd_h05_n": checked_fd,
            "bs_gamma_vs_fd_max_abs_err": float(max_abs_err),
            "bs_gamma_vs_fd_max_rel_err": float(max_rel_err),
            "expiry_sum_diff_m": float(exp_sum_diff),
            "strike_sum_diff_m": float(strike_sum_diff),
        },
        "top_call_walls_by_call_gex": top_call_by_call_gex,
        "top_call_walls_above_spot": top_call_above_spot,
        "top_call_walls_near_net": top_call_near_net,
        "top_put_walls_by_put_gex": top_put_by_put_gex,
        "top_put_walls_by_net_gex": top_put_walls_by_net_gex,
        "benchmark_strikes": bench_strike_rows,
        "dec31_implied_ranges": implied_ranges,
        "horizon_implied_ranges": implied_ranges,
    }

    summary_path = out_dir / "spx_gex_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved summary to {summary_path}")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Build SPX GEX tables from pulled intermediates")
    parser.add_argument("--work-dir", default=os.environ.get("SPX_GEX_WORK_DIR", ""))
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "spx-gex"))
    parser.add_argument("--val-date", default="", help="Override valuation date YYYY-MM-DD")
    return parser.parse_args(argv)


def resolve_work_dir(work_dir: str) -> Path:
    path = Path(work_dir) if work_dir else Path(tempfile.gettempdir()) / "spx_gex_work"
    path.mkdir(parents=True, exist_ok=True)
    return path


def main(argv=None):
    args = parse_args(argv)
    work_dir = resolve_work_dir(args.work_dir)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = (Path.cwd() / out_dir).resolve()
    meta = json.loads((work_dir / "spx_fetch_meta.json").read_text(encoding="utf-8"))
    df_raw = pd.read_csv(work_dir / "spx_options_raw.csv")
    summary = run_engine(
        df_raw,
        meta,
        work_dir,
        out_dir,
        val_date=args.val_date or None,
    )
    print("\n=== KEY RESULTS ===")
    for key, value in summary["spot_gex"].items():
        flip = summary["flips"][key]["primary_flip"]
        flip_str = f"{flip:.2f}" if flip is not None else "None"
        print(
            f"  {key:15s}: Net={value['net_gex_b']:+.3f}B "
            f"(Call={value['call_gex_b']:+.3f}B, Put={value['put_gex_b']:+.3f}B) | Flip={flip_str}"
        )
    return summary


if __name__ == "__main__":
    main()
