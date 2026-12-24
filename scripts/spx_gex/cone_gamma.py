#!/usr/bin/env python3
from __future__ import annotations
"""SPX probability cone for the SPX GEX page (combined package: gamma box from gamma_only/A + cone).

Cone code taken from the cone_fixed preview (cone part of its cone_gamma.py only).
The gamma box stays in gamma_box.py and is not duplicated here.
"""
"""SPX probability cone + 'How long or short gamma is the market?' box for the SPX GEX page.

Added 23 Dec 2026 (preview). Used by run_daily.py; regenerates on every daily run.

Cone method (revised 23 Dec 2026)
  For each listed SPX expiry from the next expiry to about 30 calendar days after the valuation
  close, the risk-neutral distribution is recovered from option mid prices:
  (1) forward from put-call parity (median of K + (C-P)/D for strikes within 60 points of spot);
  (2) implied vols inverted from bid/ask mids of out-of-the-money options relative to that forward
      (puts at/below F, calls above), SPXW only where an expiry has both roots, zero bids skipped;
  (3) one SVI curve in total variance, vega/spread weighted;
  (4) Breeden-Litzenberger density from the fitted curve; outside the quoted strikes the implied
      vol is held flat at the last quoted strike, and the CDF is capped at 1. No monotone clipping.
  T = trading days from the valuation close / 252 (builder convention); r = FRED DTB3.
  Quality gates per expiry: negative density mass inside the quoted strikes < 0.005,
  |mean - forward| < 2 points, ordered quantiles, and smooth 10%/90% edges across expiries.
  A failing expiry is dropped and interpolated over. If fewer than 5 expiries pass or the first
  one fails, the cone is not drawn (an error note is shown instead).
  Between expiries the quantile at probability p is interpolated linearly in total variance
  w = sigma_p^2 * T, where sigma_p = |ln(K_p / F)| / sqrt(T) with the parity forward F;
  the forward is interpolated log-linearly in T. From the close (T = 0) to the first expiry the
  cone opens from the close with the first expiry's implied quantile vols.

Gamma history
  SqueezeMetrics free daily DIX/GEX file (column gex). Only derived values are published
  (percentiles, multiple of the one-year median, statistics of next-day moves), with attribution.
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


# =============================================================== cone
# Fixed method (revised 23 Dec 2026 after the cone failed its independent check):
#  1. Forward per expiry from put-call parity: median of K + (C - P)/D over strikes within
#     60 points of spot, C and P = bid/ask mids, D = exp(-r T).
#  2. Implied vols inverted from bid/ask mids of out-of-the-money options relative to that
#     forward (puts at or below F, calls above), Black formula discounted with D; SPXW only
#     where an expiry has both roots; zero bids and mids below 0.1 skipped; strikes beyond
#     8 x 0.13 x sqrt(T) in log-moneyness skipped. T = trading days / 252 (page convention).
#  3. One SVI curve in total variance per expiry, weighted by vega/spread (weights capped at
#     their 90th percentile), best of 9 starts.
#  4. Density from the fitted curve by Breeden-Litzenberger on a wide log-moneyness grid.
#     Inside the quoted (fitted) strike range the SVI curve is used; outside it the implied
#     vol is held flat at its value at the last quoted strike on that side (simple tail).
#     The CDF is capped at 1 (and floored at 0). No monotone clipping is applied.
#  5. Quality gates per expiry (not loosened): negative density mass inside the quoted
#     strikes < 0.005; |mean - forward| < 2 points; quantiles ordered; the 10% and 90% edges
#     move smoothly across expiries (see EDGE_* below).
from scipy.optimize import brentq, least_squares

SVI_WING_K = 8 * 0.13          # strike filter: |ln(K/F)| <= 8 * 0.13 * sqrt(T)
EDGE_MAX_REL_JUMP = 0.35       # edge smoothness: |edge - F| / sqrt(T) may change by at most 35%
                               # (plus 3% of its own level as tolerance) between neighbour expiries
GATE_NEG_MASS = 0.005
GATE_MEAN_PTS = 2.0
MIN_PASSING_EXPIRIES = 5
QS_REPORT = ("p10", "p15", "p25", "p50", "p75", "p85", "p90")


def _svi(a, k):
    return a[0] + a[1] * (a[2] * (k - a[3]) + np.sqrt((k - a[3]) ** 2 + a[4] ** 2))


def _root_filter(d: pd.DataFrame) -> pd.DataFrame:
    if "contractSymbol" in d.columns:
        rt = d.contractSymbol.astype(str).str[:4]
        if (rt == "SPXW").any():
            return d[rt == "SPXW"]
    return d


def forward_pcp(d: pd.DataFrame, S0: float, D: float):
    c = d[d.type == "call"].drop_duplicates("strike").set_index("strike")
    p = d[d.type == "put"].drop_duplicates("strike").set_index("strike")
    j = c[["mid"]].join(p[["mid"]], lsuffix="_c", rsuffix="_p", how="inner")
    j = j[np.abs(j.index.values - S0) < 60]
    if len(j) < 3:
        raise RuntimeError("too few put-call pairs for the forward")
    return float(np.median(j.index.values + (j.mid_c.values - j.mid_p.values) / D)), int(len(j))


def _otm_ivs(d: pd.DataFrame, F: float, T: float, D: float):
    ks, ws, spr = [], [], []
    h = SVI_WING_K * math.sqrt(T)
    for typ, cp in (("put", -1), ("call", 1)):
        t = d[d.type == typ].drop_duplicates("strike")
        for K, bid, ask in zip(t.strike.values, t.bid.values, t.ask.values):
            K = float(K)
            if (K <= F) != (cp == -1) or abs(math.log(K / F)) > h:
                continue
            m = 0.5 * (float(bid) + float(ask))
            if m < 0.1:
                continue
            try:
                s = brentq(lambda s: D * cp * (F * norm.cdf(cp * (math.log(F / K) / s + s / 2))
                                              - K * norm.cdf(cp * (math.log(F / K) / s - s / 2))) - m, 1e-5, 3.0)
            except ValueError:
                continue
            vg = D * F * norm.pdf(math.log(F / K) / s + s / 2)
            ks.append(math.log(K / F))
            ws.append(s * s)
            spr.append(vg / max(float(ask) - float(bid), 0.05) / (2 * s))
    o = np.argsort(ks)
    return np.array(ks)[o], np.array(ws)[o], np.array(spr)[o]


def _fit_svi(k, w, W):
    sc = float(np.median(w))
    h = math.sqrt(sc)
    WW = np.minimum(W, np.percentile(W, 90))
    best = min((least_squares(lambda a: (_svi(a, k) - w) * WW, [sc * 0.5, h * g, -0.4, m * h, h],
                              bounds=([-1, 0, -0.999, -1, 1e-5], [1, 5, 0.999, 1, 2]),
                              x_scale=[sc, h, 1, h, h])
                for g in (0.2, 0.5, 1.0) for m in (0.0, 0.5, 1.0)), key=lambda z: z.cost)
    rmse = float(np.sqrt(np.mean((np.sqrt(np.maximum(_svi(best.x, k), 0)) - np.sqrt(w)) ** 2)))
    return best.x, rmse


def _cdf_curve(a, F, kL, kR, flat_tails=True, n=240001):
    G = np.linspace(-6.0, 6.0, n)
    w = _svi(a, G)
    if flat_tails:
        w = np.where(G < kL, _svi(a, kL), w)
        w = np.where(G > kR, _svi(a, kR), w)
    v = np.sqrt(np.maximum(w, 1e-12))
    C = F * norm.cdf(-G / v + v / 2) - F * np.exp(G) * norm.cdf(-G / v - v / 2)   # undiscounted call
    K = F * np.exp(G)
    cdf = 1.0 + np.gradient(C, K)
    return G, K, cdf


def rnd_expiry(d: pd.DataFrame, S0: float, T: float, r: float, q: float):
    """Risk-neutral distribution of one expiry from a parity forward, mid-price OTM IVs and an SVI fit."""
    D = math.exp(-r * T)
    d = _root_filter(d)
    d = d[(d.bid > 0) & (d.ask > 0)].copy()
    d["mid"] = 0.5 * (d.bid + d.ask)
    F, n_pairs = forward_pcp(d, S0, D)
    k, w, W = _otm_ivs(d, F, T, D)
    if len(k) < 8:
        raise RuntimeError("too few out-of-the-money mid quotes")
    a, fit_rmse_tv = _fit_svi(k, w, W)
    kL, kR = float(k.min()), float(k.max())

    G, K, cdf_raw = _cdf_curve(a, F, kL, kR, flat_tails=True)
    dens = np.gradient(cdf_raw, K)
    inq = (G >= kL) & (G <= kR)
    neg = np.clip(-dens, 0, None)
    neg_in = float(np.trapezoid(np.where(inq, neg, 0.0), K))
    neg_all = float(np.trapezoid(neg, K))
    iR = int(np.searchsorted(K, F * math.exp(kR)))
    iL = int(np.searchsorted(K, F * math.exp(kL)))
    cdf_at_last_quoted = float(cdf_raw[min(iR, len(K) - 1)])
    cdf_at_first_quoted = float(cdf_raw[iL])
    capped_amount = float(np.trapezoid(np.clip(cdf_raw - 1.0, 0, None), K))
    cdf = np.clip(cdf_raw, 0.0, 1.0)
    inversions = int(np.sum(np.diff(cdf) < -1e-12))
    cm = np.maximum.accumulate(cdf)          # only for inversion if a tiny dip exists; reported via 'inversions'
    qs = {name: float(np.interp(p, cm, K)) for name, p in PROBS.items()}
    mean = float(K[0] + np.trapezoid(1.0 - cdf, K))
    mass = float(cdf[-1] - cdf[0])

    # proof that the tail choice does not move the percentiles: same fit, SVI extrapolated into the wings
    _, K2, cdf2 = _cdf_curve(a, F, kL, kR, flat_tails=False)
    q2 = {name: float(np.interp(p, np.maximum.accumulate(np.clip(cdf2, 0.0, 1.0)), K2)) for name, p in PROBS.items()}
    tail_shift = max(abs(qs[n_] - q2[n_]) for n_ in PROBS)

    return {"F": F, "q": qs, "q_svi_wings": q2, "tail_shift_max_pts": tail_shift,
            "cdf_left": float(cdf[0]), "cdf_right": float(cdf[-1]), "mass_in_grid": mass,
            "neg_density_mass": neg_in, "neg_density_mass_all": neg_all,
            "cdf_at_last_quoted_strike": cdf_at_last_quoted, "cdf_at_first_quoted_strike": cdf_at_first_quoted,
            "cdf_capped_excess_integral": capped_amount, "cdf_inversions": inversions,
            "quoted_strike_range": [F * math.exp(kL), F * math.exp(kR)],
            "mean": mean, "n_strikes": int(len(k)), "n_parity_pairs": n_pairs,
            "svi_params": [float(v) for v in a], "fit_rmse_total_vol": fit_rmse_tv / math.sqrt(T)}


# --------------------------------------------------------------- stricter negative-mass count (disclosure only)
# Same construction as fix2/try2.py: analytic Black-Scholes CDF by central finite difference of the
# undiscounted call; the downward CDF jumps (atoms) caused by the flat-tail slope kink at the first and
# last quoted strike are added to the continuous negative density strictly inside the quoted strikes.
# This count is NOT a gate. It is only reported in the weakness line under the cone.
def strict_neg_mass(d: pd.DataFrame, S0: float, T: float, r: float):
    def call(F, k, w):
        v = np.sqrt(np.maximum(w, 1e-14))
        return F * norm.cdf(-k / v + v / 2) - F * np.exp(k) * norm.cdf(-k / v - v / 2)

    def wfun(a, k, kL, kR, flat):
        kk = np.clip(k, kL, kR) if flat else k
        return _svi(a, kk)

    def cdf_at(F, a, k, kL, kR, flat, h):
        return 1.0 + (call(F, k + h, wfun(a, k + h, kL, kR, flat)) - call(F, k - h, wfun(a, k - h, kL, kR, flat))) / (F * (np.exp(k + h) - np.exp(k - h)))

    D = math.exp(-r * T)
    d0 = _root_filter(d)
    d0 = d0[(d0.bid > 0) & (d0.ask > 0)].copy()
    d0["mid"] = 0.5 * (d0.bid + d0.ask)
    F, _ = forward_pcp(d0, S0, D)
    k, w, W = _otm_ivs(d0, F, T, D)
    if len(k) < 8:
        raise RuntimeError("too few out-of-the-money mid quotes")
    a, _ = _fit_svi(k, w, W)
    kL, kR = float(k.min()), float(k.max())
    H = 1e-5
    hh = 1e-4

    def one_sided(k1, k2, flat):
        kk1, kk2 = np.array([k1]), np.array([k2])
        return float((1 + (call(F, kk2, wfun(a, kk2, kL, kR, flat)) - call(F, kk1, wfun(a, kk1, kL, kR, flat))) / (F * (np.exp(kk2) - np.exp(kk1))))[0])

    cF_R = one_sided(kR, kR + 2 * hh, True)
    cF_L = one_sided(kL - 2 * hh, kL, True)
    cI_R = one_sided(kR - 2 * hh, kR, False)
    cI_L = one_sided(kL, kL + 2 * hh, False)
    atomR = cF_R - cI_R
    atomL = cI_L - cF_L
    G = np.linspace(-6, 6, 1200001)
    K = F * np.exp(G)
    inside = (G >= kL + 3 * H) & (G <= kR - 3 * H)
    cdf_flat = cdf_at(F, a, G, kL, kR, True, H)
    dens = np.gradient(cdf_flat, K)
    negc = float(np.trapezoid(np.where(inside, np.clip(-dens, 0, None), 0), K))
    return {"neg_continuous_inside": negc, "atom_right": atomR, "atom_left": atomL,
            "neg_strict": negc + max(-atomR, 0) + max(-atomL, 0)}


def strict_counts(spx_df, S0, val_date, r, trading_days_between, horizon_cal=30):
    """Stricter count over the cone's expiries, plus later expiries up to the first Friday on or after
    the cone horizon end (on 22 Dec 2026: cone horizon to 21 Jan, extended to Friday 22 Jan)."""
    exps = sorted(e for e in spx_df.expiry_date.unique() if dt.date.fromisoformat(e) > val_date)
    end_target = val_date + dt.timedelta(days=horizon_cal)
    use = [e for e in exps if dt.date.fromisoformat(e) <= end_target]
    after = [e for e in exps if dt.date.fromisoformat(e) > end_target]
    if after and (not use or dt.date.fromisoformat(use[-1]) < end_target - dt.timedelta(days=3)):
        use.append(after[0])
    ext_end = end_target
    while ext_end.weekday() != 4:
        ext_end += dt.timedelta(days=1)
    ext = list(use) + [e for e in exps if end_target < dt.date.fromisoformat(e) <= ext_end and e not in use]
    rows = []
    for e in ext:
        d = spx_df[spx_df.expiry_date == e]
        T = trading_days_between(val_date, dt.date.fromisoformat(e)) / 252.0
        try:
            z = strict_neg_mass(d, S0, T, r)
            z["error"] = None
        except Exception as ex:
            z = {"neg_strict": None, "error": f"{type(ex).__name__}: {ex}"}
        z["expiry"] = e
        z["in_cone_set"] = e in use
        rows.append(z)
    return rows


def _tdays(trading_days_between, a: dt.date, b: dt.date) -> int:
    return trading_days_between(a, b)


def build_cone(spx_df: pd.DataFrame, daily_spx: pd.DataFrame, S0: float, val_date: dt.date, r: float, q: float,
               trading_days_between, is_trading_day, horizon_cal: int = 30):
    exps = sorted(e for e in spx_df.expiry_date.unique() if dt.date.fromisoformat(e) > val_date)
    end_target = val_date + dt.timedelta(days=horizon_cal)
    use = [e for e in exps if dt.date.fromisoformat(e) <= end_target]
    after = [e for e in exps if dt.date.fromisoformat(e) > end_target]
    if after and (not use or dt.date.fromisoformat(use[-1]) < end_target - dt.timedelta(days=3)):
        use.append(after[0])
    nodes = []
    all_nodes = []
    for e in use:
        d = spx_df[spx_df.expiry_date == e]
        ed = dt.date.fromisoformat(e)
        T = trading_days_between(val_date, ed) / 252.0
        katm = float(d.iloc[(d.strike - S0).abs().argsort()].strike.iloc[0])
        ivatm = float(d[d.strike == katm].iv.mean())
        c = d[(d.strike == katm) & (d.type == "call")]
        p = d[(d.strike == katm) & (d.type == "put")]

        def mid(x):
            if not len(x):
                return float("nan")
            if x.bid.iloc[0] > 0 and x.ask.iloc[0] > 0:
                return 0.5 * (float(x.bid.iloc[0]) + float(x.ask.iloc[0]))
            return float(x.lastPrice.iloc[0])
        strad = mid(c) + mid(p)
        try:
            res = rnd_expiry(d, S0, T, r, q)
            err = None
        except Exception as ex:
            res, err = None, f"{type(ex).__name__}: {ex}"
        nd = {"date": e, "cal_days": (ed - val_date).days, "td": int(round(T * 252)), "T": T,
              "atm_strike": katm, "atm_iv": ivatm,
              "atm_sigma_pts": S0 * ivatm * math.sqrt(T), "atm_straddle": strad, "error": err}
        if res is not None:
            nd.update({"F": res["F"], "q": res["q"]})
            nd["checks"] = {k: res[k] for k in (
                "cdf_left", "cdf_right", "mass_in_grid", "neg_density_mass", "neg_density_mass_all", "mean",
                "n_strikes", "n_parity_pairs", "cdf_at_last_quoted_strike", "cdf_at_first_quoted_strike",
                "cdf_capped_excess_integral", "cdf_inversions", "quoted_strike_range", "tail_shift_max_pts",
                "fit_rmse_total_vol", "svi_params")}
            nd["q_svi_wings"] = res["q_svi_wings"]
        all_nodes.append(nd)

    # ---- quality gates per expiry
    gate_rows = []
    for nd in all_nodes:
        fails = []
        if nd["error"] is not None:
            fails.append("fit failed: " + nd["error"])
        else:
            ck = nd["checks"]
            qq = nd["q"]
            if not ck["neg_density_mass"] < GATE_NEG_MASS:
                fails.append(f"negative density mass inside quoted strikes {ck['neg_density_mass']:.5f} >= {GATE_NEG_MASS}")
            if not abs(ck["mean"] - nd["F"]) < GATE_MEAN_PTS:
                fails.append(f"|mean - forward| {abs(ck['mean'] - nd['F']):.2f} >= {GATE_MEAN_PTS}")
            if not (qq["p10"] <= qq["p15"] <= qq["p25"] <= qq["p50"] <= qq["p75"] <= qq["p85"] <= qq["p90"]):
                fails.append("crossing quantiles")
        nd["gate_fail"] = fails
    # edge smoothness across consecutive expiries (scaled distance of p10 / p90 from the forward)
    def scaled(nd, name):
        return abs(nd["q"][name] - nd["F"]) / math.sqrt(nd["T"])
    ok_idx = [i for i, nd in enumerate(all_nodes) if not nd["gate_fail"]]
    for name in ("p10", "p90"):
        for a_i, b_i in zip(ok_idx[:-1], ok_idx[1:]):
            va, vb = scaled(all_nodes[a_i], name), scaled(all_nodes[b_i], name)
            rel = abs(vb - va) / max(va, 1e-9)
            if rel > EDGE_MAX_REL_JUMP:
                all_nodes[b_i]["gate_fail"].append(
                    f"{name} edge jump {rel:.2f} vs previous passing expiry {all_nodes[a_i]['date']} > {EDGE_MAX_REL_JUMP}")
    for nd in all_nodes:
        gate_rows.append({"expiry": nd["date"], "passed": not nd["gate_fail"], "failures": list(nd["gate_fail"])})
    nodes = [nd for nd in all_nodes if not nd["gate_fail"]]
    dropped = [g for g in gate_rows if not g["passed"]]
    first_failed = bool(all_nodes and all_nodes[0]["gate_fail"])
    if len(nodes) < MIN_PASSING_EXPIRIES or first_failed:
        raise RuntimeError(f"cone quality gates: {len(nodes)} expiries passed (need {MIN_PASSING_EXPIRIES})"
                           + ("; the first expiry failed" if first_failed else ""))

    if len(nodes) < 2:
        raise RuntimeError("not enough expiries for the cone")

    # ---- interpolation grid: every trading day from the close to the last expiry, plus listed expiries
    last = dt.date.fromisoformat(nodes[-1]["date"])
    grid_dates = []
    dd = val_date
    while dd < last:
        dd = dd + dt.timedelta(days=1)
        if is_trading_day(dd):
            grid_dates.append(dd)
    for nd in nodes:
        ed = dt.date.fromisoformat(nd["date"])
        if ed not in grid_dates:
            grid_dates.append(ed)
    grid_dates = sorted(set(grid_dates))

    def T_of(dd):
        return trading_days_between(val_date, dd) / 252.0

    node_T = [0.0] + [nd["T"] for nd in nodes]
    curves = {name: [S0] for name in PROBS}
    fwds = [S0]
    for dd in grid_dates:
        T = T_of(dd)
        j = int(np.searchsorted(node_T, T, side="left"))
        j = min(max(j, 1), len(node_T) - 1)
        Ta, Tb = node_T[j - 1], node_T[j]
        a = nodes[j - 2] if j >= 2 else None
        b = nodes[j - 1]
        w = 0.0 if Tb == Ta else (T - Ta) / (Tb - Ta)
        Fa = S0 if a is None else a["F"]
        F = math.exp(math.log(Fa) + w * (math.log(b["F"]) - math.log(Fa)))
        fwds.append(F)
        for name in PROBS:
            Kb = b["q"][name]
            sb2 = math.log(Kb / b["F"]) ** 2 / b["T"]
            if a is None:
                s2 = sb2
            else:
                Ka = a["q"][name]
                sa2 = math.log(Ka / a["F"]) ** 2 / a["T"]
                s2 = sa2 + w * (sb2 - sa2)
            sgn = 1.0 if (Kb >= b["F"]) else -1.0
            if a is not None and (Ka >= a["F"]) != (Kb >= b["F"]):
                sgn = 1.0 if (Kb >= b["F"]) else -1.0
            curves[name].append(F * math.exp(sgn * math.sqrt(max(s2, 0.0) * T)))

    # ---- table rows: next expiry, 31 Dec (or nearest listed), last date
    nxt = nodes[0]["date"]
    ye = dt.date(val_date.year, 12, 31) if val_date.month == 12 else dt.date(val_date.year + 1, 12, 31)
    listed = [nd["date"] for nd in nodes]
    if ye.isoformat() in listed:
        ye_key = ye.isoformat()
    else:
        ye_key = min(listed, key=lambda e: abs((dt.date.fromisoformat(e) - ye).days))
    keys = []
    for k in (nxt, ye_key, nodes[-1]["date"]):
        if k not in keys:
            keys.append(k)
    table = []
    for k in keys:
        i = grid_dates.index(dt.date.fromisoformat(k)) + 1
        row = {"date": k, "spot": S0}
        for b, (lo_n, hi_n) in BANDS.items():
            lo_v, hi_v = curves[lo_n][i], curves[hi_n][i]
            row[b] = {"low": lo_v, "high": hi_v, "low_pct": (lo_v / S0 - 1) * 100, "high_pct": (hi_v / S0 - 1) * 100}
        row["median"] = curves["p50"][i]
        row["label"] = ("next expiry" if k == nxt else "") + (" / " if k == nxt and k == ye_key else "") + \
                       ("31 Dec" if k == ye_key else "") + (" / " if (k == ye_key or k == nxt) and k == nodes[-1]["date"] and (k != nxt or k == ye_key) else "") + \
                       ("last cone date" if k == nodes[-1]["date"] else "")
        table.append(row)

    # ---- checks
    checks = {"per_expiry": [], "monotone_widths": True, "no_crossing": True, "widths_grow_with_horizon": True}
    for nd in nodes:
        qq = nd["q"]
        widths = {b: qq[hi_n] - qq[lo_n] for b, (lo_n, hi_n) in BANDS.items()}
        order_ok = qq["p10"] <= qq["p15"] <= qq["p25"] <= qq["p50"] <= qq["p75"] <= qq["p85"] <= qq["p90"]
        one_sig_half = (qq["s_hi"] - qq["s_lo"]) / 2.0
        checks["per_expiry"].append({
            "expiry": nd["date"], "ordered": bool(order_ok),
            "mass_in_grid": nd["checks"]["mass_in_grid"], "cdf_left": nd["checks"]["cdf_left"],
            "cdf_right": nd["checks"]["cdf_right"], "neg_density_mass": nd["checks"]["neg_density_mass"],
            "mean": nd["checks"]["mean"], "forward": nd["F"],
            "mean_vs_forward_pct": (nd["checks"]["mean"] / nd["F"] - 1) * 100,
            "mean_minus_forward_pts": nd["checks"]["mean"] - nd["F"],
            "neg_density_mass_all_strikes": nd["checks"]["neg_density_mass_all"],
            "cdf_at_last_quoted_strike": nd["checks"]["cdf_at_last_quoted_strike"],
            "cdf_at_first_quoted_strike": nd["checks"]["cdf_at_first_quoted_strike"],
            "quoted_strike_range": nd["checks"]["quoted_strike_range"],
            "tail_shift_max_pts": nd["checks"]["tail_shift_max_pts"],
            "fit_rmse_total_vol": nd["checks"]["fit_rmse_total_vol"],
            "quantiles": {n_: qq[n_] for n_ in QS_REPORT},
            "quantiles_svi_wings": {n_: nd["q_svi_wings"][n_] for n_ in QS_REPORT},
            "one_sigma_half_width": one_sig_half, "atm_sigma_pts": nd["atm_sigma_pts"],
            "ratio_to_atm_sigma": one_sig_half / nd["atm_sigma_pts"] if nd["atm_sigma_pts"] else None,
            "atm_straddle": nd["atm_straddle"],
            "straddle_implied_sigma": nd["atm_straddle"] * math.sqrt(math.pi / 2) if nd["atm_straddle"] == nd["atm_straddle"] else None,
            "widths": widths})
        if not order_ok:
            checks["no_crossing"] = False
    for i in range(1, len(grid_dates) + 1):
        vals = [curves[n][i] for n in ("p10", "p15", "p25", "p50", "p75", "p85", "p90")]
        if any(vals[j] > vals[j + 1] + 1e-6 for j in range(len(vals) - 1)):
            checks["no_crossing"] = False
        if i > 1:
            for b, (lo_n, hi_n) in BANDS.items():
                if (curves[hi_n][i] - curves[lo_n][i]) < (curves[hi_n][i - 1] - curves[lo_n][i - 1]) - 1e-6:
                    checks["widths_grow_with_horizon"] = False
    for i in range(1, len(grid_dates) + 1):
        w50 = curves["p75"][i] - curves["p25"][i]
        w70 = curves["p85"][i] - curves["p15"][i]
        w80 = curves["p90"][i] - curves["p10"][i]
        if not (w50 <= w70 + 1e-6 <= w80 + 2e-6):
            checks["monotone_widths"] = False
    checks["gates"] = {"neg_density_mass_inside_quotes_lt": GATE_NEG_MASS, "abs_mean_minus_forward_lt_pts": GATE_MEAN_PTS,
                       "edge_max_rel_jump": EDGE_MAX_REL_JUMP, "min_passing_expiries": MIN_PASSING_EXPIRIES,
                       "per_expiry": gate_rows, "dropped": dropped,
                       "definition_edge_smoothness": "scaled edge |quantile - F| / sqrt(T) for p10 and p90; relative change between consecutive passing expiries must be <= edge_max_rel_jump"}
    checks["max_abs_mean_minus_forward_pts"] = max(abs(c["mean_minus_forward_pts"]) for c in checks["per_expiry"])
    checks["max_abs_mean_vs_forward_pct"] = max(abs(c["mean_vs_forward_pct"]) for c in checks["per_expiry"])
    checks["min_mass_in_grid"] = min(c["mass_in_grid"] for c in checks["per_expiry"])

    hist = daily_spx[daily_spx.date <= val_date.isoformat()].tail(21)
    history = [{"date": str(a), "close": float(b)} for a, b in zip(hist.date, hist.close)]

    try:
        strict_rows = strict_counts(spx_df, S0, val_date, r, trading_days_between, horizon_cal)
    except Exception as ex:
        strict_rows = None
        print("strict negative-mass count failed:", ex)
    checks["strict"] = strict_rows

    return {"val_date": val_date.isoformat(), "spot": S0, "r": r, "q": q,
            "nodes": nodes, "grid_dates": [val_date.isoformat()] + [d.isoformat() for d in grid_dates],
            "curves": curves, "forwards": fwds, "table": table, "table_keys": keys,
            "next_expiry": nxt, "year_end_key": ye_key, "last_date": nodes[-1]["date"],
            "history": history, "checks": checks}


# =============================================================== rendering
CONE_CSS = """
.cone-card,.gamma-card{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:16px 18px;box-shadow:var(--shadow)}
.cg-svg{display:block;width:100%;height:auto}
.cg-m{display:none}
.cone-legend{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:12px;color:var(--text-2);margin:8px 0 2px}
.cone-legend span{display:inline-flex;align-items:center;gap:6px}
.cone-legend i{display:inline-block;width:18px;height:10px;border-radius:2px}
.cone-legend i.ln{height:0;border-top:2px dashed;background:transparent!important;border-radius:0}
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
.gamma-card a,.cone-card a{color:var(--accent)}
table.gtab td.l,table.gtab th.l{white-space:normal}
.gtab-note{font-size:12px;color:var(--text-2);margin:6px 0 0}
.cone-fallback{font-size:13px;margin:0 0 10px;padding:8px 10px;border:1px solid #d9a441;border-radius:8px;background:rgba(217,164,65,.12)}
@media (max-width:640px){.cg-d{display:none}.cg-m{display:block}.gmarks{grid-template-columns:minmax(0,1fr)}.cone-card,.gamma-card{padding:12px 12px}.gv{font-size:15.5px}}
"""

C80, C70, C50 = "#dbe7f6", "#b3cdee", "#7ea6dc"
HIST_COL = "#14305a"


def _band_path(xs, up, dn):
    pts = [f"{x:.1f},{y:.1f}" for x, y in zip(xs, up)] + [f"{x:.1f},{y:.1f}" for x, y in zip(xs[::-1], dn[::-1])]
    return "M" + " L".join(pts) + " Z"


def cone_svg_mobile(cone, levels):
    W, H = 380, 560
    L, Rr, T = 44, 8, 50
    ph = 330
    hist = cone["history"]
    gd = cone["grid_dates"]
    cv = cone["curves"]
    hdates = [h["date"] for h in hist]
    hdates_pre = hdates[:-1] if hdates and hdates[-1] == gd[0] else hdates
    all_dates = hdates_pre + gd
    n = len(all_dates)
    xs_all = [L + (W - L - Rr) * i / (n - 1) for i in range(n)]
    x_of = {d: xs_all[i] for i, d in enumerate(all_dates)}
    off = len(hdates_pre)
    xc = [xs_all[off + i] for i in range(len(gd))]
    ys = [h["close"] for h in hist] + cv["p10"] + cv["p90"]
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.06
    lo -= pad
    hi += pad
    Y = lambda v: T + (hi - v) / (hi - lo) * ph
    fs = 11
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="SPX probability cone: option-implied 50, 70 and 80 percent ranges" class="cg-svg cg-m">']
    o.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
    o.append(f'<text x="{L}" y="18" font-size="14" font-weight="700" fill="#0f172a">SPX probability cone (option-implied)</text>')
    o.append(f'<text x="{L}" y="34" font-size="{fs}" fill="#475569">{_day(gd[0])} close {_fmt(cone["spot"],2)} to {_day(gd[-1])} · bands 50/70/80%</text>')
    rng = hi - lo
    step = 100 if rng < 900 else 200
    y0 = math.ceil(lo / step) * step
    while y0 <= hi:
        o.append(f'<line x1="{L}" x2="{W-Rr}" y1="{Y(y0):.1f}" y2="{Y(y0):.1f}" stroke="#e8ecf2"/>'
                 f'<text x="{L-4}" y="{Y(y0)+4:.1f}" font-size="{fs}" text-anchor="end" fill="#64748b">{y0:,.0f}</text>')
        y0 += step
    for b, col in (("p10", C80), ("p15", C70), ("p25", C50)):
        up_n = {"p10": "p90", "p15": "p85", "p25": "p75"}[b]
        o.append(f'<path d="{_band_path(xc, [Y(v) for v in cv[up_n]], [Y(v) for v in cv[b]])}" fill="{col}"/>')
    for b in ("p10", "p90"):
        o.append('<polyline points="' + " ".join(f"{x:.1f},{Y(v):.1f}" for x, v in zip(xc, cv[b])) + '" fill="none" stroke="#7ea6dc" stroke-width="1"/>')
    o.append('<polyline points="' + " ".join(f"{x:.1f},{Y(v):.1f}" for x, v in zip(xc, cv["p50"])) + '" fill="none" stroke="#1e3a8a" stroke-width="1.6" stroke-dasharray="4 3"/>')
    hx = [x_of[h["date"]] for h in hist]
    o.append('<polyline points="' + " ".join(f"{x:.1f},{Y(h['close']):.1f}" for x, h in zip(hx, hist)) + f'" fill="none" stroke="{HIST_COL}" stroke-width="2"/>')
    o.append(f'<circle cx="{xc[0]:.1f}" cy="{Y(cone["spot"]):.1f}" r="3.5" fill="{HIST_COL}"/>')
    keys = cone["table_keys"]
    for k in keys:
        x = x_of[k]
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{T+ph}" stroke="#94a3b8" stroke-dasharray="2 3"/>')
    # level lines; labels collected into a key under the chart
    key_items = []
    for val, lab, col in sorted(levels, key=lambda z: -z[0]):
        y = Y(val)
        o.append(f'<line x1="{L}" x2="{W-Rr}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="1.3" stroke-dasharray="6 4"/>')
        key_items.append((lab, val, col))
    # band-edge labels at the key dates
    rows_by_date = {r["date"]: r for r in cone["table"]}
    for ki, k in enumerate(keys):
        x = x_of[k]
        row = rows_by_date[k]
        last = ki == len(keys) - 1
        if ki == 0 and not last and x_of[keys[1]] - x < 68:
            continue  # short cone: labels would overprint those of the next key date; the table below has the numbers
        if ki == 0 and not last:
            # first key date: stack the labels outside the bands so they do not cover the price line
            hi80, hi50 = Y(row["80"]["high"]), Y(row["50"]["high"])
            lo50, lo80 = Y(row["50"]["low"]), Y(row["80"]["low"])
            for v, yy_ in ((row["80"]["high"], hi80 - 17), (row["50"]["high"], hi80 - 5),
                           (row["50"]["low"], lo80 + 13), (row["80"]["low"], lo80 + 25)):
                o.append(f'<text x="{x+3:.1f}" y="{yy_:.1f}" font-size="{fs}" text-anchor="start" fill="#0f172a" stroke="#ffffff" stroke-width="3" paint-order="stroke">{_fmt(v)}</text>')
            continue
        anchor = "end" if last else "start"
        dx = -3 if last else 4
        for b, v, dy in (("80", row["80"]["high"], -4), ("50", row["50"]["high"], -4),
                         ("50", row["50"]["low"], 12), ("80", row["80"]["low"], 12)):
            o.append(f'<text x="{x+dx:.1f}" y="{Y(v)+dy:.1f}" font-size="{fs}" text-anchor="{anchor}" fill="#0f172a" stroke="#ffffff" stroke-width="3" paint-order="stroke">{_fmt(v)}</text>')
    for d in sorted(set([all_dates[0]] + keys)):
        x = x_of[d]
        anchor = "start" if d == all_dates[0] else ("end" if d == gd[-1] else ("end" if d == keys[0] else "start"))
        ddx = -3 if d == keys[0] else (3 if (d in keys and d != gd[-1] and d != keys[0]) else 0)
        o.append(f'<text x="{x+ddx:.1f}" y="{T+ph+16}" font-size="{fs}" text-anchor="{anchor}" fill="#0f172a" font-weight="700">{_day(d)}</text>')
    yy = T + ph + 40
    o.append(f'<text x="{L}" y="{yy}" font-size="{fs}" fill="#64748b">Solid: SPX closes, last 20 sessions · dashed: median</text>')
    yy += 18
    o.append(f'<text x="{L}" y="{yy}" font-size="{fs}" font-weight="600" fill="#334155">Dashed level lines:</text>')
    for lab, val, col in key_items:
        yy += 16
        o.append(f'<line x1="{L}" x2="{L+22}" y1="{yy-4}" y2="{yy-4}" stroke="{col}" stroke-width="2" stroke-dasharray="5 3"/>')
        o.append(f'<text x="{L+28}" y="{yy}" font-size="{fs}" fill="{col}" font-weight="600">{_esc(lab)} {_fmt(val)}</text>')
    o.append("</svg>")
    H_fit = int(math.ceil(yy + 10))
    o[0] = o[0].replace(f'viewBox="0 0 {W} {H}"', f'viewBox="0 0 {W} {H_fit}"')
    return "".join(o)


def cone_svg(cone, levels, mobile=False):
    if mobile:
        return cone_svg_mobile(cone, levels)
    W, H = (380, 470) if mobile else (760, 440)
    L, Rr, T, B = (46, 8, 58, 46) if mobile else (58, 112, 40, 48)
    pw, ph = W - L - Rr, H - T - B
    hist = cone["history"]
    gd = cone["grid_dates"]
    cv = cone["curves"]
    # x positions: history dates then cone dates (grid includes val date at index 0)
    hdates = [h["date"] for h in hist]
    if hdates and hdates[-1] == gd[0]:
        hdates_pre = hdates[:-1]
    else:
        hdates_pre = hdates
    all_dates = hdates_pre + gd
    n = len(all_dates)
    xs_all = [L + pw * i / (n - 1) for i in range(n)]
    x_of = {d: xs_all[i] for i, d in enumerate(all_dates)}
    off = len(hdates_pre)
    xc = [xs_all[off + i] for i in range(len(gd))]
    ys = [h["close"] for h in hist] + cv["p10"] + cv["p90"] + [lv[0] for lv in levels]
    lo, hi = min(ys), max(ys)
    pad = (hi - lo) * 0.06
    lo -= pad
    hi += pad
    Y = lambda v: T + (hi - v) / (hi - lo) * ph
    fs = 11 if mobile else 11.5
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="SPX probability cone: option-implied 50, 70 and 80 percent ranges" class="cg-svg {"cg-m" if mobile else "cg-d"}">']
    o.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>')
    title = "SPX probability cone: option-implied ranges"
    o.append(f'<text x="{L}" y="20" font-size="{14 if mobile else 15}" font-weight="700" fill="#0f172a">{title}</text>')
    sub = f'From the {_day(gd[0])} close {_fmt(cone["spot"],2)} to {_day(gd[-1])}'
    o.append(f'<text x="{L}" y="36" font-size="{fs}" fill="#475569">{sub}</text>')
    if mobile:
        o.append(f'<text x="{L}" y="50" font-size="{fs}" fill="#475569">Bands: 50% / 70% / 80% (dark to light)</text>')
    # y grid
    rng = hi - lo
    step = 100 if rng < 900 else 200
    y0 = math.ceil(lo / step) * step
    while y0 <= hi:
        o.append(f'<line x1="{L}" x2="{W-Rr}" y1="{Y(y0):.1f}" y2="{Y(y0):.1f}" stroke="#e8ecf2"/>'
                 f'<text x="{L-5}" y="{Y(y0)+4:.1f}" font-size="{fs}" text-anchor="end" fill="#64748b">{y0:,.0f}</text>')
        y0 += step
    # bands
    for b, col in (("p10", C80), ("p15", C70), ("p25", C50)):
        up_n = {"p10": "p90", "p15": "p85", "p25": "p75"}[b]
        o.append(f'<path d="{_band_path(xc, [Y(v) for v in cv[up_n]], [Y(v) for v in cv[b]])}" fill="{col}"/>')
    for b in ("p10", "p90"):
        o.append('<polyline points="' + " ".join(f"{x:.1f},{Y(v):.1f}" for x, v in zip(xc, cv[b])) + f'" fill="none" stroke="#7ea6dc" stroke-width="1"/>')
    o.append('<polyline points="' + " ".join(f"{x:.1f},{Y(v):.1f}" for x, v in zip(xc, cv["p50"])) + '" fill="none" stroke="#1e3a8a" stroke-width="1.6" stroke-dasharray="4 3"/>')
    # history
    hx = [x_of[h["date"]] for h in hist]
    o.append('<polyline points="' + " ".join(f"{x:.1f},{Y(h['close']):.1f}" for x, h in zip(hx, hist)) + f'" fill="none" stroke="{HIST_COL}" stroke-width="2"/>')
    o.append(f'<circle cx="{xc[0]:.1f}" cy="{Y(cone["spot"]):.1f}" r="3.5" fill="{HIST_COL}"/>')
    # vertical markers at close and key dates
    keys = cone["table_keys"]
    for k in keys:
        x = x_of[k]
        o.append(f'<line x1="{x:.1f}" x2="{x:.1f}" y1="{T}" y2="{T+ph}" stroke="#94a3b8" stroke-dasharray="2 3"/>')
    # level lines
    lab_y = []
    for val, lab, col in sorted(levels, key=lambda z: -z[0]):
        y = Y(val)
        o.append(f'<line x1="{L}" x2="{W-Rr}" y1="{y:.1f}" y2="{y:.1f}" stroke="{col}" stroke-width="1.3" stroke-dasharray="6 4"/>')
        if mobile:
            o.append(f'<text x="{L+3}" y="{y-3:.1f}" font-size="{fs}" font-weight="600" fill="{col}" stroke="#ffffff" stroke-width="3" paint-order="stroke">{_esc(lab)} {_fmt(val)}</text>')
        else:
            yy = y + 4
            while any(abs(yy - p) < 13 for p in lab_y):
                yy += 13
            lab_y.append(yy)
            if lab.endswith(")") and " (" in lab:
                # fallback only: dated labels are too long for the right margin on one line
                _n, _d = lab.rsplit(" (", 1)
                o.append(f'<text x="{W-Rr+6}" y="{yy:.1f}" font-size="{fs}" font-weight="600" fill="{col}">{_esc(_n)}</text>')
                o.append(f'<text x="{W-Rr+6}" y="{yy+13:.1f}" font-size="{fs}" font-weight="600" fill="{col}">({_esc(_d)} {_fmt(val)}</text>')
                lab_y.append(yy + 13)
            else:
                o.append(f'<text x="{W-Rr+6}" y="{yy:.1f}" font-size="{fs}" font-weight="600" fill="{col}">{_esc(lab)} {_fmt(val)}</text>')
    # edge labels at key dates
    rows_by_date = {r["date"]: r for r in cone["table"]}
    for ki, k in enumerate(keys):
        x = x_of(k) if callable(x_of) else x_of[k]
        row = rows_by_date[k]
        last = (ki == len(keys) - 1)
        if mobile:
            anchor = "end" if last else "middle"
            dx = -3 if last else 0
            items = [("80", row["80"]["high"], -4), ("50", row["50"]["high"], -4),
                     ("50", row["50"]["low"], 12), ("80", row["80"]["low"], 12)]
            for b, v, dy in items:
                o.append(f'<text x="{x+dx:.1f}" y="{Y(v)+dy:.1f}" font-size="10.5" text-anchor="{anchor}" fill="#0f172a" stroke="#ffffff" stroke-width="3" paint-order="stroke">{_fmt(v)}</text>')
        else:
            anchor = "end" if last else ("start" if ki == 0 else "middle")
            dx = -4 if last else (6 if ki == 0 else 0)
            o.append(f'<text x="{x+dx:.1f}" y="{Y(row["80"]["high"])-16:.1f}" font-size="10.5" text-anchor="{anchor}" fill="#334155" stroke="#ffffff" stroke-width="3" paint-order="stroke">80%: {_fmt(row["80"]["high"])}</text>')
            o.append(f'<text x="{x+dx:.1f}" y="{Y(row["80"]["high"])-4:.1f}" font-size="10.5" text-anchor="{anchor}" fill="#0f172a" font-weight="600" stroke="#ffffff" stroke-width="3" paint-order="stroke">50%: {_fmt(row["50"]["high"])}</text>')
            o.append(f'<text x="{x+dx:.1f}" y="{Y(row["80"]["low"])+13:.1f}" font-size="10.5" text-anchor="{anchor}" fill="#0f172a" font-weight="600" stroke="#ffffff" stroke-width="3" paint-order="stroke">50%: {_fmt(row["50"]["low"])}</text>')
            o.append(f'<text x="{x+dx:.1f}" y="{Y(row["80"]["low"])+25:.1f}" font-size="10.5" text-anchor="{anchor}" fill="#334155" stroke="#ffffff" stroke-width="3" paint-order="stroke">80%: {_fmt(row["80"]["low"])}</text>')
    # x labels
    lab_dates = [all_dates[0]] + [k for k in keys]
    if mobile:
        lab_dates = [all_dates[0]] + [k for k in keys]
    else:
        lab_dates = [all_dates[0]] + [k for k in keys]
    seen = set()
    for d in sorted(set(lab_dates)):
        if d in seen:
            continue
        seen.add(d)
        x = x_of[d]
        bold = d in keys or d == gd[0]
        anchor = "start" if d == all_dates[0] else ("end" if d == gd[-1] else "middle")
        o.append(f'<text x="{x:.1f}" y="{T+ph+16}" font-size="{fs}" text-anchor="{anchor}" fill="{"#0f172a" if bold else "#64748b"}" font-weight="{700 if bold else 400}">{_day(d)}</text>')
    o.append(f'<text x="{L}" y="{H-6}" font-size="{10.5 if mobile else 11}" fill="#64748b">{"Solid: last 20 sessions of SPX closes. Dashed blue: median." if mobile else "Solid line: SPX closes, last 20 sessions · dashed blue: median · bands widen across listed expiries"}</text>')
    o.append("</svg>")
    return "".join(o)


def _fallback_expired(cone, row_date):
    """Fallback only: True if the row's date is on or before the run's valuation date."""
    rv = cone.get("run_val_date")
    return bool(rv) and str(row_date) <= str(rv)


def _fallback_label(cone, r):
    """Fallback only: label of a table row; past dates are marked 'expired' and lose 'next expiry'."""
    lab = r["label"]
    if not _fallback_expired(cone, r["date"]):
        return lab
    parts = [p.strip() for p in str(lab).split("/")]
    parts = [p for p in parts if p and p != "next expiry"]
    return " / ".join(["expired"] + parts)


def _cone_end(cone):
    return cone.get("last_date") or (cone.get("grid_dates") or [None])[-1]


def mobile_cone_tables(cone):
    out = []
    for r in cone["table"]:
        trs = ""
        for b in ("50", "70", "80"):
            x = r[b]
            trs += (f'<tr><td class="l">{b}%</td><td>{_fmt(x["low"])} – {_fmt(x["high"])}</td>'
                    f'<td>{x["low_pct"]:+.1f}% / {x["high_pct"]:+.1f}%</td></tr>')
        _lab = _fallback_label(cone, r) if cone.get("status") == "fallback" else r["label"]
        out.append(f'<div class="mtitle"><b>{_day(r["date"])} {pd.Timestamp(r["date"]).year}</b> · {_esc(_lab)} · median {_fmt(r["median"])}</div>'
                   f'<table class="gtab mtab"><tr><th class="l">Range</th><th>SPX points</th><th>vs close</th></tr>{trs}</table>')
    return "".join(out)


def _dl(d):
    t = pd.Timestamp(d)
    return f"{t.day} {t.strftime('%b')}"


def weakness_line(cone):
    """Plain-English disclosure under the cone, computed from this run's checks."""
    gates = cone.get("checks", {}).get("gates", {}).get("per_expiry") or []
    if not gates:
        return ""
    n = len(gates)
    dropped = [g for g in gates if not g["passed"]]
    last = _dl(gates[-1]["expiry"])
    lim = f"{GATE_NEG_MASS:.3f}"
    if dropped:
        k = len(dropped)
        end = cone.get("last_date") or max(g["expiry"] for g in gates if g["passed"])
        inside = [g for g in dropped if g["expiry"] <= end]
        later = k - len(inside)
        s1 = (f"{k} of {n} expiries up to {last} failed our quality checks and "
              f"{'was' if k == 1 else 'were'} left out; ")
        if not inside:
            who = "it is" if k == 1 else ("both are" if k == 2 else f"all {k} are")
            s1 += f"{who} after {_dl(end)}, so the cone ends on {_dl(end)}."
        elif not later:
            s1 += f"the cone is interpolated across {'it' if k == 1 else 'them'}."
        else:
            s1 += (f"{len(inside)} of them {'is' if len(inside) == 1 else 'are'} inside the range shown, where the cone is "
                   f"interpolated, and {later} {'is' if later == 1 else 'are'} after {_dl(end)}, where the cone ends.")
    else:
        s1 = f"All {n} expiries up to {last} passed our quality checks."
    txt = ("Known weakness: the fitted curve has a small kink at the lowest and highest quoted strikes, "
           "which creates slightly negative probabilities there. " + s1)
    st = cone.get("checks", {}).get("strict")
    if st:
        ok = [z for z in st if z.get("neg_strict") is not None]
        if len(ok) == len(st):
            fails = sum(1 for z in ok if z["neg_strict"] >= GATE_NEG_MASS)
            txt += (f" On a stricter count that includes the kinks, {fails} of {len(st)} expiries up to "
                    f"{_dl(st[-1]['expiry'])} would fail the {lim} limit.")
    return f'<p class="gtab-note cone-weakness">{txt}</p>'


def cone_section(cone, levels):
    cone = cone or {}
    status = cone.get("status", "current")
    ended = None
    if status == "fallback" and cone.get("nodes") and cone.get("run_val_date"):
        _end = _cone_end(cone)
        if _end and str(_end) <= str(cone["run_val_date"]):
            ended = _end
    if status == "unavailable" or (not cone.get("nodes")) or ended is not None:
        vd = cone.get("run_val_date") or cone.get("val_date") or ""
        why = _esc(cone.get("reason") or cone.get("error") or "not computed")
        if ended is not None:
            why = (f'the last stored cone, from the {_dl(cone["val_date"])} {pd.Timestamp(cone["val_date"]).year} close, '
                   f'ended on {_dl(ended)} {pd.Timestamp(ended).year}, so it is no longer shown. '
                   f'The cone could not be built from the {_dl(vd) + " " + str(pd.Timestamp(vd).year) if vd else "latest"} '
                   f'close: {why}')
            tail = ""
        else:
            tail = " No earlier cone is stored."
        return ('<div class="sec-head" id="cone"><h2>SPX Probability Cone</h2></div>'
                f'<div class="cone-card"><p>SPX probability cone unavailable for the {_esc(_dl(vd) + " " + str(pd.Timestamp(vd).year) if vd else "latest")} '
                f'close: {why}.{tail}</p></div>')
    banner = ""
    if status == "fallback":
        banner = (f'<p class="cone-fallback"><b>Showing the last good cone, from the {_dl(cone["val_date"])} '
                  f'{pd.Timestamp(cone["val_date"]).year} close.</b> The cone could not be built from the '
                  f'{_esc(_dl(cone.get("run_val_date", "")) + " " + str(pd.Timestamp(cone["run_val_date"]).year) if cone.get("run_val_date") else "latest")} '
                  f'close: {_esc(cone.get("reason", "unknown reason"))}.</p>')
    rows = []
    for r in cone["table"]:
        cells = ""
        for b in ("50", "70", "80"):
            x = r[b]
            cells += (f'<td>{_fmt(x["low"])} – {_fmt(x["high"])}<br><span style="color:var(--text-2);font-size:11.5px">'
                      f'{x["low_pct"]:+.1f}% / {x["high_pct"]:+.1f}%</span></td>')
        lab = f'{_day(r["date"])} {pd.Timestamp(r["date"]).year}'
        _rl = _fallback_label(cone, r) if status == "fallback" else r["label"]
        rows.append(f'<tr><td class="l"><b>{lab}</b><br><span style="color:var(--text-2);font-size:11.5px">{_esc(_rl)}</span></td>{cells}<td>{_fmt(r["median"])}</td></tr>')
    if status == "fallback" and cone.get("val_date"):
        # fallback only: the level lines are the stored cone's values, so date them
        _vd = _dl(cone["val_date"])
        levels = [(v, lab if lab.endswith(")") else f"{lab} ({_vd})", col) for v, lab, col in levels]
    if status == "fallback":
        lvl_txt = ", ".join(f"{(lab.rsplit(' (', 1)[0].lower() + ' (' + lab.rsplit(' (', 1)[1]) if ' (' in lab else lab.lower()} {_fmt(v)}"
                            for v, lab, _ in levels)
    else:
        lvl_txt = ", ".join(f"{lab.lower()} {_fmt(v)}" for v, lab, _ in levels)
    # plain line under the cone, only if the median is above the forward at every listed expiry shown
    fwd_by_date = {nd["date"]: nd["F"] for nd in cone["nodes"]}
    med_above = all(r["date"] in fwd_by_date and r["median"] > fwd_by_date[r["date"]] for r in cone["table"])
    median_note = ('<p class="gtab-note">The median sits above the forward because option prices carry a fat downside tail; '
                   'it is not a bullish forecast.</p>') if med_above else ""
    return f"""
  <div class="sec-head" id="cone"><h2>SPX Probability Cone</h2><span class="hint">Option-implied, skew-adjusted · from the {_day(cone["val_date"])} close {_fmt(cone["spot"],2)} · (d)</span></div>
  <div class="cone-card">
    {banner}
    {cone_svg(cone, levels, mobile=False)}
    {cone_svg(cone, levels, mobile=True)}
    <div class="cone-legend"><span><i style="background:{HIST_COL};height:3px"></i>SPX close, last 20 sessions</span><span><i style="background:{C50}"></i>50% range</span><span><i style="background:{C70}"></i>70% range</span><span><i style="background:{C80}"></i>80% range</span><span><i class="ln" style="border-color:#1e3a8a"></i>Median</span><span>Dashed horizontals: {lvl_txt}</span></div>
    <div class="tblwrap cg-d" style="margin-top:10px"><table class="gtab">
      <tr><th class="l">Date</th><th>50% range</th><th>70% range</th><th>80% range</th><th>Median</th></tr>
      {"".join(rows)}
    </table></div>
    <div class="cg-m" style="margin-top:10px">{mobile_cone_tables(cone)}</div>
    <p class="gtab-note">Ranges are in SPX points; percentages are vs the {_day(cone["val_date"])} close. A 70% range means option prices put about 70% probability on SPX finishing inside it at that date.</p>
    {median_note}
    {weakness_line(cone)}
    <p class="legend-d"><b>These ranges come from option prices; they are risk-neutral probabilities, not a forecast.</b> Method: for each listed expiry, the forward is taken from put-call parity and the out-of-the-money option mid prices are inverted to implied volatilities; one smooth curve (SVI) is fitted to them inside the quoted strikes, with flat implied-volatility tails outside, and the risk-neutral distribution is read from that curve (includes skew). Between expiries the ranges are interpolated in total variance. Expiries that fail the quality checks are left out and interpolated over. (d) derived.</p>
  </div>
"""


