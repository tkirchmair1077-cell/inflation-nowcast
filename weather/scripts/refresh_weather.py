#!/usr/bin/env python3
"""Zero-token refresh for the personal weather page (Lech, Kufstein/SkiWelt, Thalwil, Porto Cervo) + Europe 850 hPa globe.

Pure Python (requests + numpy). No AI involved. Pulls multi-model forecasts from the free
Open-Meteo API and writes compact JSON for the static index.html:
  data/lech.json, data/kufstein.json, data/thalwil.json, data/porto_cervo.json,
  data/europe_globe.json, data/manifest.json

Method (carried over from the Lech 2-hourly ski forecast, generalised):
  * 2-hour blocks, 5 rolling days starting today (Europe/Zurich).
  * Block sums (snowfall, rain, precipitation, sunshine) use the two preceding-hour stamps;
    instantaneous fields are the mean of the three stamps around the block; gusts are the block max.
  * Blend = weighted mean of the deterministic models available at each location
    (Open-Meteo regional/global models, ItaliaMeteo ARPAE ICON-2I where it covers the point,
    and GeoSphere Austria NWP 1 km inside the Austrian domain), with the per-location
    backtest-adjusted weights of 31 Dec 2026 (d12 / d35). Extended outlook days 1–7 use d7
    and days 8–14 use d14. Weights are renormalised over models with non-null data. No bias correction.
  * Rain = max(0, precipitation - snowfall)  [snowfall cm is ~1:1 with mm water equivalent in Open-Meteo].
  * Freezing level: native where the model provides it, otherwise derived from the model's own
    near-surface temperature at the location points with a 6.5 K/km lapse rate (median across points).
  * Ensemble spread: ICON-D2-EPS (20 members) at one anchor point per location, applied to every
    elevation of that location as a spread around the blend (documented on the page).
"""
import datetime as dt
import json
import math
import os
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = Path(__file__).resolve().parent.parent / "data"
TZ = ZoneInfo("Europe/Zurich")
UA = {"User-Agent": "personal-alpine-weather-page/1.0 (non-commercial)"}
API = "https://api.open-meteo.com/v1/forecast"
ENS_API = "https://ensemble-api.open-meteo.com/v1/ensemble"
NB = 60  # 5 days x 12 blocks

LOCATIONS = [
    {"id": "lech", "name": "Lech am Arlberg", "short": "Lech", "lat": 47.2100, "lon": 10.1419, "ski": True,
     "anchor": 1,
     "points": [
         {"id": "1450", "elev": 1450, "label": "1,450 m Village", "short": "Village", "lat": 47.2100, "lon": 10.1419},
         {"id": "2000", "elev": 2000, "label": "2,000 m Mid-Mountain", "short": "Mid-Mtn", "lat": 47.2100, "lon": 10.1419},
         {"id": "2500", "elev": 2500, "label": "2,500 m Peak/Ridge", "short": "Peak", "lat": 47.2100, "lon": 10.1419, "ridge": True},
     ], "default_elev": "2000"},
    {"id": "kufstein", "name": "Kufstein / SkiWelt", "short": "Kufstein", "lat": 47.5833, "lon": 12.1667, "ski": True,
     "anchor": 1,
     "points": [
         {"id": "500", "elev": 500, "label": "500 m Town", "short": "Town", "lat": 47.5833, "lon": 12.1667},
         {"id": "1650", "elev": 1650, "label": "1,650 m SkiWelt", "short": "SkiWelt", "lat": 47.4800, "lon": 12.2200},
     ], "default_elev": "1650"},
    {"id": "thalwil", "name": "Thalwil ZH", "short": "Thalwil", "lat": 47.2953, "lon": 8.5647, "ski": False,
     "anchor": 0,
     "points": [
         {"id": "435", "elev": 435, "label": "435 m Lake/Town", "short": "Lake/Town", "lat": 47.2953, "lon": 8.5647},
         {"id": "870", "elev": 870, "label": "870 m Uetliberg/Zimmerberg", "short": "Uetliberg", "lat": 47.2953, "lon": 8.5647},
     ], "default_elev": "435"},
    {"id": "porto_cervo", "name": "Porto Cervo · Liscia Ruja", "short": "Porto Cervo", "lat": 41.0705, "lon": 9.5285, "ski": False,
     "anchor": 0,
     "points": [
         {"id": "5", "elev": 5, "label": "5 m Liscia Ruja", "short": "Liscia Ruja", "lat": 41.0705, "lon": 9.5285},
     ], "default_elev": "5"},
]

DET = ["icon_d2", "meteoswiss_icon_ch1", "meteofrance_arome_france_hd", "meteoswiss_icon_ch2", "icon_eu",
       "ecmwf_ifs", "ecmwf_aifs025_single", "meteofrance_arpege_europe", "gfs_seamless",
       "italia_meteo_arpae_icon_2i"]
LAB = {"icon_d2": "ICON-D2", "meteoswiss_icon_ch1": "ICON-CH1", "meteofrance_arome_france_hd": "AROME-HD",
       "meteoswiss_icon_ch2": "ICON-CH2", "icon_eu": "ICON-EU", "ecmwf_ifs": "ECMWF IFS",
       "ecmwf_aifs025_single": "AIFS", "meteofrance_arpege_europe": "ARPEGE-EU", "gfs_seamless": "GFS",
       "italia_meteo_arpae_icon_2i": "ICON-2I",
       "ecmwf_ifs025": "ECMWF IFS 0.25", "icon_global": "ICON global", "gem_global": "GEM",
       "geosphere_nwp_1km": "GeoSphere 1 km"}
GEO = "geosphere_nwp_1km"
ICON2I = "italia_meteo_arpae_icon_2i"
META_DET = {"icon_d2": "dwd_icon_d2", "meteoswiss_icon_ch1": "meteoswiss_icon_ch1",
            "meteofrance_arome_france_hd": "meteofrance_arome_france_hd", "meteoswiss_icon_ch2": "meteoswiss_icon_ch2",
            "icon_eu": "dwd_icon_eu", "ecmwf_ifs": "ecmwf_ifs", "ecmwf_aifs025_single": "ecmwf_aifs025_single",
            "meteofrance_arpege_europe": "meteofrance_arpege_europe", "gfs_seamless": "ncep_gfs013",
            "italia_meteo_arpae_icon_2i": "italia_meteo_arpae_icon_2i",
            "ecmwf_ifs025": "ecmwf_ifs025"}
GEO_BBOX = (43.002, 5.0317, 51.498, 22.568)  # lat_min, lon_min, lat_max, lon_max
BLEND_NOTE = ("backtest-adjusted 31 Dec 2026 per location (OOS Nov 21–Dec 30); "
              "days 8–14 and GeoSphere 1 km not backtestable (U). "
              "Lech days 1-2: ICON-D2 only (train-picked best single model, OOS RMSE 1.62 vs blend 1.91 C (d)); blend used only as fallback. "
              "Kufstein days 1-5: equal weights (train CV shrank to equal; a Lech transfer looked better only on test data and was not used)")
WEIGHTS_PATH = DATA / "blend_weights.json"
WEIGHTS = json.loads(WEIGHTS_PATH.read_text(encoding="utf-8"))
BLEND_LOC = "lech"
SHORT = {"icon_d2", "meteoswiss_icon_ch1", "meteofrance_arome_france_hd"}
RIDGE_MODELS = ["icon_d2", "meteoswiss_icon_ch1", "meteoswiss_icon_ch2", "icon_eu"]
SURF = ("temperature_2m,apparent_temperature,snowfall,precipitation,freezing_level_height,cloud_cover,cloud_cover_low,"
        "relative_humidity_2m,dew_point_2m,sunshine_duration,wind_speed_10m,wind_gusts_10m,wind_direction_10m,pressure_msl")
FOG_PROF_MODELS = ["icon_d2", "icon_eu"]
FOG_PROF_VARS = "temperature_925hPa,relative_humidity_925hPa,temperature_850hPa,relative_humidity_850hPa"
FOG_LOCS = {"thalwil", "lech", "kufstein"}
# Calibrated strictly on Winter 2024/25 (Nov 2024-Feb 2025) against MeteoSwiss KLO (426 m) dry daytime obs (n=858 h);
# production-path 2-h block backtest (08-18 CET, Thalwil d12 weights, archived 4-model subset of 10 live models = ~47% of Thalwil d12 production blend weight, 36.8% in calib winter, 57.4% at d35)
# on 180 OOS winter days (2025/26 + Nov-Dec 2026): Day CSI 0.634 vs 0.477, FAR 23.5% vs 44.6%, Brier 0.1261 vs 0.3111.
# Day threshold 45% chosen strictly in-sample (Winter 2024/25 CSI 0.533 vs 0.500 at 50%), NOT on OOS.
FOG_W = (-3.793, 0.516, 2.245, 0.596, 0.481, 2.568, -0.537)  # intercept, s_cl, s_rh2, s_rh925, s_inv, s_spr, wb
FOG_DAY_THRESHOLD = 45

# Globe grids.
# Fine Europe grid, 4 deg: 12N-80N (18 rows) x 56W-68E (32 cols) = 576 points.
# Coarse global grid, 30 deg: 90S-90N (7 rows) x 180W-150E (12 cols) = 84 points, periodic in longitude.
# The page draws the fine grid over Europe and blends into the coarse grid outside it, so the
# shaded field covers the whole visible hemisphere with no rectangle edge.
G_LATS = list(range(12, 81, 4))
G_LONS = list(range(-56, 69, 4))
C_LATS = list(range(-90, 91, 30))
C_LONS = list(range(-180, 180, 30))
# 2-degree Alps/Europe core, nested inside the 4-degree grid. Only 850 hPa temperature and wind
# are stored, so the 3-hourly loop stays under the mobile size limit.
H_LATS = list(range(36, 61, 2))
H_LONS = list(range(-10, 29, 2))
H_VARS = "temperature_850hPa,wind_speed_850hPa,wind_direction_850hPa"
GLOBE_STEP_H = 3
GLOBE_FRAMES = 41  # 5 days, every 3 hours, inclusive of the end
GLOBE_BATCH = 96
G_MODEL = "ecmwf_ifs025"
G_VARS = ("temperature_850hPa,wind_speed_850hPa,wind_direction_850hPa,geopotential_height_500hPa,"
          "wind_speed_500hPa,wind_direction_500hPa,pressure_msl,precipitation,snowfall")

STATS = {"requests": 0, "cost": 0.0, "health": [], "generationtime_ms": 0.0}


def get(url, tag, params):
    for attempt in range(4):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=120)
        except Exception as e:  # network error
            STATS["requests"] += 1
            STATS["health"].append([tag, "exc", str(e)[:120]])
            time.sleep(3 + 3 * attempt)
            continue
        STATS["requests"] += 1
        c = float(r.headers.get("X-RateLimit-Cost", 0) or 0)
        STATS["cost"] += c
        STATS["health"].append([tag, r.status_code, round(c, 2), None if r.status_code == 200 else r.text[:200]])
        time.sleep(0.4)
        if r.status_code == 200:
            j = r.json()
            rows = j if isinstance(j, list) else [j]
            try:
                STATS["generationtime_ms"] += sum(float(x.get("generationtime_ms") or 0) for x in rows if isinstance(x, dict))
            except Exception:
                pass
            return rows
        if r.status_code == 429:
            time.sleep(20 + 20 * attempt)
        elif r.status_code >= 500:
            time.sleep(5)
        else:
            return None
    return None


def fetch_points(url, tag, params, n_expect):
    """Batch fetch; if a regional model rejects a mixed-domain batch, retry each point."""
    J = get(url, tag, params)
    if J and len(J) >= n_expect and all(row is not None for row in J[:n_expect]):
        return J
    out = []
    lats_l = str(params["latitude"]).split(",")
    lons_l = str(params["longitude"]).split(",")
    elev_l = str(params.get("elevation") or "").split(",") if params.get("elevation") else [None] * n_expect
    for i in range(n_expect):
        one = dict(params)
        one["latitude"] = lats_l[i]
        one["longitude"] = lons_l[i]
        if elev_l[i] is not None:
            one["elevation"] = elev_l[i]
        row = get(url, tag + ":" + str(i), one)
        if not row:
            out.append(None)
        else:
            out.append(row[0] if isinstance(row, list) else row)
    return out if any(x is not None for x in out) else None


def meta(folder):
    try:
        r = requests.get(f"https://api.open-meteo.com/data/{folder}/static/meta.json", headers=UA, timeout=30)
        STATS["requests"] += 1
        STATS["cost"] += float(r.headers.get("X-RateLimit-Cost", 0) or 0)
        if r.status_code != 200:
            return None
        j = r.json()
        out = {}
        for k in ("last_run_initialisation_time", "last_run_availability_time"):
            v = j.get(k)
            if isinstance(v, int):
                out[k.replace("last_run_", "").replace("_time", "")] = dt.datetime.fromtimestamp(v, dt.UTC).astimezone(TZ).isoformat(timespec="minutes")
        return out
    except Exception:
        return None


def f(v):
    return np.nan if v is None else float(v)


def series(h, k, n):
    if not h or k not in h or h[k] is None:
        return np.full(n, np.nan)
    return np.array([f(v) for v in h[k]], dtype=float)


def r1(x, n=1):
    if x is None:
        return None
    try:
        if np.isnan(x):
            return None
    except TypeError:
        pass
    v = round(float(x), n)
    return int(v) if n == 0 else v


def compass(d):
    if d is None or (isinstance(d, float) and np.isnan(d)):
        return None
    pts = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    return pts[int(((d + 22.5) % 360) // 45)]


def agg_blocks(arr, mode):
    out = np.full(NB, np.nan)
    n = len(arr)
    for b in range(NB):
        if 2 * b + 2 >= n:
            break
        if mode == "sum":
            v = arr[[2 * b + 1, 2 * b + 2]]
            if np.all(~np.isnan(v)):
                out[b] = np.sum(v)
        elif mode == "mean":
            v = arr[[2 * b, 2 * b + 1, 2 * b + 2]]
            if np.sum(~np.isnan(v)) >= 2:
                out[b] = np.nanmean(v)
        elif mode == "max":
            v = arr[[2 * b + 1, 2 * b + 2]]
            if np.any(~np.isnan(v)):
                out[b] = np.nanmax(v)
        elif mode == "circ":
            v = arr[[2 * b, 2 * b + 1, 2 * b + 2]]
            v = v[~np.isnan(v)]
            if len(v) >= 2:
                s = np.mean(np.sin(np.deg2rad(v)))
                c = np.mean(np.cos(np.deg2rad(v)))
                out[b] = (np.rad2deg(np.arctan2(s, c)) + 360) % 360
    return out


def loc_weight_table(loc_id, block):
    loc = (WEIGHTS.get("locations") or {}).get(loc_id) or {}
    table = loc.get(block)
    if not table:
        table = (WEIGHTS.get("default") or {}).get(block) or {}
    return table


def weight(m, day, loc_id=None, fallback=False):
    """Per-location d12 (days 1-2) / d35 (days 3-5). Missing or zero weights drop out; blend renormalises."""
    loc_id = loc_id or BLEND_LOC
    if fallback and day <= 1 and loc_id == "lech":
        table = ((WEIGHTS.get("locations") or {}).get("lech") or {}).get("d12_fallback") or {}
    else:
        block = "d12" if day <= 1 else "d35"
        table = loc_weight_table(loc_id, block)
    w = table.get(m)
    return 0.0 if w is None else float(w)


def ext_weight(m, day_index, loc_id=None):
    """Extended outlook: d7 for days 1-7 (index 0-6), d14 for days 8-14 (index 7-13)."""
    block = "d7" if day_index < 7 else "d14"
    table = loc_weight_table(loc_id or BLEND_LOC, block)
    w = table.get(m)
    return 0.0 if w is None else float(w)


def labelled_weights(loc_id, block):
    table = loc_weight_table(loc_id, block)
    return {LAB.get(k, k): v for k, v in table.items()}


def in_geo_domain(lat, lon):
    return GEO_BBOX[0] <= lat <= GEO_BBOX[2] and GEO_BBOX[1] <= lon <= GEO_BBOX[3]


def wavg(vals, ws):
    vals = np.array(vals, float)
    ws = np.array(ws, float)
    ok = ~np.isnan(vals)
    if ok.sum() == 0:
        return np.nan
    return float(np.sum(vals[ok] * ws[ok]) / np.sum(ws[ok]))


def blend(models, getter, b, day, circ=False):
    available = []
    for m in models:
        g = getter(m)
        if g is None:
            continue
        v = g[b]
        if v is None or np.isnan(v):
            continue
        available.append((m, v))
    # Lech days 1-2: ICON-D2 alone when that block has data; otherwise the previous d12 blend.
    use_fallback = False
    if BLEND_LOC == "lech" and day <= 1:
        icon = next((v for m, v in available if m == "icon_d2"), None)
        if icon is not None:
            return float(icon), ["icon_d2"]
        use_fallback = True
    vals, ws, used = [], [], []
    for m, v in available:
        w = weight(m, day, fallback=use_fallback)
        if w <= 0:
            continue
        vals.append(v)
        ws.append(w)
        used.append(m)
    if not vals:
        return np.nan, used
    if circ:
        s = sum(w * math.sin(math.radians(v)) for v, w in zip(vals, ws))
        c = sum(w * math.cos(math.radians(v)) for v, w in zip(vals, ws))
        return (math.degrees(math.atan2(s, c)) + 360) % 360, used
    return wavg(vals, ws), used


def solar_is_day(lat, lon, when_utc):
    """True if the sun is above the horizon (approx., refraction -0.833 deg)."""
    doy = when_utc.timetuple().tm_yday
    hour = when_utc.hour + when_utc.minute / 60
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    eqtime = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g) - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    decl = 0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g) + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g)
    tst = hour * 60 + eqtime + 4 * lon
    ha = math.radians(tst / 4 - 180)
    latr = math.radians(lat)
    cz = math.sin(latr) * math.sin(decl) + math.cos(latr) * math.cos(decl) * math.cos(ha)
    return math.degrees(math.asin(max(-1, min(1, cz)))) > -0.833


def daylight_blocks(lat, lon, start_date):
    out = np.zeros(NB)
    for b in range(NB):
        # block midpoint
        local = dt.datetime.combine(start_date, dt.time(0)) + dt.timedelta(hours=2 * b + 1)
        local = local.replace(tzinfo=TZ)
        out[b] = 1.0 if solar_is_day(lat, lon, local.astimezone(dt.UTC)) else 0.0
    return out


# ---------------------------------------------------------------- locations
def _fog_wind_bise(ws, wd):
    if ws is None or wd is None or (isinstance(ws, float) and np.isnan(ws)) or (isinstance(wd, float) and np.isnan(wd)):
        return 0.0
    if 20 <= wd <= 110:
        return 1.0 if 5 <= ws <= 35 else 0.5
    if (200 <= wd <= 310) and ws >= 18:
        return -1.0
    if ws >= 25:
        return -0.8
    return 0.0


def _fog_eval(t2, rh2, td2, cl, cl_hr, pr_h, ws, wd, t925, rh925, t850, rh850, base_elev, point_elev, is_swiss=True):
    """Evaluate fog/Hochnebel probability (0..100), estimated Nebelobergrenze (m), bise flag, and profile-degraded flag."""
    degraded = (t925 is None or rh925 is None or t850 is None or rh850 is None)
    if t2 is None or rh2 is None:
        return None, None, False, degraded
    if pr_h is not None and pr_h >= 0.4:
        return 5, None, False, degraded
    spread = (t2 - td2) if td2 is not None else max(0.0, (100.0 - rh2) / 5.0)
    cl_eff = cl_hr if cl_hr is not None else (cl if cl is not None else 0.0)
    s_cl = float(np.clip((cl_eff - 20.0) / 75.0, 0.0, 1.0))
    s_rh2 = float(np.clip((rh2 - 70.0) / 28.0, 0.0, 1.0))
    s_rh925 = float(np.clip((rh925 - 60.0) / 35.0, 0.0, 1.0)) if rh925 is not None else s_rh2
    s_spr = float(np.clip((4.0 - spread) / 3.5, 0.0, 1.0))
    s_inv = 0.0
    if t925 is not None:
        d925_std = -0.0065 * max(0.0, 780.0 - base_elev)
        s_inv = max(s_inv, float(np.clip(((t925 - t2) - d925_std) / 3.5, 0.0, 1.0)))
    if t850 is not None:
        d850_std = -0.0065 * max(0.0, 1480.0 - base_elev)
        s_inv = max(s_inv, 0.85 * float(np.clip(((t850 - t2) - (d850_std + 1.3)) / 5.5, 0.0, 1.0)))
    wb = _fog_wind_bise(ws, wd) if is_swiss else (-0.8 if (ws is not None and ws >= 22) else 0.0)
    w0, w_cl, w_rh2, w_rh925, w_inv, w_spr, w_wb = FOG_W
    z = w0 + w_cl * s_cl + w_rh2 * s_rh2 + w_rh925 * s_rh925 + w_inv * s_inv + w_spr * s_spr + w_wb * wb
    if pr_h is not None and pr_h >= 0.15:
        z -= 0.7
    p = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, z))))

    top_m = None
    if p >= 0.35:
        r0 = rh2
        r1 = rh925 if rh925 is not None else r0
        r2 = rh850 if rh850 is not None else max(40.0, r1 - 20.0)
        if is_swiss:
            if r1 < 75.0:
                frac = float(np.clip((r0 - 80.0) / max(1.0, r0 - r1), 0.15, 0.95))
                top = 435.0 + frac * (780.0 - 435.0)
            elif r2 < 78.0:
                frac = float(np.clip((r1 - 80.0) / max(1.0, r1 - r2), 0.10, 0.95))
                top = 780.0 + frac * (1480.0 - 780.0)
            else:
                top = 1550.0 + (150.0 if wb > 0.5 else 0.0)
            if wb > 0.5 and top < 1400.0:
                top += 100.0
        else:
            if r2 < 78.0 and base_elev < 1200:
                frac = float(np.clip((r0 - 80.0) / max(1.0, r0 - r2), 0.15, 0.90))
                top = base_elev + frac * max(250.0, 1480.0 - base_elev)
            else:
                top = base_elev + (300.0 if r0 >= 92 else 200.0)
        top_m = int(round(top / 50.0) * 50)

    if top_m is not None and point_elev > base_elev + 100:
        if point_elev >= top_m + 100:
            p = min(p, 0.15)
        elif point_elev >= top_m:
            p *= 0.45
        elif point_elev >= top_m - 100:
            p *= 0.75

    bise = bool(is_swiss and wd is not None and 20 <= wd <= 110 and ws is not None and ws >= 8)
    return int(round(100 * p)), (top_m if p >= 0.35 else None), bise, degraded


def _fog_sun_att(p_pct):
    if p_pct is None or p_pct < 35:
        return 1.0
    p = p_pct / 100.0
    return max(0.05, 1.0 - 1.15 * max(0.0, p - 0.15))


def fetch_fog_profile(start_date, end_date):
    """Fetch 925 hPa & 850 hPa T/RH from ICON-D2 & ICON-EU for Thalwil, Lech, Kufstein (1 batched call per model)."""
    fog_locs = [l for l in LOCATIONS if l["id"] in FOG_LOCS]
    lats = ",".join(f"{l['lat']:.4f}" for l in fog_locs)
    lons = ",".join(f"{l['lon']:.4f}" for l in fog_locs)
    out = {l["id"]: {} for l in fog_locs}
    for m in FOG_PROF_MODELS:
        J = fetch_points(API, f"fog_prof:{m}", {
            "latitude": lats, "longitude": lons,
            "hourly": FOG_PROF_VARS, "models": m,
            "start_date": start_date.isoformat(), "end_date": end_date.isoformat(),
            "timezone": "Europe/Zurich",
        }, len(fog_locs))
        if not J:
            continue
        for li, loc in enumerate(fog_locs):
            out[loc["id"]][m] = J[li].get("hourly", {}) or {}
    return out


def _fog_prof_blocks(prof_loc):
    if not prof_loc:
        return None
    keys = ("temperature_925hPa", "relative_humidity_925hPa", "temperature_850hPa", "relative_humidity_850hPa")
    res = {}
    for k in keys:
        arrs = []
        for m in FOG_PROF_MODELS:
            h = prof_loc.get(m)
            if not h:
                continue
            n = len(h.get("time", []))
            if n < 24:
                continue
            arrs.append(agg_blocks(series(h, k, n), "mean"))
        if arrs:
            with np.errstate(all="ignore"):
                res[k] = np.nanmean(np.vstack(arrs), axis=0)
        else:
            res[k] = np.full(NB, np.nan)
    return res


def _fog_prof_hourly_today(prof_loc, start_date):
    if not prof_loc:
        return None
    date = start_date.isoformat()
    keys = ("temperature_925hPa", "relative_humidity_925hPa", "temperature_850hPa", "relative_humidity_850hPa")
    res = {}
    for k in keys:
        arrs = []
        for m in FOG_PROF_MODELS:
            h = prof_loc.get(m)
            if not h:
                continue
            times = h.get("time", []) or []
            ix = {t: i for i, t in enumerate(times)}
            a = h.get(k)
            if a is None:
                continue
            vals = []
            for hh in range(24):
                i = ix.get(f"{date}T{hh:02d}:00")
                vals.append(float(a[i]) if (i is not None and i < len(a) and a[i] is not None) else np.nan)
            arrs.append(np.array(vals, dtype=float))
        if arrs:
            with np.errstate(all="ignore"):
                res[k] = np.nanmean(np.vstack(arrs), axis=0)
        else:
            res[k] = np.full(24, np.nan)
    return res


def build_location(loc, raw, ens, start_date, now_local, runs, fog_prof=None):
    global BLEND_LOC
    BLEND_LOC = loc["id"]
    pts = loc["points"]
    NP = len(pts)
    days = [start_date + dt.timedelta(days=i) for i in range(5)]
    M = {}
    for m in DET + [GEO]:
        J = raw.get(m)
        if not J or len(J) < NP:
            continue
        M[m] = {}
        fl_native_any = False
        for pi, p in enumerate(pts):
            h = J[pi].get("hourly", {})
            n = len(h.get("time", []))
            d = {}
            for k in ("snowfall", "precipitation", "sunshine_duration"):
                d[k] = agg_blocks(series(h, k, n), "sum")
            for k in ("temperature_2m", "apparent_temperature", "relative_humidity_2m", "dew_point_2m", "wind_speed_10m",
                      "cloud_cover", "cloud_cover_low", "freezing_level_height"):
                d[k] = agg_blocks(series(h, k, n), "mean")
            d["wind_gusts_10m"] = agg_blocks(series(h, "wind_gusts_10m", n), "max")
            d["wind_direction_10m"] = agg_blocks(series(h, "wind_direction_10m", n), "circ")
            if m == "meteofrance_arome_france_hd" or np.all(np.isnan(d["snowfall"])):
                T = d["temperature_2m"]
                pr = d["precipitation"]
                sf = np.clip((1.5 - T) / 1.5, 0, 1)
                d["snowfall"] = np.where(np.isnan(pr) | np.isnan(T), np.nan, pr * sf)
            d["rain"] = np.where(np.isnan(d["precipitation"]), np.nan, np.maximum(0, d["precipitation"] - np.nan_to_num(d["snowfall"], nan=0.0)))
            if not np.all(np.isnan(d["freezing_level_height"])):
                fl_native_any = True
            M[m][pi] = d
        if fl_native_any:
            M[m]["fl"] = M[m][0]["freezing_level_height"]
            M[m]["fl_src"] = "native"
        else:
            est = []
            for pi, p in enumerate(pts):
                T = M[m][pi]["temperature_2m"]
                est.append(p["elev"] + T / 6.5 * 1000.0)
            with np.errstate(all="ignore"):
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fl = np.nanmedian(np.vstack(est), axis=0)
            M[m]["fl"] = np.maximum(fl, 0)
            M[m]["fl_src"] = "derived from surface T (6.5 K/km)"
    models = [m for m in DET + [GEO] if m in M and (weight(m, 0) > 0 or weight(m, 2) > 0 or weight(m, 0, fallback=True) > 0)]

    # ensemble spread at anchor
    a = loc["anchor"]
    ens_t, ens_s, ens_p = [], [], []
    if ens:
        h = ens[a].get("hourly", {})
        n = len(h.get("time", []))
        for key, mode, store in (("temperature_2m", "mean", ens_t), ("snowfall", "sum", ens_s), ("precipitation", "sum", ens_p)):
            ks = [k for k in h if k == key or k.startswith(key + "_member")]
            for k in ks:
                store.append(agg_blocks(series(h, k, n), mode))
    ens_t = np.array(ens_t) if ens_t else np.zeros((0, NB))
    ens_s = np.array(ens_s) if ens_s else np.zeros((0, NB))
    ens_p = np.array(ens_p) if ens_p else np.zeros((0, NB))

    def col(A, b):
        if A.size == 0:
            return np.array([])
        v = A[:, b]
        return v[~np.isnan(v)]

    def pct(v, q, nd=1):
        return None if len(v) == 0 else round(float(np.percentile(v, q)), nd)

    dl = {pi: daylight_blocks(p["lat"], p["lon"], start_date) for pi, p in enumerate(pts)}
    _fp_loc_blocks = _fog_prof_blocks(fog_prof) if (loc["id"] in FOG_LOCS and fog_prof) else None
    out_blocks = {}
    for pi, p in enumerate(pts):
        blocks = []
        for b in range(NB):
            day = b // 12
            hb = (b % 12) * 2
            rec = {"b": f"{hb:02d}–{hb + 2:02d}", "d": days[day].strftime("%d"), "date": days[day].isoformat(), "sh": hb,
                   "ski": 8 <= hb < 16}
            end_local = dt.datetime.combine(days[day], dt.time(0), tzinfo=TZ) + dt.timedelta(hours=hb + 2)
            rec["past"] = end_local <= now_local
            vals = {}
            for key, name, nd in (("temperature_2m", "t", 1), ("apparent_temperature", "feels", 1), ("snowfall", "sn", 1),
                                  ("rain", "rn", 1), ("precipitation", "pr", 1), ("cloud_cover", "c", 0),
                                  ("cloud_cover_low", "cl", 0), ("relative_humidity_2m", "rh", 0),
                                  ("sunshine_duration", "sun_s", 0), ("wind_gusts_10m", "g", 0)):
                v, _ = blend(models, lambda m, key=key, pi=pi: M[m][pi][key], b, day)
                vals[name] = v
                rec[name] = r1(v, nd)
            v, _ = blend(models, lambda m, pi=pi: M[m][pi]["wind_direction_10m"], b, day, circ=True)
            rec["wd"] = r1(v, 0)
            rec["wc"] = compass(v)
            rec["sun"] = None if rec["sun_s"] is None else int(round(rec["sun_s"] / 60))
            rec.pop("sun_s")
            rec["dl"] = bool(dl[pi][b] > 0)
            tv = {LAB[m]: M[m][pi]["temperature_2m"][b] for m in models if not np.isnan(M[m][pi]["temperature_2m"][b])}
            rec["tmin"] = r1(min(tv.values())) if tv else None
            rec["tmax"] = r1(max(tv.values())) if tv else None
            rec["nm"] = len(tv)
            rows = []
            for m in models:
                d = M[m][pi]
                if np.isnan(d["temperature_2m"][b]):
                    continue
                rows.append([LAB[m], r1(d["temperature_2m"][b]), r1(d["snowfall"][b]), r1(d["rain"][b]),
                             r1(d["wind_gusts_10m"][b], 0), r1(d["cloud_cover_low"][b], 0),
                             None if np.isnan(d["sunshine_duration"][b]) else int(round(d["sunshine_duration"][b] / 60))])
            rec["m"] = rows
            tp = col(ens_t, b)
            rec["n"] = int(len(tp))
            if len(tp) >= 3 and rec["t"] is not None:
                med = float(np.median(tp))
                rec["tp10"] = round(rec["t"] + float(np.percentile(tp, 10)) - med, 1)
                rec["tp50"] = round(rec["t"] + float(np.percentile(tp, 50)) - med, 1)
                rec["tp90"] = round(rec["t"] + float(np.percentile(tp, 90)) - med, 1)
                spread = float(np.percentile(tp, 90) - np.percentile(tp, 10))
            else:
                rec["tp10"] = rec["tp50"] = rec["tp90"] = None
                spread = None
            sp = col(ens_s, b)
            rec["sp10"] = pct(sp, 10)
            rec["sp90"] = pct(sp, 90)
            pp = col(ens_p, b)
            rec["pop"] = None if len(pp) == 0 else int(round(100 * np.mean(pp > 0.2)))
            # Swiss Hochnebel / Alpine valley fog model (calibrated OOS on MeteoSwiss KLO)
            fp_b = _fp_loc_blocks
            fog_p = None
            fog_top_m = None
            fog_bise = False
            fog_deg = False
            if loc["id"] in FOG_LOCS:
                td_v, _ = blend(models, lambda m, pi=pi: M[m][pi]["dew_point_2m"], b, day)
                ws_v, _ = blend(models, lambda m, pi=pi: M[m][pi]["wind_speed_10m"], b, day)
                hr_ms = [m for m in ("meteoswiss_icon_ch1", "meteoswiss_icon_ch2", "icon_d2", "icon_eu") if m in models]
                cl_hr_v, _ = blend(hr_ms or models, lambda m, pi=pi: M[m][pi]["cloud_cover_low"], b, day)
                def _fpv(k):
                    if not fp_b:
                        return None
                    v = fp_b[k][b]
                    return None if np.isnan(v) else float(v)
                pr_h = (rec["pr"] / 2.0) if rec["pr"] is not None else 0.0
                fog_p, fog_top_m, fog_bise, fog_deg = _fog_eval(
                    rec["t"], rec["rh"], r1(td_v, 1), rec["cl"], r1(cl_hr_v, 0), pr_h,
                    r1(ws_v, 1), rec["wd"],
                    _fpv("temperature_925hPa"), _fpv("relative_humidity_925hPa"),
                    _fpv("temperature_850hPa"), _fpv("relative_humidity_850hPa"),
                    pts[0]["elev"], p["elev"], is_swiss=(loc["id"] == "thalwil"),
                )
            rec["fog_p"] = fog_p
            if fog_top_m is not None:
                rec["fog_top_m"] = fog_top_m
            if fog_bise:
                rec["bise"] = True
            if fog_deg:
                rec["fog_degraded"] = True
            if fog_p is not None and fog_p >= 35 and rec["sun"] is not None and rec["sun"] > 0:
                rec["sun_raw"] = rec["sun"]
                rec["sun"] = int(round(rec["sun"] * _fog_sun_att(fog_p)))

            # visibility
            low = rec["cl"] if rec["cl"] is not None else 0
            cld = rec["c"] if rec["c"] is not None else 0
            rh = rec["rh"] if rec["rh"] is not None else 0
            if (fog_p is not None and fog_p >= 70) or (low >= 85 and rh >= 90):
                vis = "Fog/Whiteout"
            elif (fog_p is not None and fog_p >= FOG_DAY_THRESHOLD) or (low >= 65 and rh >= 85):
                vis = "Flat Light"
            elif (fog_p is not None and fog_p >= 35) or low >= 35 or cld >= 85:
                vis = "Mixed"
            else:
                vis = "Clear"
            rec["vis"] = vis
            snow = rec["sn"] or 0
            rain = rec["rn"] or 0
            sun = rec["sun"] or 0
            windy = (rec["g"] or 0) >= (55 if p.get("ridge") else 50)
            if snow >= 0.3 and windy:
                sym = "wind_snow"
            elif rain >= 0.2 and snow >= 0.2 and (rec["t"] is None or rec["t"] > -1.0):
                sym = "rain_mix"
            elif rain >= 0.2 and snow >= 0.2:
                sym = "heavy_snow" if snow >= 1.5 else "light_snow"
            elif rain >= 0.3 and snow < 0.2:
                sym = "rain"
            elif snow >= 1.5:
                sym = "heavy_snow"
            elif snow >= 0.3:
                sym = "light_snow"
            elif vis in ("Fog/Whiteout", "Flat Light"):
                sym = "fog"
            elif rec["dl"] and sun >= 84 and (cld < 60 or low < 25):
                sym = "sun"
            elif not rec["dl"] and cld < 35:
                sym = "clear_night"
            elif rec["dl"] and sun >= 36:
                sym = "partly_cloudy"
            elif not rec["dl"] and cld < 75:
                sym = "partly_cloudy"
            elif cld >= 75 or low >= 50:
                sym = "cloudy"
            else:
                sym = "partly_cloudy"
            rec["sym"] = sym
            dr = (rec["tmax"] - rec["tmin"]) if rec["tmin"] is not None else None
            if dr is None:
                conf = None
            elif spread is None:
                conf = "High" if dr <= 3.0 else ("Low" if dr > 6.0 else "Med")
            elif spread <= 3.0 and dr <= 4.0:
                conf = "High"
            elif spread > 5.0 or dr > 6.5:
                conf = "Low"
            else:
                conf = "Med"
            rec["conf"] = conf
            rec["spread"] = None if spread is None else round(spread, 1)
            blocks.append(rec)
        out_blocks[p["id"]] = blocks

    # Layout-Update 29.12.2026: hourly values for today (1-h chart below "Heute").
    hourly_today = build_hourly_today(loc, raw, pts, models, M, start_date, fog_prof=fog_prof)

    # freezing level (GeoSphere 1 km excluded: its snowlmt is the snow line, not the 0 °C level)
    fl_out, fl_models = [], []
    fl_models_list = [m for m in models if m != GEO]
    for b in range(NB):
        day = b // 12
        v, _ = blend(fl_models_list, lambda m: M[m]["fl"], b, day)
        vv = [M[m]["fl"][b] for m in fl_models_list if not np.isnan(M[m]["fl"][b])]
        fl_out.append([r1(v, 0), r1(min(vv), 0) if vv else None, r1(max(vv), 0) if vv else None])
        fl_models.append({LAB[m]: r1(M[m]["fl"][b], 0) for m in fl_models_list if not np.isnan(M[m]["fl"][b])})

    # ridge (Lech 2,500 m)
    ridge = None
    ridge_pi = next((i for i, p in enumerate(pts) if p.get("ridge")), None)
    if ridge_pi is not None:
        ridge = []
        rm = [m for m in RIDGE_MODELS + [GEO] if m in M] or models
        for b in range(NB):
            day = b // 12
            v, _ = blend(rm, lambda m: M[m][ridge_pi]["wind_gusts_10m"], b, day)
            dv, _ = blend(rm, lambda m: M[m][ridge_pi]["wind_direction_10m"], b, day, circ=True)
            gm = {LAB[m]: r1(M[m][ridge_pi]["wind_gusts_10m"][b], 0) for m in rm if not np.isnan(M[m][ridge_pi]["wind_gusts_10m"][b])}
            risk = None if np.isnan(v) else ("high" if v > 55 else ("elevated" if v > 45 else "low"))
            ridge.append([r1(v, 0), r1(dv, 0), compass(dv), gm, risk])
        for pi, p in enumerate(pts):
            if p.get("ridge"):
                for b in range(NB):
                    out_blocks[p["id"]][b]["rg"] = ridge[b][0]
                    if ridge[b][4] and ridge[b][4] != "low":
                        out_blocks[p["id"]][b]["lh"] = ridge[b][4]

    # daily summary
    day_sum = []
    for di, dd in enumerate(days):
        idx = list(range(di * 12, di * 12 + 12))
        dayh = [i for i in idx if 8 <= (i % 12) * 2 < 18]
        e = {"date": dd.isoformat(), "label": dd.strftime("%a ") + str(dd.day) + dd.strftime(" %b"), "elev": {}}
        for pi, p in enumerate(pts):
            bl = [out_blocks[p["id"]][i] for i in idx]
            dh = [out_blocks[p["id"]][i] for i in dayh]
            ts = [x["t"] for x in bl if x["t"] is not None]
            scores = []
            for x in dh:
                s = 0
                s += {"Clear": 2, "Mixed": 1, "Flat Light": -1, "Fog/Whiteout": -2}[x["vis"]]
                if (x["sun"] or 0) >= 60:
                    s += 1
                if (x["sn"] or 0) >= 1.0:
                    s -= 1
                if (x["rn"] or 0) >= 0.5:
                    s -= 1
                if (x.get("rg") or x["g"] or 0) >= 55:
                    s -= 2
                scores.append((x["b"], s))
            best = max(scores, key=lambda z: z[1]) if scores else None
            fog_ps = [x["fog_p"] for x in dh if x.get("fog_p") is not None]
            fog_tops = [x["fog_top_m"] for x in dh if x.get("fog_top_m") is not None]
            fog_obj = None
            if loc["id"] in FOG_LOCS and fog_ps:
                prob_day = int(round(float(np.mean(fog_ps))))
                prob_peak = int(max(fog_ps))
                top_day = int(round(float(np.median(fog_tops)) / 50.0) * 50) if fog_tops else None
                clear_time = None
                if prob_day >= 35 or prob_peak >= FOG_DAY_THRESHOLD:
                    hi_idx = [j for j, x in enumerate(dh) if (x.get("fog_p") or 0) >= FOG_DAY_THRESHOLD]
                    if hi_idx:
                        last_hi = hi_idx[-1]
                        clear_time = "hält ganztags" if last_hi >= len(dh) - 2 else f"{dh[last_hi + 1]['sh']:02d}:00"
                    else:
                        clear_time = "vormittags"
                status = "hochnebel" if prob_day >= FOG_DAY_THRESHOLD else ("moeglich" if prob_day >= 35 else "frei")
                fog_obj = {
                    "prob": prob_day, "peak": prob_peak,
                    "top_m": top_day if prob_day >= 35 else None,
                    "clear_time": clear_time if prob_day >= 35 else None,
                    "status": status, "bise": any(x.get("bise") for x in dh),
                    "calibrated": (loc["id"] == "thalwil"),
                    "degraded": any(bool(x.get("fog_degraded")) for x in dh),
                }
            sun_raw_h = round(sum((x.get("sun_raw") if x.get("sun_raw") is not None else (x["sun"] or 0)) for x in bl) / 60, 1)
            sun_adj_h = round(sum(x["sun"] or 0 for x in bl) / 60, 1)
            e["elev"][p["id"]] = {
                "snow_cm": round(sum(x["sn"] or 0 for x in bl), 1),
                "rain_mm": round(sum(x["rn"] or 0 for x in bl), 1),
                "precip_mm": round(sum(x["pr"] or 0 for x in bl), 1),
                "t_min": min(ts) if ts else None, "t_max": max(ts) if ts else None,
                "gust_max": max((x["g"] or 0) for x in bl),
                "sun_h": sun_adj_h,
                "sun_h_raw": sun_raw_h,
                "pop_max": max((x["pop"] or 0) for x in bl),
                "best_block": best[0] if best else None,
                "fog_blocks_day": sum(1 for x in dh if x["vis"] in ("Fog/Whiteout", "Flat Light")),
                "fog": fog_obj,
            }
        fls = [fl_out[i][0] for i in dayh if fl_out[i][0] is not None]
        e["fl_min"] = min(fls) if fls else None
        e["fl_max"] = max(fls) if fls else None
        if ridge:
            e["ridge_gust_max"] = max((ridge[i][0] or 0) for i in idx)
        day_sum.append(e)

    cum = {}
    for p in pts:
        c, arr = 0.0, []
        for x in out_blocks[p["id"]]:
            c += x["sn"] or 0
            arr.append(round(c, 1))
        cum[p["id"]] = {"cumulative_cm": arr, "total_cm": round(c, 1)}

    return {
        "id": loc["id"], "name": loc["name"], "short": loc["short"], "ski": loc["ski"],
        "lat": loc["lat"], "lon": loc["lon"],
        "generated_at": now_local.isoformat(timespec="minutes"),
        "timezone": "Europe/Zurich",
        "days": [{"date": d.isoformat(), "dd": d.strftime("%d"), "label": d.strftime("%a ") + str(d.day) + d.strftime(" %b"),
                  "short": d.strftime("%a ") + str(d.day)} for d in days],
        "elevations": [{"id": p["id"], "elev": p["elev"], "label": p["label"], "short": p["short"], "lat": p["lat"], "lon": p["lon"],
                        "ridge": bool(p.get("ridge"))} for p in pts],
        "default_elev": loc["default_elev"],
        "fog_profile_degraded": (loc["id"] in FOG_LOCS and any(bool(x.get("fog_degraded")) for bls in out_blocks.values() for x in bls)),
        "blocks": out_blocks,
        "hourly_today": hourly_today,
        "fl": fl_out, "fl_models": fl_models,
        "fl_sources": {LAB[m]: M[m]["fl_src"] for m in fl_models_list},
        "ridge": ridge,
        "daily": day_sum, "cum": cum,
        "models_used": [LAB[m] for m in models],
        "models_missing": [LAB[m] for m in DET + [GEO] if m not in M],
        "blend_weights": {"days_1_2": labelled_weights(loc["id"], "d12"), "days_3_5": labelled_weights(loc["id"], "d35"),
                          "days_1_7": labelled_weights(loc["id"], "d7"), "days_8_14": labelled_weights(loc["id"], "d14"),
                          **({"days_1_2_fallback": {LAB.get(k, k): v for k, v in (((WEIGHTS.get("locations") or {}).get("lech") or {}).get("d12_fallback") or {}).items()}} if loc["id"] == "lech" else {}),
                          "note": BLEND_NOTE + "; renormalised over models available in each block; no bias correction"},
        "ensemble": {"model": "ICON-D2-EPS", "members": int(ens_t.shape[0]), "anchor": pts[a]["label"],
                     "note": "spread (p10-p90) from ICON-D2-EPS at the anchor point, centred on the blend; ICON-D2-EPS reaches ~48 h, later blocks use fewer members or none"},
        "model_runs": runs,
    }



def _hourly_series(h, k, axis_len):
    return series(h, k, axis_len)


def build_hourly_today(loc, raw, pts, models, M, start_date, fog_prof=None):
    global BLEND_LOC
    BLEND_LOC = loc["id"]
    """Hourly blend for today (24 periods h..h+1, Europe/Zurich), same models and day-1/2 weights as the 2-h blocks.

    Instantaneous fields (temperature, cloud, low cloud, humidity, gusts) = value at the stamp h:00.
    Preceding-hour amounts (snowfall, precipitation, sunshine) = value at the stamp (h+1):00.
    Snowfall fallback and rain = precipitation - snowfall as for the 2-h blocks. Symbol rules as for the
    2-h blocks, with the sunshine thresholds halved for the 1-h period (sun >= 42 min, partly >= 18 min).
    """
    NP = len(pts)
    date = start_date.isoformat()
    nxt = (start_date + dt.timedelta(days=1)).isoformat()
    H = {}
    for m in models:
        J = raw.get(m)
        if not J or len(J) < NP:
            continue
        H[m] = {}
        for pi in range(NP):
            h = J[pi].get("hourly", {}) or {}
            times = h.get("time", []) or []
            ix = {t: i for i, t in enumerate(times)}
            n = len(times)

            def at(k, stamp, h=h, ix=ix, n=n):
                a = h.get(k)
                i = ix.get(stamp)
                if a is None or i is None or i >= len(a) or a[i] is None:
                    return np.nan
                return float(a[i])

            d = {k: [] for k in ("t", "feels", "c", "cl", "rh", "td", "ws", "wd", "g", "sn", "pr", "sun")}
            for hh in range(24):
                s0 = date + "T%02d:00" % hh
                s1 = (date + "T%02d:00" % (hh + 1)) if hh < 23 else (nxt + "T00:00")
                d["t"].append(at("temperature_2m", s0))
                d["feels"].append(at("apparent_temperature", s0))
                d["c"].append(at("cloud_cover", s0))
                d["cl"].append(at("cloud_cover_low", s0))
                d["rh"].append(at("relative_humidity_2m", s0))
                d["td"].append(at("dew_point_2m", s0))
                d["ws"].append(at("wind_speed_10m", s0))
                d["wd"].append(at("wind_direction_10m", s0))
                d["g"].append(at("wind_gusts_10m", s0))
                d["sn"].append(at("snowfall", s1))
                d["pr"].append(at("precipitation", s1))
                d["sun"].append(at("sunshine_duration", s1))
            d = {k: np.array(v, dtype=float) for k, v in d.items()}
            if m == "meteofrance_arome_france_hd" or np.all(np.isnan(d["sn"])):
                sf = np.clip((1.5 - d["t"]) / 1.5, 0, 1)
                d["sn"] = np.where(np.isnan(d["pr"]) | np.isnan(d["t"]), np.nan, d["pr"] * sf)
            d["rn"] = np.where(np.isnan(d["pr"]), np.nan, np.maximum(0, d["pr"] - np.nan_to_num(d["sn"], nan=0.0)))
            H[m][pi] = d
    hm = [m for m in models if m in H]
    _fp_hr = _fog_prof_hourly_today(fog_prof, start_date) if (loc["id"] in FOG_LOCS and fog_prof) else None
    out = {}
    for pi, p in enumerate(pts):
        rows = []
        for hh in range(24):
            rec = {"h": hh}
            for key, nd in (("t", 1), ("feels", 1), ("sn", 1), ("rn", 1), ("pr", 1), ("c", 0), ("cl", 0),
                            ("rh", 0), ("g", 0)):
                v, _ = blend(hm, lambda m, key=key, pi=pi: H[m][pi][key], hh, 0)
                rec[key] = r1(v, nd)
            v, _ = blend(hm, lambda m, pi=pi: H[m][pi]["sun"], hh, 0)
            rec["sun"] = None if (v is None or np.isnan(v)) else int(round(v / 60))
            local = dt.datetime.combine(start_date, dt.time(0)) + dt.timedelta(hours=hh, minutes=30)
            rec["dl"] = bool(solar_is_day(p["lat"], p["lon"], local.replace(tzinfo=TZ).astimezone(dt.UTC)))
            tv = [H[m][pi]["t"][hh] for m in hm if not np.isnan(H[m][pi]["t"][hh])]
            rec["nm"] = len(tv)
            fog_p = None
            fog_top_m = None
            fog_deg = False
            if loc["id"] in FOG_LOCS:
                td_v, _ = blend(hm, lambda m, pi=pi: H[m][pi]["td"], hh, 0)
                ws_v, _ = blend(hm, lambda m, pi=pi: H[m][pi]["ws"], hh, 0)
                wd_v, _ = blend(hm, lambda m, pi=pi: H[m][pi]["wd"], hh, 0, circ=True)
                hr_ms = [m for m in ("meteoswiss_icon_ch1", "meteoswiss_icon_ch2", "icon_d2", "icon_eu") if m in hm]
                cl_hr_v, _ = blend(hr_ms or hm, lambda m, pi=pi: H[m][pi]["cl"], hh, 0)
                def _fph(k):
                    if not _fp_hr:
                        return None
                    v = _fp_hr[k][hh]
                    return None if np.isnan(v) else float(v)
                fog_p, fog_top_m, _, fog_deg = _fog_eval(
                    rec["t"], rec["rh"], r1(td_v, 1), rec["cl"], r1(cl_hr_v, 0), rec["pr"] or 0.0,
                    r1(ws_v, 1), r1(wd_v, 0),
                    _fph("temperature_925hPa"), _fph("relative_humidity_925hPa"),
                    _fph("temperature_850hPa"), _fph("relative_humidity_850hPa"),
                    pts[0]["elev"], p["elev"], is_swiss=(loc["id"] == "thalwil"),
                )
            rec["fog_p"] = fog_p
            if fog_top_m is not None:
                rec["fog_top_m"] = fog_top_m
            if fog_deg:
                rec["fog_degraded"] = True
            if fog_p is not None and fog_p >= 35 and rec["sun"] is not None and rec["sun"] > 0:
                rec["sun_raw"] = rec["sun"]
                rec["sun"] = int(round(rec["sun"] * _fog_sun_att(fog_p)))
            low = rec["cl"] if rec["cl"] is not None else 0
            cld = rec["c"] if rec["c"] is not None else 0
            rh = rec["rh"] if rec["rh"] is not None else 0
            if (fog_p is not None and fog_p >= 70) or (low >= 85 and rh >= 90):
                vis = "Fog/Whiteout"
            elif (fog_p is not None and fog_p >= FOG_DAY_THRESHOLD) or (low >= 65 and rh >= 85):
                vis = "Flat Light"
            elif (fog_p is not None and fog_p >= 35) or low >= 35 or cld >= 85:
                vis = "Mixed"
            else:
                vis = "Clear"
            rec["vis"] = vis
            snow = rec["sn"] or 0
            rain = rec["rn"] or 0
            sun = rec["sun"] or 0
            windy = (rec["g"] or 0) >= (55 if p.get("ridge") else 50)
            if snow >= 0.3 and windy:
                sym = "wind_snow"
            elif rain >= 0.2 and snow >= 0.2 and (rec["t"] is None or rec["t"] > -1.0):
                sym = "rain_mix"
            elif rain >= 0.2 and snow >= 0.2:
                sym = "heavy_snow" if snow >= 1.5 else "light_snow"
            elif rain >= 0.3 and snow < 0.2:
                sym = "rain"
            elif snow >= 1.5:
                sym = "heavy_snow"
            elif snow >= 0.3:
                sym = "light_snow"
            elif vis in ("Fog/Whiteout", "Flat Light"):
                sym = "fog"
            elif rec["dl"] and sun >= 42 and (cld < 60 or low < 25):
                sym = "sun"
            elif not rec["dl"] and cld < 35:
                sym = "clear_night"
            elif rec["dl"] and sun >= 18:
                sym = "partly_cloudy"
            elif not rec["dl"] and cld < 75:
                sym = "partly_cloudy"
            elif cld >= 75 or low >= 50:
                sym = "cloudy"
            else:
                sym = "partly_cloudy"
            rec["sym"] = sym
            rows.append(rec)
        out[p["id"]] = rows
    return {
        "date": date, "step_h": 1,
        "models": [LAB[m] for m in hm],
        "elev": out,
        "note": "1-hour periods of today from the same blend as the 2-h blocks (weights days 1-2). Instantaneous fields at h:00, snowfall/precipitation/sunshine = amount in the hour h..h+1. dl = sun above horizon at h:30.",
    }


# ---------------------------------------------------------------- 7/14-day extended outlook
EXT_MODELS = [
    {"id": "ecmwf_aifs025_single", "label": "ECMWF AIFS", "kind": "AI", "note": "ECMWF AI model"},
    {"id": "ecmwf_ifs025", "label": "ECMWF IFS", "kind": "physics", "note": "ECMWF physics model"},
    {"id": "gfs_seamless", "label": "GFS", "kind": "physics", "note": "NOAA physics model"},
    {"id": "icon_global", "label": "ICON global", "kind": "physics", "note": "DWD, about 7 days"},
    {"id": "gem_global", "label": "GEM", "kind": "physics", "note": "ECCC, about 10 days"},
]
EXT_DAILY = ("temperature_2m_min,temperature_2m_max,precipitation_sum,snowfall_sum,rain_sum,"
             "wind_speed_10m_max,wind_gusts_10m_max,wind_direction_10m_dominant,weather_code,sunshine_duration")
EXT_DAYS = 14


def _daily_list(row, key, n):
    d = (row or {}).get("daily") or {}
    arr = d.get(key)
    out = []
    for i in range(n):
        v = None if not arr or i >= len(arr) else arr[i]
        out.append(None if v is None else round(float(v), 1))
    return out


def _pct(vals, q):
    vals = sorted(v for v in vals if v is not None)
    if not vals:
        return None
    if len(vals) == 1:
        return round(vals[0], 1)
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(vals[lo], 1)
    return round(vals[lo] * (hi - pos) + vals[hi] * (pos - lo), 1)


def fetch_extended(start_date):
    """14-day daily multi-model outlook, including the ECMWF AIFS AI model, plus AIFS ensemble spread."""
    flat = [p for loc in LOCATIONS for p in loc["points"]]
    lats = ",".join(str(p["lat"]) for p in flat)
    lons = ",".join(str(p["lon"]) for p in flat)
    elevs = ",".join(str(p["elev"]) for p in flat)
    end = start_date + dt.timedelta(days=EXT_DAYS - 1)
    sd, ed = start_date.isoformat(), end.isoformat()
    by_model = {}
    for m in EXT_MODELS:
        J = fetch_points(API, "ext:" + m["id"], dict(
            latitude=lats, longitude=lons, elevation=elevs, daily=EXT_DAILY, models=m["id"],
            timezone="Europe/Zurich", start_date=sd, end_date=ed, wind_speed_unit="kmh"), len(flat))
        if J and len(J) >= len(flat):
            by_model[m["id"]] = J
        else:
            print("WARN extended model failed:", m["id"], file=sys.stderr)
    FL = get(API, "ext:gfs_freezing", dict(
        latitude=lats, longitude=lons, elevation=elevs, hourly="freezing_level_height",
        models="gfs_seamless", timezone="Europe/Zurich", start_date=sd, end_date=ed))
    anchors = [loc["points"][loc["anchor"]] for loc in LOCATIONS]
    ENS = fetch_points(ENS_API, "ext:ens_aifs", dict(
        latitude=",".join(str(p["lat"]) for p in anchors),
        longitude=",".join(str(p["lon"]) for p in anchors),
        elevation=",".join(str(p["elev"]) for p in anchors),
        daily="temperature_2m_min,temperature_2m_max,precipitation_sum,snowfall_sum",
        models="ecmwf_aifs025", timezone="Europe/Zurich", start_date=sd, end_date=ed), len(anchors))
    days = [start_date + dt.timedelta(days=i) for i in range(EXT_DAYS)]
    day_meta = [{"date": d.isoformat(), "label": d.strftime("%a ") + str(d.day) + d.strftime(" %b"),
                 "short": d.strftime("%a ") + str(d.day)} for d in days]

    def fl_day(row, di):
        h = (row or {}).get("hourly") or {}
        times = h.get("time") or []
        arr = h.get("freezing_level_height") or []
        vals = []
        prefix = days[di].isoformat()
        for t, v in zip(times, arr):
            if t.startswith(prefix) and v is not None:
                vals.append(float(v))
        if not vals:
            return None, None
        return round(min(vals)), round(max(vals))

    def ens_spread(row):
        d = (row or {}).get("daily") or {}
        members = sorted({k.split("_member")[0] for k in d if "_member" in k})
        out = {}
        for base, name in (("temperature_2m_min", "tmin"), ("temperature_2m_max", "tmax"),
                           ("precipitation_sum", "precip"), ("snowfall_sum", "snow")):
            keys = [k for k in d if k.startswith(base + "_member")]
            p10, p50, p90 = [], [], []
            for di in range(EXT_DAYS):
                vals = []
                for k in keys:
                    arr = d[k]
                    if di < len(arr) and arr[di] is not None:
                        vals.append(float(arr[di]))
                p10.append(_pct(vals, 0.10))
                p50.append(_pct(vals, 0.50))
                p90.append(_pct(vals, 0.90))
            out[name + "_p10"] = p10
            out[name + "_p50"] = p50
            out[name + "_p90"] = p90
            out[name + "_members"] = len(keys)
        return out

    result = {}
    offset = 0
    for li, loc in enumerate(LOCATIONS):
        n = len(loc["points"])
        elev = {}
        for pi, p in enumerate(loc["points"]):
            models = {}
            for m in EXT_MODELS:
                rows = by_model.get(m["id"])
                if not rows:
                    continue
                row = rows[offset + pi]
                if not row:
                    continue
                models[m["id"]] = {
                    "tmin": _daily_list(row, "temperature_2m_min", EXT_DAYS),
                    "tmax": _daily_list(row, "temperature_2m_max", EXT_DAYS),
                    "snow_cm": _daily_list(row, "snowfall_sum", EXT_DAYS),
                    "rain_mm": _daily_list(row, "rain_sum", EXT_DAYS),
                    "precip_mm": _daily_list(row, "precipitation_sum", EXT_DAYS),
                    "wind_kmh": _daily_list(row, "wind_speed_10m_max", EXT_DAYS),
                    "gust_kmh": _daily_list(row, "wind_gusts_10m_max", EXT_DAYS),
                    "wdir": _daily_list(row, "wind_direction_10m_dominant", EXT_DAYS),
                    "code": _daily_list(row, "weather_code", EXT_DAYS),
                    "sun_h": [None if v is None else round(v / 3600, 1) for v in _daily_list(row, "sunshine_duration", EXT_DAYS)],
                }
            flmin, flmax = [], []
            if FL and len(FL) > offset + pi:
                for di in range(EXT_DAYS):
                    a, b = fl_day(FL[offset + pi], di)
                    flmin.append(a)
                    flmax.append(b)
            elev[p["id"]] = {"models": models, "fl_min": flmin, "fl_max": flmax,
                             "fl_source": "GFS hourly freezing level, daily min–max"}
        spread = None
        if ENS and len(ENS) > li and ENS[li]:
            spread = ens_spread(ENS[li])
        result[loc["id"]] = {
            "days": day_meta,
            "models": [dict(m, available=m["id"] in by_model) for m in EXT_MODELS],
            "elev": elev,
            "spread": spread,
            "spread_model": "ECMWF AIFS ensemble",
            "spread_anchor": loc["points"][loc["anchor"]]["label"],
            "note": "Days 1–14 from daily model output. Central values use the per-location d7 weights on days 1–7 and d14 weights on days 8–14, renormalised over models with data. AI = ECMWF AIFS. ICON global reaches about 7 days and GEM about 10 days; later days are empty for those models. Freezing level is from GFS. Spread is the AIFS ensemble p10–p90 at the anchor elevation.",
            "blend_weights": {"days_1_7": labelled_weights(loc["id"], "d7"), "days_8_14": labelled_weights(loc["id"], "d14"),
                              "note": BLEND_NOTE},
        }
        offset += n
    return result


# ---- inserted before "# ---------------------------------------------------------------- globe"
EXT_HOURLY = ("temperature_2m,precipitation,snowfall,cloud_cover,cloud_cover_low,is_day,"
              "weather_code,freezing_level_height,wind_gusts_10m")


def fetch_extended_6h(start_date, extended):
    """6-hour buckets (00-06, 06-12, 12-18, 18-24) for the 7/14-day charts, same 5 models as the daily outlook.

    Stored as extended[loc]["h6"]. Means of instantaneous values at the stamps inside the bucket
    (h0..h0+6, like the 2-h blocks); sums of preceding-hour amounts at stamps h0+1..h0+6.
    Values are the d7/d14 weighted mean across the models that deliver the bucket. Does not touch the 5-day blocks.
    """
    if not extended:
        return
    flat = [p for loc in LOCATIONS for p in loc["points"]]
    lats = ",".join(str(p["lat"]) for p in flat)
    lons = ",".join(str(p["lon"]) for p in flat)
    elevs = ",".join(str(p["elev"]) for p in flat)
    end = start_date + dt.timedelta(days=EXT_DAYS - 1)
    J = fetch_points(API, "ext:hourly6h", dict(
        latitude=lats, longitude=lons, elevation=elevs, hourly=EXT_HOURLY,
        models=",".join(m["id"] for m in EXT_MODELS), timezone="Europe/Zurich",
        start_date=start_date.isoformat(), end_date=end.isoformat(), wind_speed_unit="kmh"), len(flat))
    if not J or len(J) < len(flat):
        print("WARN extended 6h hourly failed; keeping daily-only extended outlook", file=sys.stderr)
        return
    days = [(start_date + dt.timedelta(days=i)).isoformat() for i in range(EXT_DAYS)]

    def series(h, base, m):
        a = h.get(base + "_" + m)
        if a is None and base in h and len(EXT_MODELS) == 1:
            a = h.get(base)
        return a

    def r1(v, n=1):
        return None if v is None else round(float(v), n)

    offset = 0
    for loc in LOCATIONS:
        out = {}
        for pi, p in enumerate(loc["points"]):
            h = ((J[offset + pi] or {}) if J[offset + pi] else {}).get("hourly") or {}
            times = h.get("time") or []
            ix = {t: i for i, t in enumerate(times)}

            def stamp(date, hour):
                d = dt.date.fromisoformat(date) + dt.timedelta(days=hour // 24)
                return d.isoformat() + "T%02d:00" % (hour % 24)

            def vals(date, h0, base, mode, models, day_index):
                res = []
                for m in models:
                    a = series(h, base, m)
                    if not a:
                        continue
                    w = ext_weight(m, day_index, loc["id"]) if m in [x["id"] for x in EXT_MODELS] else 1.0
                    if m != "gfs_seamless" or base != "freezing_level_height":
                        if m in [x["id"] for x in EXT_MODELS] and w <= 0:
                            continue
                    rng = range(h0, h0 + 7) if mode == "mean" else range(h0 + 1, h0 + 7)
                    v = []
                    for s in rng:
                        i = ix.get(stamp(date, s))
                        if i is not None and i < len(a) and a[i] is not None:
                            v.append(float(a[i]))
                    need = len(list(rng))
                    if v and len(v) >= (need + 1) // 2:
                        res.append((sum(v) / len(v) if mode == "mean" else sum(v), w if w > 0 else 1.0))
                return res

            def wmean(pairs):
                if not pairs:
                    return None
                sw = sum(w for _, w in pairs)
                return None if sw <= 0 else sum(v * w for v, w in pairs) / sw

            slots = []
            mids = [m["id"] for m in EXT_MODELS]
            for di, date in enumerate(days):
                for h0 in (0, 6, 12, 18):
                    tm = vals(date, h0, "temperature_2m", "mean", mids, di)
                    pr = vals(date, h0, "precipitation", "sum", mids, di)
                    sf = vals(date, h0, "snowfall", "sum", mids, di)
                    cc = vals(date, h0, "cloud_cover", "mean", mids, di)
                    cl = vals(date, h0, "cloud_cover_low", "mean", mids, di)
                    gu = vals(date, h0, "wind_gusts_10m", "mean", mids, di)
                    fl = vals(date, h0, "freezing_level_height", "mean", ["gfs_seamless"], di)
                    fog_n = fog_d = 0
                    for m in mids:
                        wc = series(h, "weather_code", m)
                        if not wc:
                            continue
                        for s in range(h0, h0 + 7):
                            i = ix.get(stamp(date, s))
                            if i is not None and i < len(wc) and wc[i] is not None:
                                fog_d += 1
                                if int(wc[i]) in (45, 48):
                                    fog_n += 1
                    day_n = day_d = 0
                    isd = series(h, "is_day", "gfs_seamless") or series(h, "is_day", "ecmwf_ifs025")
                    if isd:
                        for s in range(h0, h0 + 6):
                            i = ix.get(stamp(date, s))
                            if i is not None and i < len(isd) and isd[i] is not None:
                                day_d += 1
                                day_n += 1 if isd[i] else 0
                    snow = wmean(sf)
                    prec = wmean(pr)
                    rain = max(0.0, prec - (snow or 0.0)) if prec is not None else None
                    tvals = [v for v, _ in tm]
                    slots.append({
                        "date": date, "h0": h0,
                        "t": r1(wmean(tm)) if tm else None,
                        "tmin": r1(min(tvals)) if tvals else None,
                        "tmax": r1(max(tvals)) if tvals else None,
                        "n": len(tm),
                        "snow": r1(snow), "rain": r1(rain),
                        "cloud": r1(wmean(cc), 0) if cc else None,
                        "low": r1(wmean(cl), 0) if cl else None,
                        "gust": r1(max(v for v, _ in gu), 0) if gu else None,
                        "fl": r1(wmean(fl), 0) if fl else None,
                        "fog": r1(fog_n / fog_d, 2) if fog_d else None,
                        "day": r1(day_n / day_d, 2) if day_d else None,
                    })
            out[p["id"]] = slots
        offset += len(loc["points"])
        if loc["id"] in extended:
            extended[loc["id"]]["h6"] = {
                "step_h": 6,
                "buckets": ["00-06", "06-12", "12-18", "18-24"],
                "models": [m["id"] for m in EXT_MODELS],
                "elev": out,
                "note": "6-hour buckets from Open-Meteo hourly output, d7/d14 weighted mean of the available models (ECMWF AIFS, ECMWF IFS, GFS, ICON global, GEM). t = weighted mean, snow/rain = bucket sum, fl = GFS freezing level mean. Spread stays the AIFS ensemble p10–p90.",
            }

# ---------------------------------------------------------------- globe
def fetch_grid(lats, lons, tag, sd, ed, variables=None):
    """Fetch one regular grid, batched so URLs stay short. Returns list of location responses in lat-outer, lon-inner order."""
    pts = [(la, lo) for la in lats for lo in lons]
    out = []
    for b in range(0, len(pts), GLOBE_BATCH):
        chunk = pts[b:b + GLOBE_BATCH]
        J = get(API, f"{tag}:{b // GLOBE_BATCH}", dict(
            latitude=",".join(str(la) for la, lo in chunk),
            longitude=",".join(str(lo) for la, lo in chunk),
            hourly=(variables or G_VARS), models=G_MODEL, timezone="Europe/Zurich", start_date=sd, end_date=ed,
            wind_speed_unit="kmh", cell_selection="nearest"))
        if not J or len(J) < len(chunk):
            return None
        out.extend(J)
    return out


def grid_frames(J, lats, lons, start_date, step_h=6, nframes=21, keys=None):
    npts = len(lats) * len(lons)
    times = J[0]["hourly"]["time"]
    idx_of = {t: i for i, t in enumerate(times)}

    def val(pi, key, i):
        h = J[pi]["hourly"]
        arr = h.get(key)
        if arr is None or i is None or i >= len(arr) or arr[i] is None:
            return None
        return arr[i]

    frames = []
    for k in range(nframes):
        t = dt.datetime.combine(start_date, dt.time(0)) + dt.timedelta(hours=step_h * k)
        i = idx_of.get(t.strftime("%Y-%m-%dT%H:%M"))
        fr = {"t": t.replace(tzinfo=TZ).isoformat(timespec="minutes"),
              "label": t.strftime("%a ") + str(t.day) + t.strftime(" %b %H:%M")}
        t850, u850, v850, z500, u500, v500, msl, p6, s6 = ([] for _ in range(9))
        for pi in range(npts):
            tt = val(pi, "temperature_850hPa", i)
            ws = val(pi, "wind_speed_850hPa", i)
            wd = val(pi, "wind_direction_850hPa", i)
            t850.append(None if tt is None else round(tt, 1))
            if ws is None or wd is None:
                u850.append(None); v850.append(None)
            else:
                u850.append(round(-ws * math.sin(math.radians(wd)), 1)); v850.append(round(-ws * math.cos(math.radians(wd)), 1))
            z = val(pi, "geopotential_height_500hPa", i)
            z500.append(None if z is None else round(z / 10.0, 1))  # dam
            ws = val(pi, "wind_speed_500hPa", i)
            wd = val(pi, "wind_direction_500hPa", i)
            if ws is None or wd is None:
                u500.append(None); v500.append(None)
            else:
                u500.append(round(-ws * math.sin(math.radians(wd)), 1)); v500.append(round(-ws * math.cos(math.radians(wd)), 1))
            pr = val(pi, "pressure_msl", i)
            msl.append(None if pr is None else round(pr, 1))
            ps, ss, cnt = 0.0, 0.0, 0
            if i is not None:
                for j in range(max(0, i - 5), i + 1):
                    a = val(pi, "precipitation", j)
                    sn = val(pi, "snowfall", j)
                    if a is not None:
                        ps += a; cnt += 1
                    if sn is not None:
                        ss += sn
            p6.append(round(ps, 1) if cnt else None)
            s6.append(round(ss, 1) if cnt else None)
        fr.update({"t850": t850, "u850": u850, "v850": v850, "z500": z500, "u500": u500, "v500": v500,
                   "mslp": msl, "p6": p6, "s6": s6})
        if keys:
            fr = {k: fr[k] for k in ("t", "label", *keys)}
        frames.append(fr)
    return frames


def coverage(frames, keys=("t850", "z500", "mslp", "p6", "u850", "s6")):
    return {k: sum(1 for fr in frames for v in fr[k] if v is not None) for k in keys}


def build_globe(JF, JC, start_date, now_local, run, JH=None):
    if not JF or len(JF) < len(G_LATS) * len(G_LONS):
        return None
    if not JC or len(JC) < len(C_LATS) * len(C_LONS):
        return None
    fine = grid_frames(JF, G_LATS, G_LONS, start_date, GLOBE_STEP_H, GLOBE_FRAMES)
    coarse = grid_frames(JC, C_LATS, C_LONS, start_date, GLOBE_STEP_H, GLOBE_FRAMES)
    core = None
    if JH and len(JH) >= len(H_LATS) * len(H_LONS):
        core = grid_frames(JH, H_LATS, H_LONS, start_date, GLOBE_STEP_H, GLOBE_FRAMES, keys=("t850", "u850", "v850"))
    # merge time labels into fine frames, coarse arrays alongside
    frames = []
    for i, (a, b) in enumerate(zip(fine, coarse)):
        fr = dict(a)
        for k in ("t850", "u850", "v850", "z500", "u500", "v500", "mslp", "p6", "s6"):
            fr["c_" + k] = b[k]
        if core:
            for k in ("t850", "u850", "v850"):
                fr["h_" + k] = core[i][k]
        frames.append(fr)
    nf = len(G_LATS) * len(G_LONS)
    nc = len(C_LATS) * len(C_LONS)
    return {
        "model": LAB[G_MODEL], "model_id": G_MODEL, "model_run": run,
        "generated_at": now_local.isoformat(timespec="minutes"),
        "grid": {"lats": G_LATS, "lons": G_LONS, "nlat": len(G_LATS), "nlon": len(G_LONS),
                  "step_deg": 4, "order": "lat outer, lon inner", "points": nf},
        "step_hours": GLOBE_STEP_H,
        "core": None if not core else {"lats": H_LATS, "lons": H_LONS, "nlat": len(H_LATS), "nlon": len(H_LONS),
                  "step_deg": 2, "prefix": "h_", "points": len(H_LATS) * len(H_LONS),
                  "fields": ["t850", "u850", "v850"],
                  "note": "2-degree Europe/Alps core for 850 hPa temperature and wind; blended into the 4-degree grid"},
        "coarse": {"lats": C_LATS, "lons": C_LONS, "nlat": len(C_LATS), "nlon": len(C_LONS),
                    "step_deg": 30, "periodic_lon": True, "prefix": "c_", "points": nc,
                    "note": "global background; arrays stored in each frame as c_<field>"},
        "units": {"t850": "degC", "u850": "km/h eastward", "v850": "km/h northward", "z500": "dam", "mslp": "hPa",
                  "p6": "mm per 6 h", "s6": "cm per 6 h"},
        "frames": frames,
        "coverage_non_null": coverage(fine),
        "coverage_total": len(fine) * nf,
        "coarse_coverage_non_null": coverage(coarse),
        "coarse_coverage_total": len(coarse) * nc,
        "core_coverage_non_null": None if not core else coverage(core, ("t850", "u850", "v850")),
        "core_coverage_total": None if not core else len(core) * len(H_LATS) * len(H_LONS),
        "pins": [{"id": l["id"], "name": l["short"], "lat": l["lat"], "lon": l["lon"]} for l in LOCATIONS],
    }


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
        return None
    return o


def write_json(name, obj):
    path = Path(DATA) / name
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as fh:
        json.dump(clean(obj), fh, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, path)
    return os.path.getsize(path)



# ---------- MeteoAlarm Switzerland warnings for Thalwil (same-origin JSON) ----------
# The public MeteoAlarm Switzerland JSON feed is the CAP content of the official feed.
# It sends no Access-Control-Allow-Origin header, so the browser cannot read it from
# GitHub Pages. This job writes weather/data/warnings_ch.json, which the page reads
# from the same origin. The workflow already commits weather/data/*.json.
# Region filter: MeteoSwiss warning region "Thalwil-Wetzikon" (areaDesc), or any
# warning polygon that contains Thalwil (47.2953 N, 8.5647 E). The CH CAP areas in
# this feed carry no EMMA_ID and no geocode.
CH_WARN_JSON = "https://feeds.meteoalarm.org/api/v1/warnings/feeds-switzerland"
CH_WARN_ATOM = "https://feeds.meteoalarm.org/feeds/meteoalarm-legacy-atom-switzerland"
CH_REGION = "Thalwil-Wetzikon"
THALWIL_LAT, THALWIL_LON = 47.2953, 8.5647
CH_LINK = "https://www.meteoswiss.admin.ch/wetter/gefahren/warnkarte.html"


def _ch_parse_time(v):
    if not v:
        return None
    try:
        t = dt.datetime.fromisoformat(str(v).replace("Z", "+00:00"))
    except Exception:
        return None
    if t.tzinfo is None:
        t = t.replace(tzinfo=dt.timezone.utc)
    return t


def _ch_point_in_poly(lat, lon, poly):
    pts = []
    for tok in str(poly).split():
        if "," not in tok:
            continue
        a, b = tok.split(",", 1)
        try:
            pts.append((float(a), float(b)))
        except ValueError:
            continue
    if len(pts) < 3:
        return False
    inside = False
    j = len(pts) - 1
    for i, (yi, xi) in enumerate(pts):
        yj, xj = pts[j]
        if ((yi > lat) != (yj > lat)) and (lon < (xj - xi) * (lat - yi) / ((yj - yi) or 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _ch_area_matches(area):
    name = (area.get("areaDesc") or "").strip()
    if name.casefold() == CH_REGION.casefold():
        return "areaDesc"
    for poly in area.get("polygon") or []:
        if _ch_point_in_poly(THALWIL_LAT, THALWIL_LON, poly):
            return "polygon"
    return None


def _ch_level(info):
    raw = ""
    for p in info.get("parameter") or []:
        if p.get("valueName") == "awareness_level":
            raw = str(p.get("value") or "")
            break
    num = None
    color = ""
    if raw:
        parts = [x.strip() for x in raw.split(";")]
        try:
            num = int(parts[0])
        except Exception:
            num = None
        if len(parts) > 1:
            color = parts[1].lower()
    sev = str(info.get("severity") or "")
    # Only the official numeric awareness level determines the displayed warning level.
    if num not in (1, 2, 3, 4, 5):
        num = None
    if not color:
        color = {1: "green", 2: "yellow", 3: "orange", 4: "red", 5: "red"}.get(num or 0, "")
    label = {1: "Stufe 1", 2: "Gelb", 3: "Orange", 4: "Rot", 5: "Dunkelrot"}.get(num or 0, sev or "Warnung")
    return {"level": num, "color": color, "label": label, "severity": sev, "awareness_level": raw}


def _ch_local(t):
    if not t:
        return None
    return t.astimezone(TZ).isoformat(timespec="minutes")


def refresh_ch_warnings(now_local=None):
    """Write data/warnings_ch.json. Never raises: a feed error must not fail the forecast refresh."""
    now_local = now_local or dt.datetime.now(TZ)
    out = Path(DATA) / "warnings_ch.json"
    try:
        atom_updated = None
        atom_entries = None
        try:
            ra = requests.get(CH_WARN_ATOM, headers=UA, timeout=40)
            if ra.status_code == 200:
                txt = ra.text
                m = __import__("re").search(r"<updated>([^<]+)</updated>", txt)
                atom_updated = m.group(1) if m else None
                atom_entries = txt.count("<entry")
        except Exception as e:
            print("WARN MeteoAlarm atom feed:", e, file=sys.stderr)

        r = requests.get(CH_WARN_JSON, headers=UA, timeout=60)
        r.raise_for_status()
        payload = r.json()
        warnings_in = payload.get("warnings") or []
        kept = []
        seen = set()
        regions_seen = set()
        geocode_seen = 0
        for w in warnings_in:
            alert = w.get("alert") or {}
            if str(alert.get("status") or "Actual") != "Actual":
                continue
            if str(alert.get("msgType") or "Alert") == "Cancel":
                continue
            infos = alert.get("info") or []
            de = next((i for i in infos if str(i.get("language") or "").lower().startswith("de")), None)
            info = de or (infos[0] if infos else None)
            if not info:
                continue
            expires = _ch_parse_time(info.get("expires"))
            if expires and expires <= now_local:
                continue
            matched = []
            areas = []
            for area in info.get("area") or []:
                if area.get("areaDesc"):
                    regions_seen.add(area.get("areaDesc"))
                if area.get("geocode"):
                    geocode_seen += 1
                how = _ch_area_matches(area)
                if how:
                    matched.append(how)
                    areas.append(area.get("areaDesc"))
            if not matched:
                continue
            ident = alert.get("identifier") or w.get("uuid") or ""
            key = (ident, info.get("event"), info.get("onset"), info.get("expires"))
            if key in seen:
                continue
            seen.add(key)
            lvl = _ch_level(info)
            onset = _ch_parse_time(info.get("onset"))
            desc = (info.get("description") or "").strip()
            impacts = ""
            for p in info.get("parameter") or []:
                if p.get("valueName") == "impacts":
                    impacts = str(p.get("value") or "").strip()
            kept.append({
                "id": ident,
                "event": info.get("event") or info.get("headline") or "Unwetterwarnung",
                "headline": info.get("headline") or "",
                "onset": _ch_local(onset),
                "expires": _ch_local(expires),
                "level": lvl["level"],
                "awareness_level": lvl["awareness_level"],
                "color": lvl["color"],
                "level_label": lvl["label"],
                "severity": lvl["severity"],
                "description": desc,
                "impacts": impacts,
                "areas": areas,
                "match": sorted(set(matched)),
            })
        kept.sort(key=lambda x: (-(x["level"] or 0), x.get("onset") or ""))
        obj = {
            "ok": True,
            "generated_at": now_local.isoformat(timespec="minutes"),
            "source": "MeteoAlarm Switzerland (CAP, MeteoSwiss)",
            "source_url": CH_WARN_JSON,
            "atom_url": CH_WARN_ATOM,
            "atom_updated": atom_updated,
            "atom_entries": atom_entries,
            "official_link": CH_LINK,
            "location": "thalwil",
            "region": {
                "areaDesc": CH_REGION,
                "point": {"lat": THALWIL_LAT, "lon": THALWIL_LON},
                "emma_id": None,
                "geocode_in_feed": geocode_seen > 0,
                "rule": "areaDesc equals 'Thalwil-Wetzikon', or a CAP polygon contains Thalwil 47.2953 N, 8.5647 E. Swiss CAP areas in this feed have no EMMA_ID/geocode.",
            },
            "feed_warnings": len(warnings_in),
            "feed_regions_seen": sorted(regions_seen),
            "warnings": kept,
        }
        size = write_json("warnings_ch.json", obj)
        print(json.dumps({"warnings_ch.json": size, "active": len(kept), "feed_warnings": len(warnings_in), "atom_entries": atom_entries}, ensure_ascii=False))
        return obj
    except Exception as e:
        print("WARN warnings_ch.json not updated:", e, file=sys.stderr)
        if not out.exists():
            try:
                write_json("warnings_ch.json", {
                    "ok": False,
                    "generated_at": now_local.isoformat(timespec="minutes"),
                    "source": "MeteoAlarm Switzerland (CAP, MeteoSwiss)",
                    "source_url": CH_WARN_JSON,
                    "official_link": CH_LINK,
                    "location": "thalwil",
                    "error": str(e)[:300],
                    "warnings": [],
                    "region": {"areaDesc": CH_REGION, "emma_id": None},
                })
            except Exception as e2:
                print("WARN could not write warnings_ch.json error stub:", e2, file=sys.stderr)
        return None



# ---- Local station fallback (Stationsabgleich 28.12.2026) ----------------------------------
# Writes data/stations_local.json: latest open station observations used by index.html when the
# live browser fetch (GeoSphere TAWES / MeteoSwiss VQHA80) fails. Never raises.
LOCAL_TAWES_URL = "https://dataset.api.hub.geosphere.at/v1/station/current/tawes-v1-10min"
LOCAL_SMN_URL = "https://data.geo.admin.ch/ch.meteoschweiz.messwerte-aktuell/VQHA80.csv"
LOCAL_TAWES_ELEV = {"11308": 1478.0, "11306": 1244.0, "11307": 1221.0, "11110": 2079.0, "11124": 2805.0,
                    "11130": 490.0, "11135": 1794.0, "8989044": 1667.0}
LOCAL_TAWES_IDS = {
    "lech": ["11308", "11306", "11307", "11110", "11124"],
    "kufstein": ["11130", "11135", "8989044"],
}
LOCAL_TAWES_NAMES = {
    "11308": "Warth", "11306": "Schröcken", "11307": "Langen am Arlberg", "11110": "Galzig", "11124": "Valluga",
    "11130": "Kufstein", "11135": "Hahnenkamm/Ehrenbachhöhe", "8989044": "Hahnenkamm/Sonnenrast",
}
LOCAL_SMN_IDS = ["WAE", "CHZ", "REH", "SMA", "KLO", "UEB", "LAE", "HOE", "NAP", "SAE", "GUT", "GVE"]
LOCAL_SMN_NAMES = {
    "WAE": ("Wädenswil", 485.0), "CHZ": ("Cham", 443.0), "REH": ("Zürich / Affoltern", 444.0),
    "SMA": ("Zürich / Fluntern", 604.0), "KLO": ("Zürich / Kloten", 426.0), "UEB": ("Uetliberg", 854.0),
    "LAE": ("Lägern", 845.0), "HOE": ("Hörnli", 1133.0), "NAP": ("Napf", 1404.0), "SAE": ("Säntis", 2501.0),
    "GUT": ("Güttingen", 440.0), "GVE": ("Genève / Cointrin", 411.0),
}


def _loc_num(v):
    try:
        if v is None or v == "-" or v == "":
            return None
        x = float(v)
        return None if math.isnan(x) else x
    except Exception:
        return None


def _loc_latest(ts, arr):
    if not isinstance(arr, list):
        return None, None
    for i in range(len(arr) - 1, -1, -1):
        if arr[i] is not None:
            return arr[i], (ts[i] if i < len(ts) else None)
    return None, None


def refresh_local_stations(now_local=None):
    """Write data/stations_local.json from GeoSphere TAWES and MeteoSwiss open data. Never raises."""
    now_local = now_local or dt.datetime.now(TZ)
    out = {"generated_at": now_local.isoformat(timespec="minutes"), "sources": {}, "stations": {"lech": [], "kufstein": [], "thalwil": []}}
    errors = []
    try:
        ids = sorted({s for v in LOCAL_TAWES_IDS.values() for s in v})
        r = requests.get(LOCAL_TAWES_URL, params={"parameters": "TL,TP,RF,RR,SCHNEE", "station_ids": ",".join(ids)}, headers=UA, timeout=40)
        r.raise_for_status()
        j = r.json()
        ts = j.get("timestamps") or []
        by_id = {}
        for ft in j.get("features") or []:
            p = ft.get("properties") or {}
            sid = str(p.get("station"))
            P = p.get("parameters") or {}
            row = {"id": sid, "name": LOCAL_TAWES_NAMES.get(sid, sid), "source": "GeoSphere TAWES", "elev": LOCAL_TAWES_ELEV.get(sid)}
            t_time = None
            for key, dst in (("TL", "t"), ("TP", "td"), ("RF", "rh"), ("RR", "rr"), ("SCHNEE", "snow_depth")):
                v, tt = _loc_latest(ts, (P.get(key) or {}).get("data"))
                row[dst] = _loc_num(v)
                if key == "TL":
                    t_time = tt
            row["time"] = t_time or (ts[-1] if ts else None)
            by_id[sid] = row
        for loc, lst in LOCAL_TAWES_IDS.items():
            out["stations"][loc] = [by_id[s] for s in lst if s in by_id]
        out["sources"]["geosphere_tawes"] = {"url": LOCAL_TAWES_URL, "ok": True}
    except Exception as e:
        errors.append("GeoSphere TAWES: " + str(e)[:160])
        out["sources"]["geosphere_tawes"] = {"url": LOCAL_TAWES_URL, "ok": False}
    try:
        r = requests.get(LOCAL_SMN_URL, headers=UA, timeout=40)
        r.raise_for_status()
        text = r.content.decode("latin-1")
        lines = [ln for ln in text.splitlines() if ln.strip()]
        head = lines[0].split(";")
        ix = {k: i for i, k in enumerate(head)}
        rows = []
        for ln in lines[1:]:
            c = ln.split(";")
            sid = c[0].strip()
            if sid not in LOCAL_SMN_IDS:
                continue
            def col(k):
                i = ix.get(k)
                return _loc_num(c[i]) if i is not None and i < len(c) else None
            stamp = c[ix["Date"]].strip() if "Date" in ix and ix["Date"] < len(c) else ""
            iso = None
            if len(stamp) == 12:
                iso = f"{stamp[0:4]}-{stamp[4:6]}-{stamp[6:8]}T{stamp[8:10]}:{stamp[10:12]}:00+00:00"  # MeteoSwiss stamps are UTC
            t = col("tre200s0")
            rh = col("ure200s0")
            td = col("tde200s0")
            if t is None and col("ta1tows0") is not None:  # tower-only stations
                t, rh, td = col("ta1tows0"), col("uretows0"), col("tdetows0")
            nm, elev = LOCAL_SMN_NAMES.get(sid, (sid, None))
            rows.append({"id": sid, "name": nm, "source": "MeteoSwiss SwissMetNet", "elev": elev, "time": iso,
                         "t": t, "td": td, "rh": rh, "rr": col("rre150z0"), "sun": col("sre000z0"),
                         "qff": col("pp0qffs0"), "ws": col("fu3010z0") or col("fu3towz0"),
                         "wd": col("dkl010z0") or col("dv1towz0"), "snow_depth": None})
        by_id = {r["id"]: r for r in rows}
        out["stations"]["thalwil"] = [r for r in rows if r["id"] in ("WAE", "CHZ", "REH", "SMA", "KLO", "UEB", "LAE")]
        val_sts = [by_id[s] for s in ("KLO", "WAE", "SMA", "REH") if s in by_id and by_id[s]["t"] is not None]
        mtn_sts = [by_id[s] for s in ("LAE", "UEB", "HOE", "NAP", "SAE") if s in by_id and by_id[s]["t"] is not None]
        fog_obs = {}
        if val_sts:
            v_t = float(np.mean([r["t"] for r in val_sts]))
            v_rh = float(np.mean([r["rh"] for r in val_sts if r["rh"] is not None])) if any(r["rh"] is not None for r in val_sts) else None
            v_rr = max((r["rr"] or 0.0) for r in val_sts)
            v_sun = max((r["sun"] or 0.0) for r in val_sts)
            v_elev = float(np.mean([r["elev"] for r in val_sts if r["elev"]]))
            inv_dt, inv_st = None, None
            for mr in mtn_sts:
                if (mr["elev"] - v_elev) <= 200:
                    continue
                dt_act = mr["t"] - v_t
                if inv_dt is None or dt_act > inv_dt:
                    inv_dt, inv_st = dt_act, mr["name"]
            is_inv = (inv_dt is not None and inv_dt > -1.0)
            obs_top_m = None
            valley_moist = (v_rh is not None and v_rh >= 86.0 and v_rr < 0.2)
            if valley_moist:
                ladder = sorted([r for r in (val_sts + mtn_sts) if r["elev"] and r["rh"] is not None], key=lambda x: x["elev"])
                last_wet = v_elev
                for lr in ladder:
                    if lr["elev"] <= v_elev + 100:
                        continue
                    spr = (lr["t"] - lr["td"]) if (lr["t"] is not None and lr["td"] is not None) else 9.0
                    if lr["rh"] < 85.0 or spr > 2.2 or ((lr["sun"] or 0) >= 5 and v_sun == 0):
                        obs_top_m = int(round(((last_wet + lr["elev"]) / 2.0) / 50.0) * 50)
                        break
                    last_wet = lr["elev"]
            bise_dp = None
            if "GUT" in by_id and "GVE" in by_id and by_id["GUT"].get("qff") and by_id["GVE"].get("qff"):
                bise_dp = round(by_id["GUT"]["qff"] - by_id["GVE"]["qff"], 1)
            parts = []
            parts.append(f"Inversion ({inv_st} {inv_dt:+.1f} °C vs. Tal)" if is_inv else "keine Inversion")
            if obs_top_m is not None:
                parts.append(f"beob. Obergrenze ~{obs_top_m} m")
            elif valley_moist and is_inv:
                parts.append("feuchte Grundschicht")
            else:
                parts.append("kein Hochnebel")
            if bise_dp is not None:
                parts.append(f"Bise ΔP {bise_dp:+.1f} hPa" + (" (Bise)" if bise_dp >= 2.0 else ""))
            fog_obs["thalwil"] = {
                "inversion": is_inv, "inv_dt": round(inv_dt, 1) if inv_dt is not None else None,
                "inv_station": inv_st, "valley_rh": round(v_rh, 0) if v_rh is not None else None,
                "valley_fog_now": bool(valley_moist and (is_inv or v_rh >= 92.0)),
                "obs_top_m": obs_top_m, "bise_dp_hpa": bise_dp,
                "summary_de": "Live-Stationen (SwissMetNet): " + " · ".join(parts),
            }
        for at_loc in ("lech", "kufstein"):
            sts = out["stations"].get(at_loc) or []
            if sts:
                low_s = min(sts, key=lambda x: x.get("elev") or 9999)
                hi_s = max(sts, key=lambda x: x.get("elev") or 0)
                if low_s.get("t") is not None and low_s.get("rh") is not None:
                    inv = (hi_s.get("t") is not None and hi_s["elev"] - low_s["elev"] > 300 and hi_s["t"] > low_s["t"] - 1.0)
                    moist = (low_s["rh"] >= 90.0 and (low_s.get("rr") or 0) < 0.2)
                    txt = f"Live-Stationen (TAWES): {low_s['name']} RH {int(round(low_s['rh']))} %" + (" · Talnebel-Inversion" if (inv and moist) else (" · Inversion" if inv else " · kein Talnebel"))
                    fog_obs[at_loc] = {"inversion": inv, "valley_fog_now": bool(inv and moist), "summary_de": txt}
        out["fog_obs"] = fog_obs
        out["sources"]["meteoswiss"] = {"url": LOCAL_SMN_URL, "ok": True}
    except Exception as e:
        errors.append("MeteoSwiss: " + str(e)[:160])
        out["sources"]["meteoswiss"] = {"url": LOCAL_SMN_URL, "ok": False}
    if errors:
        out["errors"] = errors
    try:
        if not any(out["stations"].values()):
            print("WARN stations_local.json: no station data, keeping previous file if any", errors, file=sys.stderr)
            return
        size = write_json("stations_local.json", out)
        print(json.dumps({"stations_local.json": size, "counts": {k: len(v) for k, v in out["stations"].items()}, "errors": errors}, ensure_ascii=False))
    except Exception as e:
        print("WARN stations_local.json not written:", e, file=sys.stderr)
    return out.get("fog_obs", {})


# ---- GeoSphere Austria NWP 1 km: 10th deterministic blend model (28 Dec 2026) ----------------
# GeoSphere has no elevation parameter and returns the nearest 1 km cell. Lech uses the same
# elevation-matched cells as the Lech 2-hourly pipeline; Kufstein and Thalwil use the nearest cell
# of each point. Temperature only is lapse-adjusted from the cell terrain (Open-Meteo elevation API)
# to the target elevation with 6.5 K/km (d). Snowfall: sf (kg/m2) x 0.7 -> cm, as in the Lech pipeline.
# If GeoSphere is unavailable the blend falls back to the 9 Open-Meteo models.
GEO_LECH_CELLS = {1450: (47.205, 10.1347), 2000: (47.205, 10.1617), 2500: (47.178, 10.1212)}
# Elevation-matched cells for the mountain levels of Kufstein/SkiWelt and Thalwil (terrain from the
# Open-Meteo elevation API, checked 28 Dec 2026): nearest cell 984 m for SkiWelt 1650 m and 410 m for
# Uetliberg/Zimmerberg 870 m would need lapse corrections of -4.3 °C and -3.0 °C.
GEO_ELEV_CELLS = {("kufstein", "1650"): (47.48, 12.25), ("thalwil", "870"): (47.2653, 8.5347)}
GEO_LAPSE = 0.0065
GEO_SNOW_CM_PER_MM = 0.7
GEO_PARAMS = "2t,sf,rain,snowlmt,10fg,10u,10v,sund,tcc,2r,tp"
GEO_URL = "https://dataset.api.hub.geosphere.at/v1/timeseries/forecast/nwp-v2-1h-1km"


def geo_locations():
    return [loc for loc in LOCATIONS if in_geo_domain(loc["lat"], loc["lon"])]


def _geo_points():
    pts = []
    for loc in geo_locations():
        for p in loc["points"]:
            if loc["id"] == "lech" and int(p["elev"]) in GEO_LECH_CELLS:
                pts.append(GEO_LECH_CELLS[int(p["elev"])])
            elif (loc["id"], str(p["id"])) in GEO_ELEV_CELLS:
                pts.append(GEO_ELEV_CELLS[(loc["id"], str(p["id"]))])
            else:
                pts.append((p["lat"], p["lon"]))
    return pts


def fetch_geosphere(start_date, end_date):
    """Return ({loc_id: [open-meteo-like dict per point]}, info). Never raises."""
    info = {"status": "failed"}
    try:
        pts = _geo_points()
        start_utc = (dt.datetime.combine(start_date, dt.time(0), TZ) - dt.timedelta(days=1)).astimezone(dt.UTC)
        prm = [("lat_lon", f"{a},{b}") for a, b in pts] + [("parameters", GEO_PARAMS),
               ("start", start_utc.strftime("%Y-%m-%dT%H:%M+00:00"))]
        j, last = None, None
        for attempt in range(4):
            try:
                STATS["requests"] += 1
                r = requests.get(GEO_URL, params=prm, headers=UA, timeout=90)
                if r.status_code == 200:
                    j = r.json()
                    break
                last = f"HTTP {r.status_code}: {r.text[:160]}"
            except Exception as e:
                last = f"exc {str(e)[:150]}"
            time.sleep(6)
        if j is None:
            raise RuntimeError(last)
        feats = j["features"]
        if len(feats) != len(pts):
            raise RuntimeError(f"expected {len(pts)} GeoSphere points, got {len(feats)}")
        cells = [(f["geometry"]["coordinates"][1], f["geometry"]["coordinates"][0]) for f in feats]
        terr = [None] * len(cells)
        try:
            STATS["requests"] += 1
            er = requests.get("https://api.open-meteo.com/v1/elevation", headers=UA, timeout=40, params={
                "latitude": ",".join(f"{c[0]:.4f}" for c in cells), "longitude": ",".join(f"{c[1]:.4f}" for c in cells)})
            if er.status_code == 200:
                terr = er.json().get("elevation") or terr
        except Exception:
            pass
        local_times = [dt.datetime.fromisoformat(t).astimezone(TZ).strftime("%Y-%m-%dT%H:%M") for t in j["timestamps"]]
        pos = {lt: i for i, lt in enumerate(local_times)}
        axis, t = [], dt.datetime.combine(start_date, dt.time(0))
        t_end = dt.datetime.combine(end_date, dt.time(23))
        while t <= t_end:
            axis.append(t.strftime("%Y-%m-%dT%H:%M"))
            t += dt.timedelta(hours=1)
        conv, k = {}, 0
        cell_info = {}
        for loc in geo_locations():
            conv[loc["id"]] = []
            for p in loc["points"]:
                P = feats[k]["properties"]["parameters"]
                target = float(p["elev"])
                if loc["id"] == "lech" and int(p["elev"]) in (1450, 2000, 2500):
                    tm = {1450: 1450.0, 2000: 2040.0, 2500: 2456.0}[int(p["elev"])]
                else:
                    tm = terr[k] if k < len(terr) and terr[k] is not None else target
                dT = GEO_LAPSE * (float(tm) - target)

                def g(key, i, P=P):
                    if key not in P or i >= len(P[key]["data"]):
                        return None
                    v = P[key]["data"][i]
                    return None if v is None else float(v)

                def col(fn):
                    out = []
                    for a in axis:
                        i = pos.get(a)
                        out.append(None if i is None else fn(i))
                    return out

                def nn(x):
                    return None if x is None else max(0.0, x)

                def wspd(i):
                    u, v = g("10u", i), g("10v", i)
                    return None if u is None or v is None else round(math.hypot(u, v) * 3.6, 2)

                def wdir(i):
                    u, v = g("10u", i), g("10v", i)
                    if u is None or v is None or (u == 0 and v == 0):
                        return None
                    return round((270.0 - math.degrees(math.atan2(v, u))) % 360.0, 1)

                h = {"time": axis}
                h["temperature_2m"] = col(lambda i: None if g("2t", i) is None else round(g("2t", i) + dT, 2))
                h["snowfall"] = col(lambda i: None if g("sf", i) is None else round(nn(g("sf", i)) * GEO_SNOW_CM_PER_MM, 3))
                h["rain"] = col(lambda i: None if g("rain", i) is None else round(nn(g("rain", i)), 3))
                h["precipitation"] = col(lambda i: None if g("tp", i) is None else round(nn(g("tp", i)), 3))
                h["sunshine_duration"] = col(lambda i: None if g("sund", i) is None else round(min(3600.0, nn(g("sund", i))), 0))
                h["wind_gusts_10m"] = col(lambda i: None if g("10fg", i) is None else round(g("10fg", i) * 3.6, 2))
                h["wind_direction_10m"] = col(wdir)
                h["cloud_cover"] = col(lambda i: g("tcc", i))
                h["relative_humidity_2m"] = col(lambda i: None if g("2r", i) is None else min(100.0, g("2r", i)))
                conv[loc["id"]].append({"latitude": cells[k][0], "longitude": cells[k][1], "hourly": h})
                cell_info[f"{loc['id']}:{p['id']}"] = {"cell_lat": round(cells[k][0], 4), "cell_lon": round(cells[k][1], 4),
                                                     "terrain_m": tm, "target_m": target, "lapse_adjustment_c": round(dT, 2)}
                k += 1
        ref = dt.datetime.fromisoformat(j["reference_time"])
        info = {"status": "ok", "reference_time_cet": ref.astimezone(TZ).isoformat(timespec="minutes"),
                "last_timestamp_cet": dt.datetime.fromisoformat(j["timestamps"][-1]).astimezone(TZ).isoformat(timespec="minutes"),
                "cells": cell_info}
        STATS["health"].append(["det:geosphere_nwp_1km", 200, 0.0, None])
        return conv, info
    except Exception as e:
        info = {"status": "failed", "error": str(e)[:300]}
        STATS["health"].append(["det:geosphere_nwp_1km", "failed", 0.0, str(e)[:200]])
        print("WARN GeoSphere nwp-v2-1h-1km unavailable, blend uses the Open-Meteo models:", str(e)[:200], file=sys.stderr)
        return None, info


# Site navigation (same bar as the other pages, including SPX GEX). The weather layout is
# static HTML; every refresh restores this bar if it is missing and leaves an identical page untouched.
SITENAV_BLOCK = """<style>#sitenav{position:sticky;top:0;z-index:9999;display:flex;flex-wrap:nowrap;align-items:center;gap:6px;height:44px;box-sizing:border-box;padding:0 12px;overflow-x:auto;scrollbar-width:none;background:rgba(15,23,42,.96);backdrop-filter:blur(4px);border-bottom:1px solid #334155;font:600 13px/1.2 system-ui,-apple-system,Segoe UI,sans-serif}#sitenav a{color:#e2e8f0;text-decoration:none;white-space:nowrap;flex:0 0 auto;padding:5px 12px;border-radius:999px;border:1px solid #475569}#sitenav a:hover{background:#1e293b}#sitenav a.active{background:#e2e8f0;color:#0f172a;border-color:#e2e8f0}</style>
<style>#sitenav{height:calc(44px + env(safe-area-inset-top));padding-top:env(safe-area-inset-top)}.sticky{top:calc(44px + env(safe-area-inset-top));padding-top:0}section{scroll-margin-top:calc(162px + env(safe-area-inset-top))}html,body{overflow-x:clip}</style>
<nav id="sitenav" aria-label="Pages"><a href="/inflation-nowcast/">Nowcasts</a><a href="/inflation-nowcast/staff/">Staff</a><a href="/inflation-nowcast/staff-fed/">Fed</a><a href="/inflation-nowcast/staff-ecb/">ECB</a><a href="/inflation-nowcast/staff-snb/">SNB</a><a href="/inflation-nowcast/consumer-health/">Consumer Health</a><a href="/inflation-nowcast/ai-token/">AI / Token</a><a href="/inflation-nowcast/fear-greed/">Fear &amp; Greed</a><a href="/inflation-nowcast/labour/">Labour</a><a href="/inflation-nowcast/spx-gex/">SPX GEX</a><a href="/inflation-nowcast/fx-1m/">FX 1M Setup</a><a href="/inflation-nowcast/regimes/">Regimes</a><a href="/inflation-nowcast/weather/" class="active" aria-current="page">Weather</a><a href="/inflation-nowcast/fair-value/">Fair Value</a><a href="/inflation-nowcast/cb-diffusion/">CB Diffusion</a></nav>
"""


def ensure_sitenav():
    import re
    path = ROOT / "index.html"
    if not path.is_file():
        return
    old = path.read_bytes().decode("utf-8")
    if old.count(SITENAV_BLOCK) == 1:
        return
    cleaned = re.sub(r'<style>#sitenav\{.*?</style>\n(?:<style>#sitenav\{.*?</style>\n)?<nav id="sitenav".*?</nav>\n?', '', old, flags=re.S)
    if '<nav id="sitenav"' in cleaned:
        cleaned = re.sub(r'<nav id="sitenav".*?</nav>\n?', '', cleaned, flags=re.S)
    if cleaned.count("<body>\n") != 1:
        raise RuntimeError("Cannot restore site navigation: expected one <body> in index.html")
    new = cleaned.replace("<body>\n", "<body>\n" + SITENAV_BLOCK, 1)
    path.write_bytes(new.encode("utf-8"))



# Layout update 29.12.2026 r3/r4: hourly chart "Heute im Stundenverlauf". Night hours (dl = false) are
# grouped into 3-hour periods, and the legend and method note sit in a collapsed "Legende & Methodik"
# dropdown. The weather layout is static HTML; every refresh restores the r3 chart code and dropdown
# CSS if the r2 version is present, and leaves an identical page untouched.
HOURLY_R2_FUNC = 'function renderHourlyToday(){\n  const host = $("todayHourly");\n  if(!host || !D) return;\n  const HT = D.hourly_today;\n  const date = D.days[0].date;\n  const rows = HT && HT.date === date && HT.elev ? (HT.elev[elev] || null) : null;\n  const title = \'<div class="hh"><h3>Heute im Stundenverlauf</h3><span class="sub">\' + escK(dLong(date)) + \' · \' + escK(elevLabel()) + \' · 1-h-Perioden</span></div>\';\n  if(!rows || !rows.length){\n    host.innerHTML = title + \'<p class="past">Stundenwerte für heute sind in der Prognosedatei nicht vorhanden.</p>\';\n    return;\n  }\n  const n = zurichNow();\n  const isToday = n.date === date, isOver = n.date > date;\n  const adj = hourlyStationAdj(date, rows, n.hour, isToday);\n  const W = 960, Hd = 330, ML = 46, MR = 46, top = 62, bot = 236, axisY = 262;\n  const x0 = ML, x1 = W - MR, sw = (x1 - x0) / 24;\n  const tv = rows.map(r => ok(r.t) ? r.t + adj.dt : null).filter(ok);\n  let tmin = tv.length ? Math.min(...tv) : 0, tmax = tv.length ? Math.max(...tv) : 1;\n  let lo = Math.floor(tmin - 1), hi = Math.ceil(tmax + 1);\n  if(hi - lo < 4){ const m = (hi + lo) / 2; lo = Math.floor(m - 2); hi = Math.ceil(m + 2); }\n  const Y = v => bot - (v - lo) / (hi - lo) * (bot - top);\n  const pmax = Math.max(1, ...rows.map(r => Math.max(r.sn || 0, r.rn || 0)));\n  const ptop = Math.ceil(pmax * 2) / 2;\n  const PH = 64;\n  const YP = v => bot - v / ptop * PH;\n  let q = svgOpen(W, Hd, "Stundenverlauf heute: Wettersymbole, Temperatur und Niederschlag je Stunde");\n  /* night shading */\n  rows.forEach((r, i) => { if(!r.dl) q += \'<rect x="\'+(x0 + sw * i).toFixed(1)+\'" y="\'+(top - 6)+\'" width="\'+sw.toFixed(1)+\'" height="\'+(bot - top + 6)+\'" fill="#eef2f8"/>\'; });\n  /* current hour */\n  if(isToday){\n    const i = rows.findIndex(r => r.h === n.hour);\n    if(i >= 0){\n      q += \'<rect class="nowhour" x="\'+(x0 + sw * i).toFixed(1)+\'" y="4" width="\'+sw.toFixed(1)+\'" height="\'+(axisY - 4)+\'" fill="#fff4d6" stroke="#e0a800" stroke-width="1.2" rx="3"/>\';\n      q += \'<text x="\'+(x0 + sw * (i + 0.5)).toFixed(1)+\'" y="\'+(Hd - 4)+\'" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9a6b00">jetzt</text>\';\n    }\n  }\n  /* temperature grid */\n  const step = Math.max(1, Math.ceil((hi - lo) / 5));\n  for(let v = Math.ceil(lo / step) * step; v <= hi; v += step){\n    const y = Y(v);\n    q += \'<line x1="\'+x0+\'" x2="\'+x1+\'" y1="\'+y.toFixed(1)+\'" y2="\'+y.toFixed(1)+\'" stroke="\'+(v === 0 ? \'#b8c4d1\' : \'#e3e9f0\')+\'"\'+(v === 0 ? \' stroke-dasharray="3 3"\' : \'\')+\'/>\';\n    q += \'<text x="\'+(ML - 6)+\'" y="\'+(y + 4).toFixed(1)+\'" text-anchor="end" font-size="11" fill="#b91c1c">\'+t1(v).replace("°","")+\'</text>\';\n  }\n  q += \'<text x="\'+(ML - 6)+\'" y="\'+(top - 12)+\'" text-anchor="end" font-size="10.5" fill="#b91c1c">°C</text>\';\n  /* precipitation bars + right axis */\n  rows.forEach((r, i) => {\n    const cx = x0 + sw * (i + 0.5), bw = sw * 0.3;\n    if(ok(r.sn) && r.sn > 0) q += \'<rect x="\'+(cx - bw).toFixed(1)+\'" y="\'+YP(r.sn).toFixed(1)+\'" width="\'+bw.toFixed(1)+\'" height="\'+(bot - YP(r.sn)).toFixed(1)+\'" fill="#3b82c4" opacity=".85"/>\';\n    if(ok(r.rn) && r.rn > 0) q += \'<rect x="\'+cx.toFixed(1)+\'" y="\'+YP(r.rn).toFixed(1)+\'" width="\'+bw.toFixed(1)+\'" height="\'+(bot - YP(r.rn)).toFixed(1)+\'" fill="#2a9d8f" opacity=".85"/>\';\n  });\n  [0, ptop / 2, ptop].forEach(v => { const y = YP(v); q += \'<text x="\'+(x1 + 6)+\'" y="\'+(y + 4).toFixed(1)+\'" font-size="10.5" fill="#1e4f80">\'+f1(v)+\'</text>\'; });\n  q += \'<text x="\'+(x1 + 6)+\'" y="\'+(bot - PH - 8)+\'" font-size="10.5" fill="#1e4f80">mm/cm</text>\';\n  /* temperature line */\n  let pth = "", pen = false;\n  rows.forEach((r, i) => {\n    if(!ok(r.t)){ pen = false; return; }\n    pth += (pen ? "L" : "M") + (x0 + sw * (i + 0.5)).toFixed(1) + " " + Y(r.t + adj.dt).toFixed(1) + " ";\n    pen = true;\n  });\n  q += \'<path d="\'+pth+\'" fill="none" stroke="#dc2626" stroke-width="2.4" stroke-linejoin="round"/>\';\n  rows.forEach((r, i) => {\n    if(!ok(r.t)) return;\n    const x = x0 + sw * (i + 0.5), y = Y(r.t + adj.dt);\n    q += \'<circle cx="\'+x.toFixed(1)+\'" cy="\'+y.toFixed(1)+\'" r="2.6" fill="#dc2626"/>\';\n    if(i % 3 === 0 || (isToday && r.h === n.hour)) q += \'<text x="\'+x.toFixed(1)+\'" y="\'+(y - 7).toFixed(1)+\'" text-anchor="middle" font-size="10.5" font-weight="700" fill="#991b1b" stroke="#fff" stroke-width="2.5" paint-order="stroke">\'+t1(r.t + adj.dt).replace("°","")+\'</text>\';\n  });\n  /* icons + hour labels */\n  const size = 30;\n  rows.forEach((r, i) => {\n    const x = x0 + sw * (i + 0.5);\n    let s = hourlySym(r, adj.dt);\n    if(adj.sym && i === adj.idx){\n      let sym = adj.sym;\n      if(s.night && (sym === "sun" || sym === "partly_cloudy")) sym = sym === "sun" ? "clear_night" : "partly_night";\n      if(!s.night) sym = daySym(sym, false);\n      s = { sym, night: s.night };\n    }\n    const past = isOver || (isToday && r.h < n.hour);\n    q += \'<g\'+(past ? \' opacity=".45"\' : \'\')+\'>\' + ksymChart(s.sym, x - size / 2, 14, size) + \'</g>\';\n    q += \'<text x="\'+x.toFixed(1)+\'" y="\'+axisY+\'" text-anchor="middle" font-size="10.5" fill="\'+(past ? \'#94a3b8\' : \'#14283c\')+\'">\'+(i % 2 === 0 ? String(r.h).padStart(2, "0") : \'\')+\'</text>\';\n    q += \'<title>\'+String(r.h).padStart(2,"0")+\'–\'+String(r.h + 1).padStart(2,"0")+\' Uhr: \'+escK(COND[s.sym] || s.sym)+\', \'+t1(ok(r.t) ? r.t + adj.dt : null)+\', Schnee \'+f1(r.sn)+\' cm, Regen \'+f1(r.rn)+\' mm</title>\';\n  });\n  q += \'<line x1="\'+x0+\'" x2="\'+x1+\'" y1="\'+bot+\'" y2="\'+bot+\'" stroke="#c3cfdb"/>\';\n  q += \'</svg>\';\n  const leg = \'<div class="hleg"><span><i style="background:#dc2626"></i>Temperatur °C (Stundenwert)</span><span><i class="sq" style="background:#3b82c4"></i>Neuschnee cm/h</span><span><i class="sq" style="background:#2a9d8f"></i>Regen mm/h</span><span><i class="sq" style="background:#eef2f8;border:1px solid #c3cfdb"></i>Nacht</span>\'+(isToday ? \'<span><i class="sq" style="background:#fff4d6;border:1px solid #e0a800"></i>aktuelle Stunde</span>\' : \'\')+\'</div>\';\n  const models = (HT.models || []).join(", ");\n  const note = \'<p class="hnote">Stundenwerte des Blends (\' + escK(models || (D.models_used.length + " Modelle")) + \'), Gewichte wie die 2-h-Blöcke. Temperatur zur vollen Stunde, Neuschnee und Regen als Summe der Stunde. Symbole: Tag/Nacht nach Sonnenstand, Regen/Schnee nach der Phasenregel der Seite.\' + (adj.note ? \' \' + escK(adj.note) : \'\') + \'</p>\';\n  const prevScroll = host.querySelector(".hscroll");\n  const prevLeft = prevScroll && prevScroll.dataset.day === date ? prevScroll.scrollLeft : null;\n  host.innerHTML = title + \'<div class="hscroll">\' + q + \'</div>\' + leg + note;\n  const hs = host.querySelector(".hscroll");\n  hs.dataset.day = date;\n  if(hs.scrollWidth > hs.clientWidth){\n    const nowRect = hs.querySelector(".nowhour");\n    if(prevLeft !== null) hs.scrollLeft = prevLeft;\n    else if(nowRect){\n      const a = hs.getBoundingClientRect(), b = nowRect.getBoundingClientRect();\n      hs.scrollLeft = b.left - a.left - hs.clientWidth / 2 + b.width / 2;\n    }\n  }\n  host.dataset.dt = String(adj.dt);\n  host.dataset.symadj = adj.sym || "";\n}\n\n'
HOURLY_R3_FUNC = 'function renderHourlyToday(){\n  const host = $("todayHourly");\n  if(!host || !D) return;\n  const HT = D.hourly_today;\n  const date = D.days[0].date;\n  const rows = HT && HT.date === date && HT.elev ? (HT.elev[elev] || null) : null;\n  const title = \'<div class="hh"><h3>Heute im Stundenverlauf</h3><span class="sub">\' + escK(dLong(date)) + \' · \' + escK(elevLabel()) + \' · Tag 1 h · Nacht 3 h</span></div>\';\n  if(!rows || !rows.length){\n    host.innerHTML = title + \'<p class="past">Stundenwerte für heute sind in der Prognosedatei nicht vorhanden.</p>\';\n    return;\n  }\n  const n = zurichNow();\n  const isToday = n.date === date, isOver = n.date > date;\n  const adj = hourlyStationAdj(date, rows, n.hour, isToday);\n  /* Layout-Update 29.12.2026 r3: Nachtstunden (dl = false, Sonne unter dem Horizont um h:30, gleiche\n     Tag/Nacht-Logik wie die Symbole) je Nachtabschnitt ab dessen Beginn in 3-h-Perioden zusammenfassen;\n     ein Rest von 1–2 h am Ende des Nachtabschnitts bildet eine kürzere Periode. Tagesstunden bleiben 1 h.\n     Nachtperiode: Temperatur = Mittel der Stundenwerte, Neuschnee/Regen = Summe der Stunden,\n     Symbol = häufigstes Stundensymbol der Periode (bei Gleichstand das Symbol der mittleren Stunde). */\n  const cols = [];\n  for(let i = 0; i < rows.length;){\n    if(rows[i].dl){ cols.push({ night: false, idx: [i] }); i++; continue; }\n    let j = i;\n    while(j < rows.length && !rows[j].dl) j++;\n    for(let k = i; k < j; k += 3){\n      const idx = [];\n      for(let m = k; m < Math.min(k + 3, j); m++) idx.push(m);\n      cols.push({ night: true, idx });\n    }\n    i = j;\n  }\n  const p2 = v => String(v).padStart(2, "0");\n  const r1n = v => Math.round(v * 10) / 10;\n  cols.forEach(c => {\n    const rs = c.idx.map(i => rows[i]);\n    c.h0 = rs[0].h; c.h1 = rs[rs.length - 1].h + 1; c.len = c.h1 - c.h0;\n    const tv = rs.map(r => r.t).filter(ok);\n    c.t = tv.length ? (c.night ? r1n(tv.reduce((s, v) => s + v, 0) / tv.length) : rs[0].t) : null;\n    const sumOr = k => { const v = rs.map(r => r[k]).filter(ok); return v.length ? r1n(v.reduce((s, x) => s + x, 0)) : rs[0][k]; };\n    c.sn = c.night ? sumOr("sn") : rs[0].sn;\n    c.rn = c.night ? sumOr("rn") : rs[0].rn;\n    const syms = c.idx.map(i => {\n      let s = hourlySym(rows[i], adj.dt);\n      if(adj.sym && i === adj.idx){\n        let sym = adj.sym;\n        if(s.night && (sym === "sun" || sym === "partly_cloudy")) sym = sym === "sun" ? "clear_night" : "partly_night";\n        if(!s.night) sym = daySym(sym, false);\n        s = { sym, night: s.night };\n      }\n      return s;\n    });\n    if(!c.night){ c.sym = syms[0].sym; }\n    else{\n      const cnt = {};\n      syms.forEach(s => { cnt[s.sym] = (cnt[s.sym] || 0) + 1; });\n      const mx = Math.max(...Object.values(cnt));\n      const mid = syms[Math.floor((syms.length - 1) / 2)].sym;\n      const tied = Object.keys(cnt).filter(k => cnt[k] === mx);\n      c.sym = tied.includes(mid) ? mid : syms.find(s => cnt[s.sym] === mx).sym;\n    }\n    c.now = isToday && c.h0 <= n.hour && n.hour < c.h1;\n    c.past = isOver || (isToday && c.h1 <= n.hour);\n    c.label = c.night ? p2(c.h0) + "–" + p2(c.h1) : (c.h0 % 2 === 0 ? p2(c.h0) : "");\n  });\n  const W = 960, Hd = 330, ML = 46, MR = 46, top = 62, bot = 236, axisY = 262;\n  const x0 = ML, x1 = W - MR, sw = (x1 - x0) / 24;\n  cols.forEach(c => { c.x = x0 + sw * c.h0; c.w = sw * c.len; c.cx = c.x + c.w / 2; });\n  const tv = cols.map(c => ok(c.t) ? c.t + adj.dt : null).filter(ok);\n  let tmin = tv.length ? Math.min(...tv) : 0, tmax = tv.length ? Math.max(...tv) : 1;\n  let lo = Math.floor(tmin - 1), hi = Math.ceil(tmax + 1);\n  if(hi - lo < 4){ const m = (hi + lo) / 2; lo = Math.floor(m - 2); hi = Math.ceil(m + 2); }\n  const Y = v => bot - (v - lo) / (hi - lo) * (bot - top);\n  const pmax = Math.max(1, ...cols.map(c => Math.max(c.sn || 0, c.rn || 0)));\n  const ptop = Math.ceil(pmax * 2) / 2;\n  const PH = 64;\n  const YP = v => bot - v / ptop * PH;\n  let q = svgOpen(W, Hd, "Stundenverlauf heute: Wettersymbole, Temperatur und Niederschlag, tagsüber je Stunde, nachts je 3-Stunden-Periode");\n  /* night shading */\n  cols.forEach(c => { if(c.night) q += \'<rect x="\'+c.x.toFixed(1)+\'" y="\'+(top - 6)+\'" width="\'+c.w.toFixed(1)+\'" height="\'+(bot - top + 6)+\'" fill="#eef2f8"/>\'; });\n  /* current hour / period */\n  cols.forEach(c => {\n    if(!c.now) return;\n    q += \'<rect class="nowhour" x="\'+c.x.toFixed(1)+\'" y="4" width="\'+c.w.toFixed(1)+\'" height="\'+(axisY - 4)+\'" fill="#fff4d6" stroke="#e0a800" stroke-width="1.2" rx="3"/>\';\n    q += \'<text x="\'+c.cx.toFixed(1)+\'" y="\'+(Hd - 4)+\'" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9a6b00">jetzt</text>\';\n  });\n  /* temperature grid */\n  const step = Math.max(1, Math.ceil((hi - lo) / 5));\n  for(let v = Math.ceil(lo / step) * step; v <= hi; v += step){\n    const y = Y(v);\n    q += \'<line x1="\'+x0+\'" x2="\'+x1+\'" y1="\'+y.toFixed(1)+\'" y2="\'+y.toFixed(1)+\'" stroke="\'+(v === 0 ? \'#b8c4d1\' : \'#e3e9f0\')+\'"\'+(v === 0 ? \' stroke-dasharray="3 3"\' : \'\')+\'/>\';\n    q += \'<text x="\'+(ML - 6)+\'" y="\'+(y + 4).toFixed(1)+\'" text-anchor="end" font-size="11" fill="#b91c1c">\'+t1(v).replace("°","")+\'</text>\';\n  }\n  q += \'<text x="\'+(ML - 6)+\'" y="\'+(top - 12)+\'" text-anchor="end" font-size="10.5" fill="#b91c1c">°C</text>\';\n  /* precipitation bars + right axis */\n  cols.forEach(c => {\n    const cx = c.cx, bw = sw * 0.3;\n    if(ok(c.sn) && c.sn > 0) q += \'<rect x="\'+(cx - bw).toFixed(1)+\'" y="\'+YP(c.sn).toFixed(1)+\'" width="\'+bw.toFixed(1)+\'" height="\'+(bot - YP(c.sn)).toFixed(1)+\'" fill="#3b82c4" opacity=".85"/>\';\n    if(ok(c.rn) && c.rn > 0) q += \'<rect x="\'+cx.toFixed(1)+\'" y="\'+YP(c.rn).toFixed(1)+\'" width="\'+bw.toFixed(1)+\'" height="\'+(bot - YP(c.rn)).toFixed(1)+\'" fill="#2a9d8f" opacity=".85"/>\';\n  });\n  [0, ptop / 2, ptop].forEach(v => { const y = YP(v); q += \'<text x="\'+(x1 + 6)+\'" y="\'+(y + 4).toFixed(1)+\'" font-size="10.5" fill="#1e4f80">\'+f1(v)+\'</text>\'; });\n  q += \'<text x="\'+(x1 + 6)+\'" y="\'+(bot - PH - 8)+\'" font-size="10.5" fill="#1e4f80">mm/cm</text>\';\n  /* temperature line */\n  let pth = "", pen = false;\n  cols.forEach(c => {\n    if(!ok(c.t)){ pen = false; return; }\n    pth += (pen ? "L" : "M") + c.cx.toFixed(1) + " " + Y(c.t + adj.dt).toFixed(1) + " ";\n    pen = true;\n  });\n  q += \'<path d="\'+pth+\'" fill="none" stroke="#dc2626" stroke-width="2.4" stroke-linejoin="round"/>\';\n  cols.forEach((c, k) => {\n    if(!ok(c.t)) return;\n    const x = c.cx, y = Y(c.t + adj.dt);\n    q += \'<circle cx="\'+x.toFixed(1)+\'" cy="\'+y.toFixed(1)+\'" r="2.6" fill="#dc2626"/>\';\n    if(k % 3 === 0 || c.now || c.night) q += \'<text x="\'+x.toFixed(1)+\'" y="\'+(y - 7).toFixed(1)+\'" text-anchor="middle" font-size="10.5" font-weight="700" fill="#991b1b" stroke="#fff" stroke-width="2.5" paint-order="stroke">\'+t1(c.t + adj.dt).replace("°","")+\'</text>\';\n  });\n  /* icons + period labels */\n  const size = 30;\n  cols.forEach(c => {\n    const x = c.cx;\n    q += \'<g\'+(c.past ? \' opacity=".45"\' : \'\')+\'>\' + ksymChart(c.sym, x - size / 2, 14, size) + \'</g>\';\n    q += \'<text x="\'+x.toFixed(1)+\'" y="\'+axisY+\'" text-anchor="middle" font-size="\'+(c.night ? \'10\' : \'10.5\')+\'" fill="\'+(c.past ? \'#94a3b8\' : \'#14283c\')+\'">\'+c.label+\'</text>\';\n    q += \'<title>\'+p2(c.h0)+\'–\'+p2(c.h1)+\' Uhr\'+(c.night && c.len > 1 ? \' (\'+c.len+\'-h-Periode)\' : \'\')+\': \'+escK(COND[c.sym] || c.sym)+\', \'+t1(ok(c.t) ? c.t + adj.dt : null)+\', Schnee \'+f1(c.sn)+\' cm, Regen \'+f1(c.rn)+\' mm</title>\';\n  });\n  q += \'<line x1="\'+x0+\'" x2="\'+x1+\'" y1="\'+bot+\'" y2="\'+bot+\'" stroke="#c3cfdb"/>\';\n  q += \'</svg>\';\n  const leg = \'<div class="hleg"><span><i style="background:#dc2626"></i>Temperatur °C (Tag: Stundenwert, Nacht: Mittel der Periode)</span><span><i class="sq" style="background:#3b82c4"></i>Neuschnee cm (Tag: pro Stunde, Nacht: Summe der Periode)</span><span><i class="sq" style="background:#2a9d8f"></i>Regen mm (Tag: pro Stunde, Nacht: Summe der Periode)</span><span><i class="sq" style="background:#eef2f8;border:1px solid #c3cfdb"></i>Nacht</span>\'+(isToday ? \'<span><i class="sq" style="background:#fff4d6;border:1px solid #e0a800"></i>aktuelle Stunde bzw. Nachtperiode</span>\' : \'\')+\'</div>\';\n  const models = (HT.models || []).join(", ");\n  const note = \'<p class="hnote">Stundenwerte des Blends (\' + escK(models || (D.models_used.length + " Modelle")) + \'), Gewichte wie die 2-h-Blöcke. Tagsüber 1-h-Perioden: Temperatur zur vollen Stunde, Neuschnee und Regen als Summe der Stunde. Nachts (Sonne unter dem Horizont, wie bei den Symbolen) 3-h-Perioden ab Beginn des Nachtabschnitts, Rest am Ende kürzer: ein Symbol je Periode, Temperatur als Mittel der Stundenwerte, Neuschnee und Regen als Summe der Periode, Symbol = häufigstes Stundensymbol. Symbole: Tag/Nacht nach Sonnenstand, Regen/Schnee nach der Phasenregel der Seite.\' + (adj.note ? \' \' + escK(adj.note) : \'\') + \'</p>\';\n  const prevScroll = host.querySelector(".hscroll");\n  const prevLeft = prevScroll && prevScroll.dataset.day === date ? prevScroll.scrollLeft : null;\n  const prevDrop = host.querySelector("details.hdrop");\n  const dropOpen = !!(prevDrop && prevDrop.open);\n  host.innerHTML = title + \'<div class="hscroll">\' + q + \'</div><details class="hdrop"\' + (dropOpen ? \' open\' : \'\') + \'><summary>Legende &amp; Methodik</summary>\' + leg + note + \'</details>\';\n  const hs = host.querySelector(".hscroll");\n  hs.dataset.day = date;\n  if(hs.scrollWidth > hs.clientWidth){\n    const nowRect = hs.querySelector(".nowhour");\n    if(prevLeft !== null) hs.scrollLeft = prevLeft;\n    else if(nowRect){\n      const a = hs.getBoundingClientRect(), b = nowRect.getBoundingClientRect();\n      hs.scrollLeft = b.left - a.left - hs.clientWidth / 2 + b.width / 2;\n    }\n  }\n  host.dataset.dt = String(adj.dt);\n  host.dataset.symadj = adj.sym || "";\n}\n\n'
HOURLY_R4_FUNC = 'function renderHourlyToday(){\n  const host = $("todayHourly");\n  if(!host || !D) return;\n  const HT = D.hourly_today;\n  const date = D.days[0].date;\n  const rows = HT && HT.date === date && HT.elev ? (HT.elev[elev] || null) : null;\n  const title = \'<div class="hh"><h3>Heute im Stundenverlauf</h3><span class="sub">\' + escK(dLong(date)) + \' · \' + escK(elevLabel()) + \' · Tag 1 h · Nacht 3 h</span></div>\';\n  if(!rows || !rows.length){\n    host.innerHTML = title + \'<p class="past">Stundenwerte für heute sind in der Prognosedatei nicht vorhanden.</p>\';\n    return;\n  }\n  const n = zurichNow();\n  const isToday = n.date === date, isOver = n.date > date;\n  const adj = hourlyStationAdj(date, rows, n.hour, isToday);\n  /* Layout-Update 29.12.2026 r3: Nachtstunden (dl = false, Sonne unter dem Horizont um h:30, gleiche\n     Tag/Nacht-Logik wie die Symbole) je Nachtabschnitt ab dessen Beginn in 3-h-Perioden zusammenfassen;\n     ein Rest von 1–2 h am Ende des Nachtabschnitts bildet eine kürzere Periode. Tagesstunden bleiben 1 h.\n     Nachtperiode: Temperatur = Mittel der Stundenwerte, Neuschnee/Regen = Summe der Stunden,\n     Symbol = häufigstes Stundensymbol der Periode (bei Gleichstand das Symbol der mittleren Stunde). */\n  const cols = [];\n  for(let i = 0; i < rows.length;){\n    if(rows[i].dl){ cols.push({ night: false, idx: [i] }); i++; continue; }\n    let j = i;\n    while(j < rows.length && !rows[j].dl) j++;\n    for(let k = i; k < j; k += 3){\n      const idx = [];\n      for(let m = k; m < Math.min(k + 3, j); m++) idx.push(m);\n      cols.push({ night: true, idx });\n    }\n    i = j;\n  }\n  const p2 = v => String(v).padStart(2, "0");\n  const r1n = v => Math.round(v * 10) / 10;\n  cols.forEach(c => {\n    const rs = c.idx.map(i => rows[i]);\n    c.h0 = rs[0].h; c.h1 = rs[rs.length - 1].h + 1; c.len = c.h1 - c.h0;\n    const tv = rs.map(r => r.t).filter(ok);\n    c.t = tv.length ? (c.night ? r1n(tv.reduce((s, v) => s + v, 0) / tv.length) : rs[0].t) : null;\n    const sumOr = k => { const v = rs.map(r => r[k]).filter(ok); return v.length ? r1n(v.reduce((s, x) => s + x, 0)) : rs[0][k]; };\n    c.sn = c.night ? sumOr("sn") : rs[0].sn;\n    c.rn = c.night ? sumOr("rn") : rs[0].rn;\n    const syms = c.idx.map(i => {\n      let s = hourlySym(rows[i], adj.dt);\n      if(adj.sym && i === adj.idx){\n        let sym = adj.sym;\n        if(s.night && (sym === "sun" || sym === "partly_cloudy")) sym = sym === "sun" ? "clear_night" : "partly_night";\n        if(!s.night) sym = daySym(sym, false);\n        s = { sym, night: s.night };\n      }\n      return s;\n    });\n    if(!c.night){ c.sym = syms[0].sym; }\n    else{\n      const cnt = {};\n      syms.forEach(s => { cnt[s.sym] = (cnt[s.sym] || 0) + 1; });\n      const mx = Math.max(...Object.values(cnt));\n      const mid = syms[Math.floor((syms.length - 1) / 2)].sym;\n      const tied = Object.keys(cnt).filter(k => cnt[k] === mx);\n      c.sym = tied.includes(mid) ? mid : syms.find(s => cnt[s.sym] === mx).sym;\n    }\n    c.now = isToday && c.h0 <= n.hour && n.hour < c.h1;\n    c.past = isOver || (isToday && c.h1 <= n.hour);\n    c.label = c.night ? p2(c.h0) + "–" + p2(c.h1) : p2(c.h0);\n  });\n  const W = 960, Hd = 330, ML = 46, MR = 46, top = 62, bot = 236, axisY = 262;\n  /* Layout-Update 29.12.2026 r4: kategoriale Slot-Achse. Jede Spalte (Tagesstunde oder Nachtperiode, auch\n     eine kürzere Restperiode) ist gleich breit, damit die Tagesstunden mehr Platz bekommen. */\n  const x0 = ML, x1 = W - MR, sw = (x1 - x0) / Math.max(1, cols.length);\n  cols.forEach((c, k) => { c.x = x0 + sw * k; c.w = sw; c.cx = c.x + c.w / 2; });\n  const tv = cols.map(c => ok(c.t) ? c.t + adj.dt : null).filter(ok);\n  let tmin = tv.length ? Math.min(...tv) : 0, tmax = tv.length ? Math.max(...tv) : 1;\n  let lo = Math.floor(tmin - 1), hi = Math.ceil(tmax + 1);\n  if(hi - lo < 4){ const m = (hi + lo) / 2; lo = Math.floor(m - 2); hi = Math.ceil(m + 2); }\n  const Y = v => bot - (v - lo) / (hi - lo) * (bot - top);\n  const pmax = Math.max(1, ...cols.map(c => Math.max(c.sn || 0, c.rn || 0)));\n  const ptop = Math.ceil(pmax * 2) / 2;\n  const PH = 64;\n  const YP = v => bot - v / ptop * PH;\n  let q = svgOpen(W, Hd, "Stundenverlauf heute: Wettersymbole, Temperatur und Niederschlag, tagsüber je Stunde, nachts je 3-Stunden-Periode");\n  /* night shading */\n  cols.forEach(c => { if(c.night) q += \'<rect x="\'+c.x.toFixed(1)+\'" y="\'+(top - 6)+\'" width="\'+c.w.toFixed(1)+\'" height="\'+(bot - top + 6)+\'" fill="#eef2f8"/>\'; });\n  /* current hour / period */\n  cols.forEach(c => {\n    if(!c.now) return;\n    q += \'<rect class="nowhour" x="\'+c.x.toFixed(1)+\'" y="4" width="\'+c.w.toFixed(1)+\'" height="\'+(axisY - 4)+\'" fill="#fff4d6" stroke="#e0a800" stroke-width="1.2" rx="3"/>\';\n    q += \'<text x="\'+c.cx.toFixed(1)+\'" y="\'+(Hd - 4)+\'" text-anchor="middle" font-size="10.5" font-weight="700" fill="#9a6b00">jetzt</text>\';\n  });\n  /* temperature grid */\n  const step = Math.max(1, Math.ceil((hi - lo) / 5));\n  for(let v = Math.ceil(lo / step) * step; v <= hi; v += step){\n    const y = Y(v);\n    q += \'<line x1="\'+x0+\'" x2="\'+x1+\'" y1="\'+y.toFixed(1)+\'" y2="\'+y.toFixed(1)+\'" stroke="\'+(v === 0 ? \'#b8c4d1\' : \'#e3e9f0\')+\'"\'+(v === 0 ? \' stroke-dasharray="3 3"\' : \'\')+\'/>\';\n    q += \'<text x="\'+(ML - 6)+\'" y="\'+(y + 4).toFixed(1)+\'" text-anchor="end" font-size="11" fill="#b91c1c">\'+t1(v).replace("°","")+\'</text>\';\n  }\n  q += \'<text x="\'+(ML - 6)+\'" y="\'+(top - 12)+\'" text-anchor="end" font-size="10.5" fill="#b91c1c">°C</text>\';\n  /* precipitation bars + right axis */\n  cols.forEach(c => {\n    const cx = c.cx, bw = sw * 0.3;\n    if(ok(c.sn) && c.sn > 0) q += \'<rect x="\'+(cx - bw).toFixed(1)+\'" y="\'+YP(c.sn).toFixed(1)+\'" width="\'+bw.toFixed(1)+\'" height="\'+(bot - YP(c.sn)).toFixed(1)+\'" fill="#3b82c4" opacity=".85"/>\';\n    if(ok(c.rn) && c.rn > 0) q += \'<rect x="\'+cx.toFixed(1)+\'" y="\'+YP(c.rn).toFixed(1)+\'" width="\'+bw.toFixed(1)+\'" height="\'+(bot - YP(c.rn)).toFixed(1)+\'" fill="#2a9d8f" opacity=".85"/>\';\n  });\n  [0, ptop / 2, ptop].forEach(v => { const y = YP(v); q += \'<text x="\'+(x1 + 6)+\'" y="\'+(y + 4).toFixed(1)+\'" font-size="10.5" fill="#1e4f80">\'+f1(v)+\'</text>\'; });\n  q += \'<text x="\'+(x1 + 6)+\'" y="\'+(bot - PH - 8)+\'" font-size="10.5" fill="#1e4f80">mm/cm</text>\';\n  /* temperature line */\n  let pth = "", pen = false;\n  cols.forEach(c => {\n    if(!ok(c.t)){ pen = false; return; }\n    pth += (pen ? "L" : "M") + c.cx.toFixed(1) + " " + Y(c.t + adj.dt).toFixed(1) + " ";\n    pen = true;\n  });\n  q += \'<path d="\'+pth+\'" fill="none" stroke="#dc2626" stroke-width="2.4" stroke-linejoin="round"/>\';\n  cols.forEach((c, k) => {\n    if(!ok(c.t)) return;\n    const x = c.cx, y = Y(c.t + adj.dt);\n    q += \'<circle cx="\'+x.toFixed(1)+\'" cy="\'+y.toFixed(1)+\'" r="2.6" fill="#dc2626"/>\';\n    q += \'<text x="\'+x.toFixed(1)+\'" y="\'+(y - 7).toFixed(1)+\'" text-anchor="middle" font-size="10.5" font-weight="700" fill="#991b1b" stroke="#fff" stroke-width="2.5" paint-order="stroke">\'+t1(c.t + adj.dt).replace("°","")+\'</text>\';\n  });\n  /* icons + period labels */\n  const size = 30;\n  cols.forEach(c => {\n    const x = c.cx;\n    q += \'<g\'+(c.past ? \' opacity=".45"\' : \'\')+\'>\' + ksymChart(c.sym, x - size / 2, 14, size) + \'</g>\';\n    q += \'<text x="\'+x.toFixed(1)+\'" y="\'+axisY+\'" text-anchor="middle" font-size="\'+(c.night ? \'10\' : \'10.5\')+\'" fill="\'+(c.past ? \'#94a3b8\' : \'#14283c\')+\'">\'+c.label+\'</text>\';\n    q += \'<title>\'+p2(c.h0)+\'–\'+p2(c.h1)+\' Uhr\'+(c.night && c.len > 1 ? \' (\'+c.len+\'-h-Periode)\' : \'\')+\': \'+escK(COND[c.sym] || c.sym)+\', \'+t1(ok(c.t) ? c.t + adj.dt : null)+\', Schnee \'+f1(c.sn)+\' cm, Regen \'+f1(c.rn)+\' mm</title>\';\n  });\n  q += \'<line x1="\'+x0+\'" x2="\'+x1+\'" y1="\'+bot+\'" y2="\'+bot+\'" stroke="#c3cfdb"/>\';\n  q += \'</svg>\';\n  const leg = \'<div class="hleg"><span><i style="background:#dc2626"></i>Temperatur °C (Tag: Stundenwert, Nacht: Mittel der Periode)</span><span><i class="sq" style="background:#3b82c4"></i>Neuschnee cm (Tag: pro Stunde, Nacht: Summe der Periode)</span><span><i class="sq" style="background:#2a9d8f"></i>Regen mm (Tag: pro Stunde, Nacht: Summe der Periode)</span><span><i class="sq" style="background:#eef2f8;border:1px solid #c3cfdb"></i>Nacht</span>\'+(isToday ? \'<span><i class="sq" style="background:#fff4d6;border:1px solid #e0a800"></i>aktuelle Stunde bzw. Nachtperiode</span>\' : \'\')+\'</div>\';\n  const models = (HT.models || []).join(", ");\n  const note = \'<p class="hnote">Stundenwerte des Blends (\' + escK(models || (D.models_used.length + " Modelle")) + \'), Gewichte wie die 2-h-Blöcke. Tagsüber 1-h-Perioden: Temperatur zur vollen Stunde, Neuschnee und Regen als Summe der Stunde. Nachts (Sonne unter dem Horizont, wie bei den Symbolen) 3-h-Perioden ab Beginn des Nachtabschnitts, Rest am Ende kürzer: ein Symbol je Periode, Temperatur als Mittel der Stundenwerte, Neuschnee und Regen als Summe der Periode, Symbol = häufigstes Stundensymbol. Symbole: Tag/Nacht nach Sonnenstand, Regen/Schnee nach der Phasenregel der Seite.\' + (adj.note ? \' \' + escK(adj.note) : \'\') + \'</p>\';\n  const prevScroll = host.querySelector(".hscroll");\n  const prevLeft = prevScroll && prevScroll.dataset.day === date ? prevScroll.scrollLeft : null;\n  const prevDrop = host.querySelector("details.hdrop");\n  const dropOpen = !!(prevDrop && prevDrop.open);\n  host.innerHTML = title + \'<div class="hscroll">\' + q + \'</div><details class="hdrop"\' + (dropOpen ? \' open\' : \'\') + \'><summary>Legende &amp; Methodik</summary>\' + leg + note + \'</details>\';\n  const hs = host.querySelector(".hscroll");\n  hs.dataset.day = date;\n  if(hs.scrollWidth > hs.clientWidth){\n    const nowRect = hs.querySelector(".nowhour");\n    if(prevLeft !== null) hs.scrollLeft = prevLeft;\n    else if(nowRect){\n      const a = hs.getBoundingClientRect(), b = nowRect.getBoundingClientRect();\n      hs.scrollLeft = b.left - a.left - hs.clientWidth / 2 + b.width / 2;\n    }\n  }\n  host.dataset.dt = String(adj.dt);\n  host.dataset.symadj = adj.sym || "";\n}\n\n'
HDROP_CSS_ANCHOR = '.hchart .hnote{font-size:11.5px;color:var(--mut);margin:4px 0 0;line-height:1.4}\n'
HDROP_CSS = 'details.hdrop{margin-top:6px;background:#fff;border:1px solid var(--line);border-radius:12px;padding:0 12px}\ndetails.hdrop>summary{cursor:pointer;list-style:none;display:flex;align-items:center;gap:8px;padding:8px 0;font-size:12.5px;font-weight:700;color:var(--acc)}\ndetails.hdrop>summary::-webkit-details-marker{display:none}\ndetails.hdrop>summary::before{content:"▸";font-size:12px;transition:transform .15s}\ndetails.hdrop[open]>summary::before{transform:rotate(90deg)}\ndetails.hdrop .hleg{border-top:1px solid var(--line);padding-top:8px}\ndetails.hdrop .hnote{padding-bottom:8px}\n'


R4_MOBILE_CSS_OLD = ' .hchart .hscroll > svg{min-width:640px}\n'
R4_MOBILE_CSS = ' .hchart .hscroll > svg{min-width:0}\n #todayHourly .hscroll > svg text{font-size:18px}\n #todayHourly .hscroll > svg .csym{transform-box:fill-box;transform-origin:center;transform:scale(1.7)}\n'


def ensure_hourly_r3():
    path = ROOT / "index.html"
    if not path.is_file():
        return
    old = path.read_bytes().decode("utf-8")
    new = old
    # r4: categorical slot axis. Upgrade the r3 or r2 chart function to r4; leave an r4 page untouched.
    if HOURLY_R4_FUNC not in new:
        if new.count(HOURLY_R3_FUNC) == 1:
            new = new.replace(HOURLY_R3_FUNC, HOURLY_R4_FUNC, 1)
        elif new.count(HOURLY_R2_FUNC) == 1:
            new = new.replace(HOURLY_R2_FUNC, HOURLY_R4_FUNC, 1)
    if R4_MOBILE_CSS not in new and new.count(R4_MOBILE_CSS_OLD) == 1:
        new = new.replace(R4_MOBILE_CSS_OLD, R4_MOBILE_CSS, 1)
    if HDROP_CSS not in new and new.count(HDROP_CSS_ANCHOR) == 1:
        new = new.replace(HDROP_CSS_ANCHOR, HDROP_CSS_ANCHOR + HDROP_CSS, 1)
    if new != old:
        path.write_bytes(new.encode("utf-8"))


# Webcams: self-contained data and a compact strip directly below today's weather tiles. Refreshes restore or update it.
# foto-webcam.eu permits embedding: https://www.foto-webcam.eu/page/webcam-infos.html
# Images must link to the webcam, stay uncropped at 16:9 and carry a linked credit.
# Other providers are link-only because no embedding permission was confirmed.
WEBCAMS = {
    "lech": [
        {
            "name": "Lech Dorf",
            "detail": "1’430 m · Blick zum Omeshorn",
            "page": "https://www.foto-webcam.eu/webcam/haldenhof/",
            "image": "https://www.foto-webcam.eu/webcam/haldenhof/current/400.jpg",
            "credit": "www.foto-webcam.eu",
            "embed_allowed": True
        },
        {
            "name": "Oberlech",
            "detail": "1’556 m · Pension Bergland, Süden",
            "page": "https://www.foto-webcam.eu/webcam/oberlech/",
            "image": "https://www.foto-webcam.eu/webcam/oberlech/current/400.jpg",
            "credit": "www.foto-webcam.eu",
            "embed_allowed": True
        },
        {
            "name": "Rüfikopf",
            "detail": "2’350 m · Blick nach Süden",
            "page": "https://www.foto-webcam.eu/webcam/ruefikopf/",
            "image": "https://www.foto-webcam.eu/webcam/ruefikopf/current/400.jpg",
            "credit": "www.foto-webcam.eu",
            "embed_allowed": True
        }
    ],
    "kufstein": [
        {
            "name": "Pendling · Kaisergebirge",
            "detail": "1’565 m · Blick nach Osten",
            "page": "https://www.foto-webcam.eu/webcam/pendling-ost/",
            "image": "https://www.foto-webcam.eu/webcam/pendling-ost/current/400.jpg",
            "credit": "www.foto-webcam.eu",
            "embed_allowed": True
        },
        {
            "name": "Pendling · Hinterthiersee",
            "detail": "1’565 m · Blick nach Nordwesten",
            "page": "https://www.foto-webcam.eu/webcam/pendling-west/",
            "image": "https://www.foto-webcam.eu/webcam/pendling-west/current/400.jpg",
            "credit": "www.foto-webcam.eu",
            "embed_allowed": True
        },
        {
            "name": "Kaiserlift · Brentenjoch",
            "detail": "PANOMAX 360°",
            "page": "https://webcam.kaiserlift.at/",
            "image": None,
            "credit": "Kaiserlift Kufstein / Panomax",
            "embed_allowed": False
        }
    ],
    "thalwil": [
        {
            "name": "Thalwil · Zürichsee",
            "detail": "Seglerclub, Blick nach Küsnacht",
            "page": "https://www.svt.ch/index.php?tab=webcam",
            "image": None,
            "credit": "Segler-Vereinigung Thalwil",
            "embed_allowed": False
        },
        {
            "name": "Uetliberg",
            "detail": "Uto Kulm · Region Zürich",
            "page": "https://uetliberg.roundshot.com/",
            "image": None,
            "credit": "UTO KULM / Roundshot",
            "embed_allowed": False
        },
        {
            "name": "MeteoSchweiz",
            "detail": "Wetterkamera Zürich-Fluntern",
            "page": "https://www.meteoschweiz.admin.ch/lokalprognose/thalwil/8800.html",
            "image": None,
            "credit": "MeteoSchweiz",
            "embed_allowed": False
        }
    ],
    "porto_cervo": [
        {
            "name": "Porto Cervo · Capo Ferro",
            "detail": "Küste nördlich von Porto Cervo",
            "page": "https://www.dailynautica.com/en/webcams/porto-cervo-webcam/",
            "image": None,
            "credit": "Daily Nautica / IPCamLive",
            "embed_allowed": False
        },
        {
            "name": "Porto Cervo · YCCS",
            "detail": "Yacht Club Costa Smeralda",
            "page": "https://www.yccs.it/meteo.html",
            "image": None,
            "credit": "Yacht Club Costa Smeralda",
            "embed_allowed": False
        },
        {
            "name": "Palau · Umgebung",
            "detail": "Hafen Palau, nördlich von Porto Cervo",
            "page": "https://panoramicams.com/porto-palau/",
            "image": None,
            "credit": "Panoramicams",
            "embed_allowed": False
        }
    ]
}

WEBCAM_UI = r'''<!-- WEBCAMS:UI:START -->
<div class="wxcam" id="wxCams" role="region" aria-label="Webcams" hidden>
<div class="wxcam-grid" id="wxCamsGrid"></div>
</div>
<!-- WEBCAMS:UI:END -->
'''

WEBCAM_STYLE = '<style>\n#wxCams{margin:6px 0 8px;color:var(--ink,#14283c);max-width:100%;min-width:0}\n#wxCams[hidden]{display:none}\n#wxCams .wxcam-grid{display:flex;flex-wrap:nowrap;align-items:stretch;gap:8px;overflow-x:auto;overflow-y:hidden;scrollbar-width:thin;overscroll-behavior-x:contain;padding:0;max-width:100%}\n#wxCams .wxcam-item{flex:1 1 0;min-width:0;display:flex;flex-direction:row;align-items:center;gap:7px;padding:3px;background:var(--card,#fff);border:1px solid var(--line,#e3e9f0);border-radius:10px;scroll-snap-align:start}\n#wxCams .wxcam-image{display:block;width:112px;flex:0 0 112px;aspect-ratio:16/9;border-radius:0;overflow:visible;background:var(--soft,#f7f9fc)}\n#wxCams .wxcam-image img{display:block;width:100%;height:auto;aspect-ratio:16/9;object-fit:contain}\n#wxCams .wxcam-placeholder{display:flex;align-items:center;justify-content:center;width:100%;height:100%;min-height:0;background:var(--acc2,#e8f1fa);color:var(--acc,#0f4c81);font-size:10px;line-height:1.1;text-align:center;gap:3px;padding:2px;box-sizing:border-box}\n#wxCams .wxcam-placeholder svg{width:18px;height:18px;flex:none}\n#wxCams .wxcam-text{min-width:0;display:flex;flex-direction:column;gap:1px}\n#wxCams .wxcam-name{color:var(--acc,#0f4c81);font-size:13px;line-height:1.2;font-weight:650;text-decoration:none;overflow-wrap:anywhere}\n#wxCams .wxcam-name:hover{text-decoration:underline}\n#wxCams .wxcam-credit{font-size:10px;line-height:1.2;color:var(--mut,#5b6b7c);overflow-wrap:anywhere}\n#wxCams .wxcam-credit a{color:var(--mut,#5b6b7c);text-decoration:underline}\n#wxCams .wxcam-linkonly .wxcam-image{width:32px;flex:0 0 32px;align-self:stretch;aspect-ratio:auto;min-height:32px}\n#wxCams .wxcam-linkonly .wxcam-placeholder span{display:none}\n#wxCams .wxcam-linkonly{padding:3px 8px 3px 3px}\n@media(max-width:759px){\n #wxCams .wxcam-grid{scroll-snap-type:x proximity;gap:6px}\n #wxCams .wxcam-item{flex:0 0 232px}\n #wxCams .wxcam-image{width:112px;flex-basis:112px}\n #wxCams .wxcam-linkonly{flex:0 0 164px}\n #wxCams .wxcam-linkonly .wxcam-image{width:30px;flex-basis:30px}\n}\n</style>'

WEBCAM_JS = r'''
(function(){
  "use strict";
  const data = document.getElementById("wxCamsData");
  const box = document.getElementById("wxCams");
  if(!data || !box) return;
  const cams = JSON.parse(data.textContent);
  const grid = document.getElementById("wxCamsGrid");
  const labels = {lech:"Lech / Oberlech", kufstein:"Kufstein", thalwil:"Thalwil", porto_cervo:"Porto Cervo"};
  let stamp = String(Date.now()) + "-" + Math.random().toString(36).slice(2, 8);
  let shown = null;

  function link(url, cls){
    const a = document.createElement("a");
    a.href = url; a.target = "_blank"; a.rel = "noopener";
    if(cls) a.className = cls;
    return a;
  }
  function placeholder(text){
    const p = document.createElement("span");
    p.className = "wxcam-placeholder";
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("fill", "none");
    svg.setAttribute("stroke", "currentColor");
    svg.setAttribute("stroke-width", "1.7");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M3 7h4l2-3h6l2 3h4v13H3z M12 17a4 4 0 1 0 0-8 4 4 0 0 0 0 8z");
    svg.appendChild(path);
    const label = document.createElement("span");
    label.textContent = text;
    p.appendChild(svg); p.appendChild(label);
    return p;
  }
  function loadImages(){
    if(box.hidden) return;
    grid.querySelectorAll("img[data-src]").forEach(function(img){
      const src = img.getAttribute("data-src");
      img.removeAttribute("data-src");
      img.src = src + (src.indexOf("?") === -1 ? "?" : "&") + "t=" + encodeURIComponent(stamp);
    });
  }
  function render(force){
    const id = window.__wxLocId || null;
    if(id === shown && !force) return;
    shown = id;
    grid.textContent = "";
    grid.scrollLeft = 0;
    // Free-location searches have ids starting with "free:" and show no webcams.
    const list = id && Object.prototype.hasOwnProperty.call(cams, id) ? cams[id] : null;
    if(!list || !list.length){ box.hidden = true; return; }
    box.setAttribute("aria-label", "Webcams · " + (labels[id] || id));
    grid.classList.toggle("wxcam-compact", list.every(function(c){ return !(c.embed_allowed && c.image); }));
    list.forEach(function(c){
      const item = document.createElement("div");
      const embed = !!(c.embed_allowed && c.image);
      item.className = "wxcam-item" + (embed ? "" : " wxcam-linkonly");
      const pic = link(c.page, "wxcam-image");
      pic.setAttribute("aria-label", c.name + " – Webcam öffnen (neues Fenster)");
      if(embed){
        const img = document.createElement("img");
        img.loading = "lazy";
        img.decoding = "async";
        img.width = 400; img.height = 225;
        img.alt = "Webcam " + c.name;
        img.setAttribute("data-src", c.image);
        img.addEventListener("error", function(){
          if(img.parentNode === pic) pic.replaceChild(placeholder("Bild nicht verfügbar"), img);
        });
        pic.appendChild(img);
      }else{
        pic.appendChild(placeholder("Nur Link"));
      }
      const text = document.createElement("div");
      text.className = "wxcam-text";
      const name = link(c.page, "wxcam-name");
      const shortNames = {
        "Pendling · Kaisergebirge":"Pendling Ost",
        "Pendling · Hinterthiersee":"Pendling West",
        "Kaiserlift · Brentenjoch":"Kaiserlift",
        "Thalwil · Zürichsee":"Thalwil · See",
        "Porto Cervo · Capo Ferro":"Capo Ferro",
        "Porto Cervo · YCCS":"YCCS",
        "Palau · Umgebung":"Palau"
      };
      name.textContent = (shortNames[c.name] || c.name) + " ↗";
      name.title = c.name + (c.detail ? " · " + c.detail : "");
      pic.title = name.title;
      const credit = document.createElement("span");
      credit.className = "wxcam-credit";
            const source = link(c.page);
      source.textContent = c.credit;
      credit.appendChild(source);
      text.appendChild(name); text.appendChild(credit);
      item.appendChild(pic); item.appendChild(text);
      grid.appendChild(item);
    });
    box.hidden = false;
    loadImages();
  }
  window.addEventListener("wx-location-change", function(){ render(false); });
  window.addEventListener("pageshow", function(e){
    if(e.persisted){
      stamp = String(Date.now()) + "-" + Math.random().toString(36).slice(2, 8);
      render(true);
    }
  });
  render(false);
  // Fallback if the location-change event is absent after a later page layout change.
  setInterval(function(){ render(false); }, 250);
})();
'''


def add_webcams(page):
    import re
    payload = json.dumps(WEBCAMS, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    assets = ("<!-- WEBCAMS:ASSETS:START -->\n" + WEBCAM_STYLE + "\n"
              + '<script type="application/json" id="wxCamsData">' + payload + "</script>\n"
              + "<script>" + WEBCAM_JS + "</script>\n<!-- WEBCAMS:ASSETS:END -->\n")
    new = page
    for kind in ("UI", "ASSETS"):
        start = "<!-- WEBCAMS:" + kind + ":START -->"
        end = "<!-- WEBCAMS:" + kind + ":END -->"
        if start not in new and end not in new:
            continue
        pattern = re.escape(start) + r".*?" + re.escape(end) + r"\n"
        new, count = re.subn(pattern, "", new, flags=re.S)
        if count != 1 or start in new or end in new:
            raise RuntimeError("Cannot update webcams: malformed " + kind + " block")

    anchor = '<div class="grid3" id="todayCards"><div class="card tc">Lade…</div></div>\n'
    if new.count(anchor) != 1:
        raise RuntimeError("Cannot add webcams: section 1 anchor not found")
    new = new.replace(anchor, anchor + WEBCAM_UI, 1)
    if new.count("</body>") != 1:
        raise RuntimeError("Cannot add webcams: expected one </body>")
    new = new.replace("</body>", assets + "</body>", 1)

    loc_line = "  locId = id;\n  window.__wxLocId = id;\n"
    event_line = '  window.dispatchEvent(new Event("wx-location-change"));\n'
    if new.count(loc_line) != 1:
        raise RuntimeError("Cannot add webcams: location switch anchor not found")
    if loc_line + event_line not in new:
        new = new.replace(loc_line, loc_line + event_line, 1)
    return new


def ensure_webcams():
    path = ROOT / "index.html"
    if not path.is_file():
        return
    old = path.read_bytes().decode("utf-8")
    new = add_webcams(old)
    if new != old:
        path.write_bytes(new.encode("utf-8"))


# Official warning levels: persistent replacements applied on every weather refresh.
WARNING_REPLACEMENTS = [['  const LEVEL = {1:{label:"Gelb", cls:"lv1"}, 2:{label:"Orange", cls:"lv3"}, 3:{label:"Rot", cls:"lv4"}};',
  '  const LEVEL = {1:{label:"Gelb", cls:"wl2", rank:2}, 2:{label:"Orange", cls:"wl3", rank:3}, 3:{label:"Rot", '
  'cls:"wl4", rank:4}};\n'
  '  const CH_LEVEL = {\n'
  '    1:{label:"1 · Keine Gefahr", cls:"wl1", rank:1},\n'
  '    2:{label:"2 · Gelb", cls:"wl2", rank:2},\n'
  '    3:{label:"3 · Orange", cls:"wl3", rank:3},\n'
  '    4:{label:"4 · Rot", cls:"wl4", rank:4},\n'
  '    5:{label:"5 · Dunkelrot", cls:"wl5", rank:5}\n'
  '  };\n'
  '  function warningLevel(value, table){\n'
  '    const key = (typeof value === "number" || typeof value === "string") ? String(value).trim() : "";\n'
  '    if(/^[0-9]+$/.test(key) && Object.prototype.hasOwnProperty.call(table, key)) return table[key];\n'
  '    return {label:"Stufe unbekannt", cls:"wl-unknown", rank:1.5};\n'
  '  }\n'
  '  function austriaLevel(value){\n'
  '    const v = typeof value === "string" ? value.trim().toLowerCase() : value;\n'
  '    return warningLevel(v, LEVEL);\n'
  '  }\n'
  '  function swissLevel(w){\n'
  '    if(Object.prototype.hasOwnProperty.call(w, "awareness_level")){\n'
  '      const value = w.awareness_level;\n'
  '      const raw = typeof value === \"string\" ? value.split(\";\")[0].trim() : (typeof value === \"number\" ? value : \"\");\n'
  '      return warningLevel(raw, CH_LEVEL);\n'
  '    }\n'
  '    return warningLevel(w.level, CH_LEVEL);\n'
  '  }'],
 ['      const lv = LEVEL[p.warnstufeid] || {label: "Warnung", cls: ""};',
  '      const lv = austriaLevel(p.warnstufeid);'],
 ['rank: p.warnstufeid === 3 ? 4 : p.warnstufeid === 2 ? 3 : 2, event: event,', 'rank: lv.rank, event: event,'],
 ['      const lvl = w.level || 2;\n'
  '      const rank = lvl >= 4 ? 4 : lvl === 3 ? 3 : 2;\n'
  '      const label = w.level_label || ({2:"Gelb", 3:"Orange", 4:"Rot", 5:"Dunkelrot"}[lvl] || "Warnung");\n'
  '      const cls = lvl >= 4 ? "lv4" : lvl === 3 ? "lv3" : "";',
  '      const lv = swissLevel(w);\n'
  '      const rank = lv.rank;\n'
  '      const label = lv.label;\n'
  '      const cls = lv.cls;'],
 ['    const top = Math.max.apply(null, items.map(x => x.rank || 1));\n'
  '    const cls = top >= 4 ? "lv4" : top === 3 ? "lv3" : "";\n'
  '    let h = \'<div class="active \' + cls + \'">',
  '    const top = items.slice().sort((a, b) => b.rank - a.rank)[0];\n'
  '    const cls = top ? top.cls : "wl-unknown";\n'
  '    let h = \'<div class="active wl-container \' + cls + \'">'],
 ['      h += \'<div class="witem"><span class="badge \' + esc(it.cls || "") + \'">',
  '      h += \'<div class="witem"><span class="badge wl-badge \' + esc(it.cls || "wl-unknown") + \'">'],
 ['  return \'<div class="wbadge \' + escK(top.cls || "") + \'" title="\' ',
  '  return \'<div class="wbadge wl-badge \' + escK(top.cls || "wl-unknown") + \'" title="\' '],
 ['  let h = \'<div class="hboxwarn \' + escK(top.cls || "") + \'"><b>Unwetterwarnung in diesem Zeitfenster</b>\';',
  '  let h = \'<div class="hboxwarn wl-container \' + escK(top.cls || "wl-unknown") + \'"><b>Unwetterwarnung in diesem '
  "Zeitfenster</b>';"],
 ['    h += \'<div style="margin-top:4px"><span class="badge \' + escK(it.cls || "") + \'">',
  '    h += \'<div style="margin-top:4px"><span class="badge wl-badge \' + escK(it.cls || "wl-unknown") + \'">'],
 ['  h += \'<span class="chip" id="lageWarn">Amtliche Warnungen: \' + escK(warnTxt || "werden geladen…") + '
  "'</span>';",
  '  const warnPack = window.__wxWarnBox;\n'
  '  const warnItems = warnPack && warnPack.loc === locId && Array.isArray(warnPack.items) ? warnPack.items : [];\n'
  '  const warnTop = warnItems.slice().sort((a, b) => (b.rank || 0) - (a.rank || 0))[0];\n'
  '  const warnClass = warnTop ? " wl-badge " + (warnTop.cls || "wl-unknown") : "";\n'
  '  const warnSummary = warnTop ? warnItems.map(it => it.event + " · " + it.level).join("; ") : (warnTxt || "werden '
  'geladen…");\n'
  '  h += \'<span class="chip\' + warnClass + \'" id="lageWarn">Amtliche Warnungen: \' + escK(warnSummary) + '
  "'</span>';"]]
WARNING_LEGEND = '<details id="wxWarnLegend"><summary>Legende Warnstufen</summary><div class="wl-body">\n<div class="wl-row"><b>MeteoSchweiz</b><span class="wl-badge wl1">1 · Keine Gefahr</span><span class="wl-badge wl2">2 · Gelb</span><span class="wl-badge wl3">3 · Orange</span><span class="wl-badge wl4">4 · Rot</span><span class="wl-badge wl5">5 · Dunkelrot</span></div>\n<div class="wl-row"><b>GeoSphere / MeteoAlarm AT</b><span class="wl-badge wl2">Gelb</span><span class="wl-badge wl3">Orange</span><span class="wl-badge wl4">Rot</span></div>\n<div class="wl-row"><span class="wl-badge wl-unknown">Stufe unbekannt</span><span>Keine gültige Warnstufe von der Quelle</span></div>\n</div></details>'
WARNING_STYLE = '<style id="wxWarningColors">\n.wl-badge,.wxwarn .wl-badge,.detail .hboxwarn .wl-badge,.p4 .wbadge.wl-badge,.lage .chip.wl-badge{background:#e5e7eb;color:#27303a;border:1px solid #a8afb8}\n.wl-badge.wl1,.wxwarn .wl-badge.wl1,.detail .hboxwarn .wl-badge.wl1,.p4 .wbadge.wl1,.lage .chip.wl-badge.wl1{background:#217a38;color:#fff;border:1px solid #217a38}\n.wl-badge.wl2,.wxwarn .wl-badge.wl2,.detail .hboxwarn .wl-badge.wl2,.p4 .wbadge.wl2,.lage .chip.wl-badge.wl2{background:#ffe14d;color:#17212b;border:1px solid #c9aa00}\n.wl-badge.wl3,.wxwarn .wl-badge.wl3,.detail .hboxwarn .wl-badge.wl3,.p4 .wbadge.wl3,.lage .chip.wl-badge.wl3{background:#ffa64d;color:#17212b;border:1px solid #df8127}\n.wl-badge.wl4,.wxwarn .wl-badge.wl4,.detail .hboxwarn .wl-badge.wl4,.p4 .wbadge.wl4,.lage .chip.wl-badge.wl4{background:#bd2020;color:#fff;border:1px solid #bd2020}\n.wl-badge.wl5,.wxwarn .wl-badge.wl5,.detail .hboxwarn .wl-badge.wl5,.p4 .wbadge.wl5,.lage .chip.wl-badge.wl5{background:#8b0000;color:#fff;border:1px solid #8b0000}\n.wl-badge{display:inline-block;border-radius:6px;padding:1px 8px;font-size:12px;font-weight:700;line-height:1.5}\n#wxWarnLegend{margin:3px 0 6px;font-size:13px;color:var(--mut,#5b6b7c)}\n#wxWarnLegend>summary{cursor:pointer;width:fit-content;color:var(--acc,#0f4c81);padding:3px 0}\n#wxWarnLegend .wl-body{background:#fff;border:1px solid var(--line,#e3e9f0);border-radius:10px;padding:8px 10px}\n#wxWarnLegend .wl-row{display:flex;flex-wrap:wrap;align-items:center;gap:5px;margin:5px 0}\n#wxWarnLegend .wl-row b{min-width:145px;color:var(--ink,#14283c)}\n</style>\n<style id="wxWarningBorders">\n.wxwarn .active.wl-container,.detail .hboxwarn.wl-container{background:#fff;border-color:var(--line,#e3e9f0);border-left-color:#8b949e;color:var(--ink,#14283c)}\n.wxwarn .active.wl-container.wl1,.detail .hboxwarn.wl-container.wl1{border-left-color:#217a38}\n.wxwarn .active.wl-container.wl2,.detail .hboxwarn.wl-container.wl2{border-left-color:#d6b500}\n.wxwarn .active.wl-container.wl3,.detail .hboxwarn.wl-container.wl3{border-left-color:#ee8b2e}\n.wxwarn .active.wl-container.wl4,.detail .hboxwarn.wl-container.wl4{border-left-color:#bd2020}\n.wxwarn .active.wl-container.wl5,.detail .hboxwarn.wl-container.wl5{border-left-color:#8b0000}\n</style>'


def add_warning_colors(page):
    new = page
    # Undo the compact-layout edits on an already built page, then reapply all layers.
    if "<!-- COMPACT:ASSETS:START -->" in new:
        for olds, final in reversed(COMPACT_REPLACEMENTS):
            if new.count(final) != 1:
                raise RuntimeError("Cannot rebuild compact layout: expected one anchor: " + final[:120])
            new = new.replace(final, olds[0], 1)
    for old, replacement in WARNING_REPLACEMENTS:
        if new.count(replacement) == 1:
            continue
        if new.count(old) != 1:
            migrated = False
            for previous, final in COMPACT_WARNING_MIGRATIONS:
                if final == replacement and new.count(previous) == 1:
                    new = new.replace(previous, final, 1)
                    migrated = True
                    break
            if migrated:
                continue
            raise RuntimeError("Cannot update warning colours: expected one anchor: " + old[:100])
        new = new.replace(old, replacement, 1)
    start, end = "<!-- WARNING-COLORS:START -->", "<!-- WARNING-COLORS:END -->"
    import re
    block = start + "\n" + WARNING_STYLE + "\n" + end + "\n"
    if start in new or end in new:
        new, count = re.subn(re.escape(start) + ".*?" + re.escape(end) + r"\n", "", new, flags=re.S)
        if count != 1 or start in new or end in new:
            raise RuntimeError("Cannot update warning colours: malformed style block")
    if new.count("</body>") != 1:
        raise RuntimeError("Cannot update warning colours: expected one </body>")
    new = new.replace("</body>", block + "</body>", 1)

    ls, le = "<!-- WARNING-LEGEND:START -->", "<!-- WARNING-LEGEND:END -->"
    lb = ls + "\n" + WARNING_LEGEND + "\n" + le + "\n"
    if ls in new or le in new:
        new, count = re.subn(re.escape(ls) + ".*?" + re.escape(le) + r"\n", "", new, flags=re.S)
        if count != 1 or ls in new or le in new:
            raise RuntimeError("Cannot update warning colours: malformed legend block")
    matches = list(re.finditer(r'^<div class="wxwarn" id="wxWarn"[^\n]*</div>\n', new, flags=re.M))
    if len(matches) != 1:
        raise RuntimeError("Cannot add warning legend: warning banner not found")
    pos = matches[0].end()
    return new[:pos] + lb + new[pos:]


def ensure_warning_colors():
    path = ROOT / "index.html"
    if not path.is_file():
        return
    old = path.read_bytes().decode("utf-8")
    new = add_warning_colors(old)
    if new != old:
        path.write_bytes(new.encode("utf-8"))




# Compact feedback layout: warnings inside forecast tiles and all legends at the end.
COMPACT_REPLACEMENTS = [[['window.renderLage = renderLage;'],
  'window.renderLage = renderLage;\n'
  '/* Compact layout bridge */\n'
  'window.__wxCompact = {\n'
  '  info: function(){\n'
  '    if(typeof D === "undefined" || !D || !D.days || !D.days.length) return null;\n'
  '    return {\n'
  '      loc: locId,\n'
  '      days: D.days.map(function(d){\n'
  '        return {date:d.date, start:zrhLocalMs(d.date,0), end:zrhLocalMs(d.date,24),\n'
  '          windows:dayWindows(d.date).map(function(w){return boxInterval(d.date,w);})};\n'
  '      }),\n'
  '      today: TODAY_WINS.map(function(w){return '
  '[zrhLocalMs(D.days[0].date,w.from),zrhLocalMs(D.days[0].date,w.to)];})\n'
  '    };\n'
  '  },\n'
  '  symbols: function(){\n'
  "    return Object.keys(COND).map(function(k){return '<span>' + ksym(k) + escK(COND[k]) + "
  '\'</span>\';}).join("");\n'
  '  },\n'
  '  hits: function(it, a, b){\n'
  '    const hs = typeof it.start === "number" && Number.isFinite(it.start);\n'
  '    const he = typeof it.end === "number" && Number.isFinite(it.end);\n'
  '    if(!hs && !he){\n'
  '      const first = D && D.days && D.days[0] && D.days[0].date;\n'
  '      if(!first) return false;\n'
  '      return a < zrhLocalMs(first,24) && b > zrhLocalMs(first,0);\n'
  '    }\n'
  '    return (hs ? it.start : -Infinity) < b && (he ? it.end : Infinity) > a;\n'
  '  }\n'
  '};\n'],
 [['  return pack.items.filter(it => isFinite(it.start) && isFinite(it.end) && it.start < iv[1] && it.end > iv[0]);'],
  '  return pack.items.filter(it => window.__wxCompact ? window.__wxCompact.hits(it, iv[0], iv[1]) : '
  '(isFinite(it.start) && isFinite(it.end) && it.start < iv[1] && it.end > iv[0]));'],
 [['  h += \'<span class="chip\' + warnClass + \'" id="lageWarn">Amtliche Warnungen: \' + escK(warnSummary) + '
   "'</span>';"],
  '  /* Official warnings are shown only in the affected forecast tiles. */'],
 [['<summary><span>Prognosesicherheit &amp; Warnungen</span>'], '<summary><span>Prognosesicherheit</span>'],
 [['aria-label="Prognosesicherheit und Warnungen"'], 'aria-label="Prognosesicherheit"'],
 [['<div class="wxwarn" id="wxWarn" aria-live="polite"><div class="quiet">Unwetterwarnungen werden '
   'geladen…</div></div>'],
  '<div class="wxwarn" id="wxWarn" hidden></div>'],
 [['h += \'<div class="dayblock"><div class="dayhead">'],
  'h += \'<div class="dayblock" data-date="\'+escK(date)+\'"><div class="dayhead">'],
 [['  return \'<div class="wbadge wl-badge \' + escK(top.cls || "wl-unknown") + \'" title="\' + escK(hits.map(x => '
   'x.event + " · " + x.level).join("; ")) + \'">⚠ \' + escK(top.level) + " " + escK(top.event) + extra + "</div>";'],
  '  const unknownBadge = !["wl1","wl2","wl3","wl4","wl5"].includes(top.cls);\n'
  '  const badgeText = unknownBadge ? "Stufe unbekannt · " + top.event : top.event;\n'
  '  return \'<div class="wbadge wl-badge \' + escK(unknownBadge ? "wl-unknown" : top.cls) + \'" title="\' + '
  'escK(hits.map(x => x.event + " · " + x.level).join("; ")) + \'" aria-label="\' + escK(hits.map(x => x.event + " · " '
  '+ x.level).join("; ")) + \'">⚠ \' + escK(badgeText) + extra + "</div>";'],
 [['  const extra = hits.length > 1 ? " +" + (hits.length - 1) : "";'],
  '  const extra = hits.length > 1 ? " +" + (hits.length - 1) : ""; /* compact badges */'],
 [['    if(it.desc) h += \'<div>\' + escK(it.desc) + "</div>";\n'
   '    h += "</div>";\n'
   '  });\n'
   '  h += "</div>";\n'
   '  return h;\n'
   '}'],
  '    if(it.desc) h += \'<div>\' + escK(it.desc) + "</div>";\n'
  '    h += "</div>";\n'
  '  });\n'
  '  const official = locId === "thalwil" ? "https://www.meteoswiss.admin.ch/" :\n'
  '    (locId === "porto_cervo" || String(locId).indexOf("free:") === 0 ? "https://www.meteoalarm.org/" : '
  '"https://warnungen.zamg.at/");\n'
  '  const officialName = locId === "thalwil" ? "MeteoSchweiz" :\n'
  '    (locId === "porto_cervo" || String(locId).indexOf("free:") === 0 ? "MeteoAlarm" : "GeoSphere Austria");\n'
  '  h += \'<div class="wtime"><a href="\' + official + \'" target="_blank" rel="noopener">Offizielle Warnungen: \' + '
  "officialName + '</a></div>';\n"
  '  h += "</div>";\n'
  '  return h;\n'
  '}'],
 [['  function paint(html){\n    const el = document.getElementById("wxWarn");\n    if(el) el.innerHTML = html;\n  }'],
  '  function paint(html){\n'
  '    const el = document.getElementById("wxWarn");\n'
  '    if(el){\n'
  '      const tmp = document.createElement("template");\n'
  '      tmp.innerHTML = html;\n'
  '      const quiet = tmp.content.querySelector(".quiet span");\n'
  '      window.__wxWarnStatus = {loc:locNow(), text:quiet ? quiet.textContent : ""};\n'
  '      if(el.innerHTML) el.innerHTML = "";\n'
  '    }\n'
  '    if(typeof window.__wxCompactSync === "function") window.__wxCompactSync();\n'
  '  }']]
COMPACT_UI = '<!-- COMPACT:UI:START -->\n<details id="wxAllLegends">\n<summary>Legenden</summary>\n<div class="xlg-section" id="xlg-warnings"><h3>Warnstufen</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-symbols"><h3>Wettersymbole</h3><div class="xlg-content"><div id="wxSymbols"></div></div></div>\n<div class="xlg-section" id="xlg-confidence"><h3>Prognosesicherheit</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-hourly"><h3>Stundenverlauf</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-temp"><h3>Charts · Temperatur &amp; Frostgrenze</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-precip"><h3>Charts · Neuschnee &amp; Niederschlag</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-radar"><h3>Vorschaukarte</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-globe"><h3>Weltkugel</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-polar"><h3>Polarvortex · Tageswerte</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-polarlive"><h3>Polarvortex · Live-Ansicht</h3><div class="xlg-content"></div></div>\n<div class="xlg-section" id="xlg-notation"><h3>Kennzeichnung und Sicht</h3><div class="xlg-content"></div></div>\n</details>\n<!-- COMPACT:UI:END -->\n'
COMPACT_ASSETS = '<!-- COMPACT:ASSETS:START -->\n<style id="wxCompactStyle">\n#wxWarn,#lageWarn{display:none!important}\n#l1:not(.wx-legend-moved),#l2:not(.wx-legend-moved),#radarLegend:not(.wx-legend-moved),#glegend:not(.wx-legend-moved),#pvDayLegend:not(.wx-legend-moved),.pvlegend:not(.wx-legend-moved),#wxWarnLegend:not(.wx-legend-moved),#todayHourly>details.hdrop{display:none!important}\n#todayCards .tc.wx-warned,#p4wrap .p4.wx-warned{box-shadow:inset 5px 0 0 var(--wx-warn);outline:1px solid var(--wx-warn);outline-offset:-1px}\n#todayCards .wx-warned,#p4wrap .wx-warned,#p4wrap .wx-daywarn{--wx-warn:#8b949e}\n#todayCards .wx-warned.wl1,#p4wrap .wx-warned.wl1,#p4wrap .wx-daywarn.wl1{--wx-warn:#217a38}\n#todayCards .wx-warned.wl2,#p4wrap .wx-warned.wl2,#p4wrap .wx-daywarn.wl2{--wx-warn:#d6b500}\n#todayCards .wx-warned.wl3,#p4wrap .wx-warned.wl3,#p4wrap .wx-daywarn.wl3{--wx-warn:#ee8b2e}\n#todayCards .wx-warned.wl4,#p4wrap .wx-warned.wl4,#p4wrap .wx-daywarn.wl4{--wx-warn:#bd2020}\n#todayCards .wx-warned.wl5,#p4wrap .wx-warned.wl5,#p4wrap .wx-daywarn.wl5{--wx-warn:#8b0000}\n#todayCards .tc.elapsed.wx-warned{opacity:1;filter:none}\n.wx-compact-warn,#todayCards .wx-compact-warn,#p4wrap .p4 .wbadge.wx-compact-warn,#p4wrap .wx-daywarn .wx-compact-warn{\n display:block;width:fit-content;max-width:100%;box-sizing:border-box;margin:3px 0 0;padding:0 5px;border-radius:5px;\n font-size:10.5px;line-height:1.4;font-weight:700;white-space:normal;overflow-wrap:anywhere;background:#e5e7eb;color:#27303a;border:1px solid #a8afb8}\n.wx-compact-warn.wl1,#todayCards .wx-compact-warn.wl1,#p4wrap .p4 .wbadge.wx-compact-warn.wl1,#p4wrap .wx-daywarn .wx-compact-warn.wl1{background:#217a38;color:#fff;border-color:#217a38}\n.wx-compact-warn.wl2,#todayCards .wx-compact-warn.wl2,#p4wrap .p4 .wbadge.wx-compact-warn.wl2,#p4wrap .wx-daywarn .wx-compact-warn.wl2{background:#ffe14d;color:#17212b;border-color:#c9aa00}\n.wx-compact-warn.wl3,#todayCards .wx-compact-warn.wl3,#p4wrap .p4 .wbadge.wx-compact-warn.wl3,#p4wrap .wx-daywarn .wx-compact-warn.wl3{background:#ffa64d;color:#17212b;border-color:#df8127}\n.wx-compact-warn.wl4,#todayCards .wx-compact-warn.wl4,#p4wrap .p4 .wbadge.wx-compact-warn.wl4,#p4wrap .wx-daywarn .wx-compact-warn.wl4{background:#bd2020;color:#fff;border-color:#bd2020}\n.wx-compact-warn.wl5,#todayCards .wx-compact-warn.wl5,#p4wrap .p4 .wbadge.wx-compact-warn.wl5,#p4wrap .wx-daywarn .wx-compact-warn.wl5{background:#8b0000;color:#fff;border-color:#8b0000}\n#dayTabs button.wx-daytab{background:#e5e7eb;color:#27303a;border-color:#8b949e}\n#dayTabs button.wx-daytab.wl1{background:#217a38;color:#fff;border-color:#217a38}\n#dayTabs button.wx-daytab.wl2{background:#ffe14d;color:#17212b;border-color:#c9aa00}\n#dayTabs button.wx-daytab.wl3{background:#ffa64d;color:#17212b;border-color:#df8127}\n#dayTabs button.wx-daytab.wl4{background:#bd2020;color:#fff;border-color:#bd2020}\n#dayTabs button.wx-daytab.wl5{background:#8b0000;color:#fff;border-color:#8b0000}\n#dayTabs button.wx-daytab.on{outline:2px solid #14283c;outline-offset:-3px}\n#p4wrap .wx-daywarn{margin:0 0 6px;font-size:12px}\n#p4wrap .wx-daywarn>summary{cursor:pointer}\n#p4wrap .wx-daywarn>.wx-fallback-detail{padding:6px 8px;background:#fff;border-radius:6px;border-left:4px solid var(--wx-warn)}\n#wxAllLegends{margin:12px 0 8px;background:#fff;border:1px solid var(--line,#e3e9f0);border-radius:12px;padding:0 12px;color:#14283c;font-size:12px;line-height:1.4}\n#wxAllLegends>summary{cursor:pointer;padding:9px 0;font-size:14px;font-weight:700;color:var(--acc,#0f4c81)}\n#wxAllLegends .xlg-section{border-top:1px solid var(--line,#e3e9f0);padding:8px 0;min-width:0}\n#wxAllLegends h3{font-size:13px;margin:0 0 5px;color:#14283c}\n#wxAllLegends .wl-row{display:flex;flex-wrap:wrap;gap:5px;align-items:center;margin:4px 0}\n#wxAllLegends .wl-row b{min-width:140px}\n#wxSymbols{display:flex;flex-wrap:wrap;gap:6px 12px}\n#wxSymbols span{display:inline-flex;align-items:center;gap:4px}\n#wxSymbols svg{width:24px;height:24px;flex:none}\n#wxAllLegends .hleg{display:flex;flex-wrap:wrap;gap:4px 14px;border:0;padding:0;color:var(--mut,#5b6b7c)}\n#wxAllLegends .hleg i{display:inline-block;width:14px;height:3px;vertical-align:middle;margin-right:4px;border-radius:2px}\n#wxAllLegends .hleg i.sq{height:9px;width:9px}\n#wxAllLegends .hnote{font-size:11.5px;color:var(--mut,#5b6b7c);margin:5px 0 0;padding:0}\n#wxAllLegends .glegend{background:#14243b;color:#e2e8f0;border-radius:7px;padding:8px;margin:0}\n#wxAllLegends .legend,#wxAllLegends .radarLegend{margin:0;color:#475569}\n#wxAllLegends .xlg-conf{display:flex;flex-wrap:wrap;gap:6px;margin:3px 0 6px}\n#wxAllLegends .xlg-conf span{padding:1px 7px;border-radius:6px;font-weight:700}\n#wxAllLegends p{margin:4px 0}\n</style>\n<script>\n(function(){\n"use strict";\nconst $=id=>document.getElementById(id);\nconst all=$("wxAllLegends");\nif(!all)return;\nconst levels=["wl1","wl2","wl3","wl4","wl5"];\nconst classes=levels.concat(["wl-unknown"]);\nconst esc=v=>String(v==null?"":v).replace(/[&<>"\']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",\'"\':"&quot;","\'":"&#39;"}[c]));\nconst slot=k=>$("xlg-"+k).querySelector(".xlg-content");\nconst cls=it=>it&&levels.includes(it.cls)?it.cls:"wl-unknown";\nfunction top(hits){\n const sorted=hits.slice().sort((a,b)=>(b.rank||0)-(a.rank||0));\n return sorted.find(it=>cls(it)!=="wl-unknown")||sorted[0];\n}\nfunction description(hits){return hits.map(it=>(it.event||"Unwetterwarnung")+" · "+(cls(it)==="wl-unknown"?"Stufe unbekannt":it.level)+(it.window?" · "+it.window:"")).join("; ");}\nfunction badge(hits){\n const t=top(hits),c=cls(t),b=document.createElement("div");\n b.className="wbadge wl-badge wx-compact-warn "+c;\n b.textContent="⚠ "+(hits.some(it=>cls(it)==="wl-unknown")?"Stufe unbekannt · ":"")+(t.event||"Unwetterwarnung")+(hits.length>1?" +"+(hits.length-1):"");\n b.title=description(hits);b.setAttribute("aria-label",b.title);\n return b;\n}\nfunction official(){\n const id=window.__wxLocId;\n if(id==="thalwil")return ["https://www.meteoswiss.admin.ch/wetter/gefahren/warnkarte.html","MeteoSchweiz"];\n if(id==="porto_cervo"||String(id||"").startsWith("free:"))return ["https://www.meteoalarm.org/","MeteoAlarm"];\n return ["https://warnungen.zamg.at/","GeoSphere Austria"];\n}\nfunction details(hits){\n return hits.map(it=>\'<div><span class="wl-badge \'+cls(it)+\'">\'+esc(cls(it)==="wl-unknown"?"Stufe unbekannt":it.level)+\'</span> <b>\'+esc(it.event)+\'</b>\'+\n (it.window?\'<div>\'+esc(it.window)+\'</div>\':\'\')+(it.desc?\'<div>\'+esc(it.desc)+\'</div>\':\'\')+\'</div>\').join("")+\n \'<div><a href="\'+esc(official()[0])+\'" target="_blank" rel="noopener">Offizielle Warnungen: \'+esc(official()[1])+\'</a></div>\';\n}\nfunction tile(el,hits,today){\n if(!el)return;\n const sig=JSON.stringify(hits);\n if(el.dataset.wxCompact===sig)return;\n el.dataset.wxCompact=sig;\n el.classList.remove("wx-warned",...classes);\n el.querySelectorAll(":scope > .wbadge,:scope .wx-compact-warn").forEach(x=>x.remove());\n if(el.hasAttribute("data-wx-title")){el.removeAttribute("title");el.removeAttribute("data-wx-title");}\n if(!hits.length)return;\n el.classList.add("wx-warned",cls(top(hits)));\n const b=badge(hits);\n const head=today&&el.querySelector(":scope > .wh > div");\n if(head)head.appendChild(b);else el.appendChild(b);\n if(today){el.title=description(hits);el.setAttribute("data-wx-title","1");}\n}\nfunction warnings(){\n const api=window.__wxCompact;\n if(!api)return;\n const info=api.info();\n if(!info)return;\n const pack=window.__wxWarnBox;\n const items=pack&&pack.loc===info.loc&&(!window.__wxLocId||window.__wxLocId===info.loc)&&Array.isArray(pack.items)?pack.items:[];\n const hits=iv=>items.filter(it=>api.hits(it,iv[0],iv[1]));\n const today=Array.from(document.querySelectorAll("#todayCards > .tc"));\n today.forEach((el,i)=>{if(info.today[i])tile(el,hits(info.today[i]),true);});\n info.days.forEach(d=>{\n   const tab=document.querySelector(\'#dayTabs button[data-d="\'+d.date+\'"]\');\n   const dh=hits([d.start,d.end]);\n   if(tab){\n     const sig=JSON.stringify(dh);\n     if(tab.dataset.wxCompact!==sig){\n       if(!tab.hasAttribute("data-wx-label"))tab.setAttribute("data-wx-label",tab.textContent);\n       tab.dataset.wxCompact=sig;\n       tab.classList.remove("wx-daytab",...classes);\n       tab.textContent=tab.getAttribute("data-wx-label");\n       tab.removeAttribute("title");tab.removeAttribute("aria-label");\n       if(dh.length){\n         const c=cls(top(dh));\n         tab.classList.add("wx-daytab",c);\n         tab.textContent="⚠ "+tab.textContent+(dh.some(it=>cls(it)==="wl-unknown")?" · Stufe unbekannt":"");\n         tab.title=description(dh);\n         tab.setAttribute("aria-label",tab.getAttribute("data-wx-label")+" · "+tab.title);\n       }\n     }\n   }\n   const block=document.querySelector(\'#p4wrap .dayblock[data-date="\'+d.date+\'"]\');\n   if(!block)return;\n   block.querySelectorAll(".p4grid > .p4").forEach((el,i)=>{if(d.windows[i])tile(el,hits(d.windows[i]),false);});\n\n   // Preserve warnings outside the available time windows (e.g. early morning of day 1).\n   const covered=items.filter(it=>info.days.some(day=>{\n     const db=document.querySelector(\'#p4wrap .dayblock[data-date="\'+day.date+\'"]\');\n     if(db){\n       const ts=db.querySelectorAll(".p4grid > .p4");\n       return day.windows.some((w,i)=>ts[i]&&ts[i].tagName==="BUTTON"&&api.hits(it,w[0],w[1]));\n     }\n     return day.windows.some(w=>api.hits(it,w[0],w[1]));\n   }));\n   const missing=dh.filter(it=>!covered.includes(it));\n   const fs=JSON.stringify(missing);\n   let old=block.querySelector(":scope > .wx-daywarn");\n   if(old&&old.dataset.wxCompact!==fs){old.remove();old=null;}\n   if(missing.length&&!old){\n     const det=document.createElement("details");\n     det.className="wx-daywarn "+cls(top(missing));\n     det.dataset.wxCompact=fs;\n     const sm=document.createElement("summary");sm.appendChild(badge(missing));\n     const body=document.createElement("div");body.className="wx-fallback-detail";body.innerHTML=details(missing);\n     det.appendChild(sm);det.appendChild(body);\n     const head=block.querySelector(".dayhead");\n     if(head)head.after(det);else block.prepend(det);\n   }\n });\n // Details of forecast tiles use the official link already generated by the forecast renderer.\n}\nfunction move(el,key){\n if(!el)return;\n el.classList.add("wx-legend-moved");\n const dest=slot(key);\n if(el.parentNode!==dest)dest.appendChild(el);\n}\nfunction legends(){\n const wl=$("wxWarnLegend");\n if(wl){\n   const body=wl.querySelector(".wl-body");\n   if(body){\n     const w=document.createElement("div");w.id="wxWarnLegend";\n     while(body.firstChild)w.appendChild(body.firstChild);\n     wl.replaceWith(w);\n     move(w,"warnings");\n   }else move(wl,"warnings");\n }\n document.querySelectorAll("#todayHourly details.hdrop").forEach(d=>{\n   const dest=slot("hourly");\n   dest.replaceChildren(...Array.from(d.children).filter(x=>x.tagName!=="SUMMARY"));\n   d.remove();\n });\n move($("l1"),"temp");move($("l2"),"precip");move($("radarLegend"),"radar");\n move($("glegend"),"globe");move($("pvDayLegend"),"polar");\n document.querySelectorAll(".pvlegend").forEach((el)=>{\n   if(!all.contains(el)){el.removeAttribute("aria-hidden");move(el,"polarlive");}\n });\n document.querySelectorAll(".legend,.hleg,.radarLegend,.glegend").forEach(el=>{\n   if(all.contains(el)||el.closest("#legacy"))return;\n   move(el,"notation");\n });\n const sym=$("wxSymbols");\n if(sym&&!sym.childNodes.length&&window.__wxCompact)sym.innerHTML=window.__wxCompact.symbols();\n\n if(!$("wxConfidenceLegend")){\n   const c=document.createElement("div");c.id="wxConfidenceLegend";\n   c.innerHTML=\'<div class="xlg-conf"><span style="background:#e3f5ea;color:#157347">Hoch ≥ 75 %</span><span style="background:#fff4d6;color:#8a5a00">Mittel 50–74 %</span><span style="background:#fde4e4;color:#b42318">Gering &lt; 50 %</span></div>\';\n   slot("confidence").appendChild(c);\n   const cm=document.createElement("div");cm.id="wxConfidenceMethod";slot("confidence").appendChild(cm);\n }\n document.querySelectorAll("#kCaveat li").forEach(li=>{\n   const b=li.querySelector("b");\n   if(b&&b.textContent.startsWith("Prognosesicherheit")){\n     const cm=$("wxConfidenceMethod");cm.replaceChildren();\n     const p=document.createElement("p");p.append(...Array.from(li.childNodes));cm.appendChild(p);li.remove();\n   }\n });\n const foot=$("kFoot");\n if(foot){\n   Array.from(foot.childNodes).forEach(n=>{\n     if(n.nodeType===3&&n.textContent.trim().startsWith("Kennzeichnung:")){\n       const prev=n.previousSibling;\n       const text=n.textContent.trim().replace(/^Kennzeichnung:\\s*/,"");\n       const p=document.createElement("p");p.textContent=text;\n       const vis=document.createElement("p");\n       vis.innerHTML=\'Sicht: <span style="color:var(--good);font-weight:650">gute Sicht</span> · <span style="color:var(--warn);font-weight:650">eingeschränkte Sicht</span> · <span style="color:var(--bad);font-weight:650">schlechte Sicht</span>. ⚠ Wind in einer 4-h-Kachel: Böen ab 55 km/h.\';\n       slot("notation").append(p,vis);\n       n.remove();\n       if(prev&&prev.nodeType===1&&prev.tagName==="BR")prev.remove();\n     }\n   });\n }\n let status=$("wxLegendWarningStatus");\n if(!status){status=document.createElement("p");status.id="wxLegendWarningStatus";slot("warnings").appendChild(status);}\n const st=window.__wxWarnStatus;\n const off=official();\n const text=st&&st.loc===window.__wxLocId&&st.text?st.text:"Warnungen werden in den betroffenen Vorhersagekacheln angezeigt.";\n const markup=esc(text)+\' · <a href="\'+esc(off[0])+\'" target="_blank" rel="noopener">\'+esc(off[1])+\'</a>\';\n if(status.innerHTML!==markup)status.innerHTML=markup;\n}\nlet queued=false;\nfunction run(){\n queued=false;\n observer.disconnect();\n try{legends();warnings();}\n finally{observer.observe(document.body,{childList:true,subtree:true});}\n}\nfunction schedule(){\n if(queued)return;\n queued=true;setTimeout(run,0);\n}\nconst observer=new MutationObserver(schedule);\nwindow.__wxCompactSync=schedule;\nwindow.addEventListener("wx-location-change",schedule);\nrun();\n// Location-specific data can finish loading before the final notification.\nwindow.addEventListener("load",schedule);\n})();\n</script>\n<!-- COMPACT:ASSETS:END -->\n'


def add_compact_layout(page):
    import re
    new = page
    for olds, replacement in COMPACT_REPLACEMENTS:
        if replacement in new:
            continue
        found = [old for old in olds if new.count(old) == 1]
        if len(found) != 1:
            raise RuntimeError("Cannot apply compact layout: expected one anchor: " + olds[0][:120])
        new = new.replace(found[0], replacement, 1)
    for kind in ("UI", "ASSETS"):
        start = "<!-- COMPACT:" + kind + ":START -->"
        end = "<!-- COMPACT:" + kind + ":END -->"
        if start in new or end in new:
            new, count = re.subn(re.escape(start) + r".*?" + re.escape(end) + r"\n", "", new, flags=re.S)
            if count != 1 or start in new or end in new:
                raise RuntimeError("Cannot update compact layout: malformed " + kind)
    anchor = '</footer>\n</div>\n\n<div id="legacy"'
    if new.count(anchor) != 1:
        raise RuntimeError("Cannot add legends: end-of-page anchor not found")
    new = new.replace(anchor, '</footer>\n' + COMPACT_UI + '</div>\n\n<div id="legacy"', 1)
    if new.count("</body>") != 1:
        raise RuntimeError("Cannot add compact layout: expected one </body>")
    return new.replace("</body>", COMPACT_ASSETS + "</body>", 1)


def ensure_compact_layout():
    path = ROOT / "index.html"
    if not path.is_file():
        return
    old = path.read_bytes().decode("utf-8")
    new = add_compact_layout(old)
    if new != old:
        path.write_bytes(new.encode("utf-8"))

COMPACT_WARNING_MIGRATIONS = []

def main():
    t0 = time.time()
    ensure_sitenav()
    ensure_hourly_r3()
    ensure_webcams()
    ensure_warning_colors()
    ensure_compact_layout()
    Path(DATA).mkdir(parents=True, exist_ok=True)
    now_local = dt.datetime.now(TZ)
    start_date = now_local.date()
    end_date = start_date + dt.timedelta(days=5)
    sd, ed = start_date.isoformat(), end_date.isoformat()

    # flat list of points across locations
    flat = [(loc, p) for loc in LOCATIONS for p in loc["points"]]
    lats = ",".join(str(p["lat"]) for _, p in flat)
    lons = ",".join(str(p["lon"]) for _, p in flat)
    elevs = ",".join(str(p["elev"]) for _, p in flat)

    runs = {}
    raw_by_loc = {loc["id"]: {} for loc in LOCATIONS}

    for m in DET:
        runs[LAB[m]] = meta(META_DET[m])
        J = fetch_points(API, "det:" + m, dict(latitude=lats, longitude=lons, elevation=elevs, hourly=SURF, models=m,
                                               timezone="Europe/Zurich", start_date=sd, end_date=ed, wind_speed_unit="kmh"),
                         len(flat))
        if not J:
            print("WARN deterministic model failed:", m, file=sys.stderr)
            continue
        off = 0
        for loc in LOCATIONS:
            n = len(loc["points"])
            chunk = J[off:off + n]
            if chunk and all(row is not None and (row.get("hourly") or {}).get("temperature_2m") for row in chunk):
                # Keep the model only when at least one hourly temperature is non-null.
                if any(any(v is not None for v in ((row.get("hourly") or {}).get("temperature_2m") or [])) for row in chunk):
                    raw_by_loc[loc["id"]][m] = chunk
            off += n

    geo, geo_info = fetch_geosphere(start_date, end_date)
    if geo:
        for loc in geo_locations():
            raw_by_loc[loc["id"]][GEO] = geo[loc["id"]]
        runs["GeoSphere 1 km"] = {"initialisation": geo_info.get("reference_time_cet"), "availability": None,
                                 "last_timestamp": geo_info.get("last_timestamp_cet")}

    # ensemble: one ICON-D2-EPS request per location so an out-of-domain anchor cannot fail the others
    E = []
    for loc in LOCATIONS:
        p = loc["points"][loc["anchor"]]
        one = get(ENS_API, "ens:icon_d2:" + loc["id"], dict(
            latitude=p["lat"], longitude=p["lon"], elevation=p["elev"],
            hourly="temperature_2m,snowfall,precipitation", models="icon_d2",
            timezone="Europe/Zurich", start_date=sd, end_date=ed))
        E.append(one[0] if one else None)
    runs["ICON-D2-EPS"] = None
    try:
        r = requests.get("https://ensemble-api.open-meteo.com/data/dwd_icon_d2_eps/static/meta.json", headers=UA, timeout=30)
        STATS["requests"] += 1
        if r.status_code == 200:
            j = r.json()
            runs["ICON-D2-EPS"] = {k.replace("last_run_", "").replace("_time", ""): dt.datetime.fromtimestamp(j[k], dt.UTC).astimezone(TZ).isoformat(timespec="minutes")
                                   for k in ("last_run_initialisation_time", "last_run_availability_time") if isinstance(j.get(k), int)}
    except Exception:
        pass

    extended = fetch_extended(start_date)
    try:
        fetch_extended_6h(start_date, extended)
    except Exception as e:
        print("WARN extended 6h buckets failed:", e, file=sys.stderr)

    fog_profs = fetch_fog_profile(start_date, end_date)
    sizes = {}
    ok_locs = []
    for li, loc in enumerate(LOCATIONS):
        if not raw_by_loc[loc["id"]]:
            print("ERROR no deterministic data for", loc["id"], file=sys.stderr)
            continue
        ens = None
        if E and li < len(E) and E[li]:
            ens = [E[li]] * len(loc["points"])
        obj = build_location(loc, raw_by_loc[loc["id"]], ens, start_date, now_local, runs, fog_prof=fog_profs.get(loc["id"]))
        if extended and loc["id"] in extended:
            obj["extended"] = extended[loc["id"]]
        sizes[loc["id"] + ".json"] = write_json(loc["id"] + ".json", obj)
        ok_locs.append(loc["id"])

    # globe
    JF = fetch_grid(G_LATS, G_LONS, "globe-fine:" + G_MODEL, sd, ed)
    JC = fetch_grid(C_LATS, C_LONS, "globe-coarse:" + G_MODEL, sd, ed)
    JH = fetch_grid(H_LATS, H_LONS, "globe-core:" + G_MODEL, sd, ed, H_VARS)
    grun = meta(META_DET[G_MODEL])
    globe = build_globe(JF, JC, start_date, now_local, grun, JH)
    if globe:
        sizes["europe_globe.json"] = write_json("europe_globe.json", globe)
    else:
        print("ERROR globe grid failed; keeping previous europe_globe.json if any", file=sys.stderr)

    manifest = {
        "generated_at": now_local.isoformat(timespec="minutes"),
        "start_date": sd, "end_date": (start_date + dt.timedelta(days=4)).isoformat(),
        "locations": [{"id": l["id"], "name": l["name"], "file": l["id"] + ".json"} for l in LOCATIONS if l["id"] in ok_locs],
        "globe": "europe_globe.json" if globe else None,
        "model_runs": dict(runs, **{"ECMWF IFS 0.25": grun}),
        "api": {"http_requests": STATS["requests"], "weighted_cost": round(STATS["cost"], 1),
                "weighted_cost_4x_day": round(STATS["cost"] * 4, 1),
                "generationtime_ms": round(STATS["generationtime_ms"], 1)},
        "runtime_s": round(time.time() - t0, 1),
        "health": STATS["health"],
        "geosphere_nwp_1km": geo_info,
        "blend_weights": {
            "note": BLEND_NOTE,
            "by_location": {loc["id"]: {"days_1_2": labelled_weights(loc["id"], "d12"),
                                        "days_3_5": labelled_weights(loc["id"], "d35"),
                                        "days_1_7": labelled_weights(loc["id"], "d7"),
                                        "days_8_14": labelled_weights(loc["id"], "d14")} for loc in LOCATIONS},
        },
    }
    sizes["manifest.json"] = write_json("manifest.json", manifest)
    try:
        refresh_ch_warnings(now_local)
    except Exception as e:
        print("WARN Swiss warnings refresh failed:", e, file=sys.stderr)
    try:
        _fog_obs_map = refresh_local_stations(now_local) or {}
        for _fid, _fobs in _fog_obs_map.items():
            _fp = DATA / f"{_fid}.json"
            if _fp.exists():
                _d = json.loads(_fp.read_text(encoding="utf-8"))
                _d["fog_obs"] = _fobs
                write_json(f"{_fid}.json", _d)
    except Exception as e:
        print("WARN local stations refresh failed:", e, file=sys.stderr)
    print(json.dumps({"sizes": sizes, "api": manifest["api"], "runtime_s": manifest["runtime_s"],
                      "globe_coverage": globe["coverage_non_null"] if globe else None,
                      "globe_total": globe["coverage_total"] if globe else None,
                      "runs": manifest["model_runs"]}, indent=1, default=str))
    if len(ok_locs) < len(LOCATIONS) or not globe:
        sys.exit(2)


if __name__ == "__main__":
    if sys.argv[1:] in (["--webcams-only"], ["--layout-only"]):
        ensure_webcams()
        ensure_warning_colors()
        ensure_compact_layout()
    else:
        main()
