#!/usr/bin/env python3
"""Fetch an ICON-D2 cloud and precipitation grid for the /weather/ forecast map.

Zero-token, no LLM. Called from the existing refresh-weather workflow.
Writes weather/data/forecast_map.json: 2-hour steps from the current hour through +48 h
over 45.5–48.5 N, 5.5–13.0 E. Grid step is 0.2 degrees so one refresh stays a modest
Open-Meteo request (native ICON-D2 is about 2.1 km; a full native grid would be tens of
thousands of locations).
"""
import datetime as dt
import json
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = DATA / "forecast_map.json"
API = "https://api.open-meteo.com/v1/forecast"
META = "https://api.open-meteo.com/data/dwd_icon_d2/static/meta.json"
TZ = ZoneInfo("Europe/Zurich")
UA = {"User-Agent": "personal-alpine-weather-page/1.0 (non-commercial)"}

LAT0, LAT1, DLAT = 45.5, 48.5, 0.2
LON0, LON1, DLON = 5.5, 13.0, 0.2
BATCH = 80
STEP_H = 2
HORIZON_H = 48


def grid_axes():
    lats = []
    lat = LAT0
    while lat <= LAT1 + 1e-9:
        lats.append(round(lat, 2))
        lat += DLAT
    lons = []
    lon = LON0
    while lon <= LON1 + 1e-9:
        lons.append(round(lon, 2))
        lon += DLON
    return lats, lons


def get_json(url, params=None, data=None):
    last = None
    for attempt in range(4):
        try:
            if data is None:
                r = requests.get(url, params=params, headers=UA, timeout=90)
            else:
                r = requests.post(url, data=data, headers=UA, timeout=90)
            if r.status_code == 200:
                return r.json()
            last = "HTTP %s %s" % (r.status_code, r.text[:180])
        except Exception as exc:
            last = str(exc)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(last or "request failed")


def model_run():
    try:
        meta = get_json(META)
    except Exception as exc:
        print("WARN model meta:", exc, file=sys.stderr)
        return None
    init = meta.get("last_run_initialisation_time")
    if not isinstance(init, int):
        return None
    return dt.datetime.fromtimestamp(init, dt.UTC).astimezone(TZ).isoformat(timespec="minutes")


def fetch_points(points):
    rows = []
    for start in range(0, len(points), BATCH):
        chunk = points[start:start + BATCH]
        payload = {
            "latitude": ",".join("%.2f" % p[0] for p in chunk),
            "longitude": ",".join("%.2f" % p[1] for p in chunk),
            "hourly": "cloud_cover,precipitation",
            "models": "icon_d2",
            "forecast_hours": str(HORIZON_H + 1),
            "timezone": "Europe/Zurich",
            "cell_selection": "nearest",
        }
        data = get_json(API, data=payload)
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list) or len(data) != len(chunk):
            raise RuntimeError("unexpected Open-Meteo response for batch %s" % start)
        rows.extend(data)
        time.sleep(0.15)
    return rows


def frame_indexes(times):
    """Keep the current hour and then every 2 hours, through +48 h."""
    if not times:
        return []
    picked = list(range(0, min(len(times), HORIZON_H + 1), STEP_H))
    if picked[-1] != min(len(times) - 1, HORIZON_H):
        picked.append(min(len(times) - 1, HORIZON_H))
    return picked


def main():
    lats, lons = grid_axes()
    points = [(la, lo) for la in lats for lo in lons]
    rows = fetch_points(points)
    times = rows[0]["hourly"]["time"]
    idx = frame_indexes(times)
    frames = [times[i] for i in idx]
    n = len(points)
    cloud = []
    precip = []
    for fi in idx:
        c_row = []
        p_row = []
        for row in rows:
            hourly = row.get("hourly") or {}
            cc = (hourly.get("cloud_cover") or [None])
            pr = (hourly.get("precipitation") or [None])
            cval = cc[fi] if fi < len(cc) else None
            # precipitation is the preceding-hour sum; a 2 h step sums this hour and the previous one
            pval = 0.0
            have = False
            for k in (fi - 1, fi):
                if 0 <= k < len(pr) and pr[k] is not None:
                    pval += float(pr[k])
                    have = True
            c_row.append(None if cval is None else int(round(float(cval))))
            p_row.append(None if not have else int(round(pval * 10)))
        if len(c_row) != n:
            raise RuntimeError("grid size mismatch")
        cloud.append(c_row)
        precip.append(p_row)

    now = dt.datetime.now(TZ)
    out = {
        "model": "ICON-D2",
        "model_id": "icon_d2",
        "source": "Open-Meteo",
        "run": model_run(),
        "generated_at": now.isoformat(timespec="minutes"),
        "timezone": "Europe/Zurich",
        "step_h": STEP_H,
        "horizon_h": HORIZON_H,
        "lat0": lats[0],
        "lon0": lons[0],
        "dlat": DLAT,
        "dlon": DLON,
        "nlat": len(lats),
        "nlon": len(lons),
        "south": lats[0],
        "north": lats[-1],
        "west": lons[0],
        "east": lons[-1],
        "times": frames,
        "cloud": cloud,
        "precip_tenth_mm": precip,
        "note": "cloud_cover % at the valid hour; precip_tenth_mm is the 2 h sum ending at that hour, in 0.1 mm. Grid step 0.2 deg, sampled from ICON-D2 via Open-Meteo.",
    }
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(OUT)
    print(json.dumps({
        "file": str(OUT),
        "bytes": OUT.stat().st_size,
        "points": n,
        "frames": len(frames),
        "first": frames[0] if frames else None,
        "last": frames[-1] if frames else None,
        "run": out["run"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
