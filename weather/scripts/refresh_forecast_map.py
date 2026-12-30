#!/usr/bin/env python3
"""Fetch an ICON seamless cloud and precipitation grid for the /weather/ forecast map.

Zero-token, no LLM. Called from the existing refresh-weather workflow, at most in the
02, 08, 14 and 20 UTC slots. Writes weather/data/forecast_map.json.

ICON-D2 ends before +48 h, so values come from icon_seamless (ICON-D2, then ICON-EU).
Each normal frame is a 2-hour precipitation sum. The frame whose two hours cross the
ICON-D2 end is stored as the ICON-EU hour only, labelled 1 h, using the seamless
response already fetched. Frames that still lack cloud or precipitation are dropped.
Grid step is 0.25 degrees, 403 points, 45.5–48.5 N and 5.5–13.0 E inclusive.

Open-Meteo call budget for this map, counting one location as one call:
  per scheduled run: 403 seamless locations + 1 ICON-D2 probe = 404
  per day: 4 runs * 404 = 1,616
  the rest of the weather refresh was counted by the auditor at 6,852/day
  total about 8,468/day, under the 9,000/day target and the 10,000/day free tier.
The map step does not make a second 403-point icon_eu request.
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
META_D2 = "https://api.open-meteo.com/data/dwd_icon_d2/static/meta.json"
META_EU = "https://api.open-meteo.com/data/dwd_icon_eu/static/meta.json"
TZ = ZoneInfo("Europe/Zurich")
UA = {"User-Agent": "personal-alpine-weather-page/1.0 (non-commercial)"}

# Integer hundredths of a degree so the east edge is exactly 13.00.
LAT0_C, LAT1_C, LON0_C, LON1_C, STEP_C = 4550, 4850, 550, 1300, 25
BATCH = 100
STEP_H = 2
HORIZON_H = 48


def axis(start_c, end_c, step_c):
    vals = []
    x = start_c
    while x <= end_c:
        vals.append(x / 100)
        x += step_c
    if int(round(vals[-1] * 100)) != end_c:
        vals.append(end_c / 100)
    return vals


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
            if r.status_code == 429:
                time.sleep(8 * (attempt + 1))
                continue
        except Exception as exc:
            last = str(exc)
        time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(last or "request failed")


def model_run(meta_url):
    try:
        meta = get_json(meta_url)
    except Exception as exc:
        print("WARN model meta:", exc, file=sys.stderr)
        return None
    init = meta.get("last_run_initialisation_time")
    if not isinstance(init, int):
        return None
    return dt.datetime.fromtimestamp(init, dt.UTC).astimezone(TZ).isoformat(timespec="minutes")


def fetch_points(points, model):
    rows = []
    for start in range(0, len(points), BATCH):
        chunk = points[start:start + BATCH]
        payload = {
            "latitude": ",".join("%.2f" % p[0] for p in chunk),
            "longitude": ",".join("%.2f" % p[1] for p in chunk),
            "hourly": "cloud_cover,precipitation",
            "models": model,
            "forecast_hours": str(HORIZON_H + 1),
            "past_hours": "1",
            "timezone": "Europe/Zurich",
            "cell_selection": "nearest",
        }
        data = get_json(API, data=payload)
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list) or len(data) != len(chunk):
            raise RuntimeError("unexpected Open-Meteo response for batch %s" % start)
        rows.extend(data)
        time.sleep(0.2)
    return rows


def d2_last_hour():
    """Last ICON-D2 hour at a central Alps point. Later frames are ICON-EU."""
    data = get_json(API, params={
        "latitude": "47.21",
        "longitude": "10.14",
        "hourly": "cloud_cover",
        "models": "icon_d2",
        "forecast_hours": str(HORIZON_H + 1),
        "past_hours": "1",
        "timezone": "Europe/Zurich",
    })
    hourly = data.get("hourly") or {}
    last = None
    for t, v in zip(hourly.get("time") or [], hourly.get("cloud_cover") or []):
        if v is not None:
            last = t
    return last


def frame_indexes(times):
    """Current hour and then every 2 hours, through +48 h. Index 0 is the past hour."""
    if len(times) < 2:
        return []
    # past_hours=1 puts the previous hour first; the current hour is index 1.
    start = 1
    end = min(len(times) - 1, start + HORIZON_H)
    picked = list(range(start, end + 1, STEP_H))
    if picked and picked[-1] != end:
        picked.append(end)
    return picked


def main():
    lats = axis(LAT0_C, LAT1_C, STEP_C)
    lons = axis(LON0_C, LON1_C, STEP_C)
    points = [(la, lo) for la in lats for lo in lons]
    rows = fetch_points(points, "icon_seamless")
    d2_last = d2_last_hour()
    times = rows[0]["hourly"]["time"]
    idx = frame_indexes(times)
    n = len(points)
    frames, models, cloud, precip, precip_hours, kept_idx = [], [], [], [], [], []
    for fi in idx:
        c_row, p_row = [], []
        complete = True
        for row in rows:
            hourly = row.get("hourly") or {}
            cc = hourly.get("cloud_cover") or []
            pr = hourly.get("precipitation") or []
            cval = cc[fi] if fi < len(cc) else None
            prev = pr[fi - 1] if fi - 1 < len(pr) else None
            cur = pr[fi] if fi < len(pr) else None
            if cval is None or prev is None or cur is None:
                complete = False
                break
            c_row.append(int(round(float(cval))))
            p_row.append(int(round((float(prev) + float(cur)) * 10)))
        if not complete or len(c_row) != n:
            print("DROP frame", times[fi], "incomplete ICON data", file=sys.stderr)
            continue
        frames.append(times[fi])
        models.append("ICON-EU" if d2_last and times[fi] > d2_last else "ICON-D2")
        cloud.append(c_row)
        precip.append(p_row)
        precip_hours.append(2)
        kept_idx.append(fi)

    # The boundary frame would otherwise add the last ICON-D2 hour to the first ICON-EU hour.
    # Keep only the ICON-EU hour already present in the seamless response. No second grid fetch.
    for i, fi in enumerate(kept_idx):
        if not (d2_last and fi - 1 >= 0 and times[fi - 1] <= d2_last < times[fi]):
            continue
        p_row = []
        complete = True
        for row in rows:
            pr = (row.get("hourly") or {}).get("precipitation") or []
            cur = pr[fi] if fi < len(pr) else None
            if cur is None:
                complete = False
                break
            p_row.append(int(round(float(cur) * 10)))
        if not complete or len(p_row) != n:
            print("DROP frame", frames[i], "ICON-EU hour missing", file=sys.stderr)
            frames[i] = None
            continue
        models[i] = "ICON-EU"
        precip[i] = p_row
        precip_hours[i] = 1
    kept = [i for i, t in enumerate(frames) if t]
    frames = [frames[i] for i in kept]
    models = [models[i] for i in kept]
    cloud = [cloud[i] for i in kept]
    precip = [precip[i] for i in kept]
    precip_hours = [precip_hours[i] for i in kept]

    if not frames:
        raise RuntimeError("no complete forecast frames")

    now = dt.datetime.now(TZ)
    out = {
        "model": "ICON seamless",
        "model_id": "icon_seamless",
        "source": "Open-Meteo",
        "run": model_run(META_D2),
        "run_icon_eu": model_run(META_EU),
        "d2_last": d2_last,
        "generated_at": now.isoformat(timespec="minutes"),
        "timezone": "Europe/Zurich",
        "step_h": STEP_H,
        "horizon_h": HORIZON_H,
        "lat0": lats[0],
        "lon0": lons[0],
        "dlat": STEP_C / 100,
        "dlon": STEP_C / 100,
        "nlat": len(lats),
        "nlon": len(lons),
        "south": lats[0],
        "north": lats[-1],
        "west": lons[0],
        "east": lons[-1],
        "times": frames,
        "models": models,
        "cloud": cloud,
        "precip_tenth_mm": precip,
        "precip_hours": precip_hours,
        "locations": n,
        "note": "cloud_cover % at the valid hour; precip_tenth_mm is in 0.1 mm. Normal frames sum 2 h. The frame that crosses the ICON-D2 end stores only that ICON-EU hour and precip_hours=1. Grid step 0.25 deg, 403 points. Values from icon_seamless via Open-Meteo.",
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
        "models": models,
        "first": frames[0],
        "last": frames[-1],
        "east": lons[-1],
        "d2_last": d2_last,
        "run": out["run"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("forecast map refresh failed; keeping previous forecast_map.json:", exc, file=sys.stderr)
        sys.exit(1)
