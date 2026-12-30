#!/usr/bin/env python3
"""Fetch ICON cloud and precipitation grids for the /weather/ forecast map.

Zero-token, no LLM. The refresh-weather workflow runs this script only on the scheduled
cron "20 2,8,14,20 * * *". A workflow_dispatch refreshes the forecast only. The map
step is skipped on a manual dispatch unless the input force_map is true (default false).
Writes weather/data/forecast_map.json (Alps) on each scheduled map run and, in the
08 and 20 UTC slots, weather/data/forecast_map_europe.json (Europe).

Alps: icon_seamless (ICON-D2, then ICON-EU). ICON-D2 ends before +48 h. Each normal
frame is a 2-hour precipitation sum. The frame whose two hours cross the ICON-D2 end
is stored as the ICON-EU hour only, labelled 1 h, using the seamless response already
fetched. Frames that still lack cloud or precipitation are dropped.
Grid step is 0.25 degrees, 403 points, 45.5–48.5 N and 5.5–13.0 E inclusive.

Europe: icon_eu only. ICON-D2 does not cover the Europe box. Same 48 h horizon and
2 h steps. Grid step is 2.0 degrees on both axes, 494 points: latitudes 35–71 N
(19) and longitudes 11 W–39 E (26). The east edge is 39 E so every longitude step
stays 2.0 degrees; 40 E would be a 1 degree step and would misplace the overlay.
Refreshed twice a day. Europe runs when WEATHER_MAP_SCHEDULE is the map cron and the
UTC hour is in 08–09 or 20–21. The extra hour covers a delayed start of the 08:20
and 20:20 UTC jobs, so a late start does not skip Europe. A missing Europe file does
not trigger an extra fetch outside those windows. A 1.0° grid is 1,924 points and a
1.5° grid is 875 points; neither fits two daily runs inside the remaining budget.
3 h steps would not reduce the call count, because Open-Meteo charges by location,
not by hour.

Open-Meteo call counting (https://open-meteo.com/en/pricing and
https://github.com/open-meteo/open-meteo/blob/main/docs/api-rate-limiting.md):
each location costs at least one API call. Several coordinates in one HTTP request
are summed, not counted as one call. This map requests 2 hourly variables, 1 model,
and about 2 days, so each location costs 1 call. Batching 100 points per POST only
keeps the request small.

Call budget, counting one location as one call:
  Alps, per scheduled map run: 403 seamless locations + 1 ICON-D2 probe = 404
  Alps, per day: 4 runs * 404 = 1,616
  Europe, per Europe run: 494 icon_eu locations = 494
  Europe, per day: 2 runs * 494 = 988
  map total per day: 1,616 + 988 = 2,604
  the rest of the weather refresh was counted at 6,852/day
  whole weather page: 6,852 + 2,604 = 9,456/day
  hard cap 9,500/day; free tier 10,000/day.
  A default workflow_dispatch adds 0 map calls. force_map=true runs this script;
  Europe is still fetched only inside the 08–09 or 20–21 UTC windows.
The Alps step does not make a second 403-point icon_eu request.
"""
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import requests

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = DATA / "forecast_map.json"
OUT_EU = DATA / "forecast_map_europe.json"
API = "https://api.open-meteo.com/v1/forecast"
META_D2 = "https://api.open-meteo.com/data/dwd_icon_d2/static/meta.json"
META_EU = "https://api.open-meteo.com/data/dwd_icon_eu/static/meta.json"
TZ = ZoneInfo("Europe/Zurich")
UA = {"User-Agent": "personal-alpine-weather-page/1.0 (non-commercial)"}

# Integer hundredths of a degree so the east edge is exactly 13.00.
LAT0_C, LAT1_C, LON0_C, LON1_C, STEP_C = 4550, 4850, 550, 1300, 25
# Europe: 35–71 N, 11 W–39 E, even 2.0 degree step. 19 * 26 = 494 points.
# East edge is 39 E so the last step is not 1 degree. 40 E is outside this grid.
EU_LAT0_C, EU_LAT1_C, EU_LON0_C, EU_LON1_C, EU_STEP_C = 3500, 7100, -1100, 3900, 200
MAP_CRON = "20 2,8,14,20 * * *"
# Map cron starts at minute 20. Hours 9 and 21 cover a delayed start.
EU_HOURS_UTC = (8, 9, 20, 21)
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


def build_frames(rows, times, idx, n, d2_last, model_name):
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
        if d2_last:
            models.append("ICON-EU" if times[fi] > d2_last else "ICON-D2")
        else:
            models.append(model_name)
        cloud.append(c_row)
        precip.append(p_row)
        precip_hours.append(2)
        kept_idx.append(fi)

    # The boundary frame would otherwise add the last ICON-D2 hour to the first ICON-EU hour.
    # Keep only the ICON-EU hour already present in the seamless response. No second grid fetch.
    if d2_last:
        for i, fi in enumerate(kept_idx):
            if not (fi - 1 >= 0 and times[fi - 1] <= d2_last < times[fi]):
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
    return (
        [frames[i] for i in kept],
        [models[i] for i in kept],
        [cloud[i] for i in kept],
        [precip[i] for i in kept],
        [precip_hours[i] for i in kept],
    )


def write_grid(path, payload):
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)
    print(json.dumps({
        "file": str(path),
        "bytes": path.stat().st_size,
        "points": payload["locations"],
        "frames": len(payload["times"]),
        "models": payload["models"],
        "first": payload["times"][0],
        "last": payload["times"][-1],
        "east": payload["east"],
        "d2_last": payload.get("d2_last"),
        "run": payload["run"],
    }, ensure_ascii=False))


def refresh_alps():
    lats = axis(LAT0_C, LAT1_C, STEP_C)
    lons = axis(LON0_C, LON1_C, STEP_C)
    points = [(la, lo) for la in lats for lo in lons]
    rows = fetch_points(points, "icon_seamless")
    d2_last = d2_last_hour()
    times = rows[0]["hourly"]["time"]
    idx = frame_indexes(times)
    n = len(points)
    frames, models, cloud, precip, precip_hours = build_frames(
        rows, times, idx, n, d2_last, "ICON-D2"
    )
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
    write_grid(OUT, out)


def europe_due():
    """Europe runs in the 08 and 20 UTC map slots, including a delayed start.

    The workflow passes github.event.schedule as WEATHER_MAP_SCHEDULE. That cron
    string covers 02, 08, 14 and 20, so the UTC hour window selects the Europe
    slots. Hours 09 and 21 keep a late 08:20 or 20:20 start from skipping Europe.
    WEATHER_MAP_EUROPE=1 forces a fetch for a local rebuild.
    """
    if os.environ.get("WEATHER_MAP_EUROPE") == "1":
        return True
    schedule = os.environ.get("WEATHER_MAP_SCHEDULE", "")
    event = os.environ.get("WEATHER_MAP_EVENT", "")
    if schedule and schedule != MAP_CRON:
        return False
    if event == "workflow_dispatch" and not schedule:
        # force_map dispatch: same Europe windows, no extra slot.
        return dt.datetime.now(dt.UTC).hour in EU_HOURS_UTC
    if schedule == MAP_CRON or not schedule:
        return dt.datetime.now(dt.UTC).hour in EU_HOURS_UTC
    return False


def refresh_europe():
    lats = axis(EU_LAT0_C, EU_LAT1_C, EU_STEP_C)
    lons = axis(EU_LON0_C, EU_LON1_C, EU_STEP_C)
    points = [(la, lo) for la in lats for lo in lons]
    rows = fetch_points(points, "icon_eu")
    times = rows[0]["hourly"]["time"]
    idx = frame_indexes(times)
    n = len(points)
    frames, models, cloud, precip, precip_hours = build_frames(
        rows, times, idx, n, None, "ICON-EU"
    )
    if not frames:
        raise RuntimeError("no complete Europe forecast frames")
    now = dt.datetime.now(TZ)
    out = {
        "model": "ICON-EU",
        "model_id": "icon_eu",
        "source": "Open-Meteo",
        "run": model_run(META_EU),
        "generated_at": now.isoformat(timespec="minutes"),
        "timezone": "Europe/Zurich",
        "step_h": STEP_H,
        "horizon_h": HORIZON_H,
        "lat0": lats[0],
        "lon0": lons[0],
        "dlat": EU_STEP_C / 100,
        "dlon": EU_STEP_C / 100,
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
        "note": "cloud_cover % at the valid hour; precip_tenth_mm is the 2 h sum in 0.1 mm. Grid step 2.0 deg, 494 points, 35-71 N and 11 W-39 E. Values from icon_eu via Open-Meteo. Refreshed twice a day.",
    }
    write_grid(OUT_EU, out)


def main():
    refresh_alps()
    if europe_due():
        refresh_europe()
    else:
        print("Europe grid skipped; next refresh in the 08-09 or 20-21 UTC window.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("forecast map refresh failed; keeping previous map JSON:", exc, file=sys.stderr)
        sys.exit(1)
