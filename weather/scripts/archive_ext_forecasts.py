#!/usr/bin/env python3
"""Archive Open-Meteo extended-range hourly forecasts for a later Day-14 backtest.

The live weather page cannot backtest days 8-14 from the Previous Runs API,
which only reaches previous_day7. This script stores one compact gzip JSON
snapshot per UTC run date so those lead times can be scored later.

Locations and extended-range model ids come from refresh_weather.py.
A failed model is logged and skipped. Partial data is still written.
A same-day re-run never replaces an existing file with fewer non-empty rows.

Exit codes: 0 complete, 2 partial, 1 total failure (no usable rows).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import refresh_weather as rw  # noqa: E402  locations + EXT_MODELS live here

API = rw.API
# Same Open-Meteo forecast payload; used only when the primary host is daily-capped.
API_FALLBACKS = (
    "https://historical-forecast-api.open-meteo.com/v1/forecast",
)
UA = rw.UA
TZ = rw.TZ
FORECAST_DAYS = 16
HOURLY_VARS = ("temperature_2m", "precipitation", "snowfall", "wind_speed_10m")
HOURLY = ",".join(HOURLY_VARS)
ROUND = {
    "temperature_2m": 1,
    "precipitation": 2,
    "snowfall": 2,
    "wind_speed_10m": 1,
}
# Open-Meteo static metadata folders for the page's d7/d14 models.
META_FOLDER = {
    "ecmwf_aifs025_single": "ecmwf_aifs025_single",
    "ecmwf_ifs025": "ecmwf_ifs025",
    "gfs_seamless": "ncep_gfs013",
    "icon_global": "dwd_icon",
    "gem_global": "cmc_gem_gdps_15km",
}
ATTRIBUTION = (
    "Weather data by Open-Meteo.com (https://open-meteo.com/), "
    "licensed under CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)."
)
DEFAULT_OUT = HERE.parent.parent / "archive" / "ext_forecasts"
EXIT_OK = 0
EXIT_TOTAL = 1
EXIT_PARTIAL = 2


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def archive_locations():
    """One default-elevation point per fixed weather-page location."""
    out = []
    for loc in rw.LOCATIONS:
        point = next(p for p in loc["points"] if p["id"] == loc["default_elev"])
        out.append({
            "id": loc["id"],
            "name": loc["short"],
            "lat": point["lat"],
            "lon": point["lon"],
            "elev": point["elev"],
            "point_id": point["id"],
            "point_label": point["label"],
        })
    return out


def archive_models():
    return [m["id"] for m in rw.EXT_MODELS]


def nonempty_rows(snapshot):
    return sum(1 for row in (snapshot or {}).get("rows") or [] if row.get("has_values"))


def load_snapshot(path):
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _round(var, value):
    if value is None:
        return None
    try:
        return round(float(value), ROUND[var])
    except (TypeError, ValueError):
        return None


def get_json(url, params, tag, timeout=90):
    """GET JSON with retries. Returns (payload_or_None, error_or_None)."""
    last = None
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, headers=UA, timeout=timeout)
        except Exception as exc:
            last = f"network: {exc}"[:200]
            log(f"WARN {tag} attempt {attempt + 1}: {last}")
            time.sleep(3 + 3 * attempt)
            continue
        if r.status_code == 200:
            try:
                return r.json(), None
            except ValueError as exc:
                last = f"invalid json: {exc}"[:200]
                log(f"WARN {tag} attempt {attempt + 1}: {last}")
                time.sleep(2 + 2 * attempt)
                continue
        last = f"HTTP {r.status_code}: {r.text[:180]}"
        log(f"WARN {tag} attempt {attempt + 1}: {last}")
        if r.status_code == 429:
            # A daily cap will not recover today; fail fast so the caller can
            # skip the model or try the fallback host.
            if "Daily API request limit" in (r.text or ""):
                return None, last
            time.sleep(15 + 15 * attempt)
            continue
        if r.status_code >= 500:
            time.sleep(4 + 3 * attempt)
            continue
        return None, last
    return None, last


def fetch_meta(model):
    folder = META_FOLDER.get(model)
    if not folder:
        return None
    payload, err = get_json(
        f"https://api.open-meteo.com/data/{folder}/static/meta.json",
        None,
        f"meta:{model}",
        timeout=30,
    )
    if err or not isinstance(payload, dict):
        if err:
            log(f"WARN meta {model}: {err}")
        return None
    out = {}
    for src, dest in (
        ("last_run_initialisation_time", "init_unix"),
        ("last_run_availability_time", "available_unix"),
    ):
        value = payload.get(src)
        if isinstance(value, int):
            stamp = dt.datetime.fromtimestamp(value, dt.UTC)
            out[dest] = value
            out[dest.replace("_unix", "_utc")] = stamp.isoformat(timespec="minutes")
            out[dest.replace("_unix", "_zurich")] = stamp.astimezone(TZ).isoformat(timespec="minutes")
    if "init_utc" in out:
        out["init_date"] = out["init_utc"][:10]
    return out or None


def _as_rows(payload, n_expect):
    if payload is None:
        return None
    rows = payload if isinstance(payload, list) else [payload]
    if len(rows) < n_expect:
        return None
    return rows[:n_expect]


def _fetch_model_from(url, model, locations):
    params = {
        "latitude": ",".join(str(p["lat"]) for p in locations),
        "longitude": ",".join(str(p["lon"]) for p in locations),
        "elevation": ",".join(str(p["elev"]) for p in locations),
        "hourly": HOURLY,
        "models": model,
        "forecast_days": FORECAST_DAYS,
        "timezone": "Europe/Zurich",
        "wind_speed_unit": "kmh",
    }
    payload, err = get_json(url, params, f"forecast:{model}")
    rows = _as_rows(payload, len(locations))
    if rows and all(isinstance(row, dict) and row.get("hourly") for row in rows):
        return rows, None

    if err and "Daily API request limit" in err:
        return None, err

    log(f"WARN {model}: batch fetch incomplete ({err or 'short payload'}); retrying per location")
    out = []
    errors = []
    for loc in locations:
        one = dict(params)
        one["latitude"] = str(loc["lat"])
        one["longitude"] = str(loc["lon"])
        one["elevation"] = str(loc["elev"])
        payload, err = get_json(url, one, f"forecast:{model}:{loc['id']}")
        row = None
        if isinstance(payload, list) and payload:
            row = payload[0]
        elif isinstance(payload, dict):
            row = payload
        if isinstance(row, dict) and row.get("hourly"):
            out.append(row)
        else:
            out.append(None)
            errors.append(f"{loc['id']}: {err or 'empty hourly'}")
        if err and "Daily API request limit" in err:
            return (out if any(x is not None for x in out) else None), err
    if any(row is not None for row in out):
        return out, ("; ".join(errors) if errors else None)
    return None, err or "; ".join(errors) or "no data"


def fetch_model(model, locations):
    last_err = None
    for url in (API,) + API_FALLBACKS:
        rows, err = _fetch_model_from(url, model, locations)
        if rows:
            if url != API:
                log(f"WARN {model}: primary forecast host unavailable; used {url}")
            return rows, err, url
        last_err = err
        log(f"WARN {model}: {url} failed ({err})")
    return None, last_err, None


def lead_rows(run_date, model, location, hourly, init_date):
    times = hourly.get("time") or []
    by_date = {}
    for i, stamp in enumerate(times):
        day = str(stamp)[:10]
        by_date.setdefault(day, []).append(i)

    rows = []
    for lead_day in range(1, FORECAST_DAYS + 1):
        day = (run_date + dt.timedelta(days=lead_day - 1)).isoformat()
        idxs = by_date.get(day) or []
        series = {"time": [times[i] for i in idxs]}
        any_value = False
        for var in HOURLY_VARS:
            arr = hourly.get(var)
            values = []
            for i in idxs:
                raw = None if not arr or i >= len(arr) else arr[i]
                val = _round(var, raw)
                if val is not None:
                    any_value = True
                values.append(val)
            series[var] = values
        rows.append({
            "init_date": init_date,
            "model": model,
            "location": location["id"],
            "lead_day": lead_day,
            "date": day,
            "n_hours": len(idxs),
            "has_values": any_value,
            "hourly": series,
        })
    return rows


def build_snapshot(run_date, fail_models=None):
    locations = archive_locations()
    models = archive_models()
    fail_models = set(fail_models or [])
    fail_all = "all" in fail_models
    fetched_at = dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat()
    snapshot = {
        "schema": "ext_forecasts_v1",
        "run_date": run_date.isoformat(),
        "fetched_at_utc": fetched_at,
        "timezone": "Europe/Zurich",
        "forecast_days": FORECAST_DAYS,
        "hourly_vars": list(HOURLY_VARS),
        "units": {
            "temperature_2m": "°C",
            "precipitation": "mm",
            "snowfall": "cm",
            "wind_speed_10m": "km/h",
        },
        "attribution": ATTRIBUTION,
        "source_api": API,
        "locations": locations,
        "models": {},
        "failures": [],
        "rows": [],
    }

    for model in models:
        meta = fetch_meta(model) or {}
        init_date = meta.get("init_date") or run_date.isoformat()
        try:
            init_day = dt.date.fromisoformat(init_date)
        except ValueError:
            init_day = run_date
        # Ignore retired/stale metadata folders; keep the archive keyed on a current run.
        if abs((run_date - init_day).days) > 2:
            log(f"WARN meta {model}: stale init_date {init_date}; using run_date")
            meta = dict(meta)
            meta["stale_init_date"] = init_date
            init_date = run_date.isoformat()
            meta["init_date"] = init_date
        snapshot["models"][model] = meta or {"init_date": init_date, "meta": "unavailable"}
        if fail_all or model in fail_models:
            err = "forced failure for local/testing skip"
            snapshot["failures"].append({"model": model, "error": err})
            log(f"SKIP model {model}: {err}")
            continue
        rows, err, source = fetch_model(model, locations)
        if source:
            snapshot["models"][model]["source_api"] = source
            if source != API:
                snapshot["source_api"] = source
        if not rows:
            snapshot["failures"].append({"model": model, "error": err or "fetch failed"})
            log(f"SKIP model {model}: {err or 'fetch failed'}")
            continue
        if err:
            snapshot["failures"].append({"model": model, "error": err, "partial": True})
            log(f"WARN model {model} partial: {err}")
        kept = 0
        for loc, payload in zip(locations, rows):
            if not payload:
                snapshot["failures"].append({
                    "model": model,
                    "location": loc["id"],
                    "error": "location fetch failed",
                })
                log(f"SKIP {model} {loc['id']}: location fetch failed")
                continue
            hourly = payload.get("hourly") or {}
            if "snowfall" not in hourly:
                log(f"WARN {model} {loc['id']}: snowfall missing; storing nulls")
            snapshot["rows"].extend(lead_rows(run_date, model, loc, hourly, init_date))
            kept += 1
        log(f"OK {model}: {kept}/{len(locations)} locations, init {init_date}")
        time.sleep(0.4)

    snapshot["n_rows"] = len(snapshot["rows"])
    snapshot["n_nonempty_rows"] = nonempty_rows(snapshot)
    snapshot["n_failures"] = len(snapshot["failures"])
    snapshot["partial"] = bool(snapshot["failures"]) and snapshot["n_rows"] > 0
    return snapshot


def write_snapshot(snapshot, path):
    raw = json.dumps(snapshot, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    tmp = path.with_suffix(".json.gz.tmp")
    with gzip.open(tmp, "wb", compresslevel=9) as fh:
        fh.write(raw)
    tmp.replace(path)
    return len(raw), path.stat().st_size


def write_keeping_better(snapshot, out_dir):
    """Write snapshot unless an existing day file has more non-empty rows."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{snapshot['run_date']}.json.gz"
    new_n = snapshot["n_nonempty_rows"]
    kept_existing = False
    existing_n = None
    if path.exists():
        try:
            existing = load_snapshot(path)
            existing_n = nonempty_rows(existing)
        except Exception as exc:
            log(f"WARN could not read existing {path}: {exc}")
            existing = None
        if existing is not None and new_n < existing_n:
            log(f"KEEP existing {path}: nonempty {existing_n} > new {new_n}")
            kept_existing = True
            return path, True, existing_n, path.stat().st_size, 0
    raw_n, gz_n = write_snapshot(snapshot, path)
    return path, kept_existing, new_n, gz_n, raw_n


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                   help="Directory for YYYY-MM-DD.json.gz (created if missing)")
    p.add_argument("--date", default="",
                   help="UTC run date YYYY-MM-DD. Empty uses today in UTC.")
    p.add_argument("--fail-models", default="",
                   help="Comma-separated model ids to skip, or 'all'. Used to test partial/total failure.")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.date:
        run_date = dt.date.fromisoformat(args.date)
    else:
        run_date = dt.datetime.now(dt.UTC).date()
    fail_models = [m.strip() for m in args.fail_models.split(",") if m.strip()]

    log(f"archive run_date={run_date.isoformat()} out={args.out_dir}")
    snapshot = build_snapshot(run_date, fail_models=fail_models)
    path = args.out_dir / f"{run_date.isoformat()}.json.gz"
    kept = False
    stored_n = 0
    gz_n = 0
    raw_n = 0
    if snapshot["n_nonempty_rows"] == 0:
        if path.exists():
            kept = True
            stored_n = nonempty_rows(load_snapshot(path))
            gz_n = path.stat().st_size
            log(f"KEEP existing {path}: total failure, nonempty {stored_n}")
        else:
            log("ERROR: no forecast rows stored and no existing day file")
    else:
        path, kept, stored_n, gz_n, raw_n = write_keeping_better(snapshot, args.out_dir)
        log(f"{'kept' if kept else 'wrote'} {path} rows={snapshot['n_rows']} "
            f"nonempty={snapshot['n_nonempty_rows']} stored_nonempty={stored_n} "
            f"failures={snapshot['n_failures']} json_bytes={raw_n} gzip_bytes={gz_n}")
    print(json.dumps({
        "path": str(path) if path.exists() else None,
        "run_date": snapshot["run_date"],
        "rows": snapshot["n_rows"],
        "nonempty_rows": snapshot["n_nonempty_rows"],
        "stored_nonempty_rows": stored_n,
        "kept_existing": kept,
        "partial": snapshot["partial"],
        "failures": snapshot["failures"],
        "json_bytes": raw_n,
        "gzip_bytes": gz_n,
    }, ensure_ascii=False))
    if snapshot["n_rows"] == 0 or snapshot["n_nonempty_rows"] == 0:
        log("ERROR: no forecast rows stored")
        return EXIT_TOTAL
    if snapshot["partial"] or snapshot["failures"]:
        log("WARN: partial archive run")
        return EXIT_PARTIAL
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
