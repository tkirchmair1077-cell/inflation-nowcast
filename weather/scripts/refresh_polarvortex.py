#!/usr/bin/env python3
"""Daily polar-vortex refresh for weather/ section 5.

Zero-token, no API keys, no LLM. Writes weather/data/polarvortex.json from:

  * NASA Ozone Watch ASCII (MERRA-2, GEOS FP after the MERRA-2 lag):
      U at 10 hPa, 60°N, with min / 10–90 % / mean / max climatology
      T at 10 hPa, 60–90°N polar cap, same climatology columns
  * NCEP GFS 1.00° via NOMADS GRIB filter, AWS Open Data as fallback:
      analysis fill after the last NASA analysis day, plus a 16-day forecast
      of zonal-mean U at 60°N / 10 hPa and polar-cap T

If NASA fails, or if GFS fails while a previous file exists, the last good
JSON stays in place and is marked stale. A first run without GFS may write a
NASA-only file, with the forecast labelled GEOS-FP.
The German status line is produced only from the numeric rules below.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
import traceback
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT_JSON = DATA / "polarvortex.json"
TZ = ZoneInfo("Europe/Zurich")
UTC = dt.timezone.utc
UA = {"User-Agent": "personal-alpine-weather-page/1.0 (non-commercial; polar vortex monitor)"}
TIMEOUT = 45
MISSING = -9999.0
NASA_U = "https://ozonewatch.gsfc.nasa.gov/meteorology/figures/merra2/wind/u60n_10_{season}_merra2.txt"
NASA_T = "https://ozonewatch.gsfc.nasa.gov/meteorology/figures/merra2/temperature/t60_90n_10_{season}_merra2.txt"
NOMADS = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_1p00.pl"
AWS = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
FORECAST_HOURS = tuple(range(0, 385, 24))  # 0..16 days
CHART_START_MD = (11, 1)  # 1 November of the NH winter
WEAK_MS = 15.0
STALE_AFTER_H = 36
SSW_RULE_DE = (
    "SSW nach Charlton & Polvani (2007): U10 auf 60°N unter 0 m/s von November bis März, "
    "Ereignisse mindestens 20 aufeinanderfolgende Westwindtage auseinander, keine finale Erwärmung "
    "(Westwind muss mindestens 10 Tage vor dem 30. April zurückkehren); fehlt diese Rückkehr noch, heißt das Ereignis vorläufig."
)


def log(msg: str) -> None:
    print(msg, flush=True)


def now_local() -> dt.datetime:
    return dt.datetime.now(TZ)


def iso_local(ts: dt.datetime) -> str:
    return ts.astimezone(TZ).isoformat(timespec="minutes")


def season_year(today: dt.date) -> int:
    return today.year if today.month >= 7 else today.year - 1


def de_num(x: float | None, digits: int = 1) -> str:
    if x is None or not np.isfinite(x):
        return "–"
    s = f"{x:.{digits}f}".replace(".", ",")
    return s.replace("-", "−")


def de_date(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{int(d):02d}.{int(m):02d}.{y}"


def source_label(source: str | None) -> str:
    return {
        "nasa": "NASA-Analyse",
        "gfs": "GFS-Lückenfüllung",
        "gfs-forecast": "GFS-Prognose",
        "nasa-geosfp": "GEOS-FP-Prognose",
    }.get(source or "", source or "unbekannt")


def get(url: str, **kwargs) -> requests.Response:
    last = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=TIMEOUT, **kwargs)
            if r.status_code == 200 and r.content:
                return r
            last = RuntimeError(f"HTTP {r.status_code} for {url}")
            if r.status_code in (400, 404):
                break
        except Exception as e:
            last = e
        time.sleep(2 + attempt * 3)
    raise RuntimeError(str(last))


def parse_nasa(text: str) -> dict:
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    meta = {}
    header_i = None
    for i, ln in enumerate(lines):
        if ln.lower().startswith("date"):
            header_i = i
            break
        if ":" in ln:
            k, v = ln.split(":", 1)
            meta[k.strip().lower()] = v.strip()
    if header_i is None:
        raise RuntimeError("NASA file has no Date header")
    rows = []
    for ln in lines[header_i + 1 :]:
        parts = ln.split()
        if len(parts) < 9:
            continue
        date = parts[0]
        data = float(parts[1])
        rec = {
            "date": date,
            "value": None if data == MISSING else round(data, 2),
            "min": round(float(parts[2]), 2),
            "p10": round(float(parts[3]), 2),
            "p30": round(float(parts[4]), 2),
            "mean": round(float(parts[5]), 2),
            "p70": round(float(parts[6]), 2),
            "p90": round(float(parts[7]), 2),
            "max": round(float(parts[8]), 2),
            "fcst_h": int(float(parts[9])) if len(parts) > 9 else 0,
        }
        rows.append(rec)
    if not rows:
        raise RuntimeError("NASA file has no rows")
    return {"meta": meta, "rows": rows}


def fetch_nasa(season: int) -> tuple[dict, dict, str, str]:
    if os.environ.get("PV_FORCE_NASA_FAIL") == "1":
        raise RuntimeError("forced NASA failure")
    u_url = NASA_U.format(season=season)
    t_url = NASA_T.format(season=season)
    u = parse_nasa(get(u_url).text)
    t = parse_nasa(get(t_url).text)
    return u, t, u_url, t_url


def decode_gfs(blob: bytes) -> dict:
    import eccodes
    import tempfile

    out = {}
    with tempfile.NamedTemporaryFile(suffix=".grib2") as tmp:
        tmp.write(blob)
        tmp.flush()
        with open(tmp.name, "rb") as fh:
            while True:
                gid = eccodes.codes_grib_new_from_file(fh)
                if gid is None:
                    break
                try:
                    short = eccodes.codes_get(gid, "shortName")
                    level = int(eccodes.codes_get(gid, "level"))
                    if level != 10 or short not in ("u", "t", "u10", "t10"):
                        if not (level == 10 and short in ("u", "t")):
                            continue
                    ni = int(eccodes.codes_get(gid, "Ni"))
                    nj = int(eccodes.codes_get(gid, "Nj"))
                    lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
                    dj = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
                    vals = np.asarray(eccodes.codes_get_values(gid), dtype=float).reshape(nj, ni)
                    if lat1 >= 0:
                        lats = lat1 - np.arange(nj) * dj
                    else:
                        lats = lat1 + np.arange(nj) * dj
                    i60 = int(np.argmin(np.abs(lats - 60.0)))
                    if abs(lats[i60] - 60.0) > 0.6:
                        raise RuntimeError(f"no 60N row, nearest {lats[i60]}")
                    zonal = float(np.mean(vals[i60]))
                    cap = lats >= 60.0 - 1e-6
                    ww = np.cos(np.deg2rad(lats[cap]))[:, None]
                    cap_mean = float((vals[cap] * ww).sum() / (ww.sum() * ni))
                    key = "u" if short.startswith("u") else "t"
                    out[key] = {"zonal60": round(zonal, 2), "cap": round(cap_mean, 2), "lat60": float(lats[i60])}
                finally:
                    eccodes.codes_release(gid)
    if "u" not in out or "t" not in out:
        raise RuntimeError(f"GFS GRIB missing u/t at 10 hPa: {sorted(out)}")
    return out


def nomads_url(day: dt.date, hour: int, fhr: int) -> str:
    ymd = day.strftime("%Y%m%d")
    return (
        f"{NOMADS}?file=gfs.t{hour:02d}z.pgrb2.1p00.f{fhr:03d}"
        f"&lev_10_mb=on&var_UGRD=on&var_TMP=on&dir=%2Fgfs.{ymd}%2F{hour:02d}%2Fatmos"
    )


def aws_idx_url(day: dt.date, hour: int, fhr: int) -> str:
    ymd = day.strftime("%Y%m%d")
    return f"{AWS}/gfs.{ymd}/{hour:02d}/atmos/gfs.t{hour:02d}z.pgrb2.1p00.f{fhr:03d}"


def fetch_aws_subset(day: dt.date, hour: int, fhr: int) -> bytes:
    base = aws_idx_url(day, hour, fhr)
    idx = get(base + ".idx").text.splitlines()
    parsed = []
    for ln in idx:
        parts = ln.split(":")
        if len(parts) < 6:
            continue
        parsed.append((int(parts[1]), parts[3], parts[4]))
    ranges = []
    for i, (start, var, lev) in enumerate(parsed):
        if lev == "10 mb" and var in ("UGRD", "TMP"):
            end = parsed[i + 1][0] - 1 if i + 1 < len(parsed) else ""
            ranges.append((start, end, var))
    if len(ranges) < 2:
        raise RuntimeError("AWS idx missing UGRD/TMP 10 mb")
    chunks = []
    for start, end, var in ranges:
        headers = dict(UA)
        headers["Range"] = f"bytes={start}-{end}"
        r = requests.get(base, headers=headers, timeout=TIMEOUT)
        if r.status_code not in (200, 206) or not r.content.startswith(b"GRIB"):
            raise RuntimeError(f"AWS range failed {var} HTTP {r.status_code}")
        chunks.append(r.content)
    return b"".join(chunks)


def fetch_gfs_field(day: dt.date, hour: int, fhr: int) -> dict:
    if os.environ.get("PV_FORCE_GFS_FAIL") == "1":
        raise RuntimeError("forced GFS failure")
    errors = []
    try:
        r = get(nomads_url(day, hour, fhr))
        if r.content.startswith(b"GRIB"):
            decoded = decode_gfs(r.content)
            decoded["mirror"] = "nomads"
            time.sleep(10)  # NOMADS asks for a pause between filter requests
            return decoded
        errors.append("NOMADS returned non-GRIB")
    except Exception as e:
        errors.append(f"NOMADS: {e}")
    try:
        blob = fetch_aws_subset(day, hour, fhr)
        decoded = decode_gfs(blob)
        decoded["mirror"] = "aws"
        return decoded
    except Exception as e:
        errors.append(f"AWS: {e}")
    raise RuntimeError("; ".join(errors))


def latest_gfs_cycle(now_utc: dt.datetime) -> tuple[dt.date, int]:
    if os.environ.get("PV_FORCE_GFS_FAIL") == "1":
        raise RuntimeError("forced GFS failure")
    candidates = []
    t = now_utc.replace(minute=0, second=0, microsecond=0)
    for back in range(0, 8):
        hh = (t.hour // 6) * 6
        cycle = t.replace(hour=hh) - dt.timedelta(hours=6 * back)
        cycle = cycle.replace(hour=(cycle.hour // 6) * 6)
        candidates.append((cycle.date(), cycle.hour))
    seen = set()
    ordered = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    last_err = None
    for day, hour in ordered:
        try:
            fetch_gfs_field(day, hour, 0)
            return day, hour
        except Exception as e:
            last_err = e
            log(f"GFS cycle {day} {hour:02d}Z not usable: {e}")
    raise RuntimeError(f"no GFS cycle available: {last_err}")


def previous_payload():
    if not OUT_JSON.is_file():
        return None
    try:
        return json.loads(OUT_JSON.read_text(encoding="utf-8"))
    except Exception:
        return None


def chart_start(season: int) -> dt.date:
    return dt.date(season, CHART_START_MD[0], CHART_START_MD[1])


def classify(u: float, clim_mean: float) -> str:
    if u < 0:
        return "ssw"
    if u < WEAK_MS:
        return "schwach"
    if u >= clim_mean:
        return "stark"
    return "normal"


def _consecutive_run(values: list[float | None], start: int, pred, need: int) -> int | None:
    """Return the index of the last day of a run of `need` days matching pred, else None."""
    run = 0
    for i in range(start, len(values)):
        u = values[i]
        if u is None or not pred(u):
            run = 0
            continue
        run += 1
        if run >= need:
            return i
    return None


def detect_ssw_events(analysis: list[dict], season: int, today: dt.date) -> list[dict]:
    """Charlton & Polvani 2007 major SSW dates from the analysis series."""
    by_date = {r["date"]: r for r in analysis if r.get("u") is not None}
    start = dt.date(season, 11, 1)
    end = dt.date(season + 1, 3, 31)
    april30 = dt.date(season + 1, 4, 30)
    # Walk day by day so missing dates break consecutive counts.
    days = []
    d = start
    last_needed = max(today, end)
    while d <= last_needed:
        rec = by_date.get(d.isoformat())
        days.append({"date": d, "u": None if rec is None else rec["u"]})
        d += dt.timedelta(days=1)
    values = [row["u"] for row in days]

    events = []
    i = 0
    last_central = None
    while i < len(days):
        day = days[i]["date"]
        u = days[i]["u"]
        if day < start or day > end or u is None or u >= 0:
            i += 1
            continue
        prev_u = days[i - 1]["u"] if i else None
        # Central date is the first easterly day of a reversal.
        if prev_u is not None and prev_u < 0:
            i += 1
            continue
        if last_central is not None:
            # Need 20 consecutive westerly days between events.
            w_end = _consecutive_run(values, last_central + 1, lambda x: x >= 0, 20)
            if w_end is None or w_end >= i:
                i += 1
                continue
        # Final-warming check: 10 consecutive westerly days ending on or before 30 April.
        ret_end = _consecutive_run(values, i + 1, lambda x: x >= 0, 10)
        confirmed = False
        provisional = False
        if ret_end is not None and days[ret_end]["date"] <= april30:
            confirmed = True
        elif today <= april30:
            provisional = True
        else:
            # Season past 30 April and no qualifying return: final warming, discard.
            i += 1
            continue
        events.append({
            "date": day.isoformat(),
            "u": u,
            "provisional": provisional and not confirmed,
            "label_de": "vorläufig" if (provisional and not confirmed) else "bestätigt",
        })
        last_central = i
        i += 1
    return events


def latest_ssw(events: list[dict]) -> dict | None:
    return events[-1] if events else None


def build_status(
    analysis_day: dict,
    ssw: dict | None,
    forecast: list[dict],
    forecast_label: str | None,
    stale: bool,
    data_date: str,
    gfs_data_date: str | None = None,
) -> str:
    u = analysis_day["u"]
    mean = analysis_day["mean"]
    date = analysis_day["date"]
    src = source_label(analysis_day.get("source"))
    kind = classify(u, mean)
    bits = []
    if kind == "ssw":
        bits.append(
            f"Polarwirbel: SSW. Am {de_date(date)} liegt U10 auf 60°N bei {de_num(u)} m/s "
            f"(unter 0 m/s, Analyse, {src})."
        )
    else:
        bits.append(
            f"Polarwirbel {kind}: U10 60°N am {de_date(date)} {de_num(u)} m/s "
            f"(Analyse, {src}), Klimamittel {de_num(mean)} m/s."
        )
        if ssw:
            tag = "vorläufige SSW" if ssw.get("provisional") else "SSW"
            bits.append(f" {tag} in diesem Winter am {de_date(ssw['date'])} (U10 {de_num(ssw['u'])} m/s).")
    label = forecast_label or "Prognose"
    fcst_ssw = next((f for f in forecast if f["u"] is not None and f["u"] < 0), None)
    if fcst_ssw:
        bits.append(
            f" {label}: SSW am {de_date(fcst_ssw['date'])} (U10 {de_num(fcst_ssw['u'])} m/s)."
        )
    elif forecast:
        bits.append(f" Keine SSW in der {label} bis {de_date(forecast[-1]['date'])}.")
    if stale:
        gfs_bit = f" Letzter guter GFS-Stand {de_date(gfs_data_date)}." if gfs_data_date else ""
        bits.append(f" Datenstand {de_date(data_date)}; letzter erfolgreicher Abruf.{gfs_bit}")
    return "".join(bits).replace("  ", " ").strip()


def clim_lookup(rows: list[dict]) -> dict:
    return {r["date"]: r for r in rows}


def gfs_data_date_of(payload: dict | None) -> str | None:
    if not payload:
        return None
    if payload.get("gfs_data_date"):
        return payload["gfs_data_date"]
    dates = []
    for row in payload.get("analysis") or []:
        if row.get("source") == "gfs":
            dates.append(row["date"])
    for row in payload.get("forecast") or []:
        if row.get("source") in ("gfs", "gfs-forecast"):
            dates.append(row["date"])
    return max(dates) if dates else None


def refresh() -> dict:
    generated = now_local()
    today = generated.date()
    season = season_year(today)
    prev = previous_payload()
    nasa_u, nasa_t, u_url, t_url = fetch_nasa(season)
    u_by = clim_lookup(nasa_u["rows"])
    t_by = clim_lookup(nasa_t["rows"])

    nasa_analysis = [r for r in nasa_u["rows"] if r["value"] is not None and r["fcst_h"] == 0]
    if not nasa_analysis:
        raise RuntimeError("NASA U10 has no analysis rows")
    last_nasa = nasa_analysis[-1]["date"]
    log(f"NASA analysis through {last_nasa}; source note: {nasa_u['meta'].get('source')}")

    gfs_ok = False
    gfs_cycle = None
    gfs_mirror = None
    gfs_fields = {}
    gfs_error = None
    try:
        day, hour = latest_gfs_cycle(dt.datetime.now(UTC))
        gfs_cycle = f"{day.isoformat()}T{hour:02d}:00Z"
        log(f"GFS cycle {gfs_cycle}")
        for fhr in FORECAST_HOURS:
            try:
                field = fetch_gfs_field(day, hour, fhr)
                valid = dt.datetime(day.year, day.month, day.day, hour, tzinfo=UTC) + dt.timedelta(hours=fhr)
                gfs_fields[fhr] = {"valid": valid, "field": field}
                gfs_mirror = field.get("mirror")
                log(f"  f{fhr:03d} U60={field['u']['zonal60']} Tcap={field['t']['cap']} via {field.get('mirror')}")
            except Exception as e:
                log(f"  f{fhr:03d} failed: {e}")
        if 0 in gfs_fields and any(h in gfs_fields for h in FORECAST_HOURS if h > 0):
            gfs_ok = True
        else:
            gfs_error = "GFS cycle incomplete"
    except Exception as e:
        gfs_error = str(e)
        log(f"GFS unavailable: {e}")

    if not gfs_ok and prev and prev.get("analysis"):
        raise RuntimeError(f"GFS unavailable, keeping last good file: {gfs_error}")

    start = chart_start(season)
    analysis = []
    for r in nasa_u["rows"]:
        d = dt.date.fromisoformat(r["date"])
        if d < start or r["value"] is None or r["fcst_h"] != 0:
            continue
        trow = t_by.get(r["date"], {})
        analysis.append({
            "date": r["date"],
            "u": r["value"],
            "t": trow.get("value"),
            "mean": r["mean"],
            "min": r["min"],
            "max": r["max"],
            "p10": r["p10"],
            "p90": r["p90"],
            "t_mean": trow.get("mean"),
            "t_min": trow.get("min"),
            "t_max": trow.get("max"),
            "t_p10": trow.get("p10"),
            "t_p90": trow.get("p90"),
            "source": "nasa",
            "source_de": "NASA-Analyse",
        })

    last_nasa_d = dt.date.fromisoformat(last_nasa)
    fill_day = last_nasa_d + dt.timedelta(days=1)
    if gfs_ok:
        while fill_day <= today:
            try:
                field = fetch_gfs_field(fill_day, 0, 0)
                clim = u_by.get(fill_day.isoformat())
                tclim = t_by.get(fill_day.isoformat(), {})
                if clim is None:
                    raise RuntimeError("no NASA climatology for fill day")
                analysis.append({
                    "date": fill_day.isoformat(),
                    "u": field["u"]["zonal60"],
                    "t": field["t"]["cap"],
                    "mean": clim["mean"],
                    "min": clim["min"],
                    "max": clim["max"],
                    "p10": clim["p10"],
                    "p90": clim["p90"],
                    "t_mean": tclim.get("mean"),
                    "t_min": tclim.get("min"),
                    "t_max": tclim.get("max"),
                    "t_p10": tclim.get("p10"),
                    "t_p90": tclim.get("p90"),
                    "source": "gfs",
                    "source_de": "GFS-Lückenfüllung",
                })
                log(f"filled {fill_day} from GFS analysis U={field['u']['zonal60']}")
            except Exception as e:
                log(f"GFS fill {fill_day} failed: {e}")
                if prev and prev.get("analysis"):
                    raise RuntimeError(f"GFS gap-fill failed, keeping last good file: {e}")
                break
            fill_day += dt.timedelta(days=1)

    if not analysis:
        raise RuntimeError("no analysis points")

    forecast = []
    forecast_label = None
    if gfs_ok:
        last_analysis = analysis[-1]["date"]
        for fhr, item in sorted(gfs_fields.items()):
            if fhr == 0:
                continue
            valid = item["valid"].date()
            if valid.isoformat() <= last_analysis:
                continue
            clim = u_by.get(valid.isoformat())
            tclim = t_by.get(valid.isoformat(), {})
            forecast.append({
                "date": valid.isoformat(),
                "u": item["field"]["u"]["zonal60"],
                "t": item["field"]["t"]["cap"],
                "mean": None if clim is None else clim["mean"],
                "min": None if clim is None else clim["min"],
                "max": None if clim is None else clim["max"],
                "p10": None if clim is None else clim["p10"],
                "p90": None if clim is None else clim["p90"],
                "t_mean": tclim.get("mean"),
                "t_min": tclim.get("min"),
                "t_max": tclim.get("max"),
                "source": "gfs-forecast",
                "source_de": "GFS-Prognose",
                "fhr": fhr,
            })
        forecast_label = "GFS-Prognose"
        forecast = forecast[:16]
    else:
        last_analysis = analysis[-1]["date"]
        for r in nasa_u["rows"]:
            if r["value"] is None or r["fcst_h"] <= 0:
                continue
            if r["date"] <= last_analysis:
                continue
            trow = t_by.get(r["date"], {})
            forecast.append({
                "date": r["date"],
                "u": r["value"],
                "t": trow.get("value"),
                "mean": r["mean"],
                "min": r["min"],
                "max": r["max"],
                "p10": r["p10"],
                "p90": r["p90"],
                "t_mean": trow.get("mean"),
                "t_min": trow.get("min"),
                "t_max": trow.get("max"),
                "source": "nasa-geosfp",
                "source_de": "GEOS-FP-Prognose",
                "fhr": r["fcst_h"],
            })
        forecast_label = "GEOS-FP-Prognose"
        forecast = forecast[:16]

    latest = analysis[-1]
    events = detect_ssw_events(analysis, season, today)
    ssw = latest_ssw(events)
    data_date = latest["date"]
    gfs_dates = [r["date"] for r in analysis if r["source"] == "gfs"] + [r["date"] for r in forecast if r["source"] == "gfs-forecast"]
    gfs_data_date = max(gfs_dates) if gfs_dates else None
    status = build_status(latest, ssw, forecast, forecast_label, stale=False, data_date=data_date)
    kind = classify(latest["u"], latest["mean"])
    kind_de = {"ssw": "SSW", "stark": "Stark", "normal": "Normal", "schwach": "Schwach"}[kind]

    subtitle = f"Täglich aktualisiert · Analyse ({source_label(latest['source'])}) {de_date(data_date)}"
    if forecast:
        subtitle += f" · {forecast_label} bis {de_date(forecast[-1]['date'])}"

    payload = {
        "generated_at": iso_local(generated),
        "stale": False,
        "stale_after_h": STALE_AFTER_H,
        "season": f"{season}/{season+1}",
        "analysis_date": data_date,
        "data_date": data_date,
        "gfs_data_date": gfs_data_date,
        "nasa_analysis_through": last_nasa,
        "nasa_source_note": nasa_u["meta"].get("source"),
        "nasa_climatology": nasa_u["meta"].get("climatology"),
        "gfs_cycle": gfs_cycle,
        "gfs_mirror": gfs_mirror,
        "forecast_label": forecast_label,
        "status_de": status,
        "subtitle_de": subtitle,
        "state": kind,
        "state_de": kind_de,
        "latest": {
            "date": latest["date"],
            "u": latest["u"],
            "mean": latest["mean"],
            "t": latest["t"],
            "t_mean": latest["t_mean"],
            "source": latest["source"],
            "source_de": source_label(latest["source"]),
        },
        "ssw": ssw,
        "ssw_events": events,
        "forecast_ssw": next(({"date": f["date"], "u": f["u"]} for f in forecast if f["u"] is not None and f["u"] < 0), None),
        "analysis": analysis,
        "forecast": forecast,
        "rules_de": (
            SSW_RULE_DE + " Sonst schwach unter 15 m/s, stark ab dem Klimamittel des Tages, sonst normal. "
            "Die Statuszeile wird nur aus diesen Regeln gebildet."
        ),
        "ssw_rule_de": SSW_RULE_DE,
        "sources": [
            {
                "name": "NASA Ozone Watch / GMAO MERRA-2 und GEOS FP",
                "licence": "NASA ESDIS: in der Regel CC0 / nicht urheberrechtlich geschützt in den USA; Namensnennung erbeten",
                "urls": [u_url, t_url],
                "role": "Analyse U10 60°N, Polkappen-Temperatur 60–90°N, Klimatologie min/max und Perzentile",
            },
            {
                "name": "NCEP GFS 1,00°",
                "licence": "US-Regierungsdaten, public domain (NOAA/NWS)",
                "urls": [
                    "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_1p00.pl",
                    "https://noaa-gfs-bdp-pds.s3.amazonaws.com/",
                ],
                "role": "Auffüllen fehlender Analysetage und 16-Tage-Prognose, zonal gemittelt (d)",
            },
        ],
        "provenance_de": (
            f"Analyse: NASA Ozone Watch (MERRA-2; aktuelle Tage GEOS FP) bis {de_date(last_nasa)}"
            + (f", danach GFS-Lückenfüllung bis {de_date(data_date)}" if data_date > last_nasa else "")
            + f". Klimatologie {str(nasa_u['meta'].get('climatology') or '').replace(' to ', ' bis ')}: Mittel, Spanne min–max und 10–90 %. "
            + (
                f"{forecast_label} aus GFS-Lauf {gfs_cycle} ({gfs_mirror}), zonal gemittelt aus dem 1°-Gitter (d). "
                if gfs_ok
                else (f"{forecast_label} aus der GEOS-FP-Spalte der NASA-Datei. " if forecast else "Keine Prognose verfügbar. ")
            )
            + "Keine übernommenen Fremdgrafiken. Quellen: NASA Ozone Watch, NOAA/NCEP GFS."
        ),
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {OUT_JSON}")
    log(status)
    return payload


def mark_stale(err: Exception, prev: dict | None) -> None:
    if not isinstance(prev, dict) or not prev.get("analysis"):
        log("no previous polarvortex.json to keep")
        return
    prev = dict(prev)
    prev["stale"] = True
    prev["stale_reason"] = str(err)[:300]
    prev["checked_at"] = iso_local(now_local())
    prev["stale_after_h"] = STALE_AFTER_H
    data_date = prev.get("data_date") or prev.get("analysis_date") or ""
    gfs_date = gfs_data_date_of(prev)
    prev["gfs_data_date"] = gfs_date
    latest = dict(prev.get("latest") or {})
    forecast = prev.get("forecast") or []
    ssw = prev.get("ssw")
    forecast_label = prev.get("forecast_label")
    if not forecast_label and forecast:
        src = forecast[0].get("source")
        forecast_label = "GEOS-FP-Prognose" if src == "nasa-geosfp" else "GFS-Prognose"
        prev["forecast_label"] = forecast_label
    if latest.get("u") is not None and latest.get("mean") is not None and latest.get("date"):
        prev["status_de"] = build_status(
            latest,
            ssw,
            forecast,
            forecast_label,
            stale=True,
            data_date=data_date,
            gfs_data_date=gfs_date,
        )
    if prev.get("subtitle_de") and "veraltet" not in prev.get("subtitle_de", ""):
        extra = f" · veraltet, letzter GFS-Stand {de_date(gfs_date)}" if gfs_date else " · veraltet"
        prev["subtitle_de"] = prev["subtitle_de"].rstrip() + extra
    if prev.get("provenance_de") and "veraltet" not in prev.get("provenance_de", ""):
        prev["provenance_de"] = prev["provenance_de"].rstrip() + " Die Daten sind veraltet; der letzte erfolgreiche Stand bleibt stehen."
    OUT_JSON.write_text(json.dumps(prev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("STALE polar vortex: " + str(err)[:300])


def main() -> int:
    prev = previous_payload()
    try:
        refresh()
        return 0
    except Exception as e:
        traceback.print_exc()
        mark_stale(e, prev)
        return 0


if __name__ == "__main__":
    sys.exit(main())
