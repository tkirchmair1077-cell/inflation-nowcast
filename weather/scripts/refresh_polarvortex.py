#!/usr/bin/env python3
"""Daily polar-vortex refresh for weather/ section 5.

Zero-token, no API keys, no LLM. Writes weather/data/polarvortex.json from:

  * NASA Ozone Watch ASCII (MERRA-2, GEOS FP after the MERRA-2 lag):
      U at 10 hPa, 60°N, with min / 10–90 % / mean / max climatology
      T at 10 hPa, 60–90°N polar cap, same climatology columns
  * NCEP GFS 1.00° via NOMADS GRIB filter, AWS Open Data as fallback:
      analysis fill after the last NASA analysis day, plus a 16-day forecast
      of zonal-mean U at 60°N / 10 hPa and polar-cap T

If a source fails, the last good JSON stays in place and is marked stale.
The German status line is produced only from the numeric rules below.
"""
from __future__ import annotations

import datetime as dt
import json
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
SSW_SEARCH_MD = (10, 1)
WEAK_MS = 15.0
STALE_AFTER_H = 36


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
                        # GFS shortName is u / t at 10 mb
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
    ranges = []
    parsed = []
    for ln in idx:
        parts = ln.split(":")
        if len(parts) < 6:
            continue
        parsed.append((int(parts[1]), parts[3], parts[4]))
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
    # GFS 0.25/1.00 is typically posted ~3.5–4 h after cycle time.
    candidates = []
    t = now_utc.replace(minute=0, second=0, microsecond=0)
    for back in range(0, 8):
        hh = (t.hour // 6) * 6
        cycle = t.replace(hour=hh) - dt.timedelta(hours=6 * back)
        # snap again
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


def ssw_start(season: int) -> dt.date:
    return dt.date(season, SSW_SEARCH_MD[0], SSW_SEARCH_MD[1])


def classify(u: float, clim_mean: float) -> str:
    if u < 0:
        return "ssw"
    if u < WEAK_MS:
        return "schwach"
    if u >= clim_mean:
        return "stark"
    return "normal"


def first_ssw(analysis: list[dict], start: dt.date) -> dict | None:
    prev = None
    for row in analysis:
        d = dt.date.fromisoformat(row["date"])
        if d < start:
            prev = row
            continue
        if row["u"] is not None and row["u"] < 0:
            # first day of a reversal; keep the first event of the winter
            return {"date": row["date"], "u": row["u"]}
        prev = row
    return None


def build_status(analysis_day: dict, ssw: dict | None, forecast: list[dict], stale: bool, data_date: str) -> str:
    u = analysis_day["u"]
    mean = analysis_day["mean"]
    date = analysis_day["date"]
    kind = classify(u, mean)
    bits = []
    if kind == "ssw":
        bits.append(
            f"Polarwirbel: SSW. Am {de_date(date)} liegt U10 auf 60°N bei {de_num(u)} m/s (unter 0 m/s)."
        )
    else:
        bits.append(
            f"Polarwirbel {kind}: U10 60°N am {de_date(date)} {de_num(u)} m/s, Klimamittel {de_num(mean)} m/s."
        )
        if ssw:
            bits.append(f" SSW in diesem Winter am {de_date(ssw['date'])} (U10 {de_num(ssw['u'])} m/s).")
    fcst_ssw = next((f for f in forecast if f["u"] is not None and f["u"] < 0), None)
    if fcst_ssw:
        bits.append(
            f" Prognose: SSW am {de_date(fcst_ssw['date'])} (U10 {de_num(fcst_ssw['u'])} m/s)."
        )
    elif forecast:
        bits.append(f" Keine SSW in der GFS-Prognose bis {de_date(forecast[-1]['date'])}.")
    if stale:
        bits.append(f" Datenstand {de_date(data_date)}; letzter erfolgreicher Abruf.")
    return "".join(bits).replace("  ", " ").strip()


def clim_lookup(rows: list[dict]) -> dict:
    return {r["date"]: r for r in rows}


def refresh() -> dict:
    generated = now_local()
    today = generated.date()
    season = season_year(today)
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
        if 0 in gfs_fields:
            gfs_ok = True
    except Exception as e:
        log(f"GFS unavailable: {e}")

    start = chart_start(season)
    analysis = []
    # NASA analysis days in the chart window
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
        })

    # Fill days after last NASA analysis with GFS 00Z analyses.
    last_nasa_d = dt.date.fromisoformat(last_nasa)
    fill_day = last_nasa_d + dt.timedelta(days=1)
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
            })
            log(f"filled {fill_day} from GFS analysis U={field['u']['zonal60']}")
        except Exception as e:
            log(f"GFS fill {fill_day} failed: {e}")
            break
        fill_day += dt.timedelta(days=1)

    if not analysis:
        raise RuntimeError("no analysis points")

    forecast = []
    forecast_label = None
    if gfs_ok:
        cycle_day = dt.date.fromisoformat(gfs_cycle[:10])
        cycle_hour = int(gfs_cycle[11:13])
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
                "source": "gfs",
                "fhr": fhr,
            })
        forecast_label = "GFS-Prognose"
        # keep ~16 days
        forecast = forecast[:16]
    else:
        # NASA GEOS FP forecast already in the ASCII file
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
                "fhr": r["fcst_h"],
            })
        forecast_label = "GEOS-FP-Prognose"
        forecast = forecast[:16]

    latest = analysis[-1]
    ssw = first_ssw(analysis, ssw_start(season))
    data_date = latest["date"]
    status = build_status(latest, ssw, forecast, stale=False, data_date=data_date)
    kind = classify(latest["u"], latest["mean"])
    kind_de = {"ssw": "SSW", "stark": "Stark", "normal": "Normal", "schwach": "Schwach"}[kind]

    subtitle = f"Täglich aktualisiert · Analyse {de_date(data_date)}"
    if forecast:
        subtitle += f" · {forecast_label} bis {de_date(forecast[-1]['date'])}"

    payload = {
        "generated_at": iso_local(generated),
        "stale": False,
        "season": f"{season}/{season+1}",
        "analysis_date": data_date,
        "data_date": data_date,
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
        },
        "ssw": ssw,
        "forecast_ssw": next(({"date": f["date"], "u": f["u"]} for f in forecast if f["u"] is not None and f["u"] < 0), None),
        "analysis": analysis,
        "forecast": forecast,
        "rules_de": (
            "SSW, sobald U10 auf 60°N unter 0 m/s liegt. "
            "Sonst schwach unter 15 m/s, stark ab dem Klimamittel des Tages, sonst normal. "
            "Die Statuszeile wird nur aus diesen Regeln gebildet."
        ),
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
            + (f", danach GFS-Analyse bis {de_date(data_date)}" if data_date > last_nasa else "")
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
    data_date = prev.get("data_date") or prev.get("analysis_date") or ""
    latest = prev.get("latest") or {}
    forecast = prev.get("forecast") or []
    ssw = prev.get("ssw")
    if latest.get("u") is not None and latest.get("mean") is not None and latest.get("date"):
        prev["status_de"] = build_status(
            {"date": latest["date"], "u": latest["u"], "mean": latest["mean"]},
            ssw,
            forecast,
            stale=True,
            data_date=data_date,
        )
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
