#!/usr/bin/env python3
"""Refresh the Section 4 Großwetterlage snapshot maps.

Zero-token. Downloads the latest ECMWF IFS open-data control run (0.25°, stream oper)
from the ECMWF portal or the AWS mirror, plots +12 h / +48 h / +96 h maps valid at
13:00 Europe/Zurich (nearest available step), and writes:

  data/globe_12.png, data/globe_48.png, data/globe_96.png
  data/globe_snap.json

Fields match the 28 Dec 2026 manual maps: 850 hPa temperature, 500 hPa geopotential
height, mean sea-level pressure. Orthographic projection, centre 50°N / 10°E.

If the fetch or plot fails, the previous PNGs stay in place and globe_snap.json is
marked stale with the previous run time. The script exits 0 in that case so the
rest of the weather refresh can still commit.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import tempfile
import traceback
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT_JSON = DATA / "globe_snap.json"
TZ = ZoneInfo("Europe/Zurich")
UTC = dt.timezone.utc
UA = {"User-Agent": "personal-alpine-weather-page/1.0 (non-commercial; ECMWF open data)"}

ROOTS = (
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
)
HORIZONS = (12, 48, 96)
FILES = {12: "globe_12.png", 48: "globe_48.png", 96: "globe_96.png"}
LECH_LAT, LECH_LON = 47.2100, 10.1419
G0 = 9.80665
STALE_AFTER_H = 30
# "im Ausschnitt" is the plotted map frame, not the whole orthographic disk.
FRAME = {
    "lat_min": 28.0,
    "lat_max": 80.0,
    "lon_min": -45.0,
    "lon_max": 70.0,
    "min_cos": 0.35,
    "centre_lat": 50.0,
    "centre_lon": 10.0,
    "label": "markierter Europa/Nordatlantik-Ausschnitt (28-80N, 45W-70E)",
}

# Coarse German place names for lows and highs inside the Europe disk.
REGIONS = (
    (70, 82, -10, 40, "im Nordpolarmeer nördlich von Skandinavien"),
    (68, 78, 30, 60, "an der Barentssee"),
    (74, 82, 55, 80, "in der Karasee östlich von Nowaja Semlja"),
    (64, 72, -5, 30, "über Nordskandinavien"),
    (58, 66, 4, 30, "über Skandinavien"),
    (54, 60, -2, 12, "über der nördlichen Nordsee"),
    (51, 56, -4, 9, "über der Nordsee"),
    (53, 59, 10, 22, "über der Ostsee"),
    (50, 62, -25, -4, "über dem Nordatlantik westlich von Irland und Schottland"),
    (45, 52, -20, -4, "über dem Ostatlantik westlich der Biskaya"),
    (36, 45, -20, -8, "über dem Ostatlantik westlich der Iberischen Halbinsel"),
    (36, 44, -10, 4, "über der Iberischen Halbinsel"),
    (35, 44, 4, 20, "über dem westlichen Mittelmeer"),
    (34, 42, 18, 32, "über dem östlichen Mittelmeer"),
    (42, 48, 6, 16, "über den Alpen"),
    (46, 52, 2, 16, "über Mitteleuropa"),
    (48, 55, 14, 28, "über Osteuropa"),
    (55, 62, 62, 70, "über Westsibirien"),
    (48, 55, 60, 70, "über Nordkasachstan"),
    (50, 62, 28, 62, "über dem Westen Russlands"),
    (40, 50, 20, 40, "über dem Schwarzen Meer und der Ukraine"),
    (30, 38, -10, 35, "über Nordafrika"),
    (55, 66, -30, -10, "über dem Nordatlantik südlich von Island"),
    (60, 68, -28, -12, "bei Island"),
    (48, 60, -40, -20, "über dem zentralen Nordatlantik"),
)


def log(msg):
    print(msg, flush=True)


def now_local():
    return dt.datetime.now(TZ)


def iso_local(ts):
    return ts.astimezone(TZ).isoformat(timespec="minutes")


def steps_for_run(hour):
    if hour in (0, 12):
        return list(range(0, 145, 3)) + list(range(150, 241, 6))
    return list(range(0, 91, 3))


def candidate_runs(now_utc):
    """Newest first: today and the previous two UTC days, 18/12/06/00."""
    out = []
    day0 = now_utc.date()
    for back in range(0, 3):
        day = day0 - dt.timedelta(days=back)
        for hour in (18, 12, 6, 0):
            init = dt.datetime(day.year, day.month, day.day, hour, tzinfo=UTC)
            if init <= now_utc + dt.timedelta(hours=1):
                out.append(init)
    return out


def url_join(root, init, step, suffix):
    stamp = init.strftime("%Y%m%d%H")
    return (f"{root}/{init:%Y%m%d}/{init:%H}z/ifs/0p25/oper/"
            f"{stamp}0000-{step}h-oper-fc.{suffix}")


def head_ok(url):
    try:
        r = requests.head(url, headers=UA, timeout=30, allow_redirects=True)
        if r.status_code == 200:
            return True
        if r.status_code in (403, 405):
            g = requests.get(url, headers=UA, timeout=30, stream=True)
            ok = g.status_code == 200
            g.close()
            return ok
        return False
    except Exception:
        return False


def find_latest_run(now_utc):
    errors = []
    for init in candidate_runs(now_utc):
        steps = steps_for_run(init.hour)
        probe = 12 if 12 in steps else steps[min(4, len(steps) - 1)]
        for root in ROOTS:
            url = url_join(root, init, probe, "index")
            if head_ok(url):
                return init, root
            errors.append(url)
    raise RuntimeError("no ECMWF IFS open-data run found; last probes: " + "; ".join(errors[-4:]))


def pick_step(init, horizon, steps):
    """Prefer the step valid nearest 13:00 Europe/Zurich around the named horizon."""
    target = init + dt.timedelta(hours=horizon)
    target_local = target.astimezone(TZ)
    best = None
    for day_shift in (-1, 0, 1, 2):
        day = (target_local + dt.timedelta(days=day_shift)).date()
        local_13 = dt.datetime(day.year, day.month, day.day, 13, 0, tzinfo=TZ)
        valid = local_13.astimezone(UTC)
        lead_h = (valid - init).total_seconds() / 3600.0
        # Snap 13:00 to the nearest available step (CEST can land between steps).
        if not steps:
            continue
        step = min(steps, key=lambda s: (abs(s - lead_h), -s))
        valid_step = init + dt.timedelta(hours=step)
        dist_target = abs((valid_step - target).total_seconds())
        dist_13 = abs((valid_step - valid).total_seconds())
        if dist_target <= 12 * 3600 and dist_13 <= 2 * 3600:
            key = (dist_target, dist_13, -step)
            if best is None or key < best[0]:
                best = (key, step)
    if best:
        return best[1]
    return min(steps, key=lambda s: (abs(s - horizon), -s))


def fetch_index(root, init, step):
    url = url_join(root, init, step, "index")
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    rows = []
    for line in r.text.splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def find_field(rows, param, level=None):
    for row in rows:
        if row.get("param") != param:
            continue
        if level is None or str(row.get("levelist")) == str(level):
            return row
    return None


def download_range(root, init, step, offset, length, dest):
    url = url_join(root, init, step, "grib2")
    headers = dict(UA)
    headers["Range"] = f"bytes={offset}-{offset + length - 1}"
    r = requests.get(url, headers=headers, timeout=120)
    if r.status_code not in (200, 206):
        raise RuntimeError(f"GRIB range HTTP {r.status_code} for {url}")
    dest.write_bytes(r.content)
    if dest.stat().st_size < max(1000, length // 4):
        raise RuntimeError(f"short GRIB download for {url}: {dest.stat().st_size} bytes")


def decode_grib(path):
    import eccodes

    with path.open("rb") as fh:
        gid = eccodes.codes_grib_new_from_file(fh)
        if gid is None:
            raise RuntimeError(f"empty GRIB {path}")
        try:
            ni = int(eccodes.codes_get(gid, "Ni"))
            nj = int(eccodes.codes_get(gid, "Nj"))
            lat1 = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lon1 = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            di = float(eccodes.codes_get(gid, "iDirectionIncrementInDegrees"))
            dj = float(eccodes.codes_get(gid, "jDirectionIncrementInDegrees"))
            j_pos = int(eccodes.codes_get(gid, "jScansPositively"))
            vals = np.array(eccodes.codes_get_values(gid), dtype=np.float64).reshape(nj, ni)
            short = eccodes.codes_get(gid, "shortName")
        finally:
            eccodes.codes_release(gid)
    lats = lat1 + np.arange(nj) * (dj if j_pos else -dj)
    lons = lon1 + np.arange(ni) * di
    lons = ((lons + 180.0) % 360.0) - 180.0
    order = np.argsort(lons)
    lons = lons[order]
    vals = vals[:, order]
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        vals = vals[::-1, :]
    return {"short": short, "lats": lats, "lons": lons, "values": vals}


def load_fields(root, init, step, tmp):
    rows = fetch_index(root, init, step)
    t_row = find_field(rows, "t", 850)
    gh_row = find_field(rows, "gh", 500)
    z_row = find_field(rows, "z", 500)
    msl_row = find_field(rows, "msl")
    if not t_row or not msl_row or not (gh_row or z_row):
        raise RuntimeError(f"missing t850/gh500/msl in index for step {step}")
    specs = [("t850", t_row), ("msl", msl_row)]
    if gh_row:
        specs.append(("gh500", gh_row))
    else:
        specs.append(("z500", z_row))
    fields = {}
    for name, row in specs:
        path = tmp / f"{name}_{step}.grib2"
        download_range(root, init, step, int(row["_offset"]), int(row["_length"]), path)
        fields[name] = decode_grib(path)
    t = fields["t850"]
    msl = fields["msl"]
    if "gh500" in fields:
        z = fields["gh500"]
        z_dam = z["values"] / 10.0
    else:
        z = fields["z500"]
        z_dam = (z["values"] / G0) / 10.0
    return {
        "lats": t["lats"],
        "lons": t["lons"],
        "t_c": t["values"] - 273.15,
        "z_dam": z_dam,
        "msl_hpa": msl["values"] / 100.0,
    }


def nearest(field, lat, lon):
    lats, lons, vals = field["lats"], field["lons"], field["values"]
    i = int(np.argmin(np.abs(lats - lat)))
    j = int(np.argmin(np.abs(lons - lon)))
    return float(vals[i, j]), float(lats[i]), float(lons[j])


def visible_mask(lats, lons):
    """Every grid point inside the map frame used for 'im Ausschnitt'."""
    lat0 = FRAME["centre_lat"]
    lon0 = FRAME["centre_lon"]
    lat = np.deg2rad(lats)[:, None]
    lon = np.deg2rad(lons)[None, :]
    lat0r, lon0r = np.deg2rad(lat0), np.deg2rad(lon0)
    cos_c = np.sin(lat0r) * np.sin(lat) + np.cos(lat0r) * np.cos(lat) * np.cos(lon - lon0r)
    in_box = (
        (lats[:, None] >= FRAME["lat_min"]) & (lats[:, None] <= FRAME["lat_max"])
        & (lons[None, :] >= FRAME["lon_min"]) & (lons[None, :] <= FRAME["lon_max"])
    )
    return (cos_c >= FRAME["min_cos"]) & in_box


def region_name(lat, lon):
    for lat0, lat1, lon0, lon1, name in REGIONS:
        if lat0 <= lat <= lat1 and lon0 <= lon <= lon1:
            return name
    ns = "nördlich" if lat >= 50 else "südlich"
    ew = "östlich" if lon >= 10 else "westlich"
    return f"{ns} und {ew} von Mitteleuropa ({lat:.0f}°N/{abs(lon):.0f}°{'E' if lon >= 0 else 'W'})"


def on_frame_boundary(lat, lon, step=0.26):
    return (
        abs(lat - FRAME["lat_min"]) <= step or abs(lat - FRAME["lat_max"]) <= step
        or abs(lon - FRAME["lon_min"]) <= step or abs(lon - FRAME["lon_max"]) <= step
    )


def stronger_outside_frame(msl, lats, lons, lat, lon, kind):
    """True when the extreme sits on the box edge and the field keeps rising or falling outside."""
    if not on_frame_boundary(lat, lon):
        return False
    i = int(np.argmin(np.abs(lats - lat)))
    j = int(np.argmin(np.abs(lons - lon)))
    inside = float(msl[i, j])
    nj, ni = msl.shape
    candidates = []
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ii = i + di
        jj = (j + dj) % ni
        if ii < 0 or ii >= nj:
            continue
        olat, olon = float(lats[ii]), float(lons[jj])
        outside = not (
            FRAME["lat_min"] <= olat <= FRAME["lat_max"]
            and FRAME["lon_min"] <= olon <= FRAME["lon_max"]
        )
        if outside:
            candidates.append(float(msl[ii, jj]))
    if not candidates:
        return False
    if kind == "high":
        return max(candidates) > inside + 0.05
    return min(candidates) < inside - 0.05


def frame_extreme(msl, lats, lons, vis, kind):
    """Strongest low or high: extreme MSLP on every grid point inside the map frame."""
    masked = np.where(vis, msl, np.nan)
    if not np.isfinite(masked).any():
        raise RuntimeError("map frame contains no MSLP points")
    idx = np.nanargmin(masked) if kind == "low" else np.nanargmax(masked)
    i, j = np.unravel_index(int(idx), msl.shape)
    return float(msl[i, j]), float(lats[i]), float(lons[j])


def extrema(msl, lats, lons, vis, kind, window=10, limit=4):
    """Local min (low) or max (high) on every frame grid point, strongest first."""
    fill = 1e9 if kind == "low" else -1e9
    work = np.where(vis, msl, fill)
    nj, ni = work.shape
    rows = np.where(vis.any(axis=1))[0]
    cols = np.where(vis.any(axis=0))[0]
    found = []
    if rows.size and cols.size:
        i0, i1 = int(rows[0]), int(rows[-1])
        for i in range(max(window, i0), min(nj - window, i1 + 1)):
            for j in cols:
                if not vis[i, j]:
                    continue
                jj = [(int(j) + d) % ni for d in range(-window, window + 1)]
                patch = work[i - window:i + window + 1][:, jj]
                v = work[i, j]
                if kind == "low" and v <= np.min(patch) + 1e-6:
                    found.append((float(v), float(lats[i]), float(lons[j])))
                elif kind == "high" and v >= np.max(patch) - 1e-6:
                    found.append((float(v), float(lats[i]), float(lons[j])))
    found.sort(key=lambda x: x[0] if kind == "low" else -x[0])
    kept = []
    # The reported strongest centre is the absolute extreme in the frame.
    kept.append(frame_extreme(msl, lats, lons, vis, kind))
    for item in found:
        if all(abs(item[1] - k[1]) > 6 or abs(((item[2] - k[2] + 180) % 360) - 180) > 8 for k in kept):
            kept.append(item)
        if len(kept) >= limit:
            break
    return kept


def fmt_signed(v, digits=1):
    return f"{v:+.{digits}f}".replace(".", ",")


def fmt_num(v, digits=0):
    if digits == 0:
        return str(int(round(v)))
    return f"{v:.{digits}f}".replace(".", ",")


def wd_de(day):
    names = ["Mo", "Di", "Mi", "Do", "Fr", "Sa", "So"]
    return names[day.weekday()]


def relative_label(valid_local, today):
    d = valid_local.date()
    stamp = f"{wd_de(d)} {d:%d.%m.}"
    if d == today:
        return "Heute " + stamp, "heute"
    if d == today + dt.timedelta(days=1):
        return "Morgen " + stamp, "morgen"
    return stamp, "weekday"


def edge_note(flag):
    return " (am Rand des Ausschnitts; ausserhalb noch stärker)" if flag else ""


def build_text(horizon, valid_local, today, t850, msl, low, high, low_edge=False, high_edge=False):
    d = valid_local.date()
    hm = valid_local.strftime("%H:%M")
    if d == today:
        when = f"Heute um {hm} MEZ"
    elif d == today + dt.timedelta(days=1):
        when = f"Morgen um {hm} MEZ"
    else:
        when = f"Am {wd_de(d)} {d:%d.%m.} um {hm} MEZ"
    low_p, low_lat, low_lon = low
    high_p, high_lat, high_lon = high
    return (
        f"{when} liegt über Lech in 850 hPa {fmt_signed(t850)} °C (d), "
        f"bei Bodendruck {fmt_num(msl)} hPa (d). "
        f"Das kräftigste Tief im markierten Europa/Nordatlantik-Ausschnitt (28-80N, 45W-70E) "
        f"({fmt_num(low_p, 1)} hPa, d) liegt {region_name(low_lat, low_lon)}{edge_note(low_edge)}; "
        f"das kräftigste Hoch ({fmt_num(high_p, 1)} hPa, d) liegt {region_name(high_lat, high_lon)}{edge_note(high_edge)}."
    )


def parse_run_init(value):
    if not value:
        return None
    text = str(value).replace("Z", "+00:00")
    try:
        ts = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC)


def run_age_hours(init, now_utc=None):
    now_utc = now_utc or dt.datetime.now(UTC)
    return (now_utc - init).total_seconds() / 3600.0


def apply_age_stale(payload, now_utc=None):
    """Mark stale when the run init is older than STALE_AFTER_H, even if the fetch worked."""
    now_utc = now_utc or dt.datetime.now(UTC)
    init = parse_run_init(payload.get("run_init_utc"))
    if init is None:
        payload["stale"] = True
        payload["stale_reason"] = "Laufzeit fehlt"
        return payload
    age_h = run_age_hours(init, now_utc)
    payload["run_age_h"] = round(age_h, 1)
    if age_h > STALE_AFTER_H:
        payload["stale"] = True
        payload["stale_reason"] = (
            f"Lauf {init:%d.%m.%Y %H} UTC ist {age_h:.0f} h alt (Grenze {STALE_AFTER_H} h)"
        )
        prov = payload.get("provenance") or ""
        if "veraltet" not in prov:
            payload["provenance"] = prov.rstrip() + " Die Karten sind veraltet; der letzte erfolgreiche Lauf bleibt stehen."
    else:
        payload["stale"] = False
        payload.pop("stale_reason", None)
        prov = payload.get("provenance") or ""
        payload["provenance"] = prov.replace(
            " Die Karten sind veraltet; der letzte erfolgreiche Lauf bleibt stehen.", ""
        )
    return payload


def smooth_field(a):
    """Light smoother so 0.25° contours do not break into speckles on the limb."""
    p = np.pad(a, ((1, 1), (0, 0)), mode="edge")
    p = np.concatenate([p[:, -1:], p, p[:, :1]], axis=1)
    acc = (
        p[1:-1, 1:-1] + p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    ) / 5.0
    return acc


def draw_frame(ax, ccrs):
    """Thin dashed outline of the Europe/North Atlantic extrema frame."""
    lat0, lat1 = FRAME["lat_min"], FRAME["lat_max"]
    lon0, lon1 = FRAME["lon_min"], FRAME["lon_max"]
    south_lon = np.linspace(lon0, lon1, 240)
    north_lon = np.linspace(lon0, lon1, 240)
    west_lat = np.linspace(lat0, lat1, 160)
    east_lat = np.linspace(lat0, lat1, 160)
    style = dict(transform=ccrs.PlateCarree(), color="#111827", linewidth=0.8,
                 linestyle=(0, (3, 2)), zorder=6)
    ax.plot(south_lon, np.full_like(south_lon, lat0), **style)
    ax.plot(north_lon, np.full_like(north_lon, lat1), **style)
    ax.plot(np.full_like(west_lat, lon0), west_lat, **style)
    ax.plot(np.full_like(east_lat, lon1), east_lat, **style)


def plot_map(path, fields, title, subtitle, lows, highs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    lats, lons = fields["lats"], fields["lons"]
    # Close the longitude seam for contouring.
    lon_c = np.concatenate([lons, lons[:1] + 360.0])
    z_s = smooth_field(fields["z_dam"])
    msl_s = smooth_field(fields["msl_hpa"])
    z = np.concatenate([z_s, z_s[:, :1]], axis=1)
    msl = np.concatenate([msl_s, msl_s[:, :1]], axis=1)

    cmap = LinearSegmentedColormap.from_list(
        "t850",
        ["#313695", "#4575b4", "#74add1", "#abd9e9", "#e0f3f8",
         "#ffffbf", "#fee090", "#fdae61", "#f46d43", "#d73027", "#a50026"],
    )
    fig = plt.figure(figsize=(10.66, 11.18), dpi=100, facecolor="white")
    fig.text(0.045, 0.965, title, fontsize=16, fontweight="bold", color="#1a1a1a", ha="left", va="top")
    fig.text(0.045, 0.938, subtitle, fontsize=9.5, color="#5b6b7c", ha="left", va="top")

    ax = fig.add_axes([0.03, 0.125, 0.94, 0.79], projection=ccrs.Orthographic(10, 50))
    ax.set_global()
    ax.set_facecolor("#d7e6f2")
    mesh = ax.pcolormesh(
        lons, lats, fields["t_c"], transform=ccrs.PlateCarree(), cmap=cmap,
        vmin=-30, vmax=18, shading="nearest", zorder=1,
    )
    z_levels = np.arange(480, 606, 6)
    cs_z = ax.contour(
        lon_c, lats, z, levels=z_levels, colors="#1a1a1a", linewidths=0.55,
        transform=ccrs.PlateCarree(), zorder=3,
    )
    ax.clabel(cs_z, fmt="%d", fontsize=6.5, inline=True, inline_spacing=2)
    msl_levels = np.arange(960, 1056, 5)
    cs_p = ax.contour(
        lon_c, lats, msl, levels=msl_levels, colors="white", linewidths=0.7,
        linestyles="dashed", transform=ccrs.PlateCarree(), zorder=4,
    )
    ax.clabel(cs_p, fmt="%d", fontsize=6.5, inline=True, inline_spacing=2)
    draw_frame(ax, ccrs)
    ax.coastlines(resolution="50m", linewidth=0.45, color="#1c2834", zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.25, edgecolor="#334155", zorder=5)
    gl = ax.gridlines(draw_labels=False, linewidth=0.3, color="#94a3b8", alpha=0.7, linestyle="-")
    gl.xlocator = plt.FixedLocator(list(range(-60, 81, 20)))
    gl.ylocator = plt.FixedLocator(list(range(20, 81, 10)))

    for p, lat, lon in lows:
        ax.text(lon, lat, "T", transform=ccrs.PlateCarree(), color="#b91c1c",
                fontsize=13, fontweight="bold", ha="center", va="bottom", zorder=6)
        ax.text(lon, lat - 1.6, str(int(round(p))), transform=ccrs.PlateCarree(), color="#b91c1c",
                fontsize=7, ha="center", va="top", zorder=6)
    for p, lat, lon in highs:
        ax.text(lon, lat, "H", transform=ccrs.PlateCarree(), color="#1d4ed8",
                fontsize=13, fontweight="bold", ha="center", va="bottom", zorder=6)
        ax.text(lon, lat - 1.6, str(int(round(p))), transform=ccrs.PlateCarree(), color="#1d4ed8",
                fontsize=7, ha="center", va="top", zorder=6)

    ax.plot(LECH_LON, LECH_LAT, marker="*", color="#111827", markersize=8,
            transform=ccrs.PlateCarree(), zorder=7)
    ax.text(LECH_LON + 1.2, LECH_LAT - 1.8, "Lech", transform=ccrs.PlateCarree(),
            fontsize=8, fontweight="bold", color="#111827", zorder=7)

    cax = fig.add_axes([0.18, 0.078, 0.64, 0.018])
    cb = fig.colorbar(mesh, cax=cax, orientation="horizontal", extend="both")
    cb.set_ticks(list(range(-30, 19, 6)))
    cb.ax.tick_params(labelsize=8)
    fig.text(0.50, 0.052, "Temperatur 850 hPa (°C)", fontsize=8.5, ha="center", color="#1a1a1a")
    fig.text(
        0.045, 0.028,
        "Schwarze Linien: Geopotential 500 hPa (gpdam) · weiß gestrichelt: Bodendruck (hPa) · H Hoch / T Tief · schwarz gestrichelt: Europa/Nordatlantik-Ausschnitt",
        fontsize=7.4, color="#334155", ha="left",
    )
    fig.text(
        0.045, 0.012,
        "Daten: ECMWF Open Data, CC BY 4.0 · bearbeitet",
        fontsize=7.4, color="#334155", ha="left",
    )
    fig.savefig(path, dpi=100, facecolor="white")
    plt.close(fig)
    try:
        from PIL import Image
        im = Image.open(path).convert("RGB")
        im.save(path, format="PNG", optimize=True)
    except Exception:
        pass


def previous_payload():
    if OUT_JSON.is_file():
        try:
            return json.loads(OUT_JSON.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def images_present():
    return all((DATA / name).is_file() and (DATA / name).stat().st_size > 10000 for name in FILES.values())


def mark_stale(reason, prev):
    DATA.mkdir(parents=True, exist_ok=True)
    payload = dict(prev) if isinstance(prev, dict) else {}
    payload["stale"] = True
    payload["stale_reason"] = str(reason)[:300]
    payload["checked_at"] = iso_local(now_local())
    if "run_init_utc" not in payload:
        payload["run_init_utc"] = None
        payload["note"] = "Keine aktuelle Karte; vorherige Bilder fehlen oder JSON war unlesbar."
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log("STALE globe snap: " + str(reason)[:300])


def same_run(prev, init, chosen):
    if not isinstance(prev, dict) or prev.get("stale"):
        return False
    if prev.get("run_init_utc") != init.strftime("%Y-%m-%dT%H:%M:%SZ"):
        return False
    maps = prev.get("maps") or {}
    for h in HORIZONS:
        m = maps.get(str(h)) or {}
        if int(m.get("step_h", -1)) != int(chosen[h]):
            return False
        if not (DATA / FILES[h]).is_file():
            return False
    return True


def refresh(force=False):
    DATA.mkdir(parents=True, exist_ok=True)
    prev = previous_payload()
    now_utc = dt.datetime.now(UTC)
    init, root = find_latest_run(now_utc)
    steps = steps_for_run(init.hour)
    chosen = {h: pick_step(init, h, steps) for h in HORIZONS}
    log(f"IFS run {init:%Y-%m-%d %H} UTC via {root}; steps {chosen}")
    if not force and same_run(prev, init, chosen) and images_present():
        log("globe snap already current for this run")
        # Keep labels/texts, but refresh relative wording against today.
        return rewrite_relative(prev, init, chosen)

    today = now_local().date()
    maps = {}
    with tempfile.TemporaryDirectory(prefix="globe_snap_") as td:
        tmp = Path(td)
        for horizon in HORIZONS:
            step = chosen[horizon]
            fields = load_fields(root, init, step, tmp)
            pack = {
                "lats": fields["lats"], "lons": fields["lons"],
                "values": fields["t_c"],
            }
            t850, glat, glon = nearest(pack, LECH_LAT, LECH_LON)
            msl, _, _ = nearest({"lats": fields["lats"], "lons": fields["lons"], "values": fields["msl_hpa"]}, LECH_LAT, LECH_LON)
            z500, _, _ = nearest({"lats": fields["lats"], "lons": fields["lons"], "values": fields["z_dam"]}, LECH_LAT, LECH_LON)
            vis = visible_mask(fields["lats"], fields["lons"])
            lows = extrema(fields["msl_hpa"], fields["lats"], fields["lons"], vis, "low")
            highs = extrema(fields["msl_hpa"], fields["lats"], fields["lons"], vis, "high")
            valid_utc = init + dt.timedelta(hours=step)
            valid_local = valid_utc.astimezone(TZ)
            tab, rel = relative_label(valid_local, today)
            title_core = tab if rel != "weekday" else f"{wd_de(valid_local.date())} {valid_local:%d.%m.}"
            if rel == "heute":
                title = f"Großwetterlage · Heute, {wd_de(valid_local.date())} {valid_local:%d.%m.}"
            elif rel == "morgen":
                title = f"Großwetterlage · Morgen, {wd_de(valid_local.date())} {valid_local:%d.%m.}"
            else:
                title = f"Großwetterlage · {wd_de(valid_local.date())} {valid_local:%d.%m.}"
            subtitle = (f"ECMWF IFS (HRES) {init:%d.%m.%Y %H} UTC · gültig "
                        f"{valid_local:%H:%M} MEZ (Schritt +{step} h)")
            out = DATA / FILES[horizon]
            tmp_png = tmp / FILES[horizon]
            plot_map(tmp_png, fields, title, subtitle, lows, highs)
            tmp_png.replace(out)
            low, high = lows[0], highs[0]
            low_edge = stronger_outside_frame(fields["msl_hpa"], fields["lats"], fields["lons"], low[1], low[2], "low")
            high_edge = stronger_outside_frame(fields["msl_hpa"], fields["lats"], fields["lons"], high[1], high[2], "high")
            maps[str(horizon)] = {
                "file": FILES[horizon],
                "horizon_h": horizon,
                "step_h": step,
                "valid_utc": valid_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "valid_local": iso_local(valid_local),
                "valid_date": valid_local.date().isoformat(),
                "valid_hm_local": valid_local.strftime("%H:%M"),
                "tab_label": tab,
                "relative": rel,
                "caption": f"{title_core} · gültig {valid_local:%H:%M} MEZ",
                "t850_lech_c": round(t850, 1),
                "mslp_lech_hpa": round(msl, 1),
                "z500_lech_gpdam": round(z500, 1),
                "grid_lech": {"lat": glat, "lon": glon},
                "low": {"hpa": round(low[0], 1), "lat": round(low[1], 2), "lon": round(low[2], 2),
                        "where": region_name(low[1], low[2]), "edge_stronger": low_edge},
                "high": {"hpa": round(high[0], 1), "lat": round(high[1], 2), "lon": round(high[2], 2),
                         "where": region_name(high[1], high[2]), "edge_stronger": high_edge},
                "text": build_text(horizon, valid_local, today, t850, msl, low, high, low_edge, high_edge),
            }
            log(f"wrote {out.name} step +{step} h valid {valid_local:%Y-%m-%d %H:%M} MEZ")

    generated = now_local()
    init_local = init.astimezone(TZ)
    payload = {
        "generated_at": iso_local(generated),
        "stale": False,
        "source": "ECMWF IFS HRES open data",
        "resolution_deg": 0.25,
        "mirror": root,
        "run_init_utc": init.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "run_init_local": iso_local(init_local),
        "projection": "orthographic",
        "centre": {"lat": 50, "lon": 10},
        "frame": FRAME,
        "lech": {"lat": LECH_LAT, "lon": LECH_LON},
        "fields": ["temperature_850hPa", "geopotential_height_500hPa", "pressure_msl"],
        "maps": maps,
        "provenance": provenance_text(init, init_local, maps, stale=False),
        "note": "Regelbasierte Kurztexte aus Gitterwerten (d). Keine freie Einordnung. Ausschnitt = " + FRAME["label"] + ".",
    }
    apply_age_stale(payload)
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"wrote {OUT_JSON.name}")
    return payload


def provenance_text(init, init_local, maps, stale):
    bits = []
    for h in HORIZONS:
        m = maps[str(h)]
        bits.append(f"+{m['step_h']} h ({m['valid_date'][8:10]}.{m['valid_date'][5:7]}. {m['valid_hm_local']} MEZ)")
    grid = maps["12"]["grid_lech"]
    stale_bit = " Die Karten sind veraltet; der letzte erfolgreiche Lauf bleibt stehen." if stale else ""
    return (
        f"Quelle der Karten: ECMWF IFS HRES (deterministisch), Lauf {init:%d.%m.%Y %H} UTC "
        f"(= {init_local:%H:%M} MEZ, Open Data). "
        f"Gezeigt: Temperatur 850 hPa, Geopotential 500 hPa, Bodendruck für {', '.join(bits)}. "
        f"Werte über Lech am nächsten Gitterpunkt ({fmt_num(grid['lat'], 2)}°N/{fmt_num(grid['lon'], 2)}°E). "
        f"Orthografische Projektion, Zentrum 50°N/10°E. "
        f"Tief und Hoch gelten für den markierten Europa/Nordatlantik-Ausschnitt (28-80N, 45W-70E). "
        f"Kurztexte aus den Gitterwerten (d), ohne freie Einordnung."
        f"{stale_bit} Quelle: ECMWF, CC BY 4.0, bearbeitet."
    )


def rewrite_relative(prev, init, chosen):
    """Update Heute/Morgen labels when the calendar day changed but the run did not."""
    today = now_local().date()
    maps = prev.get("maps") or {}
    changed = False
    for h in HORIZONS:
        m = maps.get(str(h))
        if not m:
            return refresh(force=True)
        valid_local = dt.datetime.fromisoformat(m["valid_local"])
        tab, rel = relative_label(valid_local, today)
        text = build_text(
            h, valid_local, today, m["t850_lech_c"], m["mslp_lech_hpa"],
            (m["low"]["hpa"], m["low"]["lat"], m["low"]["lon"]),
            (m["high"]["hpa"], m["high"]["lat"], m["high"]["lon"]),
            bool(m["low"].get("edge_stronger")),
            bool(m["high"].get("edge_stronger")),
        )
        if m.get("tab_label") != tab or m.get("text") != text:
            m["tab_label"] = tab
            m["relative"] = rel
            title_core = tab if rel != "weekday" else f"{wd_de(valid_local.date())} {valid_local:%d.%m.}"
            m["caption"] = f"{title_core} · gültig {valid_local:%H:%M} MEZ"
            m["text"] = text
            changed = True
    prev["maps"] = maps
    apply_age_stale(prev)
    if changed or prev.get("stale"):
        prev["generated_at"] = iso_local(now_local())
        OUT_JSON.write_text(json.dumps(prev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        log("updated relative labels in globe_snap.json")
    return prev


def main():
    force = "--force" in sys.argv
    prev = previous_payload()
    try:
        refresh(force=force)
    except Exception as e:
        traceback.print_exc()
        if images_present():
            if isinstance(prev, dict):
                prev = dict(prev)
                prev["stale"] = True
                prev["stale_reason"] = str(e)[:300]
                prev["checked_at"] = iso_local(now_local())
                if prev.get("provenance") and "veraltet" not in prev.get("provenance", ""):
                    prev["provenance"] = prev["provenance"].rstrip() + " Die Karten sind veraltet; der letzte erfolgreiche Lauf bleibt stehen."
                OUT_JSON.write_text(json.dumps(prev, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                log("STALE globe snap: " + str(e)[:300])
            else:
                mark_stale(e, prev)
            return 0
        mark_stale(e, prev)
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
