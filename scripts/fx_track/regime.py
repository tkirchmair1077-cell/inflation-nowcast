#!/usr/bin/env python3
"""FX 1M regime flag refresh: append one line to fx-1m/track/regime.jsonl when the regime data or status changed.

Standard library only, no keys, no AI. Writes ONLY regime.jsonl (append-only). It never touches
marks, trades, sizes or policy rates, and it never sets a size at a review: sizes at reviews keep
using the Yahoo close of the tested rule. The dollar reading here feeds the daily flag only.

Dollar: index rebuilt from the ECB euro reference rates with the public dollar-index weights
  50.14348112 * EURUSD^-0.576 * USDJPY^0.136 * GBPUSD^-0.119 * USDCAD^0.091 * USDSEK^0.042 * USDCHF^0.036
  distance = index / SMA200 (own ECB days, including that day) - 1, latest ECB day dated before --date.
  strong > +2%, weak < -2%, else neutral. Sizes: strong 0.5, neutral 1.0, weak 1.25.
  near_line: unrounded distance within 0.5 pp of +2% or -2%; then other_side gives the state and the
  combined size on the other side of that line. Stale if that ECB day is more than 6 calendar days
  before --date.
M2: USD-denominated Global M2 3-month change, same method as build_m2() (OECD DF_MONAGG broad money,
  national currency, not seasonally adjusted, 17 economies; BIS WS_XRU monthly end-of-period rates).
  Month m is usable from month-end(m) + 35 days. positive > 0 -> 1.25, else negative -> 0.5.
  Stale if the newest usable month is older than the month the 35-day rule expects and --date is more
  than M2_GRACE_DAYS after that expected month's usable_from date.
size = average of the dollar size and the M2 size (flag only).

Change detection without raw data in the repo: each line stores m2.oecd_fp, a truncated SHA-256 of the
OECD values (17 economies, months from 6 months before the month in use to the newest OECD month).
OECD is downloaded on every run. The BIS bulk file (about 10 MB) is downloaded only when needed:
no fingerprint stored yet, fingerprint changed, a newer month is usable, the last M2 status is stale,
a BIS input file is given for tests, or the last BIS download is more than 7 days old (picks up
BIS-only revisions weekly). Otherwise the stored M2 part is carried forward unchanged.

Exit codes: 0 = line appended or nothing changed, both parts ok;
3 = line appended or nothing changed, but at least one part is stale (last good value kept);
2 = error: nothing written (no last good value for a failing part, bad regime.jsonl, bad arguments).
"""
import sys
import time
sys.dont_write_bytecode = True  # never create scripts/fx_track/__pycache__

import argparse
import calendar
import csv
import datetime as dt
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from zoneinfo import ZoneInfo

ECB_HIST = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
OECD_AREAS = {"AUS": "AU", "BRA": "BR", "CAN": "CA", "CHE": "CH", "CHL": "CL", "CHN": "CN", "EA20": "XM",
              "GBR": "GB", "IDN": "ID", "IND": "IN", "JPN": "JP", "KOR": "KR", "MEX": "MX", "POL": "PL",
              "SWE": "SE", "TUR": "TR", "USA": "US"}
NAMES = {"AU": "Australia", "BR": "Brazil", "CA": "Canada", "CH": "Switzerland", "CL": "Chile", "CN": "China",
         "XM": "Euro area", "GB": "United Kingdom", "ID": "Indonesia", "IN": "India", "JP": "Japan",
         "KR": "South Korea", "MX": "Mexico", "PL": "Poland", "SE": "Sweden", "TR": "Turkiye", "US": "United States"}
OECD_URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_MONAGG/"
            + "+".join(OECD_AREAS) + ".M.MABM.XDC..N...?startPeriod={start}&format=csvfilewithlabels")
BIS_BULK = "https://data.bis.org/static/bulk/WS_XRU_csv_flat.zip"
ZURICH = ZoneInfo("Europe/Zurich")

USD_SIZE = {"strong": 0.5, "neutral": 1.0, "weak": 1.25}
M2_SIZE = {"positive": 1.25, "negative": 0.5}
USD_STALE_DAYS = 6
M2_LAG_DAYS = 35
M2_GRACE_DAYS = 20
BIS_MAX_AGE_DAYS = 7
MIN_CTY = 10
USD_MAX_ABS_DIST = 25.0
M2_MAX_ABS_CHG = 20.0
FP_BACK_MONTHS = 6


class SourceError(Exception):
    pass


def err(msg):
    print("ERROR: " + msg, file=sys.stderr)
    return 2


def utc_now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


RETRY_WAITS = (5, 15)  # 3 tries in all; worst case well inside the 600 s step timeout


def fetch(url, timeout=120, check=None):
    """Download with up to 3 tries (waits 5 s, then 15 s). check(data) raises if the body is unusable."""
    last = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "fx-1m-track/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
                length = r.headers.get("Content-Length")
            if length is not None and not r.headers.get("Content-Encoding") and len(data) != int(length):
                raise SourceError(f"incomplete download: {len(data)} of {length} bytes")
            if check is not None:
                check(data)
            return data
        except Exception as e:  # network, HTTP, incomplete or unusable body
            last = e
            print(f"NOTE: download try {attempt + 1} of 3 failed for {url.split('?')[0]}: {e}", file=sys.stderr)
            if attempt < 2:
                time.sleep(RETRY_WAITS[attempt])
    raise SourceError(f"download failed after 3 tries: {last}")


def check_oecd(data):
    head = data[:4096].decode("utf-8-sig", errors="replace")
    if "REF_AREA" not in head or "OBS_VALUE" not in head:
        raise SourceError("OECD response is not the expected CSV")


def check_zip(data):
    z = zipfile.ZipFile(io.BytesIO(data))
    bad = z.testzip()
    if bad is not None:
        raise SourceError(f"corrupt zip member {bad}")


def shift_m(m, k):
    y, mo = map(int, m.split("-"))
    t = y * 12 + mo - 1 + k
    return f"{t // 12:04d}-{t % 12 + 1:02d}"


def month_end(m):
    y, mo = map(int, m.split("-"))
    return dt.date(y, mo, calendar.monthrange(y, mo)[1])


def usable_from(m):
    return month_end(m) + dt.timedelta(days=M2_LAG_DAYS)


def expected_m2_month(today):
    """Latest month m with month-end(m) + 35 days <= today."""
    m = f"{today.year:04d}-{today.month:02d}"
    for _ in range(6):
        m = shift_m(m, -1)
        if usable_from(m) <= today:
            return m
    raise RuntimeError("no expected month")


# ---------------------------------------------------------------- dollar
def read_ecb(data):
    if data[:2] == b"PK":
        z = zipfile.ZipFile(io.BytesIO(data))
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        if not names:
            raise SourceError("ECB zip has no csv")
        data = z.read(names[0])
    text = data.decode("utf-8-sig")
    rd = csv.DictReader(io.StringIO(text))
    if not rd.fieldnames or "Date" not in rd.fieldnames:
        raise SourceError("ECB file has no Date column")
    need = ("USD", "JPY", "GBP", "CAD", "SEK", "CHF")
    for c in need:
        if c not in rd.fieldnames:
            raise SourceError(f"ECB file lacks {c}")
    out = {}
    for row in rd:
        try:
            d = dt.date.fromisoformat(row["Date"].strip())
            v = {c: float(row[c]) for c in need}
        except (ValueError, TypeError, AttributeError):
            continue
        if any(not (x > 0) for x in v.values()):
            continue
        usd = v["USD"]
        # EURUSD = USD per EUR; USDJPY = JPY per EUR / USD per EUR; GBPUSD = USD per EUR / GBP per EUR; etc.
        idx = (50.14348112 * usd ** -0.576 * (v["JPY"] / usd) ** 0.136 * (usd / v["GBP"]) ** -0.119
               * (v["CAD"] / usd) ** 0.091 * (v["SEK"] / usd) ** 0.042 * (v["CHF"] / usd) ** 0.036)
        out[d] = idx
    if not out:
        raise SourceError("ECB file has no usable rows")
    return out


def usd_signal(series, today):
    days = sorted(d for d in series if d < today)
    if len(days) < 200:
        raise SourceError(f"only {len(days)} ECB days before {today}; SMA200 needs 200")
    last = days[-1]
    window = [series[d] for d in days[-200:]]
    dist = (series[last] / (sum(window) / 200.0) - 1.0) * 100.0
    if abs(dist) > USD_MAX_ABS_DIST:
        raise SourceError(f"implausible dollar distance {dist:.2f}%")
    return last, dist


def usd_state(dist):
    return "strong" if dist > 2.0 else ("weak" if dist < -2.0 else "neutral")


def near_line_info(dist):
    d_plus, d_minus = abs(dist - 2.0), abs(dist + 2.0)
    if min(d_plus, d_minus) > 0.5:
        return False, None
    if d_plus <= d_minus:
        line = 2
        other = "neutral" if dist > 2.0 else "strong"
    else:
        line = -2
        other = "neutral" if dist < -2.0 else "weak"
    return True, (line, other)


# ---------------------------------------------------------------- M2
def read_oecd(data):
    text = data.decode("utf-8-sig")
    rd = csv.DictReader(io.StringIO(text))
    if not rd.fieldnames or "REF_AREA" not in rd.fieldnames or "OBS_VALUE" not in rd.fieldnames:
        raise SourceError("OECD file is not the expected CSV")
    loc = {}
    for row in rd:
        a = row.get("REF_AREA", "")
        if a not in OECD_AREAS or row.get("ADJUSTMENT") != "N" or not row.get("OBS_VALUE"):
            continue
        if row.get("MEASURE", "MABM") != "MABM" or row.get("UNIT_MEASURE", "XDC") != "XDC":
            continue
        m = row.get("TIME_PERIOD", "")
        if len(m) != 7 or m[4] != "-":
            continue
        try:
            v = float(row["OBS_VALUE"])
        except ValueError:
            continue
        if v > 0:
            loc.setdefault(m, {})[OECD_AREAS[a]] = v
    if not loc:
        raise SourceError("OECD file has no usable broad-money rows")
    return loc


def read_bis(data):
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile:
        raise SourceError("BIS bulk file is not a zip")
    names = [n for n in z.namelist() if n.lower().endswith(".csv")]
    if not names:
        raise SourceError("BIS bulk zip has no csv")
    fx = {}
    with z.open(names[0]) as f:
        rd = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"))
        hdr = next(rd, None)
        if not hdr:
            raise SourceError("BIS bulk csv is empty")
        col = {h.split(":")[0].strip(): i for i, h in enumerate(hdr)}
        for k in ("FREQ", "REF_AREA", "COLLECTION", "TIME_PERIOD", "OBS_VALUE"):
            if k not in col:
                raise SourceError(f"BIS bulk csv lacks {k}")
        for r in rd:
            if not r[col["FREQ"]].startswith("M") or not r[col["COLLECTION"]].startswith("E"):
                continue
            area = r[col["REF_AREA"]].split(":")[0].strip()
            if area not in NAMES:
                continue
            m = r[col["TIME_PERIOD"]].strip()
            try:
                v = float(r[col["OBS_VALUE"]])
            except ValueError:
                continue
            if len(m) == 7 and v > 0:
                fx.setdefault(m, {})[area] = v
    if not fx:
        raise SourceError("BIS bulk csv has no monthly end-of-period rows")
    return fx


def build_m2(loc, fx):
    """Chained USD index with common-country month-on-month links (>= 10 countries), as build_m2()."""
    usd = {}
    for m, cd in loc.items():
        if m not in fx:
            continue
        for c, v in cd.items():
            if c in fx[m]:
                usd.setdefault(m, {})[c] = v / fx[m][c]
    months = sorted(usd)
    idx, links, level, prev = {}, {}, 100.0, None
    for m in months:
        if prev is not None and shift_m(m, -1) == prev:
            com = sorted(set(usd[m]) & set(usd[prev]))
            links[m] = len(com)
            if len(com) >= MIN_CTY:
                level *= sum(usd[m][c] for c in com) / sum(usd[prev][c] for c in com)
        idx[m] = level
        prev = m
    return months, idx, links, usd


def m2_signal(loc, fx, today):
    months, idx, links, usd = build_m2(loc, fx)
    usable = [m for m in months if usable_from(m) <= today and shift_m(m, -3) in idx]
    if not usable:
        raise SourceError("no usable M2 month")
    m = usable[-1]
    for k in (0, -1, -2):
        mm = shift_m(m, k)
        if links.get(mm, 0) < MIN_CTY:
            raise SourceError(f"M2 link into {mm} has only {links.get(mm, 0)} common countries")
    chg = (idx[m] / idx[shift_m(m, -3)] - 1.0) * 100.0
    if abs(chg) > M2_MAX_ABS_CHG:
        raise SourceError(f"implausible M2 3-month change {chg:.2f}%")
    present = set(usd[m])
    missing = sorted(c for c in NAMES if c not in present)  # ISO codes, as the page expects
    return m, chg, len(present), missing


def oecd_fingerprint(loc, month_in_use):
    start = shift_m(month_in_use, -FP_BACK_MONTHS)
    parts = []
    for m in sorted(loc):
        if m >= start:
            for c in sorted(loc[m]):
                parts.append(f"{m}|{c}|{loc[m][c]!r}")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()[:16]


def m2_state(chg):
    return "positive" if chg > 0 else "negative"


# ---------------------------------------------------------------- ledger
def read_jsonl(path):
    out = []
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            s = line.strip()
            if not s:
                continue
            try:
                out.append(json.loads(s))
            except ValueError:
                raise ValueError(f"{os.path.basename(path)} line {n}: invalid JSON")
    return out


def append_line(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(", ", ": ")) + "\n")


def last_good(lines, part):
    for ln in reversed(lines):
        p = ln.get(part)
        if isinstance(p, dict) and p.get("state") and not ln.get("placeholder"):
            return ln
    return None


def combined(usd_size, m2_size):
    return round((usd_size + m2_size) / 2.0, 4)


def sign_flip_for(lines, month, new_state, new_is_fresh):
    """Carry or create the sign_flip record for the month in use."""
    recs = [ln for ln in lines if not ln.get("placeholder") and isinstance(ln.get("m2"), dict)
            and ln["m2"].get("month") == month and ln["m2"].get("state")]
    if not recs:
        return None
    first = recs[0]
    carried = None
    for ln in recs:
        if isinstance(ln["m2"].get("sign_flip"), dict) and ln["m2"]["sign_flip"].get("month") == month:
            carried = ln["m2"]["sign_flip"]
    if carried:
        return dict(carried)
    if new_is_fresh and new_state != first["m2"]["state"]:
        return {"month": month, "from": first["m2"]["state"], "to": new_state,
                "was_pct": first["m2"].get("chg3m_pct"),
                "first_recorded": first.get("recorded_at") or first.get("as_of")}
    return None


def strip_volatile(ln):
    return {k: v for k, v in ln.items() if k not in ("as_of", "recorded_at")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track-dir", required=True)
    ap.add_argument("--date", default="", help="Today YYYY-MM-DD (Europe/Zurich). Empty = today in Zurich.")
    ap.add_argument("--ecb-file", default="", help="Local ECB hist zip or csv instead of the download (tests).")
    ap.add_argument("--oecd-file", default="", help="Local OECD CSV instead of the download (tests).")
    ap.add_argument("--bis-file", default="", help="Local BIS bulk zip instead of the download (tests).")
    ap.add_argument("--ecb-url", default=ECB_HIST)
    ap.add_argument("--oecd-url", default="")
    ap.add_argument("--bis-url", default=BIS_BULK)
    ap.add_argument("--dry-run", action="store_true", help="Compute and print, write nothing.")
    a = ap.parse_args(argv)

    try:
        today = dt.date.fromisoformat(a.date) if a.date else dt.datetime.now(ZURICH).date()
    except ValueError:
        return err(f"bad --date {a.date!r}")
    path = os.path.join(a.track_dir, "regime.jsonl")
    try:
        lines = read_jsonl(path)
    except ValueError as e:
        return err(str(e))
    prev = lines[-1] if lines else None
    notes = []

    # ---------------- dollar ----------------
    usd_part, usd_ok = None, False
    try:
        raw = open(a.ecb_file, "rb").read() if a.ecb_file else fetch(a.ecb_url, check=check_zip)
        last, dist = usd_signal(read_ecb(raw), today)
        st = usd_state(dist)
        usd_part = {"date": last.isoformat(), "dist_pct": round(dist, 4), "state": st, "size": USD_SIZE[st],
                    "status": "ok", "source": "ecb"}
        if (today - last).days > USD_STALE_DAYS:
            usd_part["status"] = "stale"
            notes.append(f"dollar: latest ECB day {last} is more than {USD_STALE_DAYS} days before {today}")
        usd_ok = True
    except Exception as e:
        notes.append(f"dollar source failed: {e}")
    if not usd_ok:
        lg = last_good(lines, "usd")
        if lg is None:
            return err("dollar data unavailable and no last good dollar value in regime.jsonl; nothing written. "
                       + "; ".join(notes))
        usd_part = dict(lg["usd"])
        usd_part["status"] = "stale"
        dist = float(usd_part["dist_pct"])
        # age check on the kept value as well
        try:
            if (today - dt.date.fromisoformat(usd_part["date"])).days > USD_STALE_DAYS:
                notes.append(f"dollar: kept value dated {usd_part['date']} is more than {USD_STALE_DAYS} days old")
        except (KeyError, ValueError):
            pass

    # ---------------- M2 ----------------
    loc, oecd_err = None, None
    try:
        if a.oecd_file:
            raw = open(a.oecd_file, "rb").read()
        else:
            start = shift_m(f"{today.year:04d}-{today.month:02d}", -20)
            raw = fetch(a.oecd_url or OECD_URL.format(start=start), check=check_oecd)
        loc = read_oecd(raw)
    except Exception as e:
        oecd_err = str(e)
        notes.append(f"OECD download failed: {e}")

    lg_m2_line = last_good(lines, "m2")
    lg_m2 = dict(lg_m2_line["m2"]) if lg_m2_line else None
    exp = expected_m2_month(today)
    m2_part, m2_fresh, bis_checked = None, False, None
    carry_ok = False
    if loc is not None and lg_m2 is not None and lg_m2.get("oecd_fp") and not a.bis_file:
        oecd_usable = [m for m in loc if usable_from(m) <= today]
        newest_usable = max(oecd_usable) if oecd_usable else None
        fp_now = oecd_fingerprint(loc, lg_m2["month"])
        try:
            try:  # days since the BIS file was last used = days since the last line that recomputed M2
                age = (today - dt.date.fromisoformat(str(lg_m2_line.get("recorded_at") or lg_m2_line.get("as_of"))[:10])).days
            except ValueError:
                age = 999
        except ValueError:
            age = 999
        if (fp_now == lg_m2["oecd_fp"] and newest_usable is not None and newest_usable <= lg_m2["month"]
                and lg_m2.get("status") == "ok" and age <= BIS_MAX_AGE_DAYS):
            carry_ok = True
    if carry_ok:
        m2_part = dict(lg_m2)
        print(f"M2: OECD unchanged since the last line and no newer usable month; BIS bulk file not downloaded.")
    else:
        try:
            if loc is None:
                raise SourceError(f"OECD unavailable ({oecd_err})")
            raw = open(a.bis_file, "rb").read() if a.bis_file else fetch(a.bis_url, timeout=150, check=check_zip)
            fx = read_bis(raw)
            m, chg, n, missing = m2_signal(loc, fx, today)
            if lg_m2 is not None and m < lg_m2.get("month", ""):
                raise SourceError(f"newest usable M2 month {m} is older than the recorded {lg_m2.get('month')}")
            st = m2_state(chg)
            m2_part = {"month": m, "usable_from": usable_from(m).isoformat(), "chg3m_pct": round(chg, 4),
                       "state": st, "size": M2_SIZE[st], "status": "ok", "missing": missing, "oecd_fp": oecd_fingerprint(loc, m)}
            m2_fresh = True
        except Exception as e:
            notes.append(f"M2 source failed: {e}")
            if lg_m2 is None:
                return err("M2 data unavailable and no last good M2 value in regime.jsonl; nothing written. "
                           + "; ".join(notes))
            m2_part = dict(lg_m2)
            m2_part["status"] = "stale"
    # M2 publication-lag staleness
    if m2_part.get("month", "") < exp and today > usable_from(exp) + dt.timedelta(days=M2_GRACE_DAYS):
        if m2_part.get("status") != "stale":
            notes.append(f"M2: newest usable month {m2_part.get('month')} is older than expected {exp} "
                         f"by more than {M2_GRACE_DAYS} days after {usable_from(exp)}")
        m2_part["status"] = "stale"
    sf = sign_flip_for(lines, m2_part["month"], m2_part["state"], m2_fresh)
    m2_part.pop("sign_flip", None)
    if sf:
        m2_part["sign_flip"] = sf

    # ---------------- assemble ----------------
    near, other = near_line_info(dist)
    usd_part["near_line"] = near
    usd_part.pop("other_side", None)
    if near:
        usd_part["other_side"] = {"line": other[0], "state": other[1],
                                  "size": combined(USD_SIZE[other[1]], float(m2_part["size"]))}
    size = combined(float(usd_part["size"]), float(m2_part["size"]))
    line = {"as_of": today.isoformat(), "recorded_at": utc_now(), "usd": usd_part, "m2": m2_part, "size": size}
    stale = usd_part.get("status") == "stale" or m2_part.get("status") == "stale"

    changed = prev is None or prev.get("placeholder") or strip_volatile(prev) != strip_volatile(line)
    for n in notes:
        print("NOTE: " + n, file=sys.stderr)
    if a.dry_run:
        print("DRY RUN: " + json.dumps(line, ensure_ascii=False))
        return 3 if stale else 0
    if changed:
        append_line(path, line)
        print("Appended regime line: " + json.dumps(line, ensure_ascii=False))
    else:
        print("Regime data and status unchanged. Nothing to do. Latest: " + json.dumps(prev, ensure_ascii=False))
    if stale:
        print("WARNING: regime has a stale part.", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
