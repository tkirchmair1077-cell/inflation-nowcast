#!/usr/bin/env python3
"""FX 1M live track record: append one daily mark from the ECB euro reference rates.

Standard library only. The job only ever APPENDS to files under fx-1m/track/.
It never opens, closes or changes trades; at or after the review date it keeps
marking the open trades and the page shows "review due".

Files (append-only, one JSON object per line):
  trades.jsonl        trade events (open / close), written only by the entry step or a confirmed review
  marks.jsonl         one daily mark per ECB fixing date, with the raw EUR reference rates
  policy_rates.jsonl  policy-rate records with announced and effective dates
  notes.jsonl         visible notes and corrections (never overwrites)

The job is keyed on the fixing date in the ECB daily file, not on the day it runs, so a run
that starts hours late (even after midnight or on a Saturday) still records the latest
official fixing. Only that one fixing is ever added; missed days stay gaps.

Exit codes: 0 = mark appended or nothing to do (fixing already recorded with the same rates,
fixing older than the last mark, future-dated, not an FX day, before the entry);
2 = real error (bad ledger, fetch failure, malformed ECB file, conflicting data for an
existing date); 4 = mark saved (or already present) but a currency in a trade has no
policy-rate line in force at the start of one of its carry periods.
"""
import sys
sys.dont_write_bytecode = True  # never create scripts/fx_track/__pycache__

import argparse
import datetime as dt
import json
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

ECB_DAILY = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-daily.xml"
ZURICH = ZoneInfo("Europe/Zurich")
NEEDED = ("AUD", "JPY", "NOK", "CHF")
ENTRY_DATE = dt.date(2026, 12, 23)
TRACK_FILES = ("trades.jsonl", "marks.jsonl", "policy_rates.jsonl", "notes.jsonl")


def easter(year):
    a = year % 19; b = year // 100; c = year % 100; d = b // 4; e = b % 4
    f = (b + 8) // 25; g = (b - f + 1) // 3; h = (19 * a + b - d - g + 15) % 30
    i = c // 4; k = c % 4; l = (32 + 2 * e + 2 * i - h - k) % 7; m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31; day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def target_holidays(year):
    e = easter(year)
    return {dt.date(year, 1, 1), e - dt.timedelta(days=2), e + dt.timedelta(days=1),
            dt.date(year, 5, 1), dt.date(year, 12, 25), dt.date(year, 12, 26)}


def is_fx_day(d):
    return d.weekday() < 5 and d not in target_holidays(d.year)


def next_review(trades):
    """First FX day at least 30 calendar days after the latest review date, same rule as the page:
    review dates = entry (first open) + confirmed "review" events + "roll" events
    + dates of opens/closes after the entry."""
    opens = [t["date"] for t in trades if t.get("event") == "open"]
    if not opens:
        return None
    entry = min(opens)
    revs = [entry] + [t["date"] for t in trades if t.get("event") in ("review", "roll")]
    revs += [t["date"] for t in trades if t.get("event") in ("open", "close") and t["date"] > entry]
    d = dt.date.fromisoformat(max(revs)) + dt.timedelta(days=30)
    while not is_fx_day(d):
        d += dt.timedelta(days=1)
    return d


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
                raise SystemExit(err(f"{os.path.basename(path)} line {n}: invalid JSON"))
    return out


def err(msg):
    print("ERROR: " + msg, file=sys.stderr)
    return 2


def parse_ecb(xml_bytes):
    """Return {date: {ccy: rate_str}} from an ECB eurofxref XML file."""
    root = ET.fromstring(xml_bytes)
    res = {}
    for cube in root.iter():
        if cube.tag.endswith("Cube") and "time" in cube.attrib:
            day = cube.attrib["time"]
            rates = {}
            for c in cube:
                if "currency" in c.attrib:
                    rates[c.attrib["currency"]] = c.attrib["rate"]
            res[day] = rates
    return res


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "fx-1m-track/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read()


def zurich_today():
    return dt.datetime.now(ZURICH).date()


def append_line(path, obj):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, separators=(", ", ": ")) + "\n")


def missing_policy(trades, pol):
    """Currencies of trades that have no policy-rate line in force at the start of a carry period.
    Period starts follow the page: the trade's open date and every later review date before its end.
    Review dates = entry + "review"/"roll" events + opens/closes after the entry."""
    opens = [t for t in trades if t.get("event") == "open"]
    if not opens:
        return []
    entry = min(t["date"] for t in opens)
    reviews = sorted({entry} | {t["date"] for t in trades if t.get("event") in ("review", "roll")}
                     | {t["date"] for t in trades if t.get("event") in ("open", "close") and t["date"] > entry})
    close = {t["id"]: t["date"] for t in trades if t.get("event") == "close"}
    bad = []
    for t in opens:
        end = close.get(t.get("id"))
        starts = [t["date"]] + [r for r in reviews if r > t["date"] and (end is None or r < end)]
        for c in (t.get("long"), t.get("short")):
            for ps in starts:
                if c and not any(p.get("ccy") == c and p.get("effective", "") <= ps for p in pol):
                    if c not in bad:
                        bad.append(c)
    return sorted(bad)


def utc_now():
    return dt.datetime.now(dt.timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--track-dir", required=True)
    ap.add_argument("--date", default="", help="Job date YYYY-MM-DD (Europe/Zurich). Empty = today in Zurich.")
    ap.add_argument("--ecb-url", default=ECB_DAILY)
    ap.add_argument("--ecb-file", default="", help="Read the ECB XML from a local file instead of the URL (tests).")
    a = ap.parse_args(argv)

    today = dt.date.fromisoformat(a.date) if a.date else zurich_today()
    td = a.track_dir
    try:
        trades = read_jsonl(os.path.join(td, "trades.jsonl"))
        marks = read_jsonl(os.path.join(td, "marks.jsonl"))
        pol = read_jsonl(os.path.join(td, "policy_rates.jsonl"))
    except SystemExit as e:
        return int(e.code) if isinstance(e.code, int) else 2

    if not trades:
        return err("no trade entries in trades.jsonl; nothing to mark")
    if any(t.get("placeholder") for t in trades) or any(m.get("placeholder") for m in marks):
        return err("ledger still holds a placeholder entry; run the finalise step first")

    try:
        xml = open(a.ecb_file, "rb").read() if a.ecb_file else fetch(a.ecb_url)
        days = parse_ecb(xml)
    except Exception as e:  # network, HTTP, XML
        return err(f"could not read ECB reference rates: {e}")
    if not days:
        return err("ECB file contains no dated rates")

    # keyed on the fixing date in the ECB daily file (the latest date it holds), never on the run date
    key = max(days)
    try:
        fdate = dt.date.fromisoformat(key)
    except ValueError:
        return err(f"ECB file has an invalid fixing date {key!r}")
    existing = {m["date"]: m for m in marks}
    last = max(existing) if existing else None
    appended = False
    rc = 0

    if fdate > today:
        print(f"ECB fixing {key} is later than today ({today}, Zurich). Nothing to do.")
    elif not is_fx_day(fdate):
        print(f"ECB fixing date {key} is not an FX day. Nothing to do.")
    elif fdate < ENTRY_DATE:
        print(f"ECB fixing {key} is before the entry date {ENTRY_DATE}. Nothing to do.")
    elif key in existing:
        old = existing[key].get("eur", {})
        rates = days[key]
        if all(str(old.get(c)) == str(rates.get(c)) for c in set(NEEDED) | set(k for k in old if k in rates)):
            print(f"Mark for fixing {key} already recorded with the same rates. Nothing to do.")
        else:
            return err(f"mark for fixing {key} exists with different rates; corrections go into notes.jsonl, nothing overwritten")
    elif last is not None and key < last:
        print(f"ECB fixing {key} is older than the last recorded mark ({last}). Nothing to do; missed days stay gaps.")
    else:
        rates = days[key]
        need = set(NEEDED)
        for t in trades:
            if t.get("event") == "open":
                need.update(c for c in (t.get("long"), t.get("short")) if c and c != "EUR")
        missing = sorted(c for c in need if c not in rates)
        if missing:
            return err(f"ECB fixing {key} lacks {', '.join(missing)}")
        try:
            for c in need:
                if not float(rates[c]) > 0:
                    raise ValueError(c)
        except ValueError:
            return err(f"ECB fixing {key} has a non-positive or invalid rate")
        append_line(os.path.join(td, "marks.jsonl"), {
            "date": key, "source": "ECB euro reference rates", "eur": dict(sorted(rates.items())),
            "placeholder": False, "recorded_at": utc_now()})
        appended = True
        rv = next_review(trades)
        asof = max(today, fdate)
        print(f"Appended mark for fixing {key}." + (f" Review due since {rv}." if rv and asof >= rv else ""))

    bad = missing_policy(trades, pol)
    if bad:
        print(f"ERROR: no policy-rate line in force for {', '.join(bad)} at the start of a carry period. "
              + ("The fixing was saved; " if appended else "") + "carry cannot be computed until the rate line is added.", file=sys.stderr)
        rc = 4
    return rc

if __name__ == "__main__":
    sys.exit(main())
