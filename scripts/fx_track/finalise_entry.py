#!/usr/bin/env python3
"""Finalise the FX 1M live track record entry (one command, run after the ECB fixing).

1. Reads the ECB euro reference rates (daily file) and REFUSES unless the fixing is dated 2026-12-23.
2. Removes every placeholder from fx-1m/track/ and writes exactly one entry: trades opened
   23 Dec 2026 (LONG AUD/JPY and LONG NOK/CHF, CHF 50,000 each), the entry-day mark with the raw
   EUR fixings, the policy rates fixed at entry, and the initial note.
3. Writes the same ECB entry rates and derived CIP 1M forwards into fx-1m/index.html
   (elements marked data-fxtrk="..."), replacing the placeholder text.

Test-only: --test-expect-date lets a copy be tested with another fixing date. It refuses to
run on the staged publish folder.
"""
import sys
sys.dont_write_bytecode = True  # never create scripts/fx_track/__pycache__
import argparse
import datetime as dt
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fx_track as ft  # noqa: E402

ENTRY = "2026-12-23"
HERE = os.path.dirname(os.path.abspath(__file__))
STAGED = os.path.normpath(os.path.join(HERE, "..", "..", "..", "publish_pkg"))
POLICY_ENTRY = [("AUD", 4.85), ("JPY", 1.50), ("NOK", 4.50), ("CHF", 0.00)]


def fmt_rate(pair, x):
    return f"{x:.3f}" if pair == "AUD/JPY" else f"{x:.5f}"


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(", ", ": ")) + "\n")


def patch_page(page, vals):
    h = open(page, encoding="utf-8").read()
    h = re.sub(r'(<(\w+)[^>]*\bdata-fxtrk="([\w-]+)"[^>]*>)([^<]*)(</\2>)',
               lambda m: rep_full(m, vals), h)
    open(page, "w", encoding="utf-8").write(h)
    return h


def rep_full(m, vals):
    key = m.group(3)
    if key not in vals:
        raise SystemExit(f"ERROR: unknown data-fxtrk key {key}")
    return m.group(1) + vals[key] + m.group(5)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pkg", required=True, help="folder that holds fx-1m/ (the staged publish_pkg or a test copy)")
    ap.add_argument("--ecb-url", default=ft.ECB_DAILY)
    ap.add_argument("--ecb-file", default="")
    ap.add_argument("--test-expect-date", default="", help="TEST ONLY: accept a fixing with this date instead of 2026-12-23")
    a = ap.parse_args(argv)

    pkg = os.path.normpath(os.path.abspath(a.pkg))
    expect = ENTRY
    if a.test_expect_date:
        if pkg == STAGED or pkg.startswith(STAGED + os.sep):
            print("ERROR: --test-expect-date is refused on the staged publish folder", file=sys.stderr); return 2
        expect = a.test_expect_date

    try:
        xml = open(a.ecb_file, "rb").read() if a.ecb_file else ft.fetch(a.ecb_url)
        days = ft.parse_ecb(xml)
    except Exception as e:
        print(f"ERROR: could not read ECB reference rates: {e}", file=sys.stderr); return 2
    if expect not in days:
        print(f"REFUSED: ECB file is dated {', '.join(sorted(days)) or 'nothing'}, not {expect}. Nothing changed.", file=sys.stderr)
        return 3
    rates = days[expect]
    miss = [c for c in ft.NEEDED if c not in rates]
    if miss:
        print(f"ERROR: fixing lacks {miss}", file=sys.stderr); return 2
    r = {c: float(rates[c]) for c in ft.NEEDED}
    if not all(v > 0 for v in r.values()):
        print("ERROR: non-positive rate", file=sys.stderr); return 2

    track = os.path.join(pkg, "fx-1m", "track")
    os.makedirs(track, exist_ok=True)
    eur = dict(sorted(rates.items()))
    trades = []
    for tid, pair, lg, sh in (("T1", "AUD/JPY", "AUD", "JPY"), ("T2", "NOK/CHF", "NOK", "CHF")):
        trades.append({"id": tid, "event": "open", "date": ENTRY, "pair": pair, "direction": "LONG",
                       "long": lg, "short": sh, "notional_chf": 50000, "placeholder": False,
                       "source": "ECB euro reference rates", "fixing_date": expect, "eur": eur})
    marks = [{"date": ENTRY, "source": "ECB euro reference rates", "eur": eur, "placeholder": False,
             "recorded_at": ft.utc_now()}]
    pol = [{"ccy": c, "rate_pct": v, "effective": ENTRY, "recorded": ENTRY,
            "note": "policy rate fixed at entry (review date)"} for c, v in POLICY_ENTRY]
    notes = [{"date": ENTRY, "kind": "start", "placeholder": False,
              "text": "Forward paper record started at the ECB euro reference rates of 23 Dec 2026. "
                      "LONG AUD/JPY and LONG NOK/CHF, CHF 50,000 each. No real fills."}]
    write_jsonl(os.path.join(track, "trades.jsonl"), trades)
    write_jsonl(os.path.join(track, "marks.jsonl"), marks)
    write_jsonl(os.path.join(track, "policy_rates.jsonl"), pol)
    write_jsonl(os.path.join(track, "notes.jsonl"), notes)

    # Dollar/M2 average (parallel test): entry size line and first regime line, from the study inputs
    # (fx_usd_regime labels: US dollar index close of 21 Dec 2026, +5.3817% vs its 200-day average, strong;
    #  carry_regime global_m2_series USD_3M Oct 2026 +1.1362%, positive, usable from 5 Dec 2026).
    now = ft.utc_now()
    sizes = [{"date": "2026-12-23", "size": 0.875, "usd": {"date": "2026-12-21", "dist_pct": 5.3817, "state": "strong", "size": 0.5}, "usd_ecb": {"date": "2026-12-22", "dist_pct": 5.3777, "state": "strong", "size": 0.5}, "disagree": False, "m2": {"month": "2026-10", "usable_from": "2026-12-05", "chg3m_pct": 1.1362, "state": "positive", "size": 1.25, "missing": ["CA", "KR"]}, "note": "Entry size of the Dollar/M2 average (parallel test): average of dollar size 50% and M2 size 125%. usd is the Yahoo close that sets the size (latest close dated before the entry; the 22 Dec 2026 close is missing); usd_ecb is the index rebuilt from ECB rates, recorded for comparison only."}]
    regime = [{"as_of": "2026-12-23", "recorded_at": now, "usd": {"date": "2026-12-22", "dist_pct": 5.3777, "state": "strong", "size": 0.5, "status": "ok", "source": "ecb", "near_line": False}, "m2": {"month": "2026-10", "usable_from": "2026-12-05", "chg3m_pct": 1.1362, "state": "positive", "size": 1.25, "status": "ok", "missing": ["CA", "KR"]}, "size": 0.875}]
    # A rerun keeps lines appended later (append-only files).
    for fn in ("sizes.jsonl", "regime.jsonl"):
        fp = os.path.join(track, fn)
        if os.path.exists(fp) and any(l.strip() and not json.loads(l).get("placeholder") for l in open(fp, encoding="utf-8")):
            print(f"{fn} already finalised; kept unchanged.")
            if fn == "sizes.jsonl": sizes = None
            else: regime = None
    if sizes is not None: write_jsonl(os.path.join(track, "sizes.jsonl"), sizes)
    if regime is not None: write_jsonl(os.path.join(track, "regime.jsonl"), regime)

    s_aj = r["JPY"] / r["AUD"]; s_nc = r["CHF"] / r["NOK"]
    f_aj = s_aj * (1 + 0.0150 * 30 / 360) / (1 + 0.0485 * 30 / 360)
    f_nc = s_nc * (1 + 0.0000 * 30 / 360) / (1 + 0.0450 * 30 / 360)
    vals = {
        "spot-audjpy": fmt_rate("AUD/JPY", s_aj),
        "fwd-audjpy": fmt_rate("AUD/JPY", f_aj),
        "spot-nokchf": fmt_rate("NOK/CHF", s_nc),
        "fwd-nokchf": fmt_rate("NOK/CHF", f_nc),
        "entry-src": "ECB euro reference rates of 23 Dec 2026",
    }
    page = os.path.join(pkg, "fx-1m", "index.html")
    h = patch_page(page, vals)
    left = []
    h2 = re.sub(r"<script\b.*?<\/script>", "", h, flags=re.S)
    if "PLACEHOLDER" in h2:
        left.append("index.html")
    for fn in tuple(ft.TRACK_FILES) + ("sizes.jsonl", "regime.jsonl"):
        if not os.path.exists(os.path.join(track, fn)):
            left.append(fn + " missing"); continue
        for line in open(os.path.join(track, fn), encoding="utf-8"):
            if line.strip() and json.loads(line).get("placeholder") is True:
                left.append(fn)
    if left:
        print(f"ERROR: placeholder still present in {sorted(set(left))}", file=sys.stderr)
        return 2
    print("No placeholder left in the ledger or the page.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
