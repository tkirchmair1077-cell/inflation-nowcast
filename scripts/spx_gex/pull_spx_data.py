#!/usr/bin/env python3
"""Pull live ^SPX options chain (all expirations), ^SPX daily OHLC, and FRED DTB3.

Intermediates are written only to --work-dir. Nothing from this script is published.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import pandas as pd
import requests

UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
RETRY_HTTP = frozenset({401, 403, 408, 429, 500, 502, 503, 504})
YAHOO_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
FRED_DTB3_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"


def _sleep_backoff(attempt: int, base: float = 1.5) -> None:
    wait = base * (2 ** attempt)
    print(f"  retry sleep {wait:.1f}s")
    time.sleep(wait)


def get_yahoo_session(retries: int = 6):
    """Open a Yahoo session and obtain a cookie + crumb, with retry/backoff."""
    last_err = None
    for attempt in range(retries):
        session = requests.Session()
        session.headers.update(
            {
                "User-Agent": UA,
                "Accept": "application/json,text/plain,*/*",
                "Accept-Language": "en-US,en;q=0.9",
            }
        )
        try:
            session.get("https://fc.yahoo.com", timeout=20)
        except Exception as exc:
            print(f"fc.yahoo.com note (attempt {attempt + 1}/{retries}): {exc}")
        for host in YAHOO_HOSTS:
            try:
                resp = session.get(f"https://{host}/v1/test/getcrumb", timeout=20)
            except Exception as exc:
                last_err = exc
                print(f"crumb fetch error on {host}: {exc}")
                continue
            if resp.status_code == 200:
                crumb = (resp.text or "").strip()
                if crumb and len(crumb) <= 64 and "<" not in crumb:
                    return session, crumb, host
                last_err = RuntimeError(f"invalid crumb from {host!r}: {crumb[:40]!r}")
            else:
                last_err = RuntimeError(f"crumb HTTP {resp.status_code} from {host}")
                print(f"crumb HTTP {resp.status_code} from {host}")
        if attempt + 1 < retries:
            _sleep_backoff(attempt)
    raise RuntimeError(f"Failed to get Yahoo crumb after {retries} attempts: {last_err}")


def fetch_json_retry(session, url, params=None, retries=6, refresh_crumb=None):
    last_err = None
    crumb_refreshed = False
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, timeout=25)
        except Exception as exc:
            last_err = exc
            print(f"GET error {url} params={params}: {exc}")
            if attempt + 1 < retries:
                _sleep_backoff(attempt)
            continue
        if resp.status_code == 200:
            try:
                return resp.json()
            except Exception as exc:
                last_err = exc
                print(f"JSON decode error on {url}: {exc}")
                if attempt + 1 < retries:
                    _sleep_backoff(attempt)
                continue
        if resp.status_code in RETRY_HTTP:
            print(f"HTTP {resp.status_code} on {url} params={params}")
            if (
                resp.status_code in (401, 403)
                and refresh_crumb is not None
                and not crumb_refreshed
            ):
                try:
                    new_session, new_crumb, new_host = refresh_crumb()
                    session.cookies.update(new_session.cookies)
                    session.headers.update(new_session.headers)
                    if params is not None and "crumb" in params:
                        params = dict(params)
                        params["crumb"] = new_crumb
                    crumb_refreshed = True
                    print(f"Refreshed Yahoo crumb from {new_host}")
                except Exception as exc:
                    print(f"Crumb refresh failed: {exc}")
            if attempt + 1 < retries:
                _sleep_backoff(attempt)
            continue
        resp.raise_for_status()
        last_err = RuntimeError(f"HTTP {resp.status_code} on {url}")
    raise RuntimeError(f"Failed after {retries} retries: {url} {params}: {last_err}")


def _fred_csv_via_curl(url: str, timeout_s: int = 45) -> str:
    """FRED is fronted by a bot manager that can stall Python HTTP clients.

    curl over HTTP/1.1 is the fetch path already proven on GitHub Actions.
    """
    if not shutil.which("curl"):
        raise RuntimeError("curl is not available")
    with tempfile.TemporaryDirectory() as tmp:
        body_path = Path(tmp) / "body"
        cmd = [
            "curl",
            "--http1.1",
            "--silent",
            "--show-error",
            "--location",
            "--max-redirs",
            "5",
            "--connect-timeout",
            "10",
            "--max-time",
            str(timeout_s),
            "--header",
            "Accept-Encoding: identity",
            "--header",
            "Cache-Control: no-cache",
            "--header",
            "Pragma: no-cache",
            "--output",
            str(body_path),
            "--write-out",
            "%{http_code}",
            "--",
            url,
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False, timeout=timeout_s + 5)
        body = body_path.read_bytes() if body_path.exists() else b""
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            raise RuntimeError(detail[-1] if detail else f"curl exited {proc.returncode}")
        try:
            code = int(proc.stdout.decode("ascii", "replace").strip())
        except ValueError as exc:
            raise RuntimeError("curl returned a non-numeric HTTP status") from exc
        if code != 200:
            raise RuntimeError(f"FRED curl HTTP {code}")
        if not body or body.lstrip().startswith(b"<"):
            raise RuntimeError("FRED curl response was empty or HTML")
        return body.decode("utf-8")


def fetch_fred_dtb3(retries: int = 6) -> tuple[str, str, float]:
    last_err = None
    stamp = int(time.time())
    url = f"{FRED_DTB3_URL}&_={stamp}"
    for attempt in range(retries):
        text = None
        try:
            text = _fred_csv_via_curl(url)
        except Exception as curl_exc:
            print(f"FRED curl attempt {attempt + 1}/{retries} failed: {curl_exc}")
            try:
                resp = requests.get(
                    url,
                    timeout=30,
                    headers={"User-Agent": UA, "Accept": "text/csv,*/*"},
                )
                resp.raise_for_status()
                text = resp.text
                if not text or text.lstrip().startswith("<"):
                    raise RuntimeError("FRED requests response was empty or HTML")
            except Exception as req_exc:
                last_err = req_exc
                print(f"FRED requests attempt {attempt + 1}/{retries} failed: {req_exc}")
                if attempt + 1 < retries:
                    _sleep_backoff(attempt)
                continue
        try:
            from io import StringIO

            ddf = pd.read_csv(StringIO(text))
            ddf.columns = ["date", "DTB3"]
            ddf["DTB3"] = pd.to_numeric(ddf["DTB3"], errors="coerce")
            ddf = ddf.dropna(subset=["DTB3"])
            if ddf.empty:
                raise RuntimeError("FRED DTB3 CSV had no numeric rows")
            last_row = ddf.iloc[-1]
            return text, str(last_row["date"]), float(last_row["DTB3"])
        except Exception as exc:
            last_err = exc
            print(f"FRED parse attempt {attempt + 1}/{retries} failed: {exc}")
            if attempt + 1 < retries:
                _sleep_backoff(attempt)
    raise RuntimeError(f"FRED DTB3 fetch failed after {retries} attempts: {last_err}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Pull SPX options, OHLC, and FRED DTB3")
    parser.add_argument(
        "--work-dir",
        default=os.environ.get("SPX_GEX_WORK_DIR", ""),
        help="Directory for large intermediate files (never published)",
    )
    return parser.parse_args(argv)


def resolve_work_dir(work_dir: str) -> Path:
    if work_dir:
        path = Path(work_dir)
    else:
        path = Path(tempfile.gettempdir()) / "spx_gex_work"
    path.mkdir(parents=True, exist_ok=True)
    return path


def main(argv=None):
    args = parse_args(argv)
    work_dir = resolve_work_dir(args.work_dir)
    pull_utc = dt.datetime.now(dt.timezone.utc)
    print(f"Pull started: {pull_utc.isoformat()} UTC")
    print(f"Work dir: {work_dir}")

    session, crumb, host = get_yahoo_session()
    print(f"Obtained Yahoo crumb from {host} (len={len(crumb)})")

    def refresh():
        return get_yahoo_session()

    base_url = f"https://{host}/v7/finance/options/%5ESPX"
    first = fetch_json_retry(
        session, base_url, params={"crumb": crumb}, refresh_crumb=refresh
    )
    res0 = first["optionChain"]["result"][0]
    quote = res0["quote"]
    exp_timestamps = res0["expirationDates"]
    print(
        f"Spot regularMarketPrice: {quote.get('regularMarketPrice')}, "
        f"expirations: {len(exp_timestamps)}"
    )

    rows = []
    failed_exps = []

    def extract_contracts(res, exp_ts):
        exp_date = dt.datetime.fromtimestamp(exp_ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        opts = res.get("options", [])
        if not opts:
            return 0
        opt = opts[0]
        cnt = 0
        for opt_type, key in (("call", "calls"), ("put", "puts")):
            for contract in opt.get(key, []):
                rows.append(
                    {
                        "expiry_ts": exp_ts,
                        "expiry_date": exp_date,
                        "type": opt_type,
                        "contractSymbol": contract.get("contractSymbol"),
                        "strike": contract.get("strike"),
                        "lastPrice": contract.get("lastPrice"),
                        "bid": contract.get("bid"),
                        "ask": contract.get("ask"),
                        "volume": contract.get("volume"),
                        "openInterest": contract.get("openInterest"),
                        "impliedVolatility": contract.get("impliedVolatility"),
                        "inTheMoney": contract.get("inTheMoney"),
                        "lastTradeDate": contract.get("lastTradeDate"),
                    }
                )
                cnt += 1
        return cnt

    first_exp_ts = res0["options"][0]["expirationDate"] if res0.get("options") else None
    fetched_exps = 0
    if first_exp_ts is not None:
        extract_contracts(res0, first_exp_ts)
        fetched_exps += 1

    for exp_ts in exp_timestamps:
        if exp_ts == first_exp_ts:
            continue
        try:
            data = fetch_json_retry(
                session,
                base_url,
                params={"date": exp_ts, "crumb": crumb},
                refresh_crumb=refresh,
            )
            res = data["optionChain"]["result"][0]
            extract_contracts(res, exp_ts)
            fetched_exps += 1
        except Exception as exc:
            exp_date = dt.datetime.fromtimestamp(exp_ts, tz=dt.timezone.utc).strftime(
                "%Y-%m-%d"
            )
            print(f"FAILED expiry {exp_date} ({exp_ts}): {exc}")
            failed_exps.append(
                {"expiry_ts": exp_ts, "expiry_date": exp_date, "error": str(exc)}
            )
        time.sleep(0.15)

    df = pd.DataFrame(rows)
    raw_csv = work_dir / "spx_options_raw.csv"
    df.to_csv(raw_csv, index=False)
    print(
        f"Saved {len(df)} contracts across {fetched_exps}/{len(exp_timestamps)} "
        f"expirations to {raw_csv}"
    )

    ohlc_url = f"https://{host}/v8/finance/chart/%5ESPX"
    ohlc_json = fetch_json_retry(
        session,
        ohlc_url,
        params={"range": "1mo", "interval": "1d"},
        refresh_crumb=refresh,
    )
    cres = ohlc_json["chart"]["result"][0]
    ts_list = cres["timestamp"]
    q_ohlc = cres["indicators"]["quote"][0]
    ohlc_rows = []
    for i, ts in enumerate(ts_list):
        day = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d")
        ohlc_rows.append(
            {
                "date": day,
                "open": q_ohlc["open"][i],
                "high": q_ohlc["high"][i],
                "low": q_ohlc["low"][i],
                "close": q_ohlc["close"][i],
                "volume": q_ohlc["volume"][i],
            }
        )
    ohlc_df = pd.DataFrame(ohlc_rows).dropna(subset=["close"])
    ohlc_csv = work_dir / "spx_ohlc_recent.csv"
    ohlc_df.to_csv(ohlc_csv, index=False)

    dtb3_text, dtb3_date, dtb3_rate_pct = fetch_fred_dtb3()
    dtb3_path = work_dir / "fred_DTB3.csv"
    dtb3_path.write_text(dtb3_text, encoding="utf-8")
    dtb3_source = "FRED live CSV (fredgraph.csv?id=DTB3)"

    meta = {
        "pull_utc": pull_utc.isoformat(),
        "spot_regularMarketPrice": quote.get("regularMarketPrice"),
        "spot_regularMarketTime": quote.get("regularMarketTime"),
        "spot_regularMarketDayHigh": quote.get("regularMarketDayHigh"),
        "spot_regularMarketDayLow": quote.get("regularMarketDayLow"),
        "spot_regularMarketPreviousClose": quote.get("regularMarketPreviousClose"),
        "expirations_total": len(exp_timestamps),
        "expirations_fetched": fetched_exps,
        "expirations_failed": failed_exps,
        "contracts_total": int(len(df)),
        "contracts_nonzero_oi": int((df["openInterest"].fillna(0) > 0).sum()) if len(df) else 0,
        "ohlc_last_5": ohlc_df.tail(5).to_dict(orient="records"),
        "dtb3_source": dtb3_source,
        "dtb3_date": dtb3_date,
        "dtb3_rate_pct": dtb3_rate_pct,
    }
    meta_path = work_dir / "spx_fetch_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    if failed_exps:
        raise RuntimeError(
            f"{len(failed_exps)} expiration fetches failed; refusing a partial chain"
        )
    if len(df) <= 5000:
        raise RuntimeError(f"Only {len(df)} contracts pulled; expected more than 5,000")
    return meta


if __name__ == "__main__":
    main()
