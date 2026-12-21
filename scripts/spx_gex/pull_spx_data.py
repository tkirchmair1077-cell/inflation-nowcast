#!/usr/bin/env python3
"""Pull live ^SPX options chain (all expirations), ^SPX daily OHLC, and FRED DTB3.

Primary options and OHLC come from CBOE public delayed-quote JSON using Chrome
TLS impersonation. Yahoo Finance is the fallback. Intermediates are written only
to --work-dir. Nothing from this script is published.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

RETRY_HTTP = frozenset({401, 403, 408, 429, 500, 502, 503, 504})
YAHOO_HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
FRED_DTB3_URLS = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3",
    "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=DTB3",
)
CBOE_OPTIONS_URLS = (
    "https://cdn-api.cboe.com/api/global/delayed_quotes/options/_SPX.json",
    "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json",
)
CBOE_OHLC_URLS = (
    "https://cdn-api.cboe.com/api/global/delayed_quotes/charts/historical/_SPX.json",
    "https://cdn.cboe.com/api/global/delayed_quotes/charts/historical/_SPX.json",
)
CBOE_HEADERS = {
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.cboe.com/",
    "Origin": "https://www.cboe.com",
}
OPTION_SYMBOL_RE = re.compile(r"^(SPXW|SPXO|SPX)(\d{2})(\d{2})(\d{2})([CP])(\d{8})$")
ET = ZoneInfo("America/New_York")
OPTIONS_SOURCE_CBOE = "CBOE delayed quotes (_SPX options)"
OPTIONS_SOURCE_YAHOO = "Yahoo Finance v7 ^SPX options"
OHLC_SOURCE_CBOE = "CBOE historical chart (_SPX)"
OHLC_SOURCE_YAHOO = "Yahoo Finance v8 ^SPX daily chart"
OHLC_SOURCE_CBOE_SESSION = "CBOE delayed quotes session OHLC (_SPX)"


def _sleep_backoff(attempt: int, base: float = 1.5) -> None:
    wait = base * (2 ** attempt)
    print(f"  retry sleep {wait:.1f}s")
    time.sleep(wait)


def chrome_session():
    from curl_cffi import requests as cf_requests

    session = cf_requests.Session(impersonate="chrome")
    session.headers.update(
        {
            "Accept": "application/json,text/plain,*/*",
            "Accept-Language": "en-US,en;q=0.9",
        }
    )
    return session


def chrome_get_json(session, url, params=None, headers=None, timeout=40, retries=4):
    last_err = None
    for attempt in range(retries):
        try:
            resp = session.get(url, params=params, headers=headers, timeout=timeout)
        except Exception as exc:
            last_err = exc
            print(f"GET error {url}: {exc}")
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
        last_err = RuntimeError(f"HTTP {resp.status_code} on {url}")
        print(f"HTTP {resp.status_code} on {url}")
        if resp.status_code in RETRY_HTTP and attempt + 1 < retries:
            _sleep_backoff(attempt)
            continue
        break
    raise RuntimeError(f"Failed after {retries} retries: {url}: {last_err}")


def get_yahoo_session(retries: int = 4):
    """Open a Chrome-impersonated Yahoo session and obtain a cookie + crumb."""
    last_err = None
    for attempt in range(retries):
        session = chrome_session()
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


def fetch_json_retry(session, url, params=None, retries=4, refresh_crumb=None):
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


def _fred_csv_via_curl_cffi(url: str, timeout_s: int = 45) -> str:
    from curl_cffi import requests as cf_requests

    resp = cf_requests.get(
        url,
        impersonate="chrome",
        timeout=timeout_s,
        headers={"Accept": "text/csv,*/*"},
    )
    if resp.status_code != 200:
        raise RuntimeError(f"FRED curl_cffi HTTP {resp.status_code}")
    text = resp.text or ""
    if not text or text.lstrip().startswith("<"):
        raise RuntimeError("FRED curl_cffi response was empty or HTML")
    return text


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


def _parse_fred_dtb3(text: str) -> tuple[str, float]:
    from io import StringIO

    ddf = pd.read_csv(StringIO(text))
    if ddf.shape[1] < 2:
        raise RuntimeError("FRED DTB3 CSV had fewer than 2 columns")
    ddf = ddf.iloc[:, :2].copy()
    ddf.columns = ["date", "DTB3"]
    ddf["DTB3"] = pd.to_numeric(ddf["DTB3"], errors="coerce")
    ddf = ddf.dropna(subset=["DTB3"])
    if ddf.empty:
        raise RuntimeError("FRED DTB3 CSV had no numeric rows")
    last_row = ddf.iloc[-1]
    return str(last_row["date"]), float(last_row["DTB3"])


def fetch_fred_dtb3(retries: int = 6) -> tuple[str, str, float, str]:
    last_err = None
    stamp = int(time.time())
    for attempt in range(retries):
        for base in FRED_DTB3_URLS:
            url = f"{base}&_={stamp}"
            text = None
            try:
                text = _fred_csv_via_curl_cffi(url)
            except Exception as cffi_exc:
                print(
                    f"FRED curl_cffi attempt {attempt + 1}/{retries} failed for {base}: {cffi_exc}"
                )
                try:
                    text = _fred_csv_via_curl(url)
                except Exception as curl_exc:
                    last_err = curl_exc
                    print(
                        f"FRED curl attempt {attempt + 1}/{retries} failed for {base}: {curl_exc}"
                    )
                    continue
            try:
                dtb3_date, dtb3_rate_pct = _parse_fred_dtb3(text)
                if "alfred.stlouisfed.org" in base:
                    source = "ALFRED/FRED live CSV (alfredgraph.csv?id=DTB3)"
                else:
                    source = "FRED live CSV (fredgraph.csv?id=DTB3)"
                return text, dtb3_date, dtb3_rate_pct, source
            except Exception as exc:
                last_err = exc
                print(f"FRED parse attempt {attempt + 1}/{retries} failed for {base}: {exc}")
        if attempt + 1 < retries:
            _sleep_backoff(attempt, base=1.0)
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


def _expiry_still_live(expiry: dt.date, now_et: dt.datetime) -> bool:
    if expiry > now_et.date():
        return True
    if expiry < now_et.date():
        return False
    cash_close = now_et.replace(hour=16, minute=15, second=0, microsecond=0)
    return now_et < cash_close


def _parse_iso_to_unix(value) -> int | None:
    if value in (None, ""):
        return None
    if isinstance(value, (int, float)):
        return int(value)
    text = str(value).strip()
    try:
        stamp = dt.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if stamp.tzinfo is None:
        stamp = stamp.replace(tzinfo=ET)
    return int(stamp.timestamp())


def _cboe_payload(session, urls, timeout=45):
    last_err = None
    for url in urls:
        try:
            return chrome_get_json(
                session, url, headers=CBOE_HEADERS, timeout=timeout, retries=3
            )
        except Exception as exc:
            last_err = exc
            print(f"CBOE fetch failed for {url}: {exc}")
    raise RuntimeError(f"CBOE fetch failed: {last_err}")


def fetch_cboe_options(now_et: dt.datetime) -> dict:
    session = chrome_session()
    payload = _cboe_payload(session, CBOE_OPTIONS_URLS, timeout=60)
    data = payload.get("data") or {}
    options = data.get("options") or []
    if not options:
        raise RuntimeError("CBOE delayed quotes JSON had no options")

    spot = data.get("current_price") or data.get("close")
    if spot is None:
        raise RuntimeError("CBOE delayed quotes JSON had no spot price")
    spot = float(spot)

    rows = []
    expirations = set()
    skipped_expired = 0
    skipped_symbol = 0
    for contract in options:
        symbol = str(contract.get("option") or "")
        match = OPTION_SYMBOL_RE.match(symbol)
        if not match:
            skipped_symbol += 1
            continue
        year = 2000 + int(match.group(2))
        month = int(match.group(3))
        day = int(match.group(4))
        expiry = dt.date(year, month, day)
        if not _expiry_still_live(expiry, now_et):
            skipped_expired += 1
            continue
        opt_type = "call" if match.group(5) == "C" else "put"
        strike = int(match.group(6)) / 1000.0
        expiry_date = expiry.isoformat()
        expiry_ts = int(dt.datetime(year, month, day, tzinfo=dt.timezone.utc).timestamp())
        iv = contract.get("iv")
        try:
            iv = float(iv) if iv is not None else None
        except (TypeError, ValueError):
            iv = None
        if iv is not None and iv <= 0:
            iv = None
        last_price = contract.get("last_trade_price")
        in_the_money = (strike < spot) if opt_type == "call" else (strike > spot)
        rows.append(
            {
                "expiry_ts": expiry_ts,
                "expiry_date": expiry_date,
                "type": opt_type,
                "contractSymbol": symbol,
                "strike": strike,
                "lastPrice": last_price,
                "bid": contract.get("bid"),
                "ask": contract.get("ask"),
                "volume": contract.get("volume"),
                "openInterest": contract.get("open_interest"),
                "impliedVolatility": iv,
                "inTheMoney": in_the_money,
                "lastTradeDate": _parse_iso_to_unix(contract.get("last_trade_time")),
            }
        )
        expirations.add(expiry_date)

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("CBOE chain produced no live contracts")
    last_trade_time = data.get("last_trade_time")
    print(
        f"CBOE chain: {len(df)} live contracts, {len(expirations)} expirations, "
        f"spot={spot}, skipped_expired={skipped_expired}, skipped_symbol={skipped_symbol}"
    )
    return {
        "df": df,
        "spot": spot,
        "spot_time": _parse_iso_to_unix(last_trade_time),
        "spot_high": data.get("high"),
        "spot_low": data.get("low"),
        "spot_prev_close": data.get("prev_day_close"),
        "expirations_total": len(expirations),
        "expirations_fetched": len(expirations),
        "failed_exps": [],
        "session_ohlc": {
            "date": (
                dt.datetime.fromisoformat(str(last_trade_time)).date().isoformat()
                if last_trade_time
                else None
            ),
            "open": data.get("open"),
            "high": data.get("high"),
            "low": data.get("low"),
            "close": data.get("close") or spot,
            "volume": data.get("volume"),
        },
        "source": OPTIONS_SOURCE_CBOE,
    }


def _extract_yahoo_contracts(rows, res, exp_ts):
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


def fetch_yahoo_options() -> dict:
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
        f"Yahoo spot regularMarketPrice: {quote.get('regularMarketPrice')}, "
        f"expirations: {len(exp_timestamps)}"
    )

    rows = []
    failed_exps = []
    first_exp_ts = res0["options"][0]["expirationDate"] if res0.get("options") else None
    fetched_exps = 0
    if first_exp_ts is not None:
        _extract_yahoo_contracts(rows, res0, first_exp_ts)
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
            _extract_yahoo_contracts(rows, res, exp_ts)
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
    if failed_exps:
        raise RuntimeError(
            f"{len(failed_exps)} Yahoo expiration fetches failed; refusing a partial chain"
        )
    return {
        "df": df,
        "spot": quote.get("regularMarketPrice"),
        "spot_time": quote.get("regularMarketTime"),
        "spot_high": quote.get("regularMarketDayHigh"),
        "spot_low": quote.get("regularMarketDayLow"),
        "spot_prev_close": quote.get("regularMarketPreviousClose"),
        "expirations_total": len(exp_timestamps),
        "expirations_fetched": fetched_exps,
        "failed_exps": failed_exps,
        "session_ohlc": None,
        "source": OPTIONS_SOURCE_YAHOO,
        "yahoo_session": session,
        "yahoo_crumb": crumb,
        "yahoo_host": host,
    }


def fetch_cboe_ohlc() -> pd.DataFrame:
    session = chrome_session()
    payload = _cboe_payload(session, CBOE_OHLC_URLS, timeout=45)
    rows = []
    for item in payload.get("data") or []:
        close = pd.to_numeric(item.get("close"), errors="coerce")
        if pd.isna(close) or float(close) <= 0:
            continue
        rows.append(
            {
                "date": str(item.get("date")),
                "open": pd.to_numeric(item.get("open"), errors="coerce"),
                "high": pd.to_numeric(item.get("high"), errors="coerce"),
                "low": pd.to_numeric(item.get("low"), errors="coerce"),
                "close": float(close),
                "volume": pd.to_numeric(item.get("volume"), errors="coerce"),
            }
        )
    df = pd.DataFrame(rows).dropna(subset=["close"])
    if df.empty:
        raise RuntimeError("CBOE historical chart had no usable OHLC rows")
    df = df.tail(23).reset_index(drop=True)
    print(f"CBOE OHLC rows kept: {len(df)} last={df.iloc[-1]['date']}")
    return df


def fetch_yahoo_ohlc(session=None, host=None) -> pd.DataFrame:
    if session is None or host is None:
        session, _crumb, host = get_yahoo_session()
    ohlc_url = f"https://{host}/v8/finance/chart/%5ESPX"
    ohlc_json = fetch_json_retry(
        session,
        ohlc_url,
        params={"range": "1mo", "interval": "1d"},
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
    if ohlc_df.empty:
        raise RuntimeError("Yahoo chart API had no usable OHLC rows")
    print(f"Yahoo OHLC rows kept: {len(ohlc_df)} last={ohlc_df.iloc[-1]['date']}")
    return ohlc_df


def fetch_cboe_session_ohlc(session_ohlc: dict | None) -> pd.DataFrame:
    if not session_ohlc or not session_ohlc.get("date") or session_ohlc.get("close") is None:
        raise RuntimeError("CBOE session OHLC was incomplete")
    df = pd.DataFrame(
        [
            {
                "date": session_ohlc["date"],
                "open": session_ohlc.get("open"),
                "high": session_ohlc.get("high"),
                "low": session_ohlc.get("low"),
                "close": session_ohlc.get("close"),
                "volume": session_ohlc.get("volume"),
            }
        ]
    ).dropna(subset=["close"])
    if df.empty:
        raise RuntimeError("CBOE session OHLC had no close")
    return df


def pull_options(now_et: dt.datetime) -> dict:
    try:
        print("Trying primary options source: CBOE delayed quotes JSON")
        return fetch_cboe_options(now_et)
    except Exception as exc:
        print(f"CBOE options pull failed: {exc}")
        print("Trying fallback options source: Yahoo Finance v7")
        return fetch_yahoo_options()


def pull_ohlc(options_bundle: dict) -> tuple[pd.DataFrame, str]:
    try:
        print("Trying primary OHLC source: CBOE historical chart")
        return fetch_cboe_ohlc(), OHLC_SOURCE_CBOE
    except Exception as exc:
        print(f"CBOE OHLC pull failed: {exc}")
    try:
        print("Trying fallback OHLC source: Yahoo Finance v8 chart")
        session = options_bundle.get("yahoo_session")
        host = options_bundle.get("yahoo_host")
        return fetch_yahoo_ohlc(session=session, host=host), OHLC_SOURCE_YAHOO
    except Exception as exc:
        print(f"Yahoo OHLC pull failed: {exc}")
    print("Trying last-resort OHLC source: CBOE session quote")
    return fetch_cboe_session_ohlc(options_bundle.get("session_ohlc")), OHLC_SOURCE_CBOE_SESSION


def main(argv=None):
    args = parse_args(argv)
    work_dir = resolve_work_dir(args.work_dir)
    pull_utc = dt.datetime.now(dt.timezone.utc)
    now_et = pull_utc.astimezone(ET)
    print(f"Pull started: {pull_utc.isoformat()} UTC")
    print(f"Work dir: {work_dir}")

    options_bundle = pull_options(now_et)
    df = options_bundle["df"]
    raw_csv = work_dir / "spx_options_raw.csv"
    df.to_csv(raw_csv, index=False)
    print(
        f"Saved {len(df)} contracts across {options_bundle['expirations_fetched']}/"
        f"{options_bundle['expirations_total']} expirations to {raw_csv}"
    )

    ohlc_df, ohlc_source = pull_ohlc(options_bundle)
    ohlc_csv = work_dir / "spx_ohlc_recent.csv"
    ohlc_df.to_csv(ohlc_csv, index=False)

    dtb3_text, dtb3_date, dtb3_rate_pct, dtb3_source = fetch_fred_dtb3()
    dtb3_path = work_dir / "fred_DTB3.csv"
    dtb3_path.write_text(dtb3_text, encoding="utf-8")

    meta = {
        "pull_utc": pull_utc.isoformat(),
        "spot_regularMarketPrice": options_bundle["spot"],
        "spot_regularMarketTime": options_bundle["spot_time"],
        "spot_regularMarketDayHigh": options_bundle["spot_high"],
        "spot_regularMarketDayLow": options_bundle["spot_low"],
        "spot_regularMarketPreviousClose": options_bundle["spot_prev_close"],
        "expirations_total": options_bundle["expirations_total"],
        "expirations_fetched": options_bundle["expirations_fetched"],
        "expirations_failed": options_bundle["failed_exps"],
        "contracts_total": int(len(df)),
        "contracts_nonzero_oi": int((df["openInterest"].fillna(0) > 0).sum()) if len(df) else 0,
        "ohlc_last_5": ohlc_df.tail(5).to_dict(orient="records"),
        "options_source": options_bundle["source"],
        "ohlc_source": ohlc_source,
        "dtb3_source": dtb3_source,
        "dtb3_date": dtb3_date,
        "dtb3_rate_pct": dtb3_rate_pct,
    }
    meta_path = work_dir / "spx_fetch_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    if options_bundle["failed_exps"]:
        raise RuntimeError(
            f"{len(options_bundle['failed_exps'])} expiration fetches failed; refusing a partial chain"
        )
    if len(df) <= 5000:
        raise RuntimeError(f"Only {len(df)} contracts pulled; expected more than 5,000")
    return meta


if __name__ == "__main__":
    main()
