"""FIPI-US and FIPI-EA refresh.

The weekday job uses the sealed formula already published in the component
files: fixed baseline, z capped at ±3, fixed weights (not rescaled), and a
carry-forward for any component that has not released a newer value.

A run looks at the release window for one weekday morning (07:00 Europe/Zurich,
back to the previous weekday morning). If nothing in that window released, the
run stops and writes nothing. If something did, only those components are
fetched, with cache bypass, and both indices are rebuilt.
"""

from __future__ import annotations

import csv
import http.client
import io
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from calendar import monthrange
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
ZURICH = ZoneInfo("Europe/Zurich")
NEW_YORK = ZoneInfo("America/New_York")
VALUE_TOL = 5e-5

US_COMPONENTS = ROOT / "staff-fed/fipi/fipi_us_components.csv"
US_HISTORY = ROOT / "staff-fed/fipi/fipi_us_components_history.csv"
US_BLOCKS = ROOT / "staff-fed/fipi/fipi_us_blocks.csv"
US_DASHBOARD = ROOT / "staff-fed/fipi_us/dashboard_latest.json"
US_CHART = ROOT / "staff-fed/fipi_us/fipi_us.png"
US_COMPOSITE_CSV = ROOT / "staff-fed/pressure_commodity/fipi_us_composite.csv"
US_COMPOSITE_JSON = ROOT / "staff-fed/pressure_commodity/fipi_us_composite.json"
US_PRESSURE_CHART = ROOT / "staff-fed/pressure_commodity/fipi_us.png"

EA_COMPONENTS = ROOT / "staff-ecb/fipi/fipi_ea_components.csv"
EA_HISTORY = ROOT / "staff-ecb/fipi/fipi_ea_components_history.csv"
EA_BLOCKS = ROOT / "staff-ecb/fipi/fipi_ea_blocks.csv"
EA_DASHBOARD = ROOT / "staff-ecb/fipi_ea/dashboard_latest.json"
EA_CHART = ROOT / "staff-ecb/fipi_ea/fipi_ea_level_hicp.png"

HEADERS = {
    "User-Agent": "inflation-nowcast-fipi-refresh/1.0",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
}
# Akamai Bot Manager in front of fred.stlouisfed.org completes TLS and then
# holds the response with zero bytes for Python urllib on GitHub Actions
# runners, so response.read() raises TimeoutError ("The read operation timed
# out"). curl's own HTTP/1.1 client is served the CSV. Do not set a custom
# or browser User-Agent on that call: Akamai holds that fingerprint too.
CONNECT_TIMEOUT_S = 10
READ_TIMEOUT_S = 45
FETCH_ATTEMPTS = 3
RETRY_HTTP = frozenset({429, 500, 502, 503, 504})


@dataclass
class Obs:
    ref_month: str
    value: float


def fail(component_id: str, message: str) -> None:
    print(f"FIPI source failed: {component_id}: {message}", file=sys.stderr)
    raise SystemExit(1)


def job_date(as_of: str | None) -> date:
    if as_of:
        return date.fromisoformat(as_of)
    return datetime.now(ZURICH).date()


def job_window(as_of: date) -> tuple[datetime, datetime]:
    """(previous weekday 07:00 Zurich, this weekday 07:00 Zurich]."""
    end = datetime(as_of.year, as_of.month, as_of.day, 7, 0, tzinfo=ZURICH)
    cursor = as_of - timedelta(days=1)
    while cursor.weekday() >= 5:
        cursor -= timedelta(days=1)
    start = datetime(cursor.year, cursor.month, cursor.day, 7, 0, tzinfo=ZURICH)
    return start, end


def in_window(moment: datetime, start: datetime, end: datetime) -> bool:
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=ZURICH)
    return start < moment.astimezone(ZURICH) <= end


def third_thursday(year: int, month: int) -> date:
    first = date(year, month, 1)
    offset = (3 - first.weekday()) % 7
    return first + timedelta(days=offset + 14)


def nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def last_monday(year: int, month: int) -> date:
    last = date(year, month, monthrange(year, month)[1])
    return last - timedelta(days=(last.weekday() - 0) % 7)


def observed(day: date) -> date:
    if day.weekday() == 5:
        return day - timedelta(days=1)
    if day.weekday() == 6:
        return day + timedelta(days=1)
    return day


def us_holidays(year: int) -> set[date]:
    """Federal Reserve close days that also close the H.10 release."""
    days = {
        observed(date(year, 1, 1)),
        nth_weekday(year, 1, 0, 3),
        nth_weekday(year, 2, 0, 3),
        last_monday(year, 5),
        observed(date(year, 6, 19)),
        observed(date(year, 7, 4)),
        nth_weekday(year, 9, 0, 1),
        nth_weekday(year, 10, 0, 2),
        observed(date(year, 11, 11)),
        nth_weekday(year, 11, 3, 4),
        observed(date(year, 12, 25)),
    }
    return days


def is_business_day(day: date) -> bool:
    return day.weekday() < 5 and day not in us_holidays(day.year)


def next_business_day(day: date) -> date:
    cursor = day + timedelta(days=1)
    while not is_business_day(cursor):
        cursor += timedelta(days=1)
    return cursor


def previous_business_day(day: date) -> date:
    cursor = day
    while not is_business_day(cursor):
        cursor -= timedelta(days=1)
    return cursor


def month_end(year: int, month: int) -> date:
    return date(year, month, monthrange(year, month)[1])


def philly_release(year: int, month: int) -> datetime:
    # Philadelphia Fed manufacturing survey, 08:30 America/New_York.
    day = third_thursday(year, month)
    return datetime(day.year, day.month, day.day, 8, 30, tzinfo=NEW_YORK)


def dollar_release(year: int, month: int) -> datetime:
    """H.10 print that completes the month, 16:15 America/New_York the next business day."""
    last = previous_business_day(month_end(year, month))
    published = next_business_day(last)
    return datetime(published.year, published.month, published.day, 16, 15, tzinfo=NEW_YORK)


def nearby_months(as_of: date) -> list[tuple[int, int]]:
    months = []
    for shift in (-1, 0, 1):
        index = as_of.year * 12 + (as_of.month - 1) + shift
        months.append((index // 12, index % 12 + 1))
    return months


class _FetchError(Exception):
    def __init__(self, kind: str, detail: str, *, retry: bool, http_code: int | None = None, body: bytes = b""):
        super().__init__(detail)
        self.kind = kind
        self.retry = retry
        self.http_code = http_code
        self.body = body


def _fred_host(url: str) -> bool:
    host = urllib.parse.urlparse(url).hostname or ""
    return host == "fred.stlouisfed.org" or host.endswith(".stlouisfed.org")


def _fail_fetch(component_id: str, url: str, exc: _FetchError) -> None:
    if exc.http_code is not None:
        detail = exc.body[:180].decode("utf-8", "replace")
        fail(component_id, f"HTTP {exc.http_code} {url} {detail}")
    fail(component_id, f"{exc.kind}: {exc}")


def _fetch_urllib(url: str) -> bytes:
    request = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=READ_TIMEOUT_S) as response:
            return response.read()
    except urllib.error.HTTPError as exc:
        raise _FetchError(
            "HTTP",
            f"HTTP {exc.code}",
            retry=exc.code in RETRY_HTTP,
            http_code=exc.code,
            body=exc.read(180),
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise _FetchError("TimeoutError", "The read operation timed out", retry=True) from exc
        raise _FetchError("URLError", str(exc), retry=True) from exc
    except TimeoutError as exc:
        raise _FetchError("TimeoutError", "The read operation timed out", retry=True) from exc
    except (http.client.HTTPException, OSError) as exc:
        raise _FetchError(type(exc).__name__, str(exc), retry=True) from exc


def _fetch_curl(url: str) -> bytes:
    with tempfile.TemporaryDirectory() as tmp:
        body_path = Path(tmp) / "body"
        command = [
            "curl",
            "--http1.1",
            "--silent",
            "--show-error",
            "--location",
            "--max-redirs", "5",
            "--connect-timeout", str(CONNECT_TIMEOUT_S),
            "--max-time", str(READ_TIMEOUT_S),
            "--header", "Accept-Encoding: identity",
            "--header", "Cache-Control: no-cache",
            "--header", "Pragma: no-cache",
            "--output", str(body_path),
            "--write-out", "%{http_code}",
            "--",
            url,
        ]
        try:
            proc = subprocess.run(
                command,
                capture_output=True,
                check=False,
                timeout=READ_TIMEOUT_S + 5,
            )
        except subprocess.TimeoutExpired as exc:
            raise _FetchError("TimeoutError", "The read operation timed out", retry=True) from exc
        body = body_path.read_bytes() if body_path.exists() else b""
        if proc.returncode == 28:
            raise _FetchError("TimeoutError", "The read operation timed out", retry=True)
        if proc.returncode != 0:
            detail = proc.stderr.decode("utf-8", "replace").strip().splitlines()
            message = detail[-1] if detail else f"curl exited {proc.returncode}"
            raise _FetchError("URLError", message, retry=True)
        status = proc.stdout.decode("ascii", "replace").strip()
        try:
            code = int(status)
        except ValueError:
            code = 0
        if code != 200:
            raise _FetchError(
                "HTTP",
                f"HTTP {code}",
                retry=code in RETRY_HTTP or code == 0,
                http_code=code,
                body=body[:180],
            )
        if not body or body.lstrip().startswith(b"<"):
            raise _FetchError("URLError", "response was empty or HTML, not a data file", retry=True)
        return body


def _fetch(url: str) -> bytes:
    if _fred_host(url) and shutil.which("curl"):
        return _fetch_curl(url)
    return _fetch_urllib(url)


def get_bytes(url: str, component_id: str) -> bytes:
    stamp = int(datetime.now(ZURICH).timestamp())
    joiner = "&" if "?" in url else "?"
    fresh = url + joiner + f"_={stamp}"
    for attempt in range(FETCH_ATTEMPTS):
        try:
            return _fetch(fresh)
        except _FetchError as exc:
            if not exc.retry or attempt + 1 == FETCH_ATTEMPTS:
                _fail_fetch(component_id, url, exc)
            print(
                f"FIPI fetch attempt {attempt + 1}/{FETCH_ATTEMPTS} failed for {component_id}: {exc.kind}: {exc}",
                file=sys.stderr,
            )
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def eurostat_csv_stamp(dataset: str, key: str, component_id: str) -> datetime:
    url = (
        "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
        f"{dataset}/{key}?format=SDMX-CSV&startPeriod=2026-01&detail=dataonly"
    )
    text = get_bytes(url, component_id).decode("utf-8", "replace")
    line = text.splitlines()[1]
    stamp = line.split(",")[1].strip()
    parsed = datetime.strptime(stamp, "%d/%m/%y %H:%M:%S")
    return parsed.replace(tzinfo=ZURICH)


def eurostat_json_stamp(url: str, component_id: str) -> datetime:
    payload = json.loads(get_bytes(url, component_id).decode("utf-8"))
    stamp = payload.get("updated")
    if not stamp:
        fail(component_id, "Eurostat payload has no updated timestamp")
    parsed = datetime.fromisoformat(stamp)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=ZURICH)
    return parsed


def due_components(as_of: date) -> list[str]:
    """Component ids whose official release falls in this morning's window."""
    start, end = job_window(as_of)
    due: list[str] = []
    for year, month in nearby_months(as_of):
        if in_window(philly_release(year, month), start, end):
            due.append("c02_philly_future_prices_recd")
        if in_window(dollar_release(year, month), start, end):
            due.append("c12_usd_neg_6m_logchg")
    eurostat = [
        ("K1", "ei_bsin_m_r2", "M.BS-ISPE.SA.BAL.EA21", "csv"),
        ("K2", "ei_bsse_m_r2", "M.BS-PE3M.SA.BAL.EA21", "csv"),
        ("K3", "ei_bsrt_m_r2", "M.BS-RPE.SA.BAL.EA21", "csv"),
        ("K7", "ei_bsse_q_r2", "Q.BS-FLB3-PC.NSA.BAL.EA21", "csv"),
        (
            "R1_PPI",
            "",
            "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
            "sts_inppd_m?format=JSON&geo=EA21&nace_r2=MIG_ING&unit=I21&sinceTimePeriod=2026-10",
            "json",
        ),
        (
            "R2_IMP",
            "",
            "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
            "sts_inpi_m?format=JSON&geo=EA21&indic_bt=PRC_IMP_NEU&cpa2_1=CPA_B-D&unit=I21&sinceTimePeriod=2026-10",
            "json",
        ),
    ]
    for component_id, dataset, key, kind in eurostat:
        if kind == "csv":
            stamp = eurostat_csv_stamp(dataset, key, component_id)
        else:
            stamp = eurostat_json_stamp(key, component_id)
        if in_window(stamp, start, end):
            due.append(component_id)
    # Preserve a stable order and drop duplicates.
    seen: list[str] = []
    for component_id in due:
        if component_id not in seen:
            seen.append(component_id)
    return seen


def parse_fred(text: str) -> list[tuple[date, float]]:
    rows = []
    for line in text.splitlines()[1:]:
        if not line or "," not in line:
            continue
        raw_date, raw_value = line.split(",", 1)
        if raw_value in ("", "."):
            continue
        rows.append((date.fromisoformat(raw_date), float(raw_value)))
    if not rows:
        raise ValueError("FRED file has no observations")
    return rows


def fred_series(series_id: str, component_id: str) -> list[tuple[date, float]]:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    return parse_fred(get_bytes(url, component_id).decode("utf-8"))


def month_key(day: date) -> str:
    return f"{day.year}-{day.month:02d}"


def fetch_philly() -> Obs:
    rows = fred_series("PRFDFSA066MSFRBPHI", "c02_philly_future_prices_recd")
    day, value = rows[-1]
    return Obs(month_key(day), value)


def fetch_dollar() -> Obs:
    rows = fred_series("DTWEXBGS", "c12_usd_neg_6m_logchg")
    by_month: dict[str, list[float]] = {}
    for day, value in rows:
        by_month.setdefault(month_key(day), []).append(value)
    latest_day = rows[-1][0]
    complete = []
    for key, values in by_month.items():
        year, month = (int(part) for part in key.split("-"))
        if date(year, month, monthrange(year, month)[1]) <= latest_day:
            complete.append(key)
    complete.sort()
    if len(complete) < 7:
        fail("c12_usd_neg_6m_logchg", "not enough complete months")
    latest = complete[-1]
    year, month = (int(part) for part in latest.split("-"))
    lag_index = year * 12 + (month - 1) - 6
    lag = f"{lag_index // 12}-{lag_index % 12 + 1:02d}"
    if lag not in by_month:
        fail("c12_usd_neg_6m_logchg", f"missing lag month {lag}")
    current = sum(by_month[latest]) / len(by_month[latest])
    previous = sum(by_month[lag]) / len(by_month[lag])
    return Obs(latest, -100.0 * math.log(current / previous))


def fetch_balance(dataset: str, key: str, component_id: str, quarterly: bool = False) -> Obs:
    url = (
        "https://ec.europa.eu/eurostat/api/dissemination/sdmx/2.1/data/"
        f"{dataset}/{key}?format=SDMX-CSV&startPeriod=2024-01&detail=dataonly"
    )
    text = get_bytes(url, component_id).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(text)))
    if not rows:
        fail(component_id, "Eurostat returned no rows")
    rows.sort(key=lambda row: row["TIME_PERIOD"])
    last = rows[-1]
    period = last["TIME_PERIOD"]
    if quarterly:
        year, quarter = period.split("-Q")
        middle = {"1": "02", "2": "05", "3": "08", "4": "11"}[quarter]
        ref = f"{year}-{middle}"
    else:
        ref = period
    return Obs(ref, float(last["OBS_VALUE"]))


def eurostat_series(url: str, component_id: str) -> dict[str, float]:
    payload = json.loads(get_bytes(url, component_id).decode("utf-8"))
    dims = payload["dimension"]
    ids = payload["id"]
    sizes = payload["size"]
    stride = [1] * len(sizes)
    for index in range(len(sizes) - 2, -1, -1):
        stride[index] = stride[index + 1] * sizes[index + 1]
    inverse = {
        name: {position: label for label, position in dims[name]["category"]["index"].items()}
        for name in ids
    }
    series: dict[str, float] = {}
    for key, value in payload["value"].items():
        cursor = int(key)
        labels = []
        for step in stride:
            labels.append(cursor // step)
            cursor %= step
        record = {name: inverse[name][pos] for name, pos in zip(ids, labels)}
        series[record["time"]] = float(value)
    return series


def six_month_log(series: dict[str, float], component_id: str) -> Obs:
    months = sorted(series)
    if not months:
        fail(component_id, "Eurostat series is empty")
    for ref in reversed(months):
        year, month = (int(part) for part in ref.split("-"))
        lag_index = year * 12 + (month - 1) - 6
        lag = f"{lag_index // 12}-{lag_index % 12 + 1:02d}"
        if lag in series and series[lag] > 0 and series[ref] > 0:
            return Obs(ref, 100.0 * math.log(series[ref] / series[lag]))
    fail(component_id, "no 6-month pair")
    raise AssertionError("unreachable")


def fetch_ppi() -> Obs:
    url = (
        "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
        "sts_inppd_m?format=JSON&geo=EA21&nace_r2=MIG_ING&unit=I21&sinceTimePeriod=2024-01"
    )
    return six_month_log(eurostat_series(url, "R1_PPI"), "R1_PPI")


def fetch_import_prices() -> Obs:
    url = (
        "https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/"
        "sts_inpi_m?format=JSON&geo=EA21&indic_bt=PRC_IMP_NEU&cpa2_1=CPA_B-D"
        "&unit=I21&sinceTimePeriod=2024-01"
    )
    return six_month_log(eurostat_series(url, "R2_IMP"), "R2_IMP")


FETCHERS = {
    "c02_philly_future_prices_recd": fetch_philly,
    "c12_usd_neg_6m_logchg": fetch_dollar,
    "K1": lambda: fetch_balance("ei_bsin_m_r2", "M.BS-ISPE.SA.BAL.EA21", "K1"),
    "K2": lambda: fetch_balance("ei_bsse_m_r2", "M.BS-PE3M.SA.BAL.EA21", "K2"),
    "K3": lambda: fetch_balance("ei_bsrt_m_r2", "M.BS-RPE.SA.BAL.EA21", "K3"),
    "K7": lambda: fetch_balance("ei_bsse_q_r2", "Q.BS-FLB3-PC.NSA.BAL.EA21", "K7", quarterly=True),
    "R1_PPI": fetch_ppi,
    "R2_IMP": fetch_import_prices,
}


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        fields = list(reader.fieldnames or [])
        return fields, list(reader)


def write_csv(path: Path, fields: list[str], rows: list[dict[str, str]]) -> None:
    sample = path.read_bytes()[:200] if path.exists() else b""
    newline = "\r\n" if b"\r\n" in sample else "\n"
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator=newline, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    path.write_bytes(buffer.getvalue().encode())


def num(text: str) -> float:
    return float(text)


def fmt(value: float, digits: int = 6) -> str:
    text = f"{value:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("", "-0"):
        return "0"
    return text


def capped_z(value: float, mean: float, sd: float) -> tuple[float, float, bool]:
    raw = (value - mean) / sd
    capped = max(-3.0, min(3.0, raw))
    return raw, capped, abs(raw) > 3.0 + 1e-12


def changed(old: float, new: float) -> bool:
    return abs(old - new) > VALUE_TOL


def retrieved_stamp(as_of: date) -> str:
    moment = datetime(as_of.year, as_of.month, as_of.day, 7, 0, tzinfo=ZURICH)
    return moment.strftime("%Y-%m-%d %H:%M:%S %z")


def month_diff(later: str, earlier: str) -> int:
    later_year, later_month = (int(part) for part in later.split("-")[:2])
    earlier_year, earlier_month = (int(part) for part in earlier.split("-"))
    return (later_year * 12 + later_month) - (earlier_year * 12 + earlier_month)


def apply_us(as_of: date, updates: dict[str, Obs]) -> bool:
    fields, rows = read_csv(US_COMPONENTS)
    by_id = {row["component_id"]: row for row in rows}
    moved = False
    for component_id, obs in updates.items():
        row = by_id[component_id]
        if changed(num(row["latest_value"]), obs.value) or row["ref_month"] != obs.ref_month:
            moved = True
            raw, capped, at_cap = capped_z(obs.value, num(row["baseline_mean"]), num(row["baseline_sd"]))
            row["latest_value"] = fmt(obs.value, 6)
            row["ref_month"] = obs.ref_month
            row["latest_ref_month"] = obs.ref_month
            row["z_raw"] = fmt(raw, 6)
            row["z_capped"] = fmt(capped, 6)
            row["at_cap"] = "1.0" if at_cap else "0.0"
            row["contribution"] = fmt(capped / 12.0, 6)
            row["new_release_this_month"] = "1.0"
            row["carried_forward"] = "0.0"
            row["retrieved_at"] = retrieved_stamp(as_of)
    if not moved:
        return False
    publish_us(fields, rows, as_of)
    return True


def publish_us(fields: list[str], rows: list[dict[str, str]], as_of: date) -> None:
    """Write the US history, blocks, dashboard, composite and charts from the component rows."""
    by_id = {row["component_id"]: row for row in rows}
    info = as_of.isoformat()
    components = [row for row in rows if row["component_id"] != "SUM"]
    composite = sum(num(row["contribution"]) for row in components)
    new_count = sum(1 for row in components if num(row["new_release_this_month"]) >= 0.5)
    carried = [row for row in components if num(row["carried_forward"]) >= 0.5]
    incomplete = len(carried) > 0
    coverage = new_count / 12.0
    for row in components:
        row["info_date"] = info
        row["data_age_months"] = f"{month_diff(info, row['ref_month']):.1f}"
        row["incomplete_info_date"] = "1" if incomplete else "0"

    history_fields, history = read_csv(US_HISTORY)
    anchor = history[-4] if history[-1].get("incomplete") == "1" else history[-3]
    for row in components:
        earlier = num(anchor[row["name"]])
        if abs(num(row["contribution_3_info_dates_earlier"]) - earlier) > VALUE_TOL:
            row["contribution_3_info_dates_earlier"] = fmt(earlier, 6)
        delta = num(row["contribution"]) - earlier
        if abs(num(row["change_3m"]) - delta) > VALUE_TOL:
            row["change_3m"] = fmt(delta, 6)
    total = by_id["SUM"]
    total["info_date"] = info
    total["contribution"] = fmt(composite, 6)
    total["coverage_new_weight"] = f"{coverage:.6f}"
    total["change_3m"] = fmt(composite - num(anchor["FIPI-US composite"]), 6)
    total["weight"] = "12.0"
    write_csv(US_COMPONENTS, fields, rows)

    point = {name: "" for name in history_fields}
    point["info_date"] = info
    for row in components:
        point[row["name"]] = fmt(num(row["contribution"]), 6)
    point["FIPI-US composite"] = fmt(composite, 6)
    point["incomplete"] = "1" if incomplete else "0"
    if history[-1].get("incomplete") == "1":
        history[-1] = point
    else:
        history.append(point)
    write_csv(US_HISTORY, history_fields, history)

    previous = history[-2]
    block_fields, blocks = read_csv(US_BLOCKS)
    contrib = {row["component_id"]: num(row["contribution"]) for row in components}
    for block in blocks:
        if block["row_type"] == "component":
            latest = contrib[block["component_id"]]
            prior = num(previous[by_id[block["component_id"]]["name"]])
            block["info_date_latest"] = info
            block["contribution_latest"] = fmt(latest, 6)
            block["change_1m"] = fmt(latest - prior, 6)
    for block in blocks:
        if block["row_type"] != "block":
            continue
        members = [
            item for item in blocks
            if item["row_type"] == "component" and item["block"] == block["block"]
        ]
        latest = sum(num(item["contribution_latest"]) for item in members)
        prior = sum(num(item["contribution_previous"]) for item in members)
        block["info_date_latest"] = info
        block["contribution_latest"] = fmt(latest, 6)
        block["change_1m"] = fmt(latest - prior, 6)
    for block in blocks:
        if block["row_type"] == "total":
            prior = num(previous["FIPI-US composite"])
            block["info_date_latest"] = info
            block["contribution_latest"] = fmt(composite, 6)
            block["change_1m"] = fmt(composite - prior, 6)
    write_csv(US_BLOCKS, block_fields, blocks)

    composite_fields, composite_rows = read_csv(US_COMPOSITE_CSV)
    comp_point = {"T": info, "FIPI": fmt(composite, 6), "incomplete": "1" if incomplete else "0"}
    if composite_rows[-1].get("incomplete") == "1":
        composite_rows[-1] = comp_point
    else:
        composite_rows.append(comp_point)
    write_csv(US_COMPOSITE_CSV, composite_fields, composite_rows)
    update_us_json(info, composite, new_count, carried, components, incomplete, previous)
    write_us_charts(composite_rows)


def update_us_json(info, composite, new_count, carried, components, incomplete, previous) -> None:
    dashboard = json.loads(US_DASHBOARD.read_text())
    latest = dashboard["latest"]
    latest["info_date"] = info
    latest["value"] = round(composite, 3)
    mom_anchor = num(previous["FIPI-US composite"])
    # previous here is one row before the latest history row, which is the last
    # complete month. MOM3 is three history rows back from the latest point.
    history_fields, history = read_csv(US_HISTORY)
    del history_fields
    latest["mom3"] = round(composite - num(history[-4]["FIPI-US composite"]), 3)
    latest["incomplete"] = incomplete
    latest["coverage_new_weight"] = round(new_count / 12.0, 4)
    latest["n_new"] = new_count
    latest["n_components"] = 12
    name_by_id = {}
    for item in list(latest.get("carried_components") or []) + list(latest.get("components") or []):
        if item.get("id") and item.get("component"):
            name_by_id.setdefault(item["id"], item["component"])
    latest["carried_components"] = [
        {
            "id": row["component_id"].split("_", 1)[0],
            "component": name_by_id.get(row["component_id"].split("_", 1)[0], row["name"]),
            "ref_month": row["ref_month"],
        }
        for row in carried
    ]
    flags = {row["component_id"].split("_", 1)[0]: row for row in components}
    for item in latest.get("components", []):
        row = flags.get(item.get("id"))
        if not row:
            continue
        item["latest_ref_month"] = row["ref_month"]
        item["retrieved_at"] = row["retrieved_at"]
        item["new_release_this_month"] = num(row["new_release_this_month"]) >= 0.5
    latest["method_note"] = (
        "Method: carry-forward at fixed weights (1/12 each): a component without a new "
        "release for this month keeps its latest released value; baseline and ±3 caps are "
        "unchanged. The point is replaced by the complete value once all components are out."
    )
    US_DASHBOARD.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n")

    composite_json = json.loads(US_COMPOSITE_JSON.read_text())
    point = {"T": info, "FIPI": round(composite, 6), "incomplete": incomplete}
    if composite_json["history"] and composite_json["history"][-1].get("incomplete"):
        composite_json["history"][-1] = point
    else:
        composite_json["history"].append(point)
        composite_json["n"] = len(composite_json["history"])
    composite_json["latest_info_date"] = info
    composite_json["latest"] = round(composite, 6)
    composite_json["latest_incomplete"] = incomplete
    composite_json["coverage_new_weight"] = round(new_count / 12.0, 4)
    composite_json["n_new"] = new_count
    composite_json["n_components"] = 12
    composite_json["carried_components_ref"] = ";".join(
        f"{row['component_id']}:{row['ref_month']}" for row in carried
    )
    composite_json["last_complete_info_date"] = history[-2]["info_date"]
    composite_json["last_complete"] = round(num(history[-2]["FIPI-US composite"]), 6)
    US_COMPOSITE_JSON.write_text(json.dumps(composite_json, indent=1, ensure_ascii=False) + "\n")
    del mom_anchor


def write_us_charts(composite_rows: list[dict[str, str]]) -> None:
    series = [(row["T"], num(row["FIPI"]), row.get("incomplete") == "1") for row in composite_rows]
    pce = fred_yoy("PCEPI", "c_pce")
    core = fred_yoy("PCEPILFE", "c_pce_core")
    US_CHART.write_bytes(render_chart(
        series,
        "FIPI-US",
        "FIPI-US (V12R, fixed 2000–2019 baseline, H2)",
        extra=[("Headline PCE y/y", pce), ("Core PCE y/y", core)],
        size=(13.0667, 6.475),
    ))
    US_PRESSURE_CHART.write_bytes(render_chart(
        series,
        "FIPI-US",
        "FIPI-US composite",
        extra=[],
        size=(10.0, 4.6),
    ))


def fred_yoy(series_id: str, component_id: str) -> list[tuple[str, float]]:
    rows = fred_series(series_id, component_id)
    by_month = {month_key(day): value for day, value in rows}
    points = []
    for key in sorted(by_month):
        year, month = (int(part) for part in key.split("-"))
        lag_index = year * 12 + (month - 1) - 12
        lag = f"{lag_index // 12}-{lag_index % 12 + 1:02d}"
        if lag in by_month and by_month[lag]:
            points.append((f"{key}-01", 100.0 * (by_month[key] / by_month[lag] - 1.0)))
    return points


def render_chart(series, ylabel, title, extra, size) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dates = [datetime.fromisoformat(day) for day, _, _ in series]
    values = [value for _, value, _ in series]
    figure, axis = plt.subplots(figsize=size, dpi=120)
    axis.plot(dates, values, color="#1f4e79", linewidth=1.6, label=ylabel)
    axis.axhline(0.5, color="#b0b0b0", linewidth=0.6)
    axis.axhline(-0.5, color="#b0b0b0", linewidth=0.6)
    axis.axhline(0.0, color="#d0d0d0", linewidth=0.5)
    if series[-1][2]:
        axis.scatter([dates[-1]], [values[-1]], s=28, color="#c0392b", zorder=3, label="Incomplete")
    axis.set_title(title)
    axis.set_ylabel(ylabel)
    axis.grid(True, axis="y", linewidth=0.4, alpha=0.5)
    if extra:
        twin = axis.twinx()
        colors = ("#e67e22", "#1abc9c")
        for (label, points), color in zip(extra, colors):
            if not points:
                continue
            twin.plot(
                [datetime.fromisoformat(day) for day, _ in points],
                [value for _, value in points],
                color=color,
                linewidth=1.0,
                alpha=0.85,
                label=label,
            )
        twin.set_ylabel("Percent")
        handles, labels = axis.get_legend_handles_labels()
        twin_handles, twin_labels = twin.get_legend_handles_labels()
        axis.legend(handles + twin_handles, labels + twin_labels, loc="upper left", frameon=False, fontsize=8)
    else:
        axis.legend(loc="upper left", frameon=False, fontsize=8)
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", metadata={"Date": None, "Creation Time": None})
    plt.close(figure)
    return buffer.getvalue()


def apply_ea(as_of: date, updates: dict[str, Obs]) -> bool:
    fields, rows = read_csv(EA_COMPONENTS)
    by_id = {row["component_id"]: row for row in rows}
    moved = False
    for component_id, obs in updates.items():
        row = by_id[component_id]
        old = num(row["latest_value"]) if row["latest_value"] else None
        if old is None or changed(old, obs.value) or row["ref_month"] != obs.ref_month:
            if old is not None and not changed(old, obs.value) and row["ref_month"] == obs.ref_month:
                continue
            moved = True
            raw, capped, at_cap = capped_z(obs.value, num(row["baseline_mean"]), num(row["baseline_sd"]))
            weight = num(row["weight"])
            row["latest_value"] = fmt(obs.value, 6)
            row["ref_month"] = obs.ref_month
            row["z_raw"] = fmt(raw, 6)
            row["z_capped"] = fmt(capped, 6)
            row["at_cap"] = "1.0" if at_cap else "0.0"
            row["contribution"] = fmt(capped * weight, 6)
    if not moved:
        return False

    components = [row for row in rows if row["component_id"] != "SUM"]
    target = max(row["ref_month"] for row in components if row["ref_month"])
    info = as_of.isoformat()
    carried = []
    for row in components:
        row["info_date"] = info
        if row["ref_month"]:
            row["data_age_months"] = fmt(month_diff(target, row["ref_month"]), 1)
        if row["component_id"] != "K10" and row["ref_month"] < target:
            carried.append(row)
    weight_carried = sum(num(row["weight"]) for row in carried)
    coverage = 1.0 - weight_carried
    composite = sum(num(row["contribution"]) for row in components if row["contribution"])
    ex_energy = sum(
        num(row["contribution"]) for row in components
        if row["component_id"] != "K10" and row["contribution"]
    )
    total = by_id["SUM"]
    total["info_date"] = info
    total["contribution"] = fmt(composite, 6)
    write_csv(EA_COMPONENTS, fields, rows)

    history_fields, history = read_csv(EA_HISTORY)
    point = {name: history[-1][name] for name in history_fields}
    point["info_date"] = target[:7] + "-28" if False else _month_end_label(target)
    for row in components:
        if row["name"] in point and row["component_id"] != "K10":
            point[row["name"]] = fmt(num(row["contribution"]), 6)
    point["FIPI-EA excluding energy"] = fmt(ex_energy, 6)
    if history[-1]["info_date"][:7] == target:
        history[-1] = point
    else:
        history.append(point)
    write_csv(EA_HISTORY, history_fields, history)
    update_ea_dashboard(info, target, composite, ex_energy, coverage, carried, components)
    write_ea_chart(history)
    return True


def _month_end_label(ref_month: str) -> str:
    year, month = (int(part) for part in ref_month.split("-"))
    return month_end(year, month).isoformat()


def update_ea_dashboard(info, target, composite, ex_energy, coverage, carried, components) -> None:
    dashboard = json.loads(EA_DASHBOARD.read_text())
    latest = dashboard["latest"]
    history_fields, history = read_csv(EA_HISTORY)
    del history_fields
    anchor = history[-4]["FIPI-EA excluding energy"] if len(history) >= 4 else history[0]["FIPI-EA excluding energy"]
    latest["info_date"] = _month_end_label(target)
    latest["value"] = round(composite, 3)
    latest["mom3"] = round(ex_energy - num(anchor), 3)
    latest["incomplete"] = len(carried) > 0
    latest["coverage"] = round(coverage, 3)
    latest["target_month"] = target
    latest["carried"] = [{"id": row["component_id"], "ref_month": row["ref_month"]} for row in carried]
    latest["data_as_of"] = info
    latest["method_note"] = (
        "Latest month: components without a release for that month keep their latest "
        "released z-score (carry-forward, fixed weights, baseline and z-caps unchanged); "
        "the point is marked incomplete, coverage = weight share of components released "
        "for that month."
    )
    by_id = {row["component_id"]: row for row in components}
    for item in dashboard.get("components", []):
        row = by_id.get(item.get("id"))
        if not row or not row["latest_value"]:
            continue
        item["ref"] = row["ref_month"]
        item["value"] = round(num(row["latest_value"]), 3)
        item["contrib"] = round(num(row["contribution"]), 3)
    dashboard["contrib_sum"] = round(composite, 3)
    EA_DASHBOARD.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n")


def write_ea_chart(history: list[dict[str, str]]) -> None:
    series = [
        (row["info_date"], num(row["FIPI-EA excluding energy"]), False)
        for row in history
    ]
    series[-1] = (series[-1][0], series[-1][1], True)
    EA_CHART.write_bytes(render_chart(
        series,
        "FIPI-EA ex energy",
        "FIPI-EA (fixed baseline, H2), latest point uses carry-forward",
        extra=[],
        size=(12.0, 5.6),
    ))


def rebuild_us() -> int:
    """Rewrite US history, dashboard and charts from the component file."""
    fields, rows = read_csv(US_COMPONENTS)
    components = [row for row in rows if row["component_id"] != "SUM"]
    composite = sum(num(row["contribution"]) for row in components)
    stored = num(next(row["contribution"] for row in rows if row["component_id"] == "SUM"))
    if changed(composite, stored):
        print(f"FIPI-US component sum {composite:.6f} disagrees with SUM {stored:.6f}", file=sys.stderr)
        return 1
    info = date.fromisoformat(components[0]["info_date"])
    publish_us(fields, rows, info)
    print(f"FIPI-US composite {stored:.6f}")
    return 0


def rebuild_ea() -> int:
    fields, rows = read_csv(EA_COMPONENTS)
    del fields
    components = [row for row in rows if row["component_id"] != "SUM" and row["contribution"]]
    composite = sum(num(row["contribution"]) for row in components)
    stored = num(next(row["contribution"] for row in rows if row["component_id"] == "SUM"))
    if changed(composite, stored):
        print(f"FIPI-EA component sum {composite:.6f} disagrees with SUM {stored:.6f}", file=sys.stderr)
        return 1
    print(f"FIPI-EA composite {stored:.6f} matches the component file")
    return 0


def refresh(as_of: str | None = None) -> int:
    day = job_date(as_of)
    if day.weekday() >= 5 and as_of is None:
        print(f"{day.isoformat()} is a weekend. No release window. No commit.")
        return 0
    start, end = job_window(day)
    print(f"FIPI window {start.isoformat()} < release <= {end.isoformat()}")
    due = due_components(day)
    if not due:
        print("No FIPI component has a new release in this window. No commit.")
        return 0
    print("Releases in window: " + ", ".join(due))
    updates: dict[str, Obs] = {}
    for component_id in due:
        fetcher = FETCHERS.get(component_id)
        if fetcher is None:
            fail(component_id, "no fetcher")
        obs = fetcher()
        print(f"fetched {component_id} ref_month={obs.ref_month} value={obs.value:.6f}")
        updates[component_id] = obs
    us_ids = {key for key in updates if key.startswith("c")}
    ea_ids = {key for key in updates if key not in us_ids}
    wrote_us = apply_us(day, {key: updates[key] for key in us_ids}) if us_ids else False
    wrote_ea = apply_ea(day, {key: updates[key] for key in ea_ids}) if ea_ids else False
    if not wrote_us and not wrote_ea:
        print("Fetched releases match the stored values. No commit.")
        return 0
    # Both indices are checked even when only one side received a release.
    if rebuild_us() != 0 or rebuild_ea() != 0:
        return 1
    print("Rebuilt FIPI-US and FIPI-EA.")
    return 0
