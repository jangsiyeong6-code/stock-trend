"""Slow, resumable Google Trends collector (search term "<TICKER> stock", US, web, last 5 years, weekly).

One ticker per request, 45-90 s apart, exponential backoff on 429/blocks. Each ticker is saved to
its own file under the staging folder, so the run can be stopped and restarted at any time.
Tickers whose 5-year mean is below 5 are marked "검색량 낮음" (excluded later; raw file is kept).
"""
import argparse
import csv
import json
import random
import sys
import time
from datetime import UTC, date, datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent
STAGING = ROOT / "refresh-data" / "trends_staging"
TARGETS = ROOT / "data" / "trends_targets.csv"
LOW_MEAN = 5
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
API = "https://trends.google.com/trends/api"


class Blocked(Exception):
    pass


def parse_timeline(payload):
    """Return [(week_start_iso, value)] from a widgetdata/multiline response body."""
    text = payload[payload.index("{"):] if "{" in payload else ""
    try:
        points = json.loads(text)["default"]["timelineData"]
    except (ValueError, KeyError) as exc:
        raise ValueError(f"unexpected response: {payload[:120]!r}") from exc
    rows = []
    for p in points:
        week = datetime.fromtimestamp(int(p["time"]), UTC).date()
        rows.append((week.isoformat(), int(p["value"][0])))
    if not rows or any(date.fromisoformat(w).weekday() != 6 for w, _ in rows):
        raise ValueError("weeks must be Sundays (weekly resolution)")
    return rows


def mean_value(rows):
    return sum(v for _, v in rows) / len(rows)


def is_done(ticker, staging):
    return (staging / f"{ticker}.csv").exists()


def remaining(tickers, staging):
    return [t for t in tickers if not is_done(t, staging)]


def write_ticker(ticker, rows, staging):
    staging.mkdir(parents=True, exist_ok=True)
    tmp = staging / f"{ticker}.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["week", ticker])
        w.writerows(rows)
    tmp.replace(staging / f"{ticker}.csv")  # atomic: a file exists only when complete


def read_targets(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        return [r["symbol"] for r in csv.DictReader(f)]


class Client:
    def __init__(self):
        self.s = requests.Session()
        self.s.headers["User-Agent"] = UA
        self.s.get("https://trends.google.com/trends/explore?geo=US", timeout=30)  # sets NID cookie

    def _get(self, url, params):
        r = self.s.get(url, params=params, timeout=40)
        if r.status_code == 429 or "<html" in r.text[:200].lower():
            raise Blocked(f"HTTP {r.status_code}")
        r.raise_for_status()
        return r.text

    def fetch(self, ticker):
        req = {"comparisonItem": [{"keyword": f"{ticker} stock", "geo": "US", "time": "today 5-y"}],
               "category": 0, "property": ""}
        body = self._get(f"{API}/explore", {"hl": "en-US", "tz": "300", "req": json.dumps(req)})
        widget = next(w for w in json.loads(body[body.index("{"):])["widgets"] if w["id"] == "TIMESERIES")
        data = self._get(f"{API}/widgetdata/multiline", {
            "hl": "en-US", "tz": "300", "req": json.dumps(widget["request"]), "token": widget["token"]})
        return parse_timeline(data)


def save_status(staging, state):
    staging.mkdir(parents=True, exist_ok=True)
    (staging / "status.json").write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def log(staging, msg):
    line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
    print(line, flush=True)


def run(tickers, staging, client=None, sleep=time.sleep, delay=(45, 90), backoff=(300, 3600)):
    staging = Path(staging)
    todo = remaining(tickers, staging)
    state = {"total": len(tickers), "done": len(tickers) - len(todo), "remaining": len(todo),
             "failed": [], "low_volume": [], "last_error": None, "updated": None}
    client = client or Client()
    wait = backoff[0]
    for t in todo:
        while True:
            try:
                rows = client.fetch(t)
                break
            except Blocked as exc:
                state["last_error"] = f"{t}: {exc} (backoff {wait}s)"
                log(staging, f"BLOCKED {t}: {exc}; sleeping {wait}s")
                save_status(staging, state)
                sleep(wait)
                wait = min(wait * 2, backoff[1])
                client = Client()
            except Exception as exc:  # parse / network error: record and move on
                state["failed"].append(t)
                state["last_error"] = f"{t}: {exc}"
                log(staging, f"FAILED {t}: {exc}")
                rows = None
                break
        if rows is not None:
            wait = backoff[0]
            write_ticker(t, rows, staging)
            m = mean_value(rows)
            low = m < LOW_MEAN
            if low:
                state["low_volume"].append(t)
            state["done"] += 1
            log(staging, f"OK {t} weeks={len(rows)} mean={m:.1f}{' 검색량 낮음' if low else ''}")
        state["remaining"] = len(todo) - todo.index(t) - 1
        state["updated"] = datetime.now().isoformat(timespec="seconds")
        save_status(staging, state)
        sleep(random.uniform(*delay))
    return state


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", type=Path, default=TARGETS)
    ap.add_argument("--staging", type=Path, default=STAGING)
    ap.add_argument("--only", help="comma-separated tickers (test run)")
    a = ap.parse_args()
    tickers = a.only.split(",") if a.only else read_targets(a.targets)
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(run(tickers, a.staging), ensure_ascii=False))
