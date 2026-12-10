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


def parse_multi(payload, n):
    """Return n series [(week, value)] from a multi-keyword widgetdata/multiline body."""
    text = payload[payload.index("{"):] if "{" in payload else ""
    try:
        points = json.loads(text)["default"]["timelineData"]
    except (ValueError, KeyError) as exc:
        raise ValueError(f"unexpected response: {payload[:120]!r}") from exc
    weeks = [datetime.fromtimestamp(int(p["time"]), UTC).date() for p in points]
    if not weeks or any(w.weekday() != 6 for w in weeks) or any(len(p["value"]) != n for p in points):
        raise ValueError("bad multi-keyword response")
    return [[(w.isoformat(), int(p["value"][i])) for w, p in zip(weeks, points)] for i in range(n)]


def rescale(rows):
    """Rescale a series to its own 0-100 (value / own max * 100, rounded like Google)."""
    top = max(v for _, v in rows)
    if top == 0:
        return list(rows)
    return [(w, int(v / top * 100 + 0.5)) for w, v in rows]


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


    def fetch_many(self, tickers):
        req = {"comparisonItem": [{"keyword": f"{t} stock", "geo": "US", "time": "today 5-y"} for t in tickers],
               "category": 0, "property": ""}
        body = self._get(f"{API}/explore", {"hl": "en-US", "tz": "300", "req": json.dumps(req)})
        widget = next(w for w in json.loads(body[body.index("{"):])["widgets"] if w["id"] == "TIMESERIES")
        data = self._get(f"{API}/widgetdata/multiline", {
            "hl": "en-US", "tz": "300", "req": json.dumps(widget["request"]), "token": widget["token"]})
        return parse_multi(data, len(tickers))


ANCHOR = "ARW"  # modest volume (5-year mean ~7.5), single-ticker series already staged
PRESCREEN_LOW = 3.0   # own-scale mean below this, with enough resolution, => 검색량 낮음 (cutoff is 5)
MIN_RES = 10          # batch max below this is too coarse to judge -> goes to step b


def read_series(ticker, staging):
    with (Path(staging) / f"{ticker}.csv").open(encoding="utf-8") as f:
        rows = list(csv.reader(f))[1:]
    return [(w, int(float(v))) for w, v in rows]


def prescreen(client, group, staging, anchor=ANCHOR):
    """4 new tickers + anchor in one request. Returns (low, survivors{ticker: abs_volume}, series{ticker: rescaled})."""
    series = client.fetch_many(list(group) + [anchor])
    anchor_b = series[-1]
    anchor_mean = mean_value(read_series(anchor, staging))
    a_mean_b = mean_value(anchor_b)
    low, surv, scaled = [], {}, {}
    for t, b in zip(group, series):
        scaled[t] = rescale(b)
        top = max(v for _, v in b)
        own_mean = mean_value(b) / top * 100 if top else 0.0
        if top >= MIN_RES and own_mean < PRESCREEN_LOW:
            low.append(t)
        else:  # borderline or too coarse: fetch again in step b
            surv[t] = (mean_value(b) / a_mean_b * anchor_mean) if a_mean_b else mean_value(b)
    return low, surv, scaled


def chunk_by_volume(vols, size=5):
    order = sorted(vols, key=vols.get)
    return [order[i:i + size] for i in range(0, len(order), size)]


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


def run_batched(tickers, staging, client=None, sleep=time.sleep, delay=(45, 90), backoff=(300, 3600), pool_size=20):
    staging = Path(staging)
    todo = remaining(tickers, staging)
    prev = {}
    try:
        prev = json.loads((staging / "status.json").read_text("utf-8"))
    except (OSError, ValueError):
        pass
    state = {"mode": "batched", "total": len(tickers), "done": len(tickers) - len(todo), "remaining": len(todo),
             "failed": prev.get("failed", []), "low_volume": prev.get("low_volume", []), "last_error": None,
             "requests_remaining": None, "est_finish": None, "updated": None}
    client = client or Client()
    started, start_done = time.time(), state["done"]
    wait = [backoff[0]]

    def request(fn, *a):
        nonlocal client
        while True:
            try:
                out = fn(*a)
                wait[0] = backoff[0]
                return out
            except Blocked as exc:
                state["last_error"] = f"{a[1] if len(a) > 1 else a[0]}: {exc} (backoff {wait[0]}s)"
                log(staging, f"BLOCKED: {exc}; sleeping {wait[0]}s")
                save_status(staging, state)
                sleep(wait[0])
                wait[0] = min(wait[0] * 2, backoff[1])
                client = Client()
            except Exception as exc:
                state["last_error"] = str(exc)
                log(staging, f"FAILED request: {exc}")
                return None
            finally:
                pass

    def update(requests_left):
        state["remaining"] = len(remaining(tickers, staging))
        state["requests_remaining"] = requests_left
        done_now = state["done"] - start_done
        if done_now:
            per = (time.time() - started) / done_now
            state["est_finish"] = datetime.fromtimestamp(time.time() + per * state["remaining"]).isoformat(timespec="minutes")
        state["updated"] = datetime.now().isoformat(timespec="seconds")
        save_status(staging, state)

    def finish(t, rows, tag=""):
        write_ticker(t, rows, staging)
        state["done"] += 1
        log(staging, f"OK {t} weeks={len(rows)} mean={mean_value(rows):.1f}{tag}")

    def step_b(pool):
        for grp in chunk_by_volume(pool):
            if len(grp) == 1:
                res = request(lambda g: [client.fetch(g[0])], grp)
            else:
                res = request(lambda g: client.fetch_many(g), grp)
            sleep(random.uniform(*delay))
            if res is None:
                state["failed"] += grp
                continue
            for t, b in zip(grp, res):
                rows = rescale(b) if len(grp) > 1 else b
                low = mean_value(rows) < LOW_MEAN
                if low:
                    state["low_volume"].append(t)
                finish(t, rows, " 검색량 낮음" if low else "")
            update(None)

    pool = {}
    groups = [todo[i:i + 4] for i in range(0, len(todo), 4)]
    for gi, g in enumerate(groups):
        res = request(lambda grp: prescreen(client, grp, staging), g)
        sleep(random.uniform(*delay))
        if res is None:
            state["failed"] += g
            continue
        low, surv, scaled = res
        for t in low:
            state["low_volume"].append(t)
            finish(t, scaled[t], " 검색량 낮음 (사전 선별)")
        pool.update(surv)
        if len(pool) >= pool_size:
            step_b(pool)
            pool = {}
        update((len(groups) - gi - 1) + len(pool) // 5 + len(todo) // 4 // 4)
    step_b(pool)
    update(0)
    return state


def validate(tickers, staging):
    """Fetch tickers that already have single-ticker series via the batched path; compare."""
    import pandas as pd
    from analysis import detect_spikes
    client = Client()
    first, rest = tickers[:4], tickers[4:]
    low, surv, scaled = prescreen(client, first, staging)
    print("prescreen low:", low, "volumes:", {k: round(v, 1) for k, v in surv.items()})
    time.sleep(random.uniform(45, 90))
    got = {t: scaled[t] for t in first}
    for grp in ([t for t in first if t in surv] + rest,) if rest else ():
        res = client.fetch_many(grp[:5])
        got.update({t: rescale(b) for t, b in zip(grp[:5], res)})
    for t, rows in got.items():
        old = pd.Series(dict(read_series(t, staging)))
        new = pd.Series(dict(rows))
        corr = old.corr(new)
        so = set(detect_spikes(old).query("spike").index)
        sn = set(detect_spikes(new).query("spike").index)
        print(f"{t}: corr={corr:.3f} mean_old={old.mean():.1f} mean_new={new.mean():.1f} "
              f"spikes_old={len(so)} spikes_new={len(sn)} common={len(so & sn)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", type=Path, default=TARGETS)
    ap.add_argument("--staging", type=Path, default=STAGING)
    ap.add_argument("--batched", action="store_true")
    ap.add_argument("--validate", help="comma-separated tickers with existing series")
    ap.add_argument("--only", help="comma-separated tickers (test run)")
    a = ap.parse_args()
    tickers = a.only.split(",") if a.only else read_targets(a.targets)
    sys.stdout.reconfigure(encoding="utf-8")
    if a.validate:
        sys.exit(validate(a.validate.split(","), a.staging))
    runner = run_batched if a.batched else run
    print(json.dumps(runner(tickers, a.staging), ensure_ascii=False))
