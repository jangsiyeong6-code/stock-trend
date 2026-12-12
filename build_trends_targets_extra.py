"""Build the extra Google Trends target list: US-listed common stocks with market cap >= $300M
that are not already collected (weekly_us_stock_search*.csv columns or the current trends_targets.csv).

Listing = Nasdaq Trader directory (equity_search.parse_directory: no ETFs/preferreds/warrants/units);
market cap = Nasdaq screener (one call). Writes data/trends_targets.csv (symbol,source) = new targets only.
Run: python build_trends_targets_extra.py
"""
import csv
import json
from pathlib import Path
from urllib.request import Request, urlopen

import equity_search

DATA = Path(__file__).resolve().parent / "data"
MIN_CAP = 300_000_000
SCREENER = "https://api.nasdaq.com/api/screener/stocks?tableonly=true&limit=25000&download=true"


def fetch(url):
    req = Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json, text/plain, */*"})
    with urlopen(req, timeout=60) as r:
        return r.read()


def market_caps():
    rows = json.loads(fetch(SCREENER))["data"]["rows"]
    out = {}
    for r in rows:
        try:
            out[r["symbol"].strip().replace("/", ".")] = float(str(r["marketCap"]).replace(",", "") or 0)
        except ValueError:
            pass
    return out


def collected():
    seen = set()
    for p in DATA.glob("weekly_us_stock_search*.csv*"):
        import pandas as pd
        seen |= set(pd.read_csv(p, nrows=0, encoding="utf-8-sig").columns[1:])
    with (DATA / "trends_targets.csv").open(encoding="utf-8") as f:
        seen |= {r["symbol"] for r in csv.DictReader(f)}
    return seen


def targets(listings, caps, seen):
    syms = {l.symbol for l in listings if not l.etf}
    return sorted(s for s in syms if caps.get(s, 0) >= MIN_CAP and s not in seen)


def main():
    listings, failures = equity_search.load_directory(fetch)
    if failures:
        raise SystemExit(f"listing directory failed: {failures}")
    new = targets(listings, market_caps(), collected())
    with (DATA / "trends_targets.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["symbol", "source"])
        w.writerows((s, "us_300m") for s in new)
    print(len(new), "targets")


if __name__ == "__main__":
    main()
