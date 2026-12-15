"""Snapshot sector, industry, market cap and S&P index membership of the repo's ticker universe.

Run:  python build_ticker_profiles.py            (fetch tickers missing from data/ticker_profiles.csv; resume-safe)
      python build_ticker_profiles.py --refresh  (re-fetch everything)
Universe = the repo's own tickers + S&P Composite 1500 members (data/sp1500_members.csv, see sp1500.py)
+ the wider >= $300M list (data/universe_300m.csv, see build_universe.py).
Peers in the search screen's similar-case lookup are chosen from this snapshot.
Tickers that could not be fetched are listed in data/ticker_profiles_failed.csv.
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import pandas as pd
import yfinance as yf

import analysis
import sp1500

OUT = analysis.DATA_DIR / "ticker_profiles.csv"
FAILED = analysis.DATA_DIR / "ticker_profiles_failed.csv"
COLUMNS = ["symbol", "sector", "industry", "market_cap", "as_of", "index"]
RETRIES = 3
SAVE_EVERY = 200


def universe():
    listed = pd.read_csv(analysis.DATA_DIR / "downloaded_tickers.csv", encoding="utf-8-sig")["종목"]
    wide = analysis.DATA_DIR / "universe_300m.csv"      # 시가총액 3억 달러 이상 미국 보통주 (build_universe.py)
    extra = pd.read_csv(wide, encoding="utf-8-sig")["symbol"] if wide.exists() else []
    return sorted({*analysis.TICKERS, *listed, *sp1500.load_members()["symbol"], *extra, *trends_symbols()})


def trends_symbols():
    """Tickers with weekly search data (weekly_us_stock_search*.csv) plus the Google Trends collector targets."""
    found = set()
    for path in analysis.DATA_DIR.glob("weekly_us_stock_search*.csv"):
        found |= set(pd.read_csv(path, nrows=0, encoding="utf-8-sig").columns[1:])
    targets = analysis.DATA_DIR / "trends_targets.csv"
    if targets.exists():
        found |= set(pd.read_csv(targets, encoding="utf-8-sig")["symbol"])
    return found


def membership():
    members = sp1500.load_members()
    return dict(zip(members["symbol"], members["index"]))


def profile(symbol, index_of=None):
    row = {"symbol": symbol, "sector": "", "industry": "", "market_cap": "", "as_of": date.today().isoformat(),
           "index": (index_of or {}).get(symbol, "")}
    for attempt in range(RETRIES):
        try:
            info = yf.Ticker(symbol.replace(".", "-")).info
            row.update(sector=info.get("sector") or "", industry=info.get("industry") or "",
                       market_cap=info.get("marketCap") or "")
            return row
        except Exception:  # one failing ticker must not abort the snapshot
            time.sleep(2 ** attempt)
    row["failed"] = True
    return row


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    index_of = membership()
    old = pd.DataFrame(columns=COLUMNS)
    if OUT.exists() and not args.refresh:
        old = pd.read_csv(OUT, encoding="utf-8-sig", dtype=str).fillna("")
        old = old.reindex(columns=COLUMNS).fillna("")
    done = set(old.loc[old["market_cap"] != "", "symbol"])
    todo = [s for s in universe() if s not in done]
    kept = old[old["market_cap"] != ""] if len(old) else old
    rows, failed = [], []
    for i in range(0, len(todo), SAVE_EVERY):
        with ThreadPoolExecutor(max_workers=3) as pool:
            for row in pool.map(lambda s: profile(s, index_of), todo[i:i + SAVE_EVERY]):
                (failed if row.pop("failed", False) or row["market_cap"] == "" else rows).append(row)
        out = pd.concat([kept, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
        out["index"] = out["symbol"].map(index_of).fillna("")
        out.sort_values("symbol").to_csv(OUT, index=False, encoding="utf-8-sig")
        print(f"{min(i + SAVE_EVERY, len(todo))}/{len(todo)}")
    out = pd.concat([kept, pd.DataFrame(rows, columns=COLUMNS)], ignore_index=True)
    out["index"] = out["symbol"].map(index_of).fillna("")
    out.sort_values("symbol").to_csv(OUT, index=False, encoding="utf-8-sig")
    pd.DataFrame(failed, columns=COLUMNS)[["symbol"]].to_csv(FAILED, index=False, encoding="utf-8-sig")
    print(f"{len(out)} tickers ({len(failed)} failed/no market cap) -> {OUT}")


if __name__ == "__main__":
    main()
