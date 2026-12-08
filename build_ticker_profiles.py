"""Snapshot sector, industry and market cap of the repo's ticker universe.

Run:  python build_ticker_profiles.py   (writes data/ticker_profiles.csv)
Peers in the search screen's similar-case lookup are chosen from this snapshot.
"""

from concurrent.futures import ThreadPoolExecutor
from datetime import date
import pandas as pd
import yfinance as yf

import analysis

OUT = analysis.DATA_DIR / "ticker_profiles.csv"


def universe():
    listed = pd.read_csv(analysis.DATA_DIR / "downloaded_tickers.csv", encoding="utf-8-sig")["종목"]
    return sorted({*analysis.TICKERS, *listed})


def profile(symbol):
    try:
        info = yf.Ticker(symbol.replace(".", "-")).info
        return {"symbol": symbol, "sector": info.get("sector") or "", "industry": info.get("industry") or "",
                "market_cap": info.get("marketCap") or "", "as_of": date.today().isoformat()}
    except Exception:  # one failing ticker must not abort the snapshot
        return {"symbol": symbol, "sector": "", "industry": "", "market_cap": "", "as_of": date.today().isoformat()}


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(profile, universe()))
    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(rows)} tickers -> {OUT}")
