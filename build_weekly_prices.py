"""Compact weekly price bars (10 years) for every ticker in data/ticker_profiles.csv.

Run:  python build_weekly_prices.py            (fetch tickers missing from data/weekly_prices.csv.gz; resume-safe)
      python build_weekly_prices.py --refresh  (re-fetch everything)
One row per ticker and completed Sunday-start week: session (last trading day of that week), open (first session's
open), close (last session's close), volume (sum). Prices are split/dividend adjusted as of download day, so a later
split makes old rows stale -> refresh periodically. Failed tickers go to data/weekly_prices_failed.csv.
The similar-cases code (equity_history) uses these bars for peers instead of downloading daily history live.
"""

import argparse
import time

import pandas as pd
import yfinance as yf

import analysis

OUT = analysis.DATA_DIR / "weekly_prices.csv.gz"
FAILED = analysis.DATA_DIR / "weekly_prices_failed.csv"
PROFILES = analysis.DATA_DIR / "ticker_profiles.csv"
COLUMNS = ["symbol", "session", "open", "close", "volume"]
HISTORY_YEARS = 10
BATCH = 100
RETRIES = 4
MIN_WEEKS = 4          # fewer completed weeks = delisted/acquired or just listed -> recorded as failed


def to_weekly(daily, symbol, today):
    """Daily Open/Close/Volume frame (index = dates) -> completed weekly bars for `symbol`."""
    frame = daily.dropna(subset=["Close"])
    frame = frame[frame["Close"] > 0]
    if frame.empty:
        return pd.DataFrame(columns=COLUMNS)
    index = pd.DatetimeIndex(frame.index)
    if index.tz is not None:
        index = index.tz_localize(None)
    frame = frame.set_axis(index.normalize())
    week = frame.index.to_period("W-SAT").start_time
    grouped = frame.groupby(week)
    weekly = pd.DataFrame({
        "session": frame.index.to_series().groupby(week).last().dt.strftime("%Y-%m-%d"),
        "open": grouped["Open"].first().round(4), "close": grouped["Close"].last().round(4),
        "volume": grouped["Volume"].sum().fillna(0).round().astype("int64"),
    })
    weekly = weekly[weekly.index + pd.Timedelta(days=6) < pd.Timestamp(today).normalize()]   # completed weeks only
    return weekly.reset_index(drop=True).assign(symbol=symbol)[COLUMNS]


def download(symbols, start):
    for attempt in range(RETRIES):
        try:
            data = yf.download(symbols, start=start, auto_adjust=True, progress=False, threads=True,
                               multi_level_index=True)
            if not data.empty:
                return data
        except Exception:
            pass
        time.sleep(2 ** attempt * 2)
    return pd.DataFrame()


def load(path=OUT):
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"symbol": str})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args(argv)
    today = pd.Timestamp.today().normalize()
    start = (today - pd.DateOffset(years=HISTORY_YEARS)).strftime("%Y-%m-%d")
    symbols = sorted(set(pd.read_csv(PROFILES, encoding="utf-8-sig")["symbol"]))
    old = pd.DataFrame(columns=COLUMNS) if args.refresh else load()
    have = set(old["symbol"])
    todo = [s for s in symbols if s not in have]
    frames, failed = [old], []
    for i in range(0, len(todo), BATCH):
        chunk = todo[i:i + BATCH]
        data = download([s.replace(".", "-") for s in chunk], start)
        for symbol in chunk:
            key = symbol.replace(".", "-")
            try:
                daily = pd.DataFrame({c: data[c][key] for c in ("Open", "Close", "Volume")})
                weekly = to_weekly(daily, symbol, today)
                if len(weekly) < MIN_WEEKS:
                    raise ValueError("no prices")
                frames.append(weekly)
            except Exception:
                failed.append(symbol)
        out = pd.concat(frames, ignore_index=True).sort_values(["symbol", "session"])
        out.to_csv(OUT, index=False, compression="gzip")      # partial progress is kept
        print(f"{min(i + BATCH, len(todo))}/{len(todo)}")
    pd.DataFrame({"symbol": failed}).to_csv(FAILED, index=False, encoding="utf-8-sig")
    out = pd.concat(frames, ignore_index=True)
    print(f"{len(out)} rows, {out['symbol'].nunique()} tickers, {len(failed)} failed -> {OUT}")


if __name__ == "__main__":
    main()
