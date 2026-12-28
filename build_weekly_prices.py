"""Compact weekly price bars (10 years) for every ticker in data/ticker_profiles.csv.

Run:  python build_weekly_prices.py            (fetch tickers missing from data/weekly_prices.csv.gz; resume-safe)
      python build_weekly_prices.py --refresh  (re-fetch everything)
      python build_weekly_prices.py --extend   (weekly job: also append the newly completed weeks of tickers already stored)
One row per ticker and completed Sunday-start week: session (last trading day of that week), open (first session's
open), close (last session's close), volume (sum). Prices are split/dividend adjusted as of download day, so a later
split or dividend changes the basis; --extend re-downloads the last stored week and rescales the stored history when it moved. Failed tickers go to data/weekly_prices_failed.csv.
The similar-cases code (equity_history) uses these bars for peers instead of downloading daily history live.
"""

import argparse
import time

import pandas as pd
import yfinance as yf

import analysis
import data_quality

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


def extend(old, symbols, today):
    """Weekly bars after each stored ticker's last session, for tickers already in `old`. Returns (new_rows, failed_symbols).
    Prices are adjusted as of the download day: the last stored week is re-downloaded and, if its close changed (a dividend or split since), the whole stored history of that ticker is rescaled by the ratio."""
    last = old.groupby("symbol")["session"].max()
    last_close = old.sort_values("session").groupby("symbol")["close"].last()
    factors = {}
    symbols = [s for s in symbols if s in last.index]
    frames, failed = [], []
    for i in range(0, len(symbols), BATCH):
        chunk = symbols[i:i + BATCH]
        start = (pd.Timestamp(min(last[s] for s in chunk)) - pd.Timedelta(days=14)).strftime("%Y-%m-%d")
        data = download([s.replace(".", "-") for s in chunk], start)
        for symbol in chunk:
            key = symbol.replace(".", "-")
            try:
                daily = pd.DataFrame({c: data[c][key] for c in ("Open", "Close", "Volume")})
                weekly = to_weekly(daily, symbol, today)
            except Exception:
                failed.append(symbol)
                continue
            same = weekly[weekly["session"] == last[symbol]]
            if len(same) == 1 and last_close[symbol] > 0 and same["close"].iloc[0] > 0:
                factors[symbol] = float(same["close"].iloc[0] / last_close[symbol])      # 그 사이 배당·분할로 기준이 바뀐 비율
            frames.append(weekly[weekly["session"] > last[symbol]])
        print(f"extend {min(i + BATCH, len(symbols))}/{len(symbols)}", flush=True)
    new = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    extend.factors = factors
    return new, failed


def tidy_output(frame):
    """Sort, drop duplicate (symbol, session) rows and repair one-week bad prints (see data_quality.clean_bad_ticks)."""
    frame = frame.drop_duplicates(["symbol", "session"]).sort_values(["symbol", "session"]).reset_index(drop=True)
    frame, fixed = data_quality.clean_bad_ticks(frame, volume="volume", open_col="open")
    if fixed:
        print(f"repaired {fixed} one-week bad price rows")
    return frame


def load(path=OUT):
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, dtype={"symbol": str})


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--extend", action="store_true")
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
        out = tidy_output(pd.concat(frames, ignore_index=True))
        out.to_csv(OUT, index=False, compression="gzip")      # partial progress is kept
        print(f"{min(i + BATCH, len(todo))}/{len(todo)}")
    pd.DataFrame({"symbol": failed}).to_csv(FAILED, index=False, encoding="utf-8-sig")
    out = pd.concat(frames, ignore_index=True)
    if args.extend and not args.refresh:
        new, ext_failed = extend(out, symbols, today)
        out, rescaled = data_quality.rescale_for_overlap(out, extend.factors)    # 새로 받은 가격 기준에 맞춰 옛 줄 전체를 곱함
        print(f"extend: {rescaled} tickers rescaled for dividends/splits since the last run")
        print(f"extend: {len(new)} new weekly rows, {len(ext_failed)} tickers without data")
        out = tidy_output(pd.concat([out, new], ignore_index=True))
        out.to_csv(OUT, index=False, compression="gzip")
    print(f"{len(out)} rows, {out['symbol'].nunique()} tickers, {len(failed)} failed -> {OUT}")


if __name__ == "__main__":
    main()
