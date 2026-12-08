"""Quarterly earnings results (EPS estimate/actual/surprise) and the price reaction to each report.

Run:  python earnings_results.py              (fetch tickers missing from data/earnings_results.csv, resume-safe)
      python earnings_results.py --refresh    (re-fetch every ticker)
      python earnings_results.py --tickers GOOG,AAPL

Reaction = the first regular session that can react to the report:
  장전/장중 report -> the report day's own session; 장후 report -> the next session.
  gap_pct   = that session's open / previous close - 1
  close_pct = that session's close / previous close - 1
  volume_ratio = that session's volume / mean volume of the 20 sessions before it
Prices are split/dividend adjusted (yfinance auto_adjust), so the ratios are consistent.
Report time is read from yfinance (US Eastern); a 00:00 stamp means the time is unknown (미상) and no reaction is computed.
"""

import argparse
import sys
import time
from datetime import time as dtime

import numpy as np
import pandas as pd
import yfinance as yf

import analysis

OUT = analysis.DATA_DIR / "earnings_results.csv"
FAILED = analysis.DATA_DIR / "earnings_results_failed.csv"
PROFILES = analysis.DATA_DIR / "ticker_profiles.csv"
LIMIT = 100                    # ~25 years of quarters; trimmed to the price window below
HISTORY_YEARS = 10             # same window as equity_history.HISTORY_YEARS
VOLUME_WINDOW = 20
BATCH = 40
RETRIES = 4
OPEN_TIME, CLOSE_TIME = dtime(9, 30), dtime(16, 0)
BEFORE, DURING, AFTER, UNKNOWN = "장전", "장중", "장후", "미상"
COLUMNS = ["symbol", "report_date", "report_time", "timing", "eps_estimate", "eps_actual", "surprise_pct",
           "reaction_date", "gap_pct", "close_pct", "volume_ratio"]


def timing_of(stamp):
    """장전 / 장중 / 장후 / 미상 from an Eastern-time report timestamp."""
    clock = stamp.time()
    if clock == dtime(0, 0):
        return UNKNOWN
    return BEFORE if clock < OPEN_TIME else AFTER if clock >= CLOSE_TIME else DURING


def parse_events(raw, symbol):
    """yfinance get_earnings_dates() frame -> tidy rows (one per report, newest last)."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)
    index = pd.DatetimeIndex(raw.index)
    if index.tz is not None:
        index = index.tz_convert("America/New_York")
    out = pd.DataFrame({
        "symbol": symbol,
        "report_date": index.strftime("%Y-%m-%d"),
        "report_time": index.strftime("%H:%M"),
        "timing": [timing_of(ts) for ts in index],
        "eps_estimate": pd.to_numeric(raw["EPS Estimate"], errors="coerce").to_numpy(),
        "eps_actual": pd.to_numeric(raw["Reported EPS"], errors="coerce").to_numpy(),
        "surprise_pct": pd.to_numeric(raw["Surprise(%)"], errors="coerce").to_numpy(),
    })
    out = out.drop_duplicates("report_date").sort_values("report_date").reset_index(drop=True)
    return out.reindex(columns=COLUMNS)


def add_reactions(events, prices, symbol):
    """Fill reaction_date/gap_pct/close_pct/volume_ratio from daily prices (columns Open/Close/Volume x symbol)."""
    events = events.copy()
    events["reaction_date"] = events["reaction_date"].astype("object")
    try:
        daily = pd.DataFrame({"open": prices["Open"][symbol], "close": prices["Close"][symbol],
                              "volume": prices["Volume"][symbol]}).dropna(subset=["close"])
    except KeyError:
        return events
    daily.index = pd.DatetimeIndex(daily.index).tz_localize(None).normalize() if daily.index.tz is not None \
        else pd.DatetimeIndex(daily.index).normalize()
    if daily.empty:
        return events
    days = daily.index
    avg20 = daily["volume"].shift(1).rolling(VOLUME_WINDOW, min_periods=VOLUME_WINDOW).mean()
    for i, row in events.iterrows():
        if row["timing"] == UNKNOWN or pd.isna(row["eps_actual"]):
            continue                      # not reported yet / time unknown
        day = pd.Timestamp(row["report_date"])
        pos = days.searchsorted(day, side="right" if row["timing"] == AFTER else "left")
        if pos <= 0 or pos >= len(days) or days[pos - 1] < day - pd.Timedelta(days=10):
            continue                      # no prior close in the price window
        if pos - 1 < 0 or (days[pos] - day).days > 7:
            continue                      # reaction session missing (e.g. report after the last price)
        prev, cur = daily.iloc[pos - 1], daily.iloc[pos]
        events.at[i, "reaction_date"] = days[pos].strftime("%Y-%m-%d")
        events.at[i, "close_pct"] = round((cur["close"] / prev["close"] - 1) * 100, 2)
        if np.isfinite(cur["open"]) and cur["open"] > 0:
            events.at[i, "gap_pct"] = round((cur["open"] / prev["close"] - 1) * 100, 2)
        if np.isfinite(avg20.iloc[pos]) and avg20.iloc[pos] > 0 and np.isfinite(cur["volume"]):
            events.at[i, "volume_ratio"] = round(cur["volume"] / avg20.iloc[pos], 2)
    return events


def fetch_raw(symbol):
    """get_earnings_dates with retry/backoff. Raises the last error."""
    last = None
    for attempt in range(RETRIES):
        try:
            return yf.Ticker(symbol.replace(".", "-")).get_earnings_dates(limit=LIMIT)
        except Exception as exc:  # network / rate limit
            last = exc
            time.sleep(2 ** attempt)
    raise last


def download_prices(symbols, start):
    for attempt in range(RETRIES):
        try:
            data = yf.download(list(symbols), start=start, auto_adjust=True, progress=False, threads=False,
                               multi_level_index=True)
            if not data.empty:
                return data
        except Exception:
            pass
        time.sleep(2 ** attempt)
    return pd.DataFrame()


def load(path=OUT):
    """Stored earnings results; empty frame when the file is missing."""
    if not path.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=True)


def universe():
    symbols = set(analysis.TICKERS)
    if PROFILES.exists():
        symbols |= set(pd.read_csv(PROFILES, encoding="utf-8-sig")["symbol"])
    return sorted(symbols)


def collect(symbols, existing, start, today, log=print):
    frames, failed = [existing], []
    for i in range(0, len(symbols), BATCH):
        chunk = symbols[i:i + BATCH]
        prices = download_prices([s.replace(".", "-") for s in chunk], start)
        for symbol in chunk:
            try:
                events = parse_events(fetch_raw(symbol), symbol)
                if events.empty:
                    raise ValueError("실적 데이터 없음")
                events = events[events["report_date"] >= start]
                price_symbol = symbol.replace(".", "-")
                frames.append(add_reactions(events, prices, price_symbol).assign(symbol=symbol))
            except Exception as exc:
                failed.append({"symbol": symbol, "reason": f"{type(exc).__name__}: {exc}"[:120]})
                log(f"{symbol}: {exc}")
        merged = pd.concat(frames, ignore_index=True).sort_values(["symbol", "report_date"])
        merged.to_csv(OUT, index=False, encoding="utf-8-sig")   # partial progress is kept
        log(f"{min(i + BATCH, len(symbols))}/{len(symbols)} done")
    return pd.concat(frames, ignore_index=True), pd.DataFrame(failed, columns=["symbol", "reason"])


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--tickers", default="")
    args = parser.parse_args(argv)
    today = pd.Timestamp.today().normalize()
    start = (today - pd.DateOffset(years=HISTORY_YEARS)).strftime("%Y-%m-%d")
    symbols = [s for s in args.tickers.split(",") if s] or universe()
    existing = load()
    if args.refresh or args.tickers:
        existing = existing[~existing["symbol"].isin(symbols)]
    else:
        symbols = [s for s in symbols if s not in set(existing["symbol"])]
    result, failed = collect(symbols, existing, start, today)
    result = result.sort_values(["symbol", "report_date"])
    result.to_csv(OUT, index=False, encoding="utf-8-sig")
    failed.to_csv(FAILED, index=False, encoding="utf-8-sig")
    print(f"{len(result)} rows, {result['symbol'].nunique()} tickers, {len(failed)} failed -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
