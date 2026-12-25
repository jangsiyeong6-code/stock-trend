"""The one command to add newly collected Trends tickers (and everything that follows from them).

    python update_v6.py

Steps (each skips what is already done, so it is safe to run again and again, also while collect_trends.py is running):
  1. build_trends_v6.merge   new staging CSVs -> weekly_us_stock_search_v6 / ticker_groups_v6 / new_spikes_v6 (mean < 5 excluded)
  2. earnings_results.py     earnings history for the newly added tickers (Yahoo Finance)
  3. news_v6 targets/collect/gdelt/build   news cause + mood for the new spike weeks only (earnings, SEC EDGAR, GDELT headlines;
     Google News RSS only with --gnews). Weeks whose headlines could not be fetched stay pending (not 'no news') until a later run.
Options: --retry  also re-query weeks whose first headline search found no cause (ticker / full-name query forms, in-window matches only);
  --no-news  stop after step 1 (offline); --no-earnings  skip step 2.
"""
import sys

import pandas as pd

import build_trends_v6 as bt
import earnings_results as er
import news_v6 as n6


def missing_earnings():
    have = set(er.load()["symbol"])
    if er.FAILED.exists():                      # Yahoo had no earnings dates for these last time; do not retry every run
        have |= set(pd.read_csv(er.FAILED, encoding="utf-8-sig")["symbol"])
    wide = pd.read_csv(bt.WIDE, index_col=0, nrows=0, encoding="utf-8-sig")
    return [t for t in wide.columns if t not in have]


def main(argv):
    s = bt.merge()
    print(f"1. 합치기: 새로 {s['added']}종목, 제외 {s['excluded']}종목, 새 급증 {s['new_spikes']}주 (누적 {s['total_tickers']}종목)", flush=True)
    if "--no-news" in argv:
        return
    todo = [] if "--no-earnings" in argv else missing_earnings()
    if todo:
        print(f"2. 실적 이력 {len(todo)}종목", flush=True)
        er.main(["--tickers", ",".join(todo)])
    n6.make_targets()
    n6.nv.collect()
    if "--gnews" in argv:
        n6.nv.collect_gnews()
    n6.collect_gdelt()
    if "--retry" in argv:
        n6.collect_retry()
        print(f"재조회로 원인이 나와 다시 분류할 주 {n6.reclassify_retried()}개", flush=True)
    n6.build()


if __name__ == "__main__":
    main(sys.argv[1:])
