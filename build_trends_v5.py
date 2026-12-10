"""Merge the Google Trends collector output into v5 data files (same form as v3/v4).

Reads refresh-data/trends_staging/<TICKER>.csv (from collect_trends.py), drops tickers whose
5-year mean is under 5 ("검색량 낮음"), and writes
  data/weekly_us_stock_search_v5.csv  (week x ticker, same layout as v4)
  data/ticker_groups_v5.csv           (S&P 500 대형 / 400 중형 / 600 소형, others 기타)
  data/new_spikes_v5.csv              (spike weeks: analysis.detect_spikes with the default settings)
Run: python build_trends_v5.py
"""
import pandas as pd

import analysis
from collect_trends import LOW_MEAN, STAGING, read_series
from spikes_v3 import find_spikes

DATA = analysis.DATA_DIR
GROUP = {"S&P 500": "대형", "S&P 400": "중형", "S&P 600": "소형"}


def existing_tickers():
    have = set(analysis.TICKERS)
    for p in DATA.glob("weekly_us_stock_search*.csv"):
        if not p.stem.endswith("v5"):
            have |= set(pd.read_csv(p, index_col=0, nrows=0, encoding="utf-8-sig").columns)
    return have


def main():
    have = existing_tickers()
    cols, low, dup = {}, [], []
    for f in sorted(STAGING.glob("*.csv")):
        t = f.stem
        if t in have:
            dup.append(t)
            continue
        s = pd.Series(dict(read_series(t, STAGING)))
        (low if s.mean() < LOW_MEAN else []).append(t)
        if s.mean() >= LOW_MEAN:
            cols[t] = s
    wide = pd.DataFrame(cols).sort_index()
    wide.index.name = None
    wide = wide[sorted(wide.columns)]
    wide.to_csv(DATA / "weekly_us_stock_search_v5.csv", encoding="utf-8-sig")
    members = pd.read_csv(DATA / "sp1500_members.csv", encoding="utf-8-sig").set_index("symbol")["index"]
    groups = pd.Series({t: GROUP.get(members.get(t), "기타") for t in wide.columns}, name="그룹")
    groups.to_csv(DATA / "ticker_groups_v5.csv", encoding="utf-8-sig")
    w = wide.copy()
    w.index = pd.to_datetime(w.index)
    w = w[w.index + pd.Timedelta(days=6) < pd.Timestamp.today().normalize()]
    spikes = find_spikes(w, groups)
    spikes.to_csv(DATA / "new_spikes_v5.csv", index=False, encoding="utf-8-sig")
    print(f"kept {wide.shape[1]} tickers, low-volume excluded {len(low)}, already-in-repo skipped {dup}")
    print(f"spike weeks: {len(spikes)}; by group: {groups.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
