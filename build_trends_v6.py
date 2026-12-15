"""Merge the Google Trends collector output (refresh-data/trends_staging/<T>.csv) into the v6 data files.

Idempotent and incremental: running it again only adds tickers that are not merged yet
(neither in an earlier weekly_us_stock_search*.csv nor in the v6 file nor in the excluded list).
Nothing in the staging folder is changed (read only), so it is safe while the collector still runs.

  data/weekly_us_stock_search_v6.csv  week x ticker (same layout as v4/v5)
  data/ticker_groups_v6.csv           S&P 500 대형 / 400 중형 / 600 소형, others 기타
  data/new_spikes_v6.csv              spike weeks (analysis.detect_spikes, default settings; finished weeks only)
  data/trends_v6_excluded.csv         tickers left out because the 5-year mean is under 5 (검색량 낮음)

One command for everything (merge -> spikes -> news cause), also for later runs: python update_v6.py
This script alone: python build_trends_v6.py
"""
import pandas as pd

import analysis
from collect_trends import LOW_MEAN, STAGING, read_series
from spikes_v3 import find_spikes

DATA = analysis.DATA_DIR
WIDE = DATA / "weekly_us_stock_search_v6.csv"
GROUPS = DATA / "ticker_groups_v6.csv"
SPIKES = DATA / "new_spikes_v6.csv"
EXCLUDED = DATA / "trends_v6_excluded.csv"
GROUP = {"S&P 500": "대형", "S&P 400": "중형", "S&P 600": "소형"}


def earlier_tickers():
    """Tickers already in the repo before v6 (data/<T>.csv, v1-v5 wide files)."""
    have = set(analysis.TICKERS)
    for p in DATA.glob("weekly_us_stock_search*.csv"):
        if not p.stem.endswith("v6"):
            have |= set(pd.read_csv(p, index_col=0, nrows=0, encoding="utf-8-sig").columns)
    return have


def read_wide(path):
    if not path.exists():
        return pd.DataFrame()
    w = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
    w.index = w.index.astype(str)
    return w


def read_excluded(path):
    if not path.exists():
        return pd.DataFrame(columns=["종목", "평균"])
    return pd.read_csv(path, encoding="utf-8-sig")


def load_new(staging, skip):
    """(kept {ticker: Series}, excluded [(ticker, mean)], earlier-in-repo [ticker]) for staging CSVs not in skip."""
    kept, low, dup = {}, [], []
    earlier = earlier_tickers()
    for f in sorted(staging.glob("*.csv")):
        t = f.stem
        if t in skip:
            continue
        if t in earlier:
            dup.append(t)
            continue
        s = pd.Series(dict(read_series(t, staging)), dtype="float64")
        if s.empty:
            continue
        if s.mean() < LOW_MEAN:
            low.append((t, round(float(s.mean()), 3)))
        else:
            kept[t] = s
    return kept, low, dup


def group_of(tickers):
    members = pd.read_csv(DATA / "sp1500_members.csv", encoding="utf-8-sig").set_index("symbol")["index"]
    return pd.Series({t: GROUP.get(members.get(t), "기타") for t in tickers}, name="그룹")


def spikes_for(wide, groups):
    """Spike weeks of the given tickers; weeks not finished yet are left out (same rule as v5)."""
    w = wide.copy()
    w.index = pd.to_datetime(w.index)
    w = w[w.index + pd.Timedelta(days=6) < pd.Timestamp.today().normalize()]
    sp = find_spikes(w, groups)
    sp["검색량"] = sp["검색량"].astype(int)
    return sp


def merge(staging=STAGING, wide_path=WIDE, groups_path=GROUPS, spikes_path=SPIKES, excluded_path=EXCLUDED):
    """Add what is new in staging. Returns dict of counts for this run."""
    wide = read_wide(wide_path)
    excluded = read_excluded(excluded_path)
    kept, low, dup = load_new(staging, set(wide.columns) | set(excluded["종목"]))
    stat = {"added": len(kept), "excluded": len(low), "earlier": dup, "new_spikes": 0}
    if low:
        excluded = pd.concat([excluded, pd.DataFrame(low, columns=["종목", "평균"])], ignore_index=True)
        excluded.sort_values("종목").to_csv(excluded_path, index=False, encoding="utf-8-sig")
    if kept:
        new = pd.DataFrame(kept)
        wide = pd.concat([wide, new], axis=1).sort_index() if len(wide.columns) else new.sort_index()
        wide = wide[sorted(wide.columns)]
        wide.index.name = None
        wide.astype("Int64").to_csv(wide_path, encoding="utf-8-sig")
        g_new = group_of(new.columns)
        old = pd.read_csv(groups_path, index_col=0, encoding="utf-8-sig")["그룹"] if groups_path.exists() else pd.Series(dtype=object)
        groups = pd.concat([old, g_new]).sort_index().rename("그룹")
        groups.to_csv(groups_path, encoding="utf-8-sig")
        sp_new = spikes_for(new, g_new)
        old_sp = pd.read_csv(spikes_path, encoding="utf-8-sig") if spikes_path.exists() else sp_new.iloc[0:0]
        sp = pd.concat([old_sp, sp_new], ignore_index=True)
        sp.to_csv(spikes_path, index=False, encoding="utf-8-sig")
        stat["new_spikes"] = len(sp_new)
    stat["total_tickers"] = len(wide.columns)
    stat["total_excluded"] = len(excluded)
    return stat


def main():
    s = merge()
    print(f"v6 합치기: 새로 {s['added']}종목 추가, 검색량 낮음 {s['excluded']}종목 제외, 급증 {s['new_spikes']}주 추가 "
          f"(누적 {s['total_tickers']}종목, 제외 {s['total_excluded']}종목); 기존 저장소에 있어 건너뜀 {s['earlier']}")


if __name__ == "__main__":
    main()
