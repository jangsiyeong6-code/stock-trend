"""오늘 목록(S) 종목의 2004–2017 주간 종가를 야후에서 받아 저장 (옛 방식 학습 자료: 앱 모델을 오늘 목록으로 맞출 때와 같은 종류의 긴 이력)."""
import sys
import warnings
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pit_universe as pu  # noqa: E402

OUT = pu.CACHE / "s_hist_close.pkl"


def main():
    syms = list(pd.read_csv(pu.DATA / "weekly_prices.csv.gz", usecols=["symbol"])["symbol"].unique())
    import yfinance as yf
    parts = [pd.read_pickle(OUT)] if OUT.exists() else []
    have = set(parts[0].columns) if parts else set()
    todo = [s for s in syms if s not in have]
    for i in range(0, len(todo), 60):
        b = todo[i:i + 60]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                d = yf.download(b, start="2003-12-01", end="2017-02-01", interval="1d", auto_adjust=True, progress=False, threads=True, group_by="column")
            except Exception as e:                                     # noqa: BLE001
                print("batch fail", i, type(e).__name__)
                continue
        if d is None or d.empty:
            continue
        c = d["Close"] if "Close" in d else d
        if isinstance(c, pd.Series):
            c = c.to_frame(b[0])
        c.index = pd.DatetimeIndex(c.index).tz_localize(None)
        w = c.groupby(c.index.to_period("W-SAT").start_time).last().dropna(axis=1, how="all")
        parts.append(w)
        pd.concat(parts, axis=1).to_pickle(OUT)
        print(f"{i + len(b)}/{len(todo)} got {w.shape[1]}", flush=True)
    allp = pd.concat(parts, axis=1)
    allp = allp.loc[:, ~allp.columns.duplicated()]
    allp.to_pickle(OUT)
    print("종목", allp.shape[1], "주", allp.shape[0])


if __name__ == "__main__":
    main()
