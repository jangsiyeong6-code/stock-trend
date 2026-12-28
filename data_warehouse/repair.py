"""창고 자료의 알려진 오류를 고친다 (규칙 기반). 수집기도 같은 함수를 부르고, 이미 쌓인 파일은 run_all() 로 한 번에 고친다.

  dedupe_dataset   일봉 갱신 파일(incr_*)이 앞선 파일과 겹쳐 같은 (종목, 날짜) 가 여러 줄인 것 -> 나중 파일의 줄만 남긴다
  sanitize_prices  말이 안 되는 수정종가(-inf, 0, 음수, 종가의 1000분의 1 미만·100배 초과) 를 비운다(NaN)
  repair_master    상장 중인 종목에 붙은 폐지일·폐지 사유를 지운다
설명: docs/DATA_QUALITY.md
"""
import pandas as pd

from . import config
from .config import log
from .store import dataset_files, write_parquet

KEY = ["ticker", "date"]


def _ordered(files):
    """b_* (처음 전체 받기) 다음에 incr_* (갱신, 날짜순). 나중 파일이 더 새 값이다."""
    return sorted(files, key=lambda f: (f.name.startswith("incr_"), f.name))


def dedupe_dataset(name, key=KEY):
    """같은 key 가 여러 파일에 있으면 가장 나중 파일의 줄만 남긴다. 고친 파일 수와 지운 줄 수를 돌려준다."""
    files = _ordered(dataset_files(name))
    seen = set()                 # 나중 파일들의 key (갱신 파일만 쌓는다: 처음 전체 받기 파일끼리는 겹치지 않는다)
    dropped = rewritten = 0
    for f in reversed(files):
        df = pd.read_parquet(f)
        if seen:
            keys = pd.MultiIndex.from_frame(df[key])
            dup = keys.isin(seen)
            inner = df.duplicated(key, keep="last")
            drop = dup | inner
        else:
            drop = df.duplicated(key, keep="last")
        if drop.any():
            write_parquet(df[~drop], f, sort=key)
            dropped += int(drop.sum())
            rewritten += 1
            df = df[~drop]
        if f.name.startswith("incr_"):
            seen.update(pd.MultiIndex.from_frame(df[key]).tolist())
    return {"files_rewritten": rewritten, "rows_dropped": dropped}


def sanitize_prices(name):
    """모든 파일의 수정종가를 점검해 오류 값을 비운다. 고친 줄 수를 돌려준다."""
    from data_quality import clean_adj_close
    total = 0
    for f in dataset_files(name):
        df = pd.read_parquet(f)
        df, n = clean_adj_close(df)
        if n:
            write_parquet(df, f, sort=KEY)
            total += n
    return {"rows_fixed": total}


def repair_master():
    from data_quality import clean_master_delist
    files = dataset_files("us_master")
    if not files:
        return {"rows_fixed": 0}
    m = pd.read_parquet(files[0])
    m, n = clean_master_delist(m)
    if n:
        write_parquet(m, files[0])
    return {"rows_fixed": n}


def apply_reuse(table=None):
    """코드 재사용(docs/DATA_QUALITY.md): 폐지 종목 일봉을 앞·뒤 주인으로 나누고, 마스터·티커 이력의 앞선 주인 줄에 '코드@cik' 이름표를 단다."""
    import data_quality as dq
    t = table if table is not None else pd.read_csv(dq.REUSE_FILE, dtype={"ticker": str, "key": str})
    out = {"prices_rows": 0, "master_rows": 0, "history_rows": 0}
    for f in dataset_files("us_delisted_prices_daily"):
        df = pd.read_parquet(f)
        df, n = dq.split_reused_prices(df, t)
        if n:
            write_parquet(df, f, sort=KEY)
            out["prices_rows"] += n
    for ds, key in (("us_master", "master_rows"), ("us_ticker_history", "history_rows")):
        files = dataset_files(ds)
        if not files:
            continue
        m = pd.read_parquet(files[0])
        m["ticker"] = m["ticker"].astype(object)
        m, n = dq.apply_reuse_keys(m, "ticker", "cik", t)
        if n:
            if "yahoo_ticker" in m:
                hit = m["ticker"].str.contains("@", na=False)
                m.loc[hit, "yahoo_ticker"] = m.loc[hit, "ticker"]
            write_parquet(m, files[0])
            out[key] = n
    return out


def run_all(datasets=("us_prices_daily",)):
    out = {}
    for ds in datasets:
        out[ds] = {"dedupe": dedupe_dataset(ds), "adj_close": sanitize_prices(ds)}
        log(f"repair {ds}: {out[ds]}")
    out["us_master"] = repair_master()
    out["reuse"] = apply_reuse()
    return out
