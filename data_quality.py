"""수집한 자료의 품질 점검과 안전한 고침 (규칙 기반, AI 호출 없음). 설명: docs/DATA_QUALITY.md

    python data_quality.py                  점검만 하고 data/data_quality_report.json·.txt 를 쓴다 (새 문제가 있으면 경고, 종료 코드 4)
    python data_quality.py --fix            저장소 자료(data/weekly_prices.csv.gz, data/delisted_weekly.csv.gz)의 잘못된 한 주짜리 가격을 고친다
    python data_quality.py --fix-warehouse  자료 창고(STOCK_DATA_DIR)의 중복 행·말이 안 되는 수정종가·마스터의 폐지일 오류를 고친다
    python data_quality.py --save-baseline  지금의 문제 개수를 '알려진 수준'으로 저장한다 (이보다 늘면 경고)

고치는 방법은 모두 '만드는 코드'의 함수(아래 clean_*)이고, 만드는 코드(build_weekly_prices.py, 창고 수집기)도 같은 함수를 부른다.
점검 함수(audit_*)는 읽기만 한다.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORT_JSON = DATA / "data_quality_report.json"
REPORT_TXT = DATA / "data_quality_report.txt"
BASELINE = DATA / "data_quality_baseline.json"

OUTLIER_FACTOR = 3.0        # 한 주 종가가 앞뒤 주의 3배 이상이거나 1/3 이하
NEIGHBOUR_TOL = 0.15        # 그런데 앞주와 뒷주는 서로 15% 안
MIN_NEIGHBOUR_PRICE = 0.05  # 앞뒤 주 가격이 5센트 미만인 동전주 구간은 잔 숫자 흔들림이 커서 이 규칙에서 뺀다
LOW_DOLLAR_VOLUME = 1e6     # 그 주 거래대금(종가 x 거래량)이 100만 달러 미만이면 '거의 거래 없는 주'로 본다
MIN_CAP = 3e8
SPLIT_RATIOS = (2, 3, 4, 5, 10, 20)
ADJ_RATIO_RANGE = (1e-3, 1e2)   # 수정종가/종가가 이 범위 밖이면 야후 오류로 본다


# ---------------------------------------------------------------- 고치는 함수 (만드는 코드가 부른다)
def bad_tick_mask(df, group="symbol", order="session", price="close", volume=None):
    """한 주만 튀었다가 바로 돌아오고(앞뒤 주 가격은 서로 비슷) 그 주 거래가 거의 없는 줄 = 잘못된 호가·체결 (야후 오류).
    진짜 급등락(GME 2021-01 등)은 거래대금이 커서 걸리지 않는다. volume 이 없는 표(상장폐지 주간 종가)는 3배 이상 튄 것만 본다."""
    d = df.sort_values([group, order])
    g = d.groupby(group, sort=False)[price]
    prev, nxt = g.shift(1), g.shift(-1)
    up = (d[price] >= OUTLIER_FACTOR * prev) & (d[price] >= OUTLIER_FACTOR * nxt)
    down = (d[price] * OUTLIER_FACTOR <= prev) & (d[price] * OUTLIER_FACTOR <= nxt)
    calm = (nxt / prev - 1).abs() <= NEIGHBOUR_TOL
    mask = (up | down) & calm & (prev >= MIN_NEIGHBOUR_PRICE) & (nxt >= MIN_NEIGHBOUR_PRICE)
    if volume is not None:
        mask &= (d[volume] <= 0) | (d[price] * d[volume] < LOW_DOLLAR_VOLUME)
    return mask.reindex(df.index).fillna(False)


def clean_bad_ticks(df, group="symbol", order="session", price="close", volume=None, open_col=None):
    """잘못된 한 주를 앞주 종가로 이어 붙인다(그 주 수익률 0%, 다음 주에 진짜 수익률). 줄을 지우지 않아 주 간격이 그대로다.
    (고친 표, 고친 줄 수) 를 돌려준다."""
    mask = bad_tick_mask(df, group, order, price, volume)
    if not mask.any():
        return df, 0
    out = df.sort_values([group, order]).copy()
    m = mask.reindex(out.index)
    prev = out.groupby(group, sort=False)[price].shift(1)
    out.loc[m, price] = prev[m]
    if open_col:
        out.loc[m, open_col] = prev[m]
    return out.sort_index(), int(m.sum())


def clean_adj_close(df):
    """수정종가가 없거나(-inf, 0, 음수) 종가의 1000분의 1 미만·100배 초과(야후 오류, 예: 1e17) 이면 비운다(NaN). (표, 고친 줄 수)."""
    if "adj_close" not in df:
        return df, 0
    r = df["adj_close"] / df["close"].where(df["close"] > 0)
    bad = df["adj_close"].notna() & (~np.isfinite(df["adj_close"]) | (df["adj_close"] <= 0) | (r < ADJ_RATIO_RANGE[0]) | (r > ADJ_RATIO_RANGE[1]))
    if not bad.any():
        return df, 0
    out = df.copy()
    out.loc[bad, "adj_close"] = np.nan
    return out, int(bad.sum())


def clean_master_delist(master):
    """상장 중(status=listed)인 종목에는 폐지일·폐지 사유를 두지 않는다 (같은 코드를 다른 회사가 이어 쓰거나 거래소만 옮긴 경우가 폐지로 잘못 붙던 것)."""
    out = master.copy()
    bad = (out["status"] == "listed") & (out["delist_date"].notna() | out["delist_reason"].notna())
    out.loc[bad, ["delist_date", "delist_reason"]] = None
    return out, int(bad.sum())


# ---------------------------------------------------------------- 같은 코드를 다른 회사가 이어 쓴 경우 (코드 재사용)
REUSE_FILE = DATA / "ticker_reuse.csv"
REUSE_STOP = set("inc incorporated corp corporation co company ltd limited plc holdings holding group the common stock class a b ordinary shares sa nv ag lp llc trust new de md".split())
# 이름 규칙이 '다른 회사'로 잘못 보는, 사람이 확인한 같은 사업의 재편 (코드, 이유)
REUSE_SAME = {"FUN": "Cedar Fair 와 Six Flags 합병 뒤 같은 코드 유지", "BH": "OBH 지주 재편", "PFSI": "PNMAC = PennyMac", "TREE": "합병용 껍데기 회사들의 재편", "HR": "HRTI 지주 재편"}
# 사람이 확인한 서로 다른 회사 (이름이 겹쳐 보여도)
REUSE_DIFFERENT = {t: "이름이 비슷하지만 다른 회사(사람이 확인)" for t in "ECHO AMBR ARIS ARRY ATCX CORE CZR DYN HCICU HZN JCAP LGCY NHIC RDUS TWLV".split()}


def _reuse_tokens(name):
    import re
    return [t for t in re.sub(r"[^a-z0-9 ]", " ", str(name).lower()).split() if t not in REUSE_STOP and len(t) >= 3]


def same_business(a, b):
    """두 회사 이름이 같은 사업으로 보이는가: 의미 있는 낱말 하나가 다른 쪽 낱말의 앞부분이면 같다 (APACHE / APA, Cigna Holding / The Cigna Group)."""
    return any(x.startswith(y) or y.startswith(x) for x in _reuse_tokens(a) for y in _reuse_tokens(b))


def reuse_key(ticker, cik):
    return f"{ticker}@{int(cik)}"


def build_reuse_table(events, current):
    """같은 종목 코드를 여러 회사가 쓴 경우를 찾아 앞선 회사마다 한 줄. events = 폐지 사건표(cik, name, ticker, delist_date), current = 지금 상장 종목(ticker, cik, name).
    마지막 주인(지금 상장 중인 회사, 없으면 가장 늦게 폐지된 회사)과 이름 규칙으로 견줘 verdict = same(같은 사업) / different(다른 회사).
    key = different 면 '코드@cik' (그 회사만의 이름표), 아니면 코드 그대로."""
    e = events.dropna(subset=["ticker"]).copy()
    e = e[e["ticker"].astype(str).str.fullmatch(r"[A-Za-z0-9.\-]{1,10}")]
    e["last_date"] = pd.to_datetime(e["delist_date"])
    cur = current.dropna(subset=["ticker", "cik"]).drop_duplicates("ticker").set_index("ticker")
    rows = []
    for t, g in e.groupby("ticker"):
        g = g.sort_values("last_date").drop_duplicates("cik")
        holders = [(int(r.cik), r.name, r.last_date) for r in g.itertuples()]
        if t in cur.index:
            c = int(cur.loc[t, "cik"])
            holders = [h for h in holders if h[0] != c] + [(c, cur.loc[t, "name"], pd.NaT)]
        if len(holders) < 2:
            continue
        last = holders[-1]
        for cik, name, dt in holders[:-1]:
            if t in REUSE_DIFFERENT:
                same, basis = False, REUSE_DIFFERENT[t]
            elif t in REUSE_SAME:
                same, basis = True, REUSE_SAME[t]
            else:
                same, basis = same_business(name, last[1]), "이름 규칙"
            rows.append({"ticker": t, "cik": cik, "name": name, "delist_date": dt.date().isoformat() if pd.notna(dt) else "", "last_holder_cik": last[0], "last_holder_name": last[1],
                         "verdict": "same" if same else "different", "key": t if same else reuse_key(t, cik), "basis": basis})
    return pd.DataFrame(rows, columns=["ticker", "cik", "name", "delist_date", "last_holder_cik", "last_holder_name", "verdict", "key", "basis"])


def apply_reuse_keys(df, ticker_col, cik_col, table=None):
    """다른 회사로 판정된 앞선 주인의 줄에서 종목 코드를 '코드@cik' 로 바꾼다 (이미 바뀐 줄·다른 줄은 그대로). (표, 바꾼 줄 수)."""
    if table is None:
        if not REUSE_FILE.exists():
            return df, 0
        table = pd.read_csv(REUSE_FILE, dtype={"ticker": str, "key": str})
    t = table[table["verdict"] == "different"]
    if t.empty or ticker_col not in df or cik_col not in df:
        return df, 0
    want = dict(zip(zip(t["cik"].astype("int64"), t["ticker"]), t["key"]))
    cik = pd.to_numeric(df[cik_col], errors="coerce")
    new = [want.get((int(c), tk)) if pd.notna(c) else None for c, tk in zip(cik, df[ticker_col])]
    hit = pd.Series([n is not None for n in new], index=df.index)
    if not hit.any():
        return df, 0
    out = df.copy()
    out.loc[hit, ticker_col] = pd.Series(new, index=df.index)[hit]
    return out, int(hit.sum())


def build_reuse(data=DATA, warehouse=None):
    """폐지 사건표(+되찾은 사건)와 창고 us_master 의 지금 상장 종목으로 코드 재사용 표를 새로 만든다 (창고가 없으면 사건끼리만 견준다)."""
    data = Path(data)
    parts = []
    for name in ("delisted_events.csv", "pit_recovered_events.csv"):
        if (data / name).exists():
            d = pd.read_csv(data / name, dtype={"ticker": str})
            d, _ = apply_reuse_keys(d, "ticker", "cik", pd.DataFrame(columns=["cik", "ticker", "key", "verdict"]))
            parts.append(d[["cik", "name", "ticker", "delist_date"]])
    ev = pd.concat(parts).drop_duplicates("cik")
    cur = pd.DataFrame(columns=["ticker", "cik", "name"])
    if warehouse is not None and (Path(warehouse) / "us_master").exists():
        import duckdb
        cur = duckdb.connect().sql(f"select ticker, cik, name from read_parquet('{(Path(warehouse) / 'us_master' / '*.parquet').as_posix()}') where status = 'listed'").df()
    return build_reuse_table(unkey_events(ev), cur)


def unkey_events(ev):
    """이미 '코드@cik' 이름표가 붙은 줄을 원래 코드로 되돌린다 (표를 다시 만들 때 쓴다)."""
    out = ev.copy()
    out["ticker"] = out["ticker"].astype(str).str.split("@").str[0].where(out["ticker"].notna())
    return out


def split_reused_prices(df, table, ticker_col="ticker", date_col="date", grace_days=7):
    """코드가 두 회사 이상의 시세를 섞은 일봉 표(폐지 종목 일봉)를 나눈다: 다른 회사로 판정된 앞선 주인의 폐지일(+7일) 이전 줄은 '코드@cik',
    그 뒤 줄은 뒤 주인의 것으로 코드 그대로 둔다. 앞선 주인이 둘 이상이면 폐지일 순서대로 구간을 나눈다. (표, 바꾼 줄 수)."""
    t = table[(table["verdict"] == "different") & table["ticker"].isin(df[ticker_col].unique())].copy()
    if t.empty:
        return df, 0
    out = df.copy()
    when = pd.to_datetime(out[date_col])
    changed = 0
    for tk, g in t.groupby("ticker"):
        g = g.assign(d=pd.to_datetime(g["delist_date"])).dropna(subset=["d"]).sort_values("d")
        rows = out[ticker_col] == tk
        lo = pd.Timestamp.min
        for r in g.itertuples():
            hi = r.d + pd.Timedelta(days=grace_days)
            part = rows & (when > lo) & (when <= hi)
            out.loc[part, ticker_col] = r.key
            changed += int(part.sum())
            lo = hi
    return out, changed


# 코드를 쓰는 저장소 파일: (파일, 종목 코드 열, cik 열)
REUSE_FILES = [("delisted_events.csv", "ticker", "cik"), ("pit_recovered_events.csv", "ticker", "cik"), ("delisted_coverage.csv", "ticker", "cik"),
               ("delisted_price_audit.csv", "ticker", "cik"), ("delisted_final_values.csv", "ticker", "cik"), ("delisted_weekly.csv.gz", "symbol", "cik"),
               ("delisted_insider_weekly.csv.gz", "ticker", "cik"), ("delisted_short_interest.csv.gz", "ticker", "cik"),
               ("delisted_short_volume_weekly.csv.gz", "ticker", "cik"), ("delisted_inst13f_quarterly.csv.gz", "ticker", "cik"),
               ("delisted_shares_outstanding.csv.gz", "ticker", "cik"), ("pit_universe_spans.csv.gz", "symbol", "cik")]


def fix_reuse_files(data=DATA, table=None):
    """위 파일들에 이름표를 적용한다 (여러 번 해도 같다). {파일: 바뀐 줄 수}."""
    out = {}
    for name, tcol, ccol in REUSE_FILES:
        p = Path(data) / name
        if not p.exists():
            continue
        d = pd.read_csv(p, dtype={tcol: str}, low_memory=False)
        d, n = apply_reuse_keys(d, tcol, ccol, table)
        if n:
            d.to_csv(p, index=False, compression="gzip" if name.endswith(".gz") else "infer", encoding="utf-8")
        out[name] = n
    return out


# ---------------------------------------------------------------- 배당 때문에 어긋난 주간 가격
DIV_TOL = 0.0005


def rescale_to_reference(w, ref):
    """주간 가격(symbol, session, open, close, volume)을 기준(symbol, session, ref_close: 더 나중에 받은 수정종가)에 맞춘다.
    같은 날짜에서 기준/주간 비율이 0.05% 넘게 다르고 0.5–1.5 안이면 그 줄의 시가·종가에 그 비율을 곱한다 (배당 뒤에 더 낮아진 수정 기준).
    (표, 고친 줄 수, 고친 종목 수)."""
    m = w.merge(ref, on=["symbol", "session"], how="left")
    f = m["ref_close"] / m["close"]
    hit = f.notna() & ((f - 1).abs() > DIV_TOL) & (f > 0.5) & (f < 1.5)
    if not hit.any():
        return w, 0, 0
    out = w.copy()
    out.loc[hit.to_numpy(), "close"] = (out.loc[hit.to_numpy(), "close"] * f[hit].to_numpy()).round(4)
    out.loc[hit.to_numpy(), "open"] = (out.loc[hit.to_numpy(), "open"] * f[hit].to_numpy()).round(4)
    return out, int(hit.sum()), int(out.loc[hit.to_numpy(), "symbol"].nunique())


def rescale_for_overlap(old, factors):
    """--extend 에서: 다시 받은 같은 마지막 주 종가 / 저장된 마지막 주 종가 = factors[symbol] (배당·분할로 기준이 바뀐 비율).
    0.05% 넘게 다르고 0.2–5 안이면 그 종목의 저장된 모든 줄에 곱한다. (표, 고친 종목 수)."""
    use = {s: f for s, f in factors.items() if abs(f - 1) > DIV_TOL and 0.2 < f < 5}
    if not use:
        return old, 0
    out = old.copy()
    k = out["symbol"].map(use)
    hit = k.notna()
    out.loc[hit, "close"] = (out.loc[hit, "close"] * k[hit]).round(4)
    out.loc[hit, "open"] = (out.loc[hit, "open"] * k[hit]).round(4)
    return out, len(use)


# ---------------------------------------------------------------- 점검 함수 (읽기만)
def _count(mask):
    return int(mask.sum())


def audit_weekly_prices(w):
    """data/weekly_prices.csv.gz 모양의 표(symbol, session, open, close, volume) 점검. 개수와 종목 수를 돌려준다."""
    d = w.sort_values(["symbol", "session"]).copy()
    d["s"] = pd.to_datetime(d["session"])
    res = {"rows": len(d), "symbols": int(d["symbol"].nunique())}
    res["duplicate_weeks"] = _count(d.duplicated(["symbol", "session"]))
    for col in ("open", "close"):
        res[f"nonpositive_{col}"] = _count(d[col] <= 0)
    res["missing_values"] = int(d[["open", "close", "volume"]].isna().sum().sum())
    d["week"] = d["s"].dt.to_period("W-SAT").dt.start_time
    res["duplicate_calendar_weeks"] = _count(d.duplicated(["symbol", "week"]))
    span = d.groupby("symbol")["week"].agg(["min", "max", "nunique"])
    missing = ((span["max"] - span["min"]).dt.days // 7 + 1) - span["nunique"]
    res["missing_weeks"] = int(missing.clip(lower=0).sum())
    res["symbols_with_missing_weeks"] = int((missing > 0).sum())
    res["midweek_session_rows"] = _count(~d["s"].dt.day_of_week.isin([3, 4]))     # 목·금이 아닌 마지막 거래일 = 덜 채워진 주
    d["ret"] = d.groupby("symbol")["close"].pct_change()
    for r in SPLIT_RATIOS:       # 분할·병합 비율과 맞는 하루 점프 (진짜 폭락·급등과 섞여 있어 '의심' 개수)
        lo, hi = (1 - 1 / r) * 0.97, (1 - 1 / r) * 1.03
        res[f"split_like_jumps_{r}"] = _count((d["ret"] < -lo) & (d["ret"] > -hi))
    res["split_like_rows_total"] = sum(res[f"split_like_jumps_{r}"] for r in SPLIT_RATIOS)
    mask = bad_tick_mask(d, volume="volume")
    res["bad_tick_rows"] = _count(mask)
    res["bad_tick_symbols"] = int(d.loc[mask, "symbol"].nunique())
    res["zero_volume_rows"] = _count(d["volume"] <= 0)
    res["flat_close_rows"] = _count(d.groupby("symbol")["close"].diff() == 0)
    return res


def audit_delisted_weekly(dw, events=None):
    """data/delisted_weekly.csv.gz (cik, symbol, week, close) 점검: 중복·0 이하·한 주짜리 튐·폐지일과 마지막 가격 주의 차이."""
    d = dw.sort_values(["symbol", "week"])
    res = {"rows": len(d), "symbols": int(d["symbol"].nunique()), "duplicate_weeks": _count(d.duplicated(["symbol", "week"])),
           "nonpositive_close": _count(d["close"] <= 0)}
    res["bad_tick_rows"] = _count(bad_tick_mask(d, order="week"))
    if events is not None and len(events):
        e = events.dropna(subset=["ticker"]).drop_duplicates("ticker").set_index("ticker")["delist_date"]
        last = d.groupby("symbol")["week"].max()
        diff = (pd.to_datetime(last) - pd.to_datetime(last.index.map(e))).dt.days
        res["symbols_priced_over_90d_after_delisting"] = int((diff > 90).sum())
    return res


def audit_events(ev):
    """data/delisted_events.csv 점검: 같은 코드를 쓴 서로 다른 회사, 폐지일이 서류일+10일로 '추정'인지."""
    e = ev.dropna(subset=["ticker"])
    dup = e[e["ticker"].duplicated(keep=False)]
    gap = (pd.to_datetime(ev["delist_date"]) - pd.to_datetime(ev["delist_filed"])).dt.days
    return {"events": len(ev), "tickers_used_by_more_than_one_company": int(dup["ticker"].nunique()), "events_without_ticker": int(ev["ticker"].isna().sum()),
            "delist_date_is_filing_plus_10d_estimate": _count(gap == 10), "still_listed_flag_true": _count(ev["still_listed"].astype(str) == "True")}


def audit_universe(u):
    """data/universe_300m.csv 점검: 시가총액 3억 달러 미만·결측·중복·거래소 코드 이상·해외 보통주."""
    return {"rows": len(u), "below_300m": _count(u["market_cap"] < MIN_CAP), "missing_cap": int(u["market_cap"].isna().sum()),
            "duplicate_symbols": _count(u["symbol"].duplicated()), "unknown_exchange_code": _count(~u["exchange"].isin(["NYSE", "NASDAQ", "NYSE American"])),
            "foreign_ordinary_shares_by_name": _count(u["name"].str.contains(r"Ordinary Shares|Subordinate Voting|Common Shares", case=False, regex=True)),
            "price_below_5": _count(u["price"] < 5)}


def audit_spans(s, w=None):
    """data/pit_universe_spans.csv.gz 점검: 거꾸로 된 기간·겹치는 기간, 그리고 폐지로 끝난 회사의 코드를 다른 회사가 이어 쓰며 주간 가격이 이어지는 경우."""
    d = s.assign(a=pd.to_datetime(s["start_week"]), b=pd.to_datetime(s["end_week"])).sort_values(["symbol", "a"])
    res = {"spans": len(d), "end_before_start": _count(d["b"] < d["a"]), "overlapping_spans": _count(d["a"] <= d.groupby("symbol")["b"].shift())}
    if w is not None:
        g = w.assign(s=pd.to_datetime(w["session"])).groupby("symbol")["s"].agg(["min", "max"])
        x = d[(d["kind"] == "D") & d["symbol"].isin(g.index)]
        wmin, wmax = x["symbol"].map(g["min"]), x["symbol"].map(g["max"])
        res["delisted_spans_where_ticker_price_continues_after"] = _count((wmin <= x["b"]) & (wmax > x["b"] + pd.Timedelta(days=60)))
    return res


def audit_warehouse(root):
    """창고 일봉(us_prices_daily)·마스터(us_master) 점검. duckdb 가 없거나 창고가 없으면 None."""
    root = Path(root)
    pdir, mdir = root / "us_prices_daily", root / "us_master"
    if not pdir.exists() or not mdir.exists():
        return None
    try:
        import duckdb
    except ImportError:
        return None
    con = duckdb.connect()
    P = f"read_parquet('{(pdir / '*.parquet').as_posix()}')"
    M = f"read_parquet('{(mdir / '*.parquet').as_posix()}')"
    row = con.sql(f"""select count(*) rows, count(distinct ticker) tickers,
        count(*) - (select count(*) from (select 1 from {P} group by ticker, date)) duplicate_rows,
        count(*) filter (where close is null or close <= 0) nonpositive_close,
        count(*) filter (where adj_close <= 0 or adj_close = 'inf'::double or isnan(adj_close)) nonpositive_adj_close,
        count(*) filter (where adj_close > 0 and close > 0 and (adj_close/close > {ADJ_RATIO_RANGE[1]} or adj_close/close < {ADJ_RATIO_RANGE[0]})) absurd_adj_close,
        count(*) filter (where high < low) high_below_low,
        count(*) filter (where close > high*1.001 or close < low*0.999) close_outside_range
        from {P}""").fetchall()[0]
    res = dict(zip(["rows", "tickers", "duplicate_rows", "nonpositive_close", "nonpositive_adj_close", "absurd_adj_close", "high_below_low", "close_outside_range"], map(int, row)))
    m = con.sql(f"select status, delist_date, delist_reason, ticker, last_price from {M}").df()
    res["master_rows"] = len(m)
    res["master_duplicate_tickers"] = _count(m["ticker"].duplicated())
    res["master_listed_with_delist_date"] = _count((m["status"] == "listed") & m["delist_date"].notna())
    late = pd.to_datetime(m["last_price"], errors="coerce") > pd.to_datetime(m["delist_date"], errors="coerce") + pd.Timedelta(days=400)
    res["master_delisted_but_priced_400d_after"] = _count((m["status"] == "delisted") & late)      # 코드 재사용 의심 (참고용)
    return res


def unadjusted_splits(w, splits):
    """주간 가격에서 분할·병합이 가격에 반영되지 않은 곳: 일봉의 분할(1.5배 이상 또는 2/3 이하)이 있었던 주에 주간 종가가 분할 비율만큼 뛰었으면 '미반영'.
    w = 주간 가격 표, splits = (ticker, date, splits) 표 (창고 일봉에서 뽑는다). 미반영 줄 수를 돌려준다."""
    d = w.sort_values(["symbol", "session"]).copy()
    d["ret"] = d.groupby("symbol")["close"].pct_change()
    d["ps"] = pd.to_datetime(d.groupby("symbol")["session"].shift())
    d["s"] = pd.to_datetime(d["session"])
    sp = splits[((splits["splits"] >= 1.5) | (splits["splits"] <= 0.67)) & (splits["splits"] > 0)].assign(date=lambda x: pd.to_datetime(x["date"]))
    m = d.assign(ticker=d["symbol"].str.replace(".", "-", regex=False)).merge(sp, on="ticker")
    m = m[(m["date"] > m["ps"]) & (m["date"] <= m["s"])]
    return _count(((1 / (1 + m["ret"])) / m["splits"] - 1).abs() < 0.15)


def audit_reuse(data=DATA, warehouse=None):
    """코드 재사용: 표에 있는 '다른 회사' 판정 줄이 아직 이름표 없이 남았는지, 표에 없는 새 재사용 사례가 생겼는지."""
    data = Path(data)
    if not (data / "ticker_reuse.csv").exists():
        return None
    table = pd.read_csv(data / "ticker_reuse.csv", dtype={"ticker": str, "key": str})
    res = {"reuse_cases": len(table), "different_company": _count(table["verdict"] == "different"), "same_business": _count(table["verdict"] == "same")}
    unkeyed = 0
    for name, tcol, ccol in REUSE_FILES:
        p = data / name
        if p.exists():
            d = pd.read_csv(p, dtype={tcol: str}, usecols=[tcol, ccol], low_memory=False)
            unkeyed += apply_reuse_keys(d, tcol, ccol, table)[1]
    res["reuse_rows_without_key"] = unkeyed
    fresh = build_reuse(data, warehouse)
    old = set(zip(table["ticker"], table["cik"].astype("int64")))
    res["new_reuse_cases_not_in_table"] = sum(1 for t, c in zip(fresh["ticker"], fresh["cik"].astype("int64")) if (t, c) not in old)
    return res


def run_audit(data=DATA, warehouse=None):
    """모든 점검을 돌려 {이름: {지표: 값}} 을 돌려준다. 자료 파일이 없으면 그 부분은 빠진다."""
    out = {}
    wp = Path(data) / "weekly_prices.csv.gz"
    w = pd.read_csv(wp, dtype={"symbol": str}) if wp.exists() else None
    if w is not None:
        out["weekly_prices"] = audit_weekly_prices(w)
    ev_path = Path(data) / "delisted_events.csv"
    ev = pd.read_csv(ev_path, dtype={"ticker": str}) if ev_path.exists() else None
    if ev is not None:
        out["delisted_events"] = audit_events(ev)
    dwp = Path(data) / "delisted_weekly.csv.gz"
    if dwp.exists():
        out["delisted_weekly"] = audit_delisted_weekly(pd.read_csv(dwp, dtype={"symbol": str}), ev)
    up = Path(data) / "universe_300m.csv"
    if up.exists():
        out["universe_300m"] = audit_universe(pd.read_csv(up, encoding="utf-8-sig"))
    sp = Path(data) / "pit_universe_spans.csv.gz"
    if sp.exists():
        out["pit_universe_spans"] = audit_spans(pd.read_csv(sp), w)
    ru = audit_reuse(data, warehouse)
    if ru:
        out["ticker_reuse"] = ru
    if warehouse is not None:
        wh = audit_warehouse(warehouse)
        if wh:
            if w is not None:
                import duckdb
                sp = duckdb.connect().sql(f"select ticker, date, splits from read_parquet('{(Path(warehouse) / 'us_prices_daily' / '*.parquet').as_posix()}') where splits > 0 and splits <> 1 and date >= '2016-12-01'").df()
                wh["weekly_unadjusted_splits"] = unadjusted_splits(w, sp)
            out["warehouse"] = wh
    return out


# 이 지표들이 알려진 수준보다 늘면 '새 문제'로 경고한다 (나머지 지표는 참고용 숫자).
WATCH = {
    "weekly_prices": ["duplicate_weeks", "nonpositive_close", "nonpositive_open", "missing_values", "duplicate_calendar_weeks", "missing_weeks", "bad_tick_rows", "midweek_session_rows"],
    "delisted_weekly": ["duplicate_weeks", "nonpositive_close", "bad_tick_rows"],
    "delisted_events": ["events_without_ticker"],
    "universe_300m": ["below_300m", "missing_cap", "duplicate_symbols"],
    "pit_universe_spans": ["end_before_start"],
    "ticker_reuse": ["reuse_rows_without_key", "new_reuse_cases_not_in_table"],
    "warehouse": ["weekly_unadjusted_splits", "duplicate_rows", "nonpositive_close", "nonpositive_adj_close", "absurd_adj_close", "master_listed_with_delist_date"],
}


def compare(report, baseline):
    """경고 목록: 감시 지표가 기준선보다 늘었으면 한 줄씩. 기준선이 없으면 0 을 기준으로 본다."""
    warns = []
    for part, keys in WATCH.items():
        for k in keys:
            if part in report and k in report[part]:
                now, base = report[part][k], (baseline or {}).get(part, {}).get(k, 0)
                if now > base:
                    warns.append(f"{part}.{k}: {now:,} (알려진 수준 {base:,})")
    return warns


def render_text(report, warns, today=None):
    lines = [f"자료 품질 점검 {today or date.today().isoformat()}  (설명: docs/DATA_QUALITY.md)", ""]
    for part, vals in report.items():
        lines.append(f"[{part}]")
        lines += [f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}" for k, v in vals.items()]
    lines += ["", "경고 " + (f"{len(warns)}건" if warns else "없음 (새 문제 없음)")]
    lines += [f"  - {w}" for w in warns]
    return "\n".join(lines) + "\n"


def write_report(report, warns, data=DATA, today=None):
    data = Path(data)
    payload = {"date": today or date.today().isoformat(), "warnings": warns, "report": report}
    (data / "data_quality_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (data / "data_quality_report.txt").write_text(render_text(report, warns, today), encoding="utf-8")


def load_baseline(data=DATA):
    p = Path(data) / "data_quality_baseline.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# ---------------------------------------------------------------- 고치기 (저장소 자료)
def fix_repo(data=DATA):
    """저장소 주간 가격 파일 둘의 한 주짜리 잘못된 가격을 고친다. 몇 줄을 고쳤는지 돌려준다."""
    out = {}
    p = Path(data) / "weekly_prices.csv.gz"
    if p.exists():
        w = pd.read_csv(p, dtype={"symbol": str})
        w, n = clean_bad_ticks(w, volume="volume", open_col="open")
        if n:
            w.sort_values(["symbol", "session"]).to_csv(p, index=False, compression="gzip")
        out["weekly_prices"] = n
    p = Path(data) / "delisted_weekly.csv.gz"
    if p.exists():
        d = pd.read_csv(p, dtype={"symbol": str})
        d, n = clean_bad_ticks(d, order="week")
        if n:
            d.sort_values(["cik", "week"]).to_csv(p, index=False, compression="gzip")
        out["delisted_weekly"] = n
    return out


def wh_root(a):
    if a.no_warehouse:
        return None
    try:
        from data_warehouse import config
        return config.root()
    except Exception:
        return None


def fix_dividends(warehouse, data=DATA):
    """저장소 주간 가격을 창고 일봉의 수정종가(더 나중에 받아 배당이 더 반영됨)에 맞춘다. 창고가 없으면 아무것도 안 한다."""
    p = Path(data) / "weekly_prices.csv.gz"
    if warehouse is None or not p.exists() or not (Path(warehouse) / "us_prices_daily").exists():
        return {"rows": 0, "symbols": 0}
    import duckdb
    ref = duckdb.connect().sql(f"select replace(ticker, '-', '.') symbol, cast(date as varchar) session, adj_close ref_close from read_parquet('{(Path(warehouse) / 'us_prices_daily' / '*.parquet').as_posix()}') where adj_close > 0 and date >= '2016-12-01'").df()
    w = pd.read_csv(p, dtype={"symbol": str})
    ref = ref.drop_duplicates(["symbol", "session"])
    # 야후는 BRK-B 처럼 하이픈, 저장소는 BRK.B 처럼 점을 쓰는 종목: 두 이름 다 맞춰 본다
    ref2 = ref.assign(symbol=ref["symbol"].str.replace(".", "-", regex=False))
    w2, n, k = rescale_to_reference(w, pd.concat([ref, ref2]).drop_duplicates(["symbol", "session"]))
    if n:
        w2.to_csv(p, index=False, compression="gzip")
    return {"rows": n, "symbols": k}


def main(argv=None):
    ap = argparse.ArgumentParser(description="자료 품질 점검·고침")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--fix-warehouse", action="store_true")
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--build-reuse", action="store_true", help="코드 재사용 표(data/ticker_reuse.csv)를 새로 만들고 이름표를 적용")
    ap.add_argument("--fix-dividends", action="store_true", help="주간 가격을 창고 일봉 수정종가에 맞춘다 (배당 뒤 어긋남)")
    ap.add_argument("--no-warehouse", action="store_true", help="창고 점검을 건너뜀")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.fix:
        print("고친 줄 수:", fix_repo())
    if a.build_reuse or a.fix:
        if a.build_reuse:
            fresh = build_reuse(DATA, wh_root(a))
            fresh.to_csv(REUSE_FILE, index=False, encoding="utf-8")
            print("코드 재사용 표:", len(fresh), "줄")
        print("이름표 적용:", fix_reuse_files())
    if a.fix_dividends:
        print("배당 어긋남 고침:", fix_dividends(wh_root(a)))
    wh = None
    if not a.no_warehouse:
        try:
            from data_warehouse import config
            wh = config.root()
        except Exception:
            wh = None
    if a.fix_warehouse:
        from data_warehouse import repair
        print("창고 고침:", repair.run_all())
    report = run_audit(DATA, wh)
    baseline = load_baseline()
    warns = compare(report, baseline)
    if a.save_baseline:
        BASELINE.write_text(json.dumps({p: {k: report[p][k] for k in ks if k in report[p]} for p, ks in WATCH.items() if p in report}, ensure_ascii=False, indent=1), encoding="utf-8")
        warns = []
    write_report(report, warns)
    print(render_text(report, warns))
    return 4 if warns else 0


if __name__ == "__main__":
    sys.exit(main())
