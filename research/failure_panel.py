"""실패(상장폐지) 위험 연구의 '그날 알 수 있던 값' 표 만들기 (규칙 기반, AI 없음).

한 행 = (종목 또는 폐지 회사, 월말 t). 값은 전부 t 까지 공개된 것만 쓴다.
  * 살아남은 종목: 키 "S:티커", 가격 표(data/weekly_prices.csv.gz)에 있고, 최근 3년 안에 (발행주식수 x 종가)가 3억 달러 이상이었던 때.
  * 폐지된 회사:   키 "D:CIK", data/delisted_events.csv 의 사건(3억 달러 이상 이력)이고 폐지일 3년(1,100일) 전 ~ 폐지일 사이의 월말.
    (폐지 회사의 자료는 collect_delisted_b.py 가 폐지 3년 전부터만 모았다 -> 폐지가 3년보다 먼 회사는 그 앞 구간 행이 없다. 문서에 한계로 적었다.)
가격이 없는 폐지 회사를 위해 '가격 대용'을 같은 방식으로 양쪽에 만든다: 내부자 거래 서식(Form 4)에 적힌 거래 가격 점들
  (폐지 회사: data/delisted_insider_px.csv.gz, 살아남은 종목: 내부자 거래가 있었던 주의 종가).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import collect_delisted_b as cd  # noqa: E402
import collect_short_insider_13f as cs  # noqa: E402

DATA = ROOT / "data"
GRID_START, GRID_END = pd.Timestamp("2019-01-31"), pd.Timestamp("2026-11-30")
DATA_END = pd.Timestamp("2026-12-11")          # 가격 표의 마지막 날. 이보다 뒤에 결과가 나오는 행은 라벨을 모른다.
CAP_MIN = 300e6
CAP_LOOKBACK_WEEKS = 156                       # 최근 3년 안에 한 번이라도 3억 달러 이상
DELIST_WINDOW_DAYS = cd.BEFORE_DAYS            # 1,100일
STRICT = {"파산", "상장 요건 미달·자진"}          # 엄격한 '실패'. 넓은 실패 = 여기에 '기타(사유 불명)'를 더한 것
PX_WINDOW_DAYS, PX_MAX_POINTS, PX_MIN_SPAN = 400, 6, 45
MARKET_CODES = {"P", "S", "F"}
NEW_FEATURES = ["si_pct", "dtc", "sv_ratio", "inst_chg", "ins_net_bp", "ins_sellers", "ins_cluster",
                "f_nt", "f_audit", "f_listing", "f_exec", "f_offer", "leverage", "intcov", "altman_z", "ohlson_o", "gc_proxy"]
PRICE_FEATURES = ["pvol", "pdd", "pret"]


# ---------------------------------------------------------------- 순수 함수 (tests/test_failure_risk.py)

def month_ends(start=GRID_START, end=GRID_END):
    return pd.date_range(start, end, freq="ME")


def trailing_sum(table, key, avail, cols, grid, days):
    """표(key, avail, cols = 그 행의 값)에서 grid(key, t) 마다 (t-days, t] 에 공개된 값의 합. 누적합의 차이로 구한다."""
    t = table[[key, avail, *cols]].sort_values(avail).copy()
    for c in cols:
        t[c] = t[c].fillna(0)
    t[cols] = t.groupby(key)[cols].cumsum()
    t = t.rename(columns={avail: "_a"})
    g = grid[[key, "t"]].copy()
    g["_row"] = np.arange(len(g))
    out = {}
    for shift, tag in ((0, "_now"), (days, "_old")):
        q = g.assign(_q=g["t"] - pd.Timedelta(days=shift)).sort_values("_q")
        m = pd.merge_asof(q, t.sort_values("_a"), left_on="_q", right_on="_a", by=key)
        m = m.sort_values("_row")
        out[tag] = m[cols].fillna(0).to_numpy()
    return pd.DataFrame(out["_now"] - out["_old"], columns=cols, index=grid.index)


def price_proxy(dates, prices, t, window=PX_WINDOW_DAYS, max_points=PX_MAX_POINTS, min_span=PX_MIN_SPAN):
    """t 이전 window 일 안의 (최대 max_points 개) 가격 점들로 (변동성 대용, 고점 대비, 처음 대비 수익). 점이 모자라면 NaN 셋.
    dates: 오름차순 np.datetime64 배열, prices: 같은 길이.
      pvol = sqrt(평균( (연속 두 점의 로그 변화)^2 / (간격 연수, 최소 7일) )), pdd = 마지막/최고 - 1, pret = 마지막/처음 - 1 (-0.99~3 으로 자름)."""
    nan = (np.nan, np.nan, np.nan)
    hi = np.searchsorted(dates, np.datetime64(t), side="right")
    lo = np.searchsorted(dates, np.datetime64(t - pd.Timedelta(days=window)), side="left")
    lo = max(lo, hi - max_points)
    if hi - lo < 2:
        return nan
    d, p = dates[lo:hi], np.asarray(prices[lo:hi], float)
    if (d[-1] - d[0]) / np.timedelta64(1, "D") < min_span or np.any(p <= 0) or not np.all(np.isfinite(p)):
        return nan
    dt = np.maximum(np.diff(d) / np.timedelta64(1, "D"), 7.0) / 365.0
    pvol = float(np.sqrt(np.mean(np.diff(np.log(p)) ** 2 / dt)))
    return pvol, float(p[-1] / p.max() - 1), float(np.clip(p[-1] / p[0] - 1, -0.99, 3.0))


def altman_book(wc_ta, re_ta, ebit_ta, eq_tl):
    """Altman Z'' (시가총액이 필요 없는 장부 기준 형태): 6.56 WC/TA + 3.26 RE/TA + 6.72 EBIT/TA + 1.05 자기자본/부채. 폐지 회사는 가격이 없어 이 형태를 쓴다."""
    return (6.56 * wc_ta + 3.26 * re_ta.clip(-5, 2) + 6.72 * ebit_ta.clip(-2, 1) + 1.05 * eq_tl.clip(-5, 20)).clip(-30, 30)


def failure_label(outcome, reason, delist, t, days, strict=True, censor_merger=False, end=DATA_END):
    """행 하나의 라벨. 반환 (y, usable).
    y = t 뒤 days 일 안에 '실패로 폐지'되면 1. 인수합병은 실패가 아니므로 0(= 합병으로 사라진 것은 '실패 아님'). censor_merger=True 면 그 구간 안에 합병된 행은 쓰지 않는다(결과를 모름).
    usable = t+days 가 자료 끝 이전(결과를 알 수 있다)."""
    if t + pd.Timedelta(days=days) > end:
        return 0, False
    if pd.isna(delist) or delist > t + pd.Timedelta(days=days):
        return 0, True
    if outcome == "failure" and (reason in STRICT or not strict):
        return 1, True
    if outcome == "failure":                       # 엄격한 라벨에서 '기타(사유 불명)' 폐지 = 실패인지 불확실 -> 쓰지 않음
        return 0, False
    return 0, not censor_merger


# ---------------------------------------------------------------- 자료 읽기

def load_price_matrix():
    w = pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol", "session", "close"], dtype={"symbol": str}, parse_dates=["session"])
    w["week"] = w["session"].dt.to_period("W-SAT").dt.start_time
    close = w.pivot_table(index="week", columns="symbol", values="close", aggfunc="last").sort_index()
    return close.reindex(pd.date_range(close.index.min(), close.index.max(), freq="7D"))


def survivor_caps(close, grid_t):
    """살아남은 종목의 (t, 티커) 마다 최근 3년 최고 시가총액, 종가. 발행주식수는 공개 시점 기준 계단식, 없으면 오늘 값(universe_300m)."""
    sh = pd.read_csv(DATA / "shares_outstanding.csv.gz", parse_dates=["avail"])
    shp = sh.pivot_table(index=sh["avail"].dt.to_period("W-SAT").dt.start_time, columns="ticker", values="shares", aggfunc="last")
    shw = shp.reindex(shp.index.union(close.index)).sort_index().ffill().reindex(close.index).reindex(columns=close.columns)
    uni = pd.read_csv(DATA / "universe_300m.csv").set_index("symbol")
    now = (uni["market_cap"] / uni["price"]).reindex(close.columns)
    shw = shw.fillna(pd.DataFrame(np.tile(now.to_numpy(), (len(shw), 1)), index=shw.index, columns=shw.columns))
    cap = close * shw
    cap3 = cap.rolling(CAP_LOOKBACK_WEEKS, min_periods=1).max()
    rows = []
    for t in grid_t:
        i = close.index.searchsorted(t - pd.Timedelta(days=6), side="right") - 1
        if i < 0:
            continue
        c, c3, k = close.iloc[i], cap3.iloc[i], cap.iloc[i]
        ok = c.notna() & (c3 >= CAP_MIN) & ((t - close.index[i]).days < 14)
        rows.append(pd.DataFrame({"key": "S:" + c.index[ok], "t": t, "cap": k[ok].to_numpy(), "close": c[ok].to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def skeleton(events, close):
    """(키, t) 행 목록 + 사건 정보 + 시가총액."""
    grid_t = month_ends()
    s = survivor_caps(close, grid_t)
    listed_now = set(events.loc[events["still_listed"], "current_tickers"].dropna().astype(str).str.split(r"[ ,;]+").explode())   # 파산 뒤에도 거래되는 회사는 폐지 쪽으로만 센다
    s = s[~s["key"].str[2:].isin(listed_now)]
    s["group"] = "S"
    rows = []
    for _, e in events.iterrows():
        lo = max(GRID_START, e["delist_date"] - pd.Timedelta(days=DELIST_WINDOW_DAYS))
        ts = grid_t[(grid_t >= lo) & (grid_t < e["delist_date"])]
        if len(ts):
            rows.append(pd.DataFrame({"key": f"D:{int(e['cik'])}", "t": ts, "cap": float(e["float_usd"]) if pd.notna(e["float_usd"]) else np.nan,
                                      "delist": e["delist_date"], "outcome": e["outcome"], "reason": e["reason"], "group": "D"}))
    d = pd.concat(rows, ignore_index=True)
    out = pd.concat([s.drop(columns="close"), d], ignore_index=True)
    return out.reset_index(drop=True), s


def add_short(g):
    rd = cs.read_yearly
    si = rd("short_interest", parse_dates=["settle", "avail"])
    si["key"] = "S:" + si["ticker"]
    dsi = pd.read_csv(DATA / "delisted_short_interest.csv.gz", parse_dates=["settle", "avail"])
    dsi["key"] = "D:" + dsi["cik"].astype(str)
    S = pd.concat([si, dsi], ignore_index=True)[["key", "avail", "si_pct", "dtc"]]
    S["si_pct"] = S["si_pct"].where(S["si_pct"].between(0, 100))
    S = S.dropna(subset=["avail"]).sort_values("avail")
    m = pd.merge_asof(g.sort_values("t"), S, left_on="t", right_on="avail", by="key", tolerance=pd.Timedelta(days=40))
    m = m.drop(columns="avail")
    sv = rd("short_volume_weekly", parse_dates=["week"])
    sv["key"] = "S:" + sv["ticker"]
    dsv = pd.read_csv(DATA / "delisted_short_volume_weekly.csv.gz", parse_dates=["week"])
    dsv["key"] = "D:" + dsv["cik"].astype(str)
    V = pd.concat([sv, dsv], ignore_index=True)[["key", "week", "short_ratio", "total_k"]].sort_values(["key", "week"]).reset_index(drop=True)
    V["x"] = V["short_ratio"] * V["total_k"]
    grp = V.groupby("key")
    num = sum(grp["x"].shift(k) if k else V["x"] for k in range(4))
    den = sum(grp["total_k"].shift(k) if k else V["total_k"] for k in range(4))
    span = (V["week"] - grp["week"].shift(3)).dt.days
    V["sv_ratio"] = (num / den).where(span.eq(21) & (den > 0))
    V["avail"] = V["week"] + pd.Timedelta(days=13)                               # 일별 공매도 거래량은 한 주 늦춰 쓴다 (PR #25 와 같음)
    V = V.dropna(subset=["sv_ratio"])[["key", "avail", "sv_ratio"]].sort_values("avail")
    m = pd.merge_asof(m.sort_values("t"), V, left_on="t", right_on="avail", by="key", tolerance=pd.Timedelta(days=21)).drop(columns="avail")
    return m.reset_index(drop=True)


def add_13f(g):
    q = pd.read_csv(DATA / "inst13f_quarterly.csv.gz", parse_dates=["period", "avail"])
    q["key"] = "S:" + q["ticker"]
    dq = pd.read_csv(DATA / "delisted_inst13f_quarterly.csv.gz", parse_dates=["period", "avail"])
    dq["key"] = "D:" + dq["cik"].astype(str)
    Q = pd.concat([q, dq], ignore_index=True)[["key", "period", "avail", "holders"]].sort_values(["key", "period"]).reset_index(drop=True)
    prev = Q.groupby("key")["holders"].shift(1)
    gap = (Q["period"] - Q.groupby("key")["period"].shift(1)).dt.days
    Q["inst_chg"] = (Q["holders"] / prev.where(prev > 0) - 1).where(gap.between(80, 100)).clip(-0.9, 2.0)
    Q = Q.dropna(subset=["inst_chg"])[["key", "avail", "inst_chg"]].sort_values("avail")
    m = pd.merge_asof(g.sort_values("t"), Q, left_on="t", right_on="avail", by="key", tolerance=pd.Timedelta(days=200)).drop(columns="avail")
    return m.reset_index(drop=True)


def add_insider(g):
    ins = pd.read_csv(DATA / "insider_weekly.csv.gz", parse_dates=["week"])
    ins["key"] = "S:" + ins["ticker"]
    ins_end = ins["week"].max() + pd.Timedelta(days=28)
    dins = pd.read_csv(DATA / "delisted_insider_weekly.csv.gz", parse_dates=["week"])
    dins["key"] = "D:" + dins["cik"].astype(str)
    I = pd.concat([ins, dins], ignore_index=True)[["key", "week", "net_value", "ns", "cluster"]]
    I["avail"] = I["week"] + pd.Timedelta(days=6)
    I["cl"] = (I["cluster"] > 0).astype(float)
    ts = trailing_sum(I, "key", "avail", ["net_value", "ns", "cl"], g, 91)
    out = g.copy()
    out["ins_net_bp"] = np.clip(ts["net_value"] / out["cap"].where(out["cap"] > 0) * 1e4, -500, 500)
    out["ins_sellers"] = ts["ns"].clip(upper=50)
    out["ins_cluster"] = (ts["cl"] > 0).astype(float)
    late = out["key"].str.startswith("S:") & (out["t"] > ins_end)                # SEC 가 올린 내부자 자료가 끝난 뒤의 살아남은 종목은 모른다(0 이 아니다)
    out.loc[late, ["ins_net_bp", "ins_sellers", "ins_cluster"]] = np.nan
    return out


def add_filings(g):
    f = pd.read_csv(DATA / "filings_events_weekly.csv.gz", parse_dates=["week"])
    f["key"] = "S:" + f["ticker"]
    df = pd.read_csv(DATA / "delisted_filings_events_weekly.csv.gz", parse_dates=["week"])
    df["key"] = "D:" + df["cik"].astype(str)
    F = pd.concat([f, df], ignore_index=True)
    F["avail"] = F["week"] + pd.Timedelta(days=7)                                # 접수 주의 다음 주부터 (PR #24 와 같음)
    F["f_nt"], F["f_audit"], F["f_listing"] = F["nt10k"] + F["nt10q"], F["i401"] + F["i402"], F["i301"]
    F["f_exec"], F["f_offer"], F["f_bk"] = F["i502"], F["s3"] + F["b424"], F["i103"]
    cols = ["f_nt", "f_audit", "f_listing", "f_exec", "f_offer", "f_bk"]
    ts = trailing_sum(F, "key", "avail", cols, g, 364)
    out = g.copy()
    for c in cols:
        out[c] = ts[c].clip(upper=20)
    bk = trailing_sum(F, "key", "avail", ["f_bk"], g, 182)["f_bk"]
    out["in_bankruptcy"] = (bk > 0)                                              # 최근 26주 안에 파산 신청(8-K 1.03)을 낸 회사: 이미 파산 중이라 예측 대상에서 뺀다
    return out


def fundamentals_table():
    import new_data_c_experiment as nc
    f = pd.read_csv(DATA / "fundamentals_quarterly.csv.gz", parse_dates=["end", "avail"])
    f["ticker"] = "S:" + f["ticker"]
    d = pd.read_csv(DATA / "delisted_fundamentals_quarterly.csv.gz", parse_dates=["end", "avail"])
    d["ticker"] = "D:" + d["cik"].astype(str)
    allf = pd.concat([f, d.drop(columns="cik")], ignore_index=True)
    fr = nc.fund_rows(allf)
    eq_tl = fr["equity"] / fr["tl"].where(fr["tl"] > 0)
    fr["altman_z"] = altman_book(fr["wc_ta"], fr["re_ta"], fr["ebit_ta"], eq_tl)
    return fr.rename(columns={"ticker": "key"})[["key", "avail", "leverage", "intcov", "altman_z", "ohlson_o", "gc_proxy"]]


def add_fundamentals(g):
    Fq = fundamentals_table().dropna(subset=["avail"]).sort_values("avail")
    return pd.merge_asof(g.sort_values("t"), Fq, left_on="t", right_on="avail", by="key", tolerance=pd.Timedelta(days=400)).drop(columns="avail").reset_index(drop=True)


def monthly_points(dates, prices):
    """거래 가격 점들 -> 달마다 마지막 한 점 (두 집단의 점 밀도를 비슷하게 맞춘다). 반환 (날짜 배열, 가격 배열), 오름차순."""
    d = pd.DataFrame({"date": pd.to_datetime(dates), "price": np.asarray(prices, float)}).sort_values("date")
    d = d[d["price"] > 0].groupby(d["date"].dt.to_period("M")).last()
    return d["date"].to_numpy(), d["price"].to_numpy(float)


def add_price_proxy(g, close):
    """가격 대용(pvol, pdd, pret): 실패 회사 = Form 4 거래 가격(폐지 3년 전부터 시간에 고르게 뽑은 것), 살아남은 종목 = 내부자 거래가 있었던 주의 종가.
    양쪽 모두 달마다 마지막 한 점만 쓰고 최근 400일의 마지막 6점으로 계산한다. 인수합병 회사는 가격 점을 모으지 않아 비어 있다 (가격 비교 표에서 빠진다)."""
    px = pd.read_csv(DATA / "delisted_form4_px_full.csv.gz", parse_dates=["date"])
    px = px[px["code"].isin(MARKET_CODES)]                                       # 시장 가격 거래만: 공개시장 매수 P · 매도 S · 세금 원천징수 F (옵션 행사가·부여가는 시장 가격이 아니라 뺀다)
    pts = {f"D:{int(c)}": monthly_points(x["date"], x["price"]) for c, x in px.groupby("cik")}
    ins = pd.read_csv(DATA / "insider_weekly.csv.gz", usecols=["week", "ticker", "nb", "ns"], parse_dates=["week"])
    ins = ins[(ins["nb"].fillna(0) + ins["ns"].fillna(0)) > 0]
    cl = close.stack().rename("price").reset_index()
    cl.columns = ["week", "ticker", "price"]
    m = ins.merge(cl, on=["week", "ticker"]).dropna()
    m["date"] = m["week"] + pd.Timedelta(days=3)
    for tk, x in m.groupby("ticker"):
        pts["S:" + tk] = monthly_points(x["date"], x["price"])
    res = np.full((len(g), 3), np.nan)
    keys, ts = g["key"].to_numpy(), g["t"].to_numpy()
    for i in range(len(g)):
        p = pts.get(keys[i])
        if p is not None:
            res[i] = price_proxy(p[0], p[1], pd.Timestamp(ts[i]))
    out = g.copy()
    out[PRICE_FEATURES] = res
    return out


def build_panel(verbose=True):
    ev = cd.load_events()
    close = load_price_matrix()
    g, _ = skeleton(ev, close)
    say = print if verbose else (lambda *a, **k: None)
    say(f"뼈대 {len(g)} 행 (살아남은 {int((g.group == 'S').sum())}, 폐지 {int((g.group == 'D').sum())})")
    for f in (add_short, add_13f, add_insider, add_filings, add_fundamentals):
        g = f(g)
        say(f"  {f.__name__} 끝")
    g = add_price_proxy(g, close)
    g["year"] = g["t"].dt.year
    return g.sort_values(["t", "key"]).reset_index(drop=True)
