"""시점별(point-in-time) 미국 종목 목록 만들기 — 그 주에 상장되어 있었고 그때 시가총액이 3억 달러 이상이던 종목 (규칙 기반, AI 호출 없음).

    python research/pit_fetch.py all            # 먼저: FINRA 목록·SEC frames·시장 입력 내려받기 (research/cache/pit/)
    python research/pit_universe.py listing     # FINRA 거래소 상장 이력 -> 종목 분류·회사번호(CIK) 연결
    python research/pit_universe.py prices      # 오늘 목록 밖에 있는 '살아 있는 종목'의 주간 가격 (야후가 주는 것만)
    python research/pit_universe.py build       # 주별 포함 구간·범위 표·data/pit_*.csv.gz

종목 네 가지 (kind):
  S  오늘 목록(data/weekly_prices.csv.gz 2,740개): 가격 있음. 그때 시가총액 = 주간 종가 x 그때 발행주식수(SEC 표지, 분할 보정)
  X  오늘은 3억 달러 밑(또는 목록에 없음)이지만 과거에 거래소에 상장돼 있던 살아 있는 종목: 야후가 가격을 주는 것만
  D  폐지 사건표(data/delisted_events.csv): 그때 시가총액 대신 SEC 공개 유통 시가총액(시가총액보다 작다) >= 3억. 가격이 없으면 폐지일 수익률 규칙으로만 들어온다
  M  FINRA 에는 있었는데 위 어디에도 못 붙은 종목: 센 것만 하고 수익 계산에는 넣지 않는다 (범위 표에 '빠진 것'으로 적는다)
"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import delisted_measure as dmz  # noqa: E402

DATA = ROOT / "data"
CACHE = HERE / "cache" / "pit"
MCAP_MIN = 300e6
SHARES_LAG_DAYS = 14             # 표지 날짜 + 14일 뒤부터 안다고 본다 (collect_short_insider_13f.py 와 같다)
FLOAT_LAG_DAYS = dmz.FLOAT_LAG_DAYS
SHARES_MAX_AGE = 730             # 이보다 오래된 발행주식수는 쓰지 않는다
FLOAT_MAX_AGE = 800
SPLIT_RATIOS = [2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30, 40, 50, 100]

STOP = set("inc incorporated corp corporation co company ltd limited plc holdings holding group the common stock class a b ordinary shares sa nv ag lp llc trust".split())
BAD_NAME = re.compile(r"\b(ETF|ETN|ETFS|FUND|FD|TRUST|TR|WARRANTS?|WTS?|UNITS?|RIGHTS?|NOTES?|PREFERRED|PFD|DEPOSITARY|SERIES|SER|ACQUISITION|ACQ|INDEX|ISHARES|SPDR|PROSHARES|"
                      r"VANECK|INVESCO|DIREXION|PORTFOLIO|BULLETSHARES|MUNI|BOND|DAILY|TARGET|2X|3X|DEBENTURES|SUBORDINATED|CUMULATIVE|PERPETUAL|ULTRA|SHORT|LEVERAGED|PHYSICAL|DEPOSI\w*|ET)\b", re.I)


FOREIGN_NAME = re.compile(r"\b(ADS|ADR|S\.?A\.?|N\.?V\.?|LIMITED|LTD\.?|PLC|AG|SE|OYJ|A/S|S\.?P\.?A\.?|ORDINARY|ACCIONES|SAB|S\.A\.B\.|B\.?V\.?|AMERICA)\b|\bAmerican Depos", re.I)


def norm_name(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    return "".join(w for w in s.split() if w not in STOP)


# ---------------------------------------------------------------- 발행주식수: 분할 보정

def adjust_shares(obs):
    """obs: DataFrame(end, val) (시간순). 이웃한 두 값의 비율이 흔한 분할 비율(2:1, 3:1, ..., 1:2, 1:10 ...)에 가깝고 크기가 1.8배 이상(또는 0.56배 이하)이면
    분할로 보고, 그 앞의 값을 모두 지금 기준으로 바꾼다 (가격 표가 분할을 지금 기준으로 고쳐 놓았기 때문). 반환: val_adj Series."""
    v = obs["val"].astype(float).to_numpy().copy()
    adj = np.ones(len(v))
    for i in range(len(v) - 1, 0, -1):
        if v[i - 1] <= 0 or v[i] <= 0:
            continue
        r = v[i] / v[i - 1]
        if r >= 1.8 or r <= 0.56:
            k = max(r, 1 / r)
            near = min(abs(np.log(k) - np.log(s)) for s in SPLIT_RATIOS)
            if near < 0.07:
                adj[:i] *= r
    return pd.Series(v * adj, index=obs.index)


def known_asof(weeks, tab, date_col, val_col, lag_days, max_age):
    """주 x 값: 그 주 시작일에 이미 알 수 있던 가장 최근 값 (없거나 max_age 보다 오래되면 NaN)."""
    t = tab[[date_col, val_col]].dropna().copy()
    t["known"] = pd.to_datetime(t[date_col]) + pd.Timedelta(days=lag_days)
    t = t.sort_values("known")
    wk = pd.DataFrame({"week": weeks})
    m = pd.merge_asof(wk, t[["known", val_col]], left_on="week", right_on="known")
    ok = (m["week"] - m["known"]).dt.days <= max_age
    return pd.Series(np.where(ok, m[val_col], np.nan), index=weeks)


MAX_MCAP = 1e12                  # 이보다 큰 값은 자료 오류
MAX_MCAP_OVER_FLOAT = 20.0       # 시가총액이 그때 아는 공개 유통 시가총액의 20배를 넘으면 발행주식수·분할 보정 오류로 보고 뺀다 (유통 시총은 시총보다 작은 값)
GLITCH_DOWN, GLITCH_UP = -0.95, 4.0
MAX_MCAP_X = 5e10               # 오늘 목록 밖 종목이 5백억 달러를 넘었을 리는 거의 없다 (넘으면 발행주식수 오류)


def qc_mcap(m, float_obs):
    """시가총액 자료 점검: 1조 달러 초과, 또는 아는 공개 유통 시가총액의 20배 초과인 주는 NaN (포함 안 함)."""
    m = m.where(m <= MAX_MCAP)
    if float_obs is not None and len(float_obs):
        fk = known_asof(m.index, float_obs, "end", "float", FLOAT_LAG_DAYS, FLOAT_MAX_AGE)
        m = m.where(~(fk > 0) | (m <= MAX_MCAP_OVER_FLOAT * fk))
    return m


def price_glitch(close, elig):
    """처음 포함된 주부터 마지막 포함된 주까지 사이에 주간 수익이 -95% 이하이거나 +400% 이상인 주가 있는 종목 = 야후 가격 오류로 보고 통째로 뺀다."""
    r = close.pct_change(fill_method=None)
    bad = []
    for c in close.columns:
        e = elig[c]
        if not e.any():
            continue
        a, b = e.idxmax(), e[::-1].idxmax()
        x = r.loc[a:b, c]
        if ((x <= GLITCH_DOWN) | (x >= GLITCH_UP)).any() or (close.loc[a:b, c] <= 0).any():
            bad.append(c)
    return bad


def mcap_series(close, sec_obs, shares_now=None):
    """한 종목의 주별 시가총액. close: 주별 종가(지금 기준 조정). sec_obs: DataFrame(end, val) SEC 표지 발행주식수 또는 None.
    shares_now: 지금 발행주식수(있으면 SEC 이력의 마지막 값이 이것과 맞게 크기를 맞춘다: 복수 종류 주식 등).
    반환 (mcap Series, 방법). 방법: 'sec'(SEC 이력) / 'const'(SEC 값이 없어 지금 발행주식수를 계속 씀) / 'none'.
    SEC 이력이 있어도 어느 주에 쓸 값이 없으면(첫 공시 전·너무 오래됨) 그 주는 NaN = 포함 안 함."""
    if sec_obs is not None and len(sec_obs) >= 1:
        o = sec_obs.sort_values("end").reset_index(drop=True)
        o["val_adj"] = adjust_shares(o)
        if shares_now and o["val_adj"].iloc[-1] > 0:
            scale = shares_now / o["val_adj"].iloc[-1]
            if 0.2 <= scale <= 5:
                o["val_adj"] = o["val_adj"] * scale
        sh = known_asof(close.index, o, "end", "val_adj", SHARES_LAG_DAYS, SHARES_MAX_AGE)
        return close * sh, "sec"
    if shares_now:
        return close * shares_now, "const"
    return close * np.nan, "none"


# ---------------------------------------------------------------- FINRA 상장 이력

def load_finra():
    import glob
    L = []
    for f in sorted(glob.glob(str(CACHE / "finra" / "*.gz"))):
        d = pd.read_csv(f, dtype=str)
        d["settle"] = pd.to_datetime(re.search(r"shrt(\d{8})", f).group(1))
        L.append(d)
    a = pd.concat(L, ignore_index=True)
    a = a[a["marketClassCode"] != "OTC"]
    return a


def symbol_table(a):
    g = a.groupby("symbolCode").agg(first=("settle", "min"), last=("settle", "max"), n=("settle", "size"), name=("issueName", "last"), cls=("marketClassCode", "last"))
    g.index.name = "symbol"
    return g


def sec_tables():
    fl = pd.read_csv(CACHE / "float_all.csv.gz")
    sh = pd.read_csv(CACHE / "shares_all.csv.gz")
    return fl, sh


def cik_for_symbols(g, fl, sh):
    """FINRA 심볼 -> CIK: (1) SEC 티커표에 지금 그 심볼이 있고 이름 앞부분이 같은 것, (2) SEC frames 의 회사 이름과 앞 14자가 같고 그 이름이 하나뿐인 것."""
    names = pd.concat([fl[["cik", "name"]], sh[["cik", "name"]]]).drop_duplicates()
    names["n"] = names["name"].map(norm_name)
    idx = {}
    for c, n in zip(names["cik"], names["n"]):
        idx.setdefault(n[:14], set()).add(int(c))
    ct = json.loads((CACHE / "company_tickers.json").read_text(encoding="utf-8"))
    tk = {v["ticker"].upper(): (int(v["cik_str"]), v["title"]) for v in ct.values()}
    out = {}
    for s, nm in zip(g.index, g["name"]):
        n = norm_name(nm)
        if len(n) < 5:
            continue
        if s in tk and norm_name(tk[s][1])[:8] == n[:8]:
            out[s] = tk[s][0]
            continue
        c = idx.get(n[:14])
        if c and len(c) == 1:
            out[s] = next(iter(c))
    return pd.Series(out, name="cik")


def stage_listing():
    a = load_finra()
    g = symbol_table(a)
    fl, sh = sec_tables()
    g["cik"] = cik_for_symbols(g, fl, sh)
    g["op_like"] = [bool(re.fullmatch(r"[A-Z]{1,5}", s)) and not BAD_NAME.search(str(n)) for s, n in zip(g.index, g["name"])]
    last_all = a["settle"].max()
    g["alive"] = g["last"] >= last_all - pd.Timedelta(days=20)
    w = pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol"])
    S = set(w["symbol"].unique())
    ev = dmz.load_events()
    ev_t = ev.dropna(subset=["ticker"])
    ev_t = ev_t[ev_t["ticker"].astype(str) != ""]
    ev_match = set()
    for r in ev_t.itertuples():
        if r.ticker in g.index and g.loc[r.ticker, "last"] <= pd.Timestamp(r.delist_date) + pd.Timedelta(days=45):
            ev_match.add(r.ticker)
    fmax = fl.groupby("cik")["val"].max()
    g["float_max"] = g["cik"].map(fmax)
    g["cat"] = "other"
    g.loc[g.index.isin(S), "cat"] = "S"
    g.loc[(g["cat"] == "other") & g.index.isin(ev_match), "cat"] = "D"
    g["foreign_like"] = [bool(FOREIGN_NAME.search(str(n))) for n in g["name"]]
    cand = (g["cat"] == "other") & g["op_like"] & ~g["foreign_like"] & g["cik"].notna() & g["alive"] & ((g["float_max"] >= 1e8) | g["float_max"].isna())
    g.loc[cand, "cat"] = "X"
    miss = (g["cat"] == "other") & g["op_like"] & g["cik"].notna() & ~g["alive"] & (g["float_max"] >= MCAP_MIN)
    g.loc[miss, "cat"] = "M"
    g.reset_index().to_csv(CACHE / "listing.csv", index=False)
    print(g["cat"].value_counts().to_string())
    print("X(alive 후보):", int((g["cat"] == "X").sum()), " M(빠진 폐지 후보, 유통 시총 3억 이상):", int((g["cat"] == "M").sum()))
    return g


# ---------------------------------------------------------------- 야후 가격 (X)

def fetch_weekly_batch(symbols, start="2016-11-01"):
    import yfinance as yf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        d = yf.download(list(symbols), start=start, interval="1d", auto_adjust=True, progress=False, threads=True, group_by="column")
    if d is None or d.empty:
        return pd.DataFrame()
    c = d["Close"] if "Close" in d else d
    if isinstance(c, pd.Series):
        c = c.to_frame(symbols[0])
    c.index = pd.DatetimeIndex(c.index).tz_localize(None)
    wk = c.index.to_period("W-SAT").start_time
    return c.groupby(wk).last()


def stage_prices():
    g = pd.read_csv(CACHE / "listing.csv", parse_dates=["first", "last"]).set_index("symbol")
    X = list(g.index[g["cat"] == "X"])
    out = CACHE / "x_close.pkl"
    have = pd.read_pickle(out) if out.exists() else pd.DataFrame()
    todo = [s for s in X if s not in have.columns and s not in getattr(stage_prices, "_dead", set())]
    parts = [have] if len(have.columns) else []
    for i in range(0, len(todo), 60):
        b = todo[i:i + 60]
        try:
            p = fetch_weekly_batch(b)
        except Exception as e:                                  # noqa: BLE001
            print("배치 실패", i, type(e).__name__)
            continue
        p = p.dropna(axis=1, how="all")
        parts.append(p)
        print(f"  {i + len(b)}/{len(todo)}: 받은 종목 {p.shape[1]}", flush=True)
        pd.concat(parts, axis=1).to_pickle(out)
    allp = pd.concat(parts, axis=1) if parts else pd.DataFrame()
    allp = allp.loc[:, ~allp.columns.duplicated()]
    allp.to_pickle(out)
    print("야후 가격을 받은 X 종목:", allp.shape[1], "/", len(X))


# ---------------------------------------------------------------- 빠진 폐지 되찾기 (M -> 사건)

def stage_recover(workers=3):
    """25-NSE 사건표에 없지만 FINRA 에서 사라진 회사(M): SEC submissions 로 사유를 같은 규칙으로 가르고(8-K 1.03 파산, 2.01 인수 ...),
    지금도 거래소에 다른 종목 코드로 상장돼 있으면 폐지가 아니라고 보고 뺀다. data/pit_recovered_events.csv."""
    from concurrent.futures import ThreadPoolExecutor
    import delisted_data as dd
    g = pd.read_csv(CACHE / "listing.csv", parse_dates=["first", "last"])
    last_all = g["last"].max()
    fl, sh = sec_tables()
    surv = pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol"])["symbol"].unique()
    ct = json.loads((CACHE / "company_tickers.json").read_text(encoding="utf-8"))
    tk_cik = {v["ticker"].upper(): int(v["cik_str"]) for v in ct.values()}
    covered = {tk_cik.get(s.upper()) for s in surv} | set(dmz.load_events()["cik"]) | set(pd.read_csv(DATA / "delisted_events.csv")["cik"])
    x_ciks = set(g.loc[g["cat"] == "X", "cik"].dropna().astype(int))
    m = g[(g["cat"] == "M") & ~g["cik"].isin(covered | x_ciks) & (g["last"] <= last_all - pd.Timedelta(days=45))].copy()
    m["cik"] = m["cik"].astype(int)
    m = m.sort_values("last").drop_duplicates("cik", keep="last")
    print("되찾을 후보 회사:", len(m))
    fmax = fl.groupby("cik")["val"].max()

    def one(r):
        try:
            sub = dd.load_submissions(int(r.cik))
        except RuntimeError:
            return None
        if sub is None:
            return None
        d = (r.last + pd.Timedelta(days=7)).strftime("%Y-%m-%d")
        filings = dd.all_filings(sub)
        reason, basis = dd.classify(filings, d)
        still = bool(sub.get("tickers")) and any(sub.get("exchanges") or [])
        return {"cik": int(r.cik), "name": sub.get("name", ""), "sic": sub.get("sic", ""), "ticker": r.symbol, "delist_date": d, "reason": reason, "basis": basis,
                "still_listed": still, "float_max": float(fmax.get(r.cik, np.nan)), "last_periodic": dd.last_periodic(filings)}

    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, list(m.itertuples()))):
            if r:
                rows.append(r)
            if (i + 1) % 100 == 0:
                print("  ...", i + 1, flush=True)
    df = pd.DataFrame(rows)
    df["spac_or_fund"] = df["sic"].astype(str).isin(["6770", "6798"])
    import data_quality
    df, _ = data_quality.apply_reuse_keys(df, "ticker", "cik")     # 코드 재사용 이름표 (docs/DATA_QUALITY.md)
    df.to_csv(DATA / "pit_recovered_events.csv", index=False, encoding="utf-8")
    print(df.groupby(["still_listed", "reason"]).size().to_string())
    return df


# ---------------------------------------------------------------- 주별 포함 판정과 범위 표

def spans(flag):
    """주별 bool Series -> [(시작 주, 끝 주)] (연속 구간)."""
    f = flag.fillna(False).to_numpy(bool)
    out, i, n = [], 0, len(f)
    idx = flag.index
    while i < n:
        if f[i]:
            j = i
            while j + 1 < n and f[j + 1]:
                j += 1
            out.append((idx[i], idx[j]))
            i = j + 1
        else:
            i += 1
    return out


def load_all_events():
    """폐지 사건표(25-NSE) + FINRA 에서 사라진 회사를 SEC 서류로 되찾은 것(pit_recovered_events.csv). 열: cik, name, ticker, reason, delist_date, delist_week, src."""
    ev = dmz.load_events()[["cik", "name", "ticker", "reason", "delist_date", "delist_week"]].copy()
    ev["src"] = "sec_25nse"
    p = DATA / "pit_recovered_events.csv"
    if p.exists():
        r = pd.read_csv(p)
        r = r[(~r["still_listed"].astype(bool) | (r["reason"] == "파산")) & ~r["spac_or_fund"].astype(bool) & ~r["cik"].isin(ev["cik"])].copy()
        r["delist_week"] = pd.to_datetime(r["delist_date"]).dt.to_period("W-SAT").dt.start_time
        r["src"] = "finra_gap"
        ev = pd.concat([ev, r[ev.columns]], ignore_index=True)
    return ev.reset_index(drop=True)


def build_pit(verbose=True):
    """세계 구성 요소를 만든다. 반환 dict: weeks, S_close, S_mcap, S_elig, X_close, X_mcap, X_elig, events(D), D_elig(주 x cik), listing, 방법별 개수."""
    surv = dmz.load_survivors()
    weeks = surv.index
    g = pd.read_csv(CACHE / "listing.csv", parse_dates=["first", "last"]).set_index("symbol")
    fl, sh = sec_tables()
    sh_by = {int(c): d[["end", "val"]] for c, d in sh.groupby("cik")}
    uni = pd.read_csv(DATA / "universe_300m.csv").set_index("symbol")
    shares_now = (uni["market_cap"] / uni["price"]).to_dict()
    ct = json.loads((CACHE / "company_tickers.json").read_text(encoding="utf-8"))
    tk_cik = {v["ticker"].upper(): int(v["cik_str"]) for v in ct.values()}
    sm, sel, meth = {}, {}, {}
    for s in surv.columns:
        m, how = mcap_series(surv[s], sh_by.get(tk_cik.get(s.upper())), shares_now.get(s))
        sm[s], meth[s] = m, how
    flt = fl.rename(columns={"val": "float"})
    fl_by = {int(c): d[["end", "float"]] for c, d in flt.groupby("cik")}
    S_mcap = pd.DataFrame(sm)
    for s in S_mcap.columns:
        S_mcap[s] = qc_mcap(S_mcap[s], fl_by.get(tk_cik.get(s.upper())))
    S_elig = S_mcap >= MCAP_MIN
    # 검증: 마지막 주 시가총액 / universe_300m 의 오늘 시가총액
    last = S_mcap.iloc[-1].dropna()
    ratio = (last / uni["market_cap"].reindex(last.index)).dropna()
    # X: 오늘 목록 밖의 살아 있는 종목
    xc = pd.read_pickle(CACHE / "x_close.pkl").reindex(weeks)
    xc = xc.loc[:, xc.columns.isin(g.index[g["cat"] == "X"])]
    n_x_all = int(xc.notna().any().sum())
    xc = xc.where(xc > 0)                                       # 0 이하 가격은 야후 조정 오류
    xc = xc.loc[:, xc.notna().sum() >= 20]
    xm, xmeth = {}, {}
    for s in xc.columns:
        cik = int(g.loc[s, "cik"]) if s in g.index and pd.notna(g.loc[s, "cik"]) else None
        m, how = mcap_series(xc[s], sh_by.get(cik), None)
        xm[s], xmeth[s] = qc_mcap(m, fl_by.get(cik)).where(lambda v: v <= MAX_MCAP_X), how
    X_mcap = pd.DataFrame(xm)
    X_elig = X_mcap >= MCAP_MIN
    glitch = price_glitch(xc, X_elig)
    X_elig = X_elig.loc[:, ~X_elig.columns.isin(glitch)]
    keepX = X_elig.columns[X_elig.any()]
    # D: 폐지 사건 (공개 유통 시가총액 기준)
    ev = load_all_events()
    surv_ciks = {tk_cik.get(s.upper()) for s in surv.columns} - {None}
    x_ciks = {int(g.loc[s, "cik"]) for s in xc.columns if s in g.index and pd.notna(g.loc[s, "cik"])}
    ev = ev[~ev["cik"].isin(surv_ciks | x_ciks)].reset_index(drop=True)
    flt["known"] = pd.to_datetime(flt["end"]) + pd.Timedelta(days=FLOAT_LAG_DAYS)
    D_elig = dmz.eligible_matrix(set(ev["cik"]), weeks, flt.sort_values("known"))
    for r in ev.itertuples():                                    # 폐지 주부터는 상장 종목이 아니다
        D_elig.loc[weeks >= r.delist_week, r.cik] = False
    covered = surv_ciks | x_ciks | set(ev["cik"])
    g = g.copy()
    dup = (g["cat"] == "M") & g["cik"].isin(covered)             # 종목 코드만 바뀐 같은 회사(예: FB -> META)는 빠진 폐지가 아니다
    g.loc[dup, "cat"] = "renamed"
    out = dict(X_close_all_n=n_x_all, x_glitch_excluded=sorted(glitch), weeks=weeks, S_close=surv, S_mcap=S_mcap, S_elig=S_elig, X_close=xc[keepX], X_mcap=X_mcap[keepX], X_elig=X_elig[keepX],
               events=ev, D_elig=D_elig, listing=g, sec_ratio=ratio, S_method=pd.Series(meth), X_method=pd.Series(xmeth)[keepX], universe=uni)
    if verbose:
        print(f"S 종목 {surv.shape[1]}: 방법 {pd.Series(meth).value_counts().to_dict()}, 마지막 주 시총 비율 중앙값 {ratio.median():.2f} (0.8–1.25 안 {((ratio > .8) & (ratio < 1.25)).mean():.0%})")
        print(f"X 종목 가격 {xc.shape[1]} -> 한 번이라도 3억 이상 {len(keepX)}")
        print(f"D 사건 {len(ev)}")
    return out


def coverage_by_year(P):
    """연도별 평균 주간 개수: 거래소 상장(FINRA, 보통주 꼴 이름), 우리 목록의 종류별 포함 수, 가격 없는 폐지 종목, 빠진 것(M)."""
    weeks = P["weeks"]
    g = P["listing"]
    ev, De = P["events"], P["D_elig"]
    priced = set(dmz.load_priced())
    rows = []
    op = g[g["op_like"]]
    for y in range(2018, int(weeks[-1].year) + 1):
        wk = weeks[(weeks.year == y) & (weeks >= pd.Timestamp("2017-12-31"))]
        if len(wk) == 0:
            continue
        listed = np.mean([((op["first"] <= pd.Timestamp(t) + pd.Timedelta(days=13)) & (op["last"] >= pd.Timestamp(t) - pd.Timedelta(days=13))).sum() for t in wk[::4]])
        M = g[g["cat"] == "M"]
        m_el = np.mean([((M["first"] <= t + pd.Timedelta(days=13)) & (M["last"] >= t - pd.Timedelta(days=13))).sum() for t in wk[::4]])
        dmat = De.loc[wk]
        d_pr = [c for c in dmat.columns if c in priced]
        d_unpr = [c for c in dmat.columns if c not in priced]
        rows.append({"year": y, "finra_operating_like_listed": float(listed),
                     "S_eligible": float(P["S_elig"].loc[wk].sum(axis=1).mean()), "S_in_today_universe": float(P["S_close"].loc[wk].notna().sum(axis=1).mean()),
                     "X_eligible": float(P["X_elig"].loc[wk].sum(axis=1).mean()),
                     "D_eligible_unpriced": float(dmat[d_unpr].sum(axis=1).mean()), "D_eligible_priced": float(dmat[d_pr].sum(axis=1).mean()) if d_pr else 0.0,
                     "M_listed_float_ge_300m_not_matched": float(m_el)})
    df = pd.DataFrame(rows)
    df["pit_total"] = df[["S_eligible", "X_eligible", "D_eligible_unpriced", "D_eligible_priced"]].sum(axis=1)
    df["share_without_price"] = df["D_eligible_unpriced"] / df["pit_total"]
    return df


def write_outputs(P):
    DATA.mkdir(exist_ok=True)
    rows = []
    for kind, el, mth in (("S", P["S_elig"], P["S_method"]), ("X", P["X_elig"], P["X_method"])):
        for c in el.columns:
            for a, b in spans(el[c]):
                rows.append((kind, c, "", a.date(), b.date(), mth.get(c, "")))
    ev, De = P["events"], P["D_elig"]
    for r in ev.itertuples():
        for a, b in spans(De[r.cik]):
            rows.append(("D", r.ticker if isinstance(r.ticker, str) else "", int(r.cik), a.date(), b.date(), f"{r.reason}|{r.src}"))
    sp = pd.DataFrame(rows, columns=["kind", "symbol", "cik", "start_week", "end_week", "method_or_reason"])
    import data_quality
    sp, _ = data_quality.apply_reuse_keys(sp, "symbol", "cik")     # 코드를 이어 쓴 다른 회사와 섞이지 않게 '코드@cik' 이름표 (docs/DATA_QUALITY.md)
    sp.to_csv(DATA / "pit_universe_spans.csv.gz", index=False, compression="gzip")
    xc = P["X_close"]
    first = P["X_elig"].apply(lambda s: s.idxmax())
    long = []
    for c in xc.columns:
        s = xc[c].dropna()
        s = s[s.index >= first[c] - pd.Timedelta(weeks=60)]
        long.append(pd.DataFrame({"symbol": c, "week": s.index.date, "close": s.round(4).to_numpy()}))
    pd.concat(long).to_csv(DATA / "pit_extra_weekly.csv.gz", index=False, compression="gzip")
    cov = coverage_by_year(P)
    cov.round(2).to_csv(DATA / "pit_coverage_by_year.csv", index=False)
    lst = P["listing"].reset_index()
    lst = lst[lst["op_like"] | lst["cat"].isin(["S", "X", "D", "M"])]
    lst[["symbol", "name", "cls", "first", "last", "cat", "cik"]].to_csv(DATA / "pit_finra_symbols.csv.gz", index=False, compression="gzip")
    g = P["listing"]
    ev = P["events"]
    x_all = g[g["cat"] == "X"]
    summ = {"finra_symbols_exchange_listed": int(len(g)), "finra_by_category": g["cat"].value_counts().to_dict(),
            "x_candidates": int(len(x_all)), "x_with_yahoo_price": int(P["X_close_all_n"]), "x_price_glitch_excluded": len(P["x_glitch_excluded"]), "x_ever_eligible": int(P["X_close"].shape[1]),
            "s_symbols": int(P["S_close"].shape[1]), "s_share_methods": P["S_method"].value_counts().to_dict(),
            "s_last_week_mcap_ratio_median": float(P["sec_ratio"].median()), "s_last_week_mcap_ratio_within_20pct": float(((P["sec_ratio"] > .8) & (P["sec_ratio"] < 1.25)).mean()),
            "events": int(len(ev)), "events_by_src": ev["src"].value_counts().to_dict(), "events_by_reason": ev["reason"].value_counts().to_dict(),
            "events_by_reason_and_src": {f"{a}|{b}": int(n) for (a, b), n in ev.groupby(["src", "reason"]).size().items()},
            "events_with_price": int(sum(1 for c in ev["cik"] if c in set(dmz.load_priced()))),
            "events_by_delist_year": {int(k): int(v) for k, v in pd.to_datetime(ev["delist_date"]).dt.year.value_counts().sort_index().items()}}
    (DATA / "pit_coverage_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"저장: spans {len(sp):,}행, extra prices {sum(len(x) for x in long):,}행, coverage {len(cov)}행")
    return cov


def stage_build():
    P = build_pit()
    cov = write_outputs(P)
    print(cov.round(1).to_string())


if __name__ == "__main__":
    a = sys.argv[1:] or ["listing"]
    for s in a:
        {"listing": stage_listing, "prices": stage_prices, "build": stage_build, "recover": stage_recover}.get(s, lambda: None)()
