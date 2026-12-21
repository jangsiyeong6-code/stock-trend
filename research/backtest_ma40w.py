"""40주 이동평균 전략 과거 시험 — "매주 금요일 종가가 40주 단순이동평균 위면 보유, 아래면 현금".
실제 주문·증권사 연결·API 키 없음. 과거 가격으로 "그 규칙을 따랐다면"만 계산한다. AI/LLM 없이 규칙(수식)만 쓴다.

미리 정한 것 (결과를 보기 전에 research/holdout_lock_ma40w.json 에 못 박음. 값이 다르면 실행을 거부한다):
  변형 6개: sma40w(기본) / sma40w_b1(±1% 띠) / sma40w_b3(±3% 띠) / ema40w / sma200d(일봉 200일선, 참고) / sma10m(월봉 10개월선, 참고)
  체결: 금요일(그 주 마지막 거래일) 종가로 판단 → 다음 거래일 시가에 체결(기본). "같은 종가 체결"은 낙관적 상한.
  비용: 한쪽 0·5·10·25bp. 기본 비교 비용은 주식·ETF 10bp, 비트코인 25bp.
  봉인 구간: 2015년부터(비트코인은 2020년부터). 개발 구간 자료만으로 시장별 '개발 최고 변형'을 고른 뒤 봉인 구간에서 확인.
  다중비교: 시장 7계열 × 변형 6 = 42개 검정, 정상 부트스트랩(평균 블록 10주)으로 샤프 차이 p값, Holm·Bonferroni 보정.
현금 수익: 미국 13주 단기국채 금리(^IRX). 코스피는 한국 단기금리를 쉽게 못 받아 0 으로 두고(기본), 미국 금리로 바꾼 민감도를 따로 보인다.

    python research/backtest_ma40w.py [--out research/results_ma40w.json] [--refresh] [--boot 2000]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "ma40w"
LOCK = HERE / "holdout_lock_ma40w.json"

# 계열: 티커, 시장, 종류, 현금 방식, 평가 시작일(이 날짜 이후부터만 평가, 이동평균 준비는 그 이전 자료 사용)
SERIES = {
    "SP500_IDX": dict(ticker="^GSPC", market="S&P 500", kind="지수(배당 제외)", cash="usd", start="1960-01-01"),
    "SPY": dict(ticker="SPY", market="S&P 500", kind="ETF(배당 포함)", cash="usd", start="1993-01-01"),
    "NASDAQ_IDX": dict(ticker="^IXIC", market="나스닥", kind="지수(배당 제외)", cash="usd", start="1971-01-01"),
    "QQQ": dict(ticker="QQQ", market="나스닥", kind="ETF(배당 포함)", cash="usd", start="1999-01-01"),
    "KOSPI_IDX": dict(ticker="^KS11", market="코스피", kind="지수(배당 제외)", cash="zero", start="1996-01-01"),
    "KODEX200": dict(ticker="069500.KS", market="코스피", kind="ETF(KODEX 200, 배당 포함)", cash="zero", start="2007-01-01"),
    "BTC": dict(ticker="BTC-USD", market="비트코인", kind="현물 가격(달러)", cash="usd", start="2014-01-01"),
}
MARKETS = ["S&P 500", "나스닥", "코스피", "비트코인"]
# 변형: (주기, 평균 종류, 길이, 띠)
VARIANTS = {
    "sma40w": ("W", "sma", 40, 0.0),
    "sma40w_b1": ("W", "sma", 40, 0.01),
    "sma40w_b3": ("W", "sma", 40, 0.03),
    "ema40w": ("W", "ema", 40, 0.0),
    "sma200d": ("D", "sma", 200, 0.0),
    "sma10m": ("M", "sma", 10, 0.0),
}
PRIMARY = "sma40w"
COSTS_BP = [0, 5, 10, 25]
HEADLINE_COST = {"equity": 10, "BTC": 25}
EXECS = ("open", "close")
WHIPSAW_DAYS = 56
CRISES = {
    "S&P 500": {"2000~02": ("2000-01-01", "2002-12-31"), "2008": ("2008-01-01", "2008-12-31"),
              "2020": ("2020-01-01", "2020-12-31"), "2022": ("2022-01-01", "2022-12-31")},
    "나스닥": {"2000~02": ("2000-01-01", "2002-12-31"), "2008": ("2008-01-01", "2008-12-31"),
            "2020": ("2020-01-01", "2020-12-31"), "2022": ("2022-01-01", "2022-12-31")},
    "코스피": {"1997~98": ("1997-01-01", "1998-12-31"), "2008": ("2008-01-01", "2008-12-31"),
            "2020": ("2020-01-01", "2020-12-31"), "2022": ("2022-01-01", "2022-12-31")},
    "비트코인": {"2018": ("2018-01-01", "2018-12-31"), "2020": ("2020-01-01", "2020-12-31"),
              "2022": ("2022-01-01", "2022-12-31")},
}
TAX = dict(rate=0.22, deduction=2_500_000, start_wealth=100_000_000, series=("SPY", "QQQ"))
SEED = 20261221
MAX_GAP_DAYS = 20


# ───────────────────────── 자료 ─────────────────────────
def _download(ticker):
    import yfinance as yf
    d = yf.download(ticker, start="1950-01-01", auto_adjust=False, progress=False)
    d.columns = d.columns.get_level_values(0)
    return d


def load_prices(ticker, refresh=False):
    """일봉 -> 열: sig(판단용 원 종가), o·c(배당 반영 시가·종가). 시가가 없거나 종가와 같은 날은 시가=종가(그날 종가 체결)로 둔다."""
    p = CACHE / (ticker.replace("^", "_").replace(".", "_") + ".csv")
    if refresh or not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        for k in range(4):
            try:
                _download(ticker).to_csv(p)
                break
            except Exception:  # noqa: BLE001  (네트워크 오류는 잠깐 쉬고 다시)
                time.sleep(3 * (k + 1))
    d = pd.read_csv(p, index_col=0, parse_dates=True)
    return clean_prices(d)


def clean_prices(d):
    d = d.dropna(subset=["Close"])
    d = d[d["Close"] > 0].sort_index()
    d = d[~d.index.duplicated()]
    gap = d.index.to_series().diff().dt.days
    if (gap > MAX_GAP_DAYS).any():                               # 자료가 크게 비는 구간이 있으면 마지막 빈 구간 뒤부터만 쓴다 (낡은 값이 평균에 섞이지 않게)
        d = d[d.index >= gap[gap > MAX_GAP_DAYS].index[-1]]
    adj = d["Adj Close"] if "Adj Close" in d else d["Close"]
    f = (adj / d["Close"]).fillna(1.0)
    o = d["Open"].where((d["Open"] > 0) & (d["Open"] != d["Close"]), d["Close"])
    return pd.DataFrame({"sig": d["Close"], "o": o * f, "c": d["Close"] * f})


def load_cash_yield(refresh=False):
    p = CACHE / "_IRX.csv"
    if refresh or not p.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        _download("^IRX").to_csv(p)
    d = pd.read_csv(p, index_col=0, parse_dates=True)["Close"]
    return d[d >= 0].dropna().sort_index()


def cash_daily(index, mode, irx=None):
    """막대마다 현금이 불어나는 비율 (연 금리% × 지난 막대와의 달력 일수 / 365)."""
    if mode == "zero" or irx is None:
        return pd.Series(0.0, index=index)
    y = irx.reindex(irx.index.union(index)).ffill().reindex(index).fillna(0.0)
    dt = index.to_series().diff().dt.days.fillna(1).clip(lower=1)
    return y / 100.0 * dt / 365.0


# ───────────────────────── 신호 ─────────────────────────
def period_last_mask(index, freq):
    """각 기간(주: 금요일로 끝나는 주, 월)의 마지막 거래일 표시. 'D' 는 매일."""
    if freq == "D":
        return np.ones(len(index), bool)
    key = index.to_period("W-FRI" if freq == "W" else "M")
    s = pd.Series(np.arange(len(index)), index=index)
    last = s.groupby(key).last().to_numpy()
    m = np.zeros(len(index), bool)
    m[last] = True
    return m


def hysteresis(price, ma, band):
    """price > ma(1+band) 면 1, price < ma(1-band) 면 0, 그 사이는 이전 상태 유지. ma 가 비면 0."""
    out = np.zeros(len(price))
    st = 0.0
    for i in range(len(price)):
        if np.isfinite(ma[i]):
            if price[i] > ma[i] * (1 + band):
                st = 1.0
            elif price[i] < ma[i] * (1 - band):
                st = 0.0
        out[i] = st
    return out


def build_signal(sig, variant):
    """일 단위 index 위의 '그날 종가에 정해진 목표 포지션'(0/1)과, 신호가 처음 유효해지는 날짜."""
    freq, kind, n, band = VARIANTS[variant]
    mask = period_last_mask(sig.index, freq)
    px = sig[mask]
    ma = px.rolling(n).mean() if kind == "sma" else px.ewm(span=n, adjust=False, min_periods=n).mean()
    want_d = pd.Series(hysteresis(px.to_numpy(), ma.to_numpy(), band), index=px.index)
    first = ma.first_valid_index()
    want = want_d.reindex(sig.index).ffill().fillna(0.0)
    return want, first


# ───────────────────────── 시뮬레이션 ─────────────────────────
def simulate(o, c, want, cash, mode, cost, start):
    """start 부터 평가. 반환: 일 수익률, 그날 보유 비중(held), 체결 포지션(pos_exec), 체결가(px).
    open: 어제 종가에 정한 want 를 오늘 시가에 체결. close: 오늘 종가에 체결(낙관적)."""
    o, c, want, cash = (x.to_numpy(float) if hasattr(x, "to_numpy") else np.asarray(x, float) for x in (o, c, want, cash))
    n = len(c)
    sh = lambda a, k: np.r_[np.zeros(k), a[:-k]] if k else a  # noqa: E731
    if mode == "open":
        p_new, p_prev = sh(want, 1), sh(want, 2)
        px = o
    else:
        p_new, p_prev = want, sh(want, 1)
        px = c
    i0 = start
    p_prev = p_prev.copy()
    p_prev[i0] = 0.0                                              # 평가 첫날은 현금에서 시작 (사서 보유도 똑같이 첫날 산다)
    prev_c = np.r_[np.nan, c[:-1]]
    if mode == "open":
        gap, intra = o / prev_c - 1, c / o - 1
        mkt = p_prev * np.nan_to_num(gap) + p_new * intra
        held = p_new
        ret = mkt + (1 - p_new) * cash - cost * np.abs(p_new - p_prev)
    else:
        rcc = np.nan_to_num(c / prev_c - 1)
        mkt = p_prev * rcc
        held = p_prev
        ret = mkt + (1 - p_prev) * cash - cost * np.abs(p_new - p_prev)
    sl = slice(i0, n)
    return ret[sl], held[sl], p_new[sl], px[sl]


def trade_list(dates, pos, px, cost):
    """체결 포지션 변화에서 매수·매도 목록. 반환: 변화 횟수(매수+매도), 왕복 목록 [(진입일, 진입가, 청산일, 청산가, 순수익률)],
    끝까지 안 판 포지션의 (진입일, 진입가) 또는 None."""
    pos = np.asarray(pos)
    prev = np.r_[0.0, pos[:-1]]
    ent, trips, changes = None, [], 0
    for i in np.flatnonzero(pos != prev):
        changes += 1
        if pos[i] > prev[i]:
            ent = i
        elif ent is not None:
            net = px[i] / px[ent] * (1 - cost) / (1 + cost) - 1
            trips.append((dates[ent], px[ent], dates[i], px[i], float(net)))
            ent = None
    return changes, trips, (None if ent is None else (dates[ent], px[ent]))


def week_key(index):
    return index.to_period("W-FRI")


def weekly_returns(ret):
    return (1 + ret).groupby(week_key(ret.index)).prod() - 1


def max_drawdown(eq):
    eq = np.asarray(eq, float)
    return float((eq / np.maximum.accumulate(eq) - 1).min())


def cagr_of(ret):
    if len(ret) < 2:
        return float("nan")
    yrs = max((ret.index[-1] - ret.index[0]).days / 365.25, 1e-9)
    return float((1 + ret).prod() ** (1 / yrs) - 1)


def sharpe_of(ret, cash):
    rw, cw = weekly_returns(ret), weekly_returns(cash.reindex(ret.index))
    ex = (rw - cw).dropna()
    return float(ex.mean() / ex.std(ddof=1) * np.sqrt(52)) if len(ex) > 10 and ex.std(ddof=1) > 0 else float("nan")


def calendar_year_returns(ret):
    out = {}
    for y, g in ret.groupby(ret.index.year):
        if (g.index[-1] - g.index[0]).days >= 350:
            out[int(y)] = float((1 + g).prod() - 1)
    return out


def basic_metrics(ret, cash, held):
    eq = np.r_[1.0, (1 + ret).cumprod().to_numpy()]
    yrs = (ret.index[-1] - ret.index[0]).days / 365.25
    return {"cagr": cagr_of(ret), "sharpe": sharpe_of(ret, cash), "mdd": max_drawdown(eq),
            "time_in_market": float(np.mean(held)), "years": float(yrs), "total_return": float(eq[-1] - 1)}


def slice_run(run, lo=None, hi=None):
    """한 시험 결과를 날짜 구간으로 자른다 (포지션 상태는 이어짐)."""
    idx = run["ret"].index
    m = np.ones(len(idx), bool)
    if lo is not None:
        m &= idx >= pd.Timestamp(lo)
    if hi is not None:
        m &= idx <= pd.Timestamp(hi)
    return m


def full_metrics(run, cash, mask, ppy_dates):
    """구간 mask 안에서 모든 지표 (거래 횟수·휘핍소 포함)."""
    r = run["ret"][mask]
    if len(r) < 60:
        return None
    m = basic_metrics(r, cash.reindex(r.index), run["held"][mask])
    d = ppy_dates
    ent_in = [t for t in run["trips"] if mask[d.get_indexer([t[0]])[0]]]
    ch = [x for x in run["change_dates"] if r.index[0] <= x <= r.index[-1]]
    m["trades_per_year"] = len(ch) / m["years"] if m["years"] > 0 else float("nan")
    m["round_trips"] = len(ent_in)
    m["whipsaws"] = int(sum(1 for t in ent_in if t[4] < 0 and (t[2] - t[0]).days <= WHIPSAW_DAYS))
    yr = calendar_year_returns(r)
    if yr:
        wy = min(yr, key=yr.get)
        m["worst_year"] = {"year": wy, "return": yr[wy]}
    return m


def run_one(df, want, cash, mode, cost, start):
    ret, held, pos, px = simulate(df["o"], df["c"], want, cash, mode, cost, start)
    idx = df.index[start:]
    ch, trips, open_entry = trade_list(idx, pos, px, cost)
    pv = np.r_[0.0, pos[:-1]]
    return {"ret": pd.Series(ret, index=idx), "held": held, "trips": trips, "open_entry": open_entry,
            "last_close": float(df["c"].iloc[-1]), "cost": cost, "change_dates": [idx[i] for i in np.flatnonzero(pos != pv)]}


# ───────────────────────── 세금(미국 ETF) ─────────────────────────
def after_tax_cagr(run, rate=TAX["rate"], deduction=TAX["deduction"], w0=TAX["start_wealth"]):
    """미국 ETF: 해마다 실현 이익 중 250만원을 넘는 부분에 22% (손실은 같은 해 안에서만 상쇄, 이월 없음).
    환율은 무시(달러 수익률을 그대로 원화로 본다). 끝에 남은 포지션도 마지막 종가로 팔아 세금을 낸다 — 사서 보유도 똑같이."""
    ret, idx = run["ret"].to_numpy(), run["ret"].index
    exits = {t[2]: t for t in run["trips"]}
    entries = {t[0] for t in run["trips"]}
    oe = run["open_entry"]
    if oe is not None:
        entries.add(oe[0])
    last_of_year = set(pd.Series(np.arange(len(idx)), index=idx).groupby(idx.year).last().to_numpy().tolist())
    w, year_gain, basis = w0, 0.0, {}
    for i, d in enumerate(idx):
        if d in entries:
            basis[d] = w                                         # 진입 직전의 자산 (그날 수익률을 받기 전)
        w *= 1 + ret[i]
        if d in exits:
            t = exits[d]
            year_gain += basis[t[0]] * t[4]
        if i in last_of_year:
            if i == len(idx) - 1 and oe is not None:
                c = run["cost"]
                year_gain += basis[oe[0]] * (run["last_close"] / oe[1] * (1 - c) / (1 + c) - 1)
            w -= max(0.0, year_gain - deduction) * rate
            year_gain = 0.0
    yrs = (idx[-1] - idx[0]).days / 365.25
    return float((w / w0) ** (1 / yrs) - 1)


# ───────────────────────── 표본 나누기·위기 ─────────────────────────
def decades(run, cash, hold, lo_year):
    out = {}
    idx = run["ret"].index
    for dec in range((lo_year // 10) * 10, int(idx[-1].year) + 1, 10):
        a, b = pd.Timestamp(f"{dec}-01-01"), pd.Timestamp(f"{dec + 9}-12-31")
        m = (idx >= a) & (idx <= b)
        if m.sum() < 252 * 3 or (idx[m][-1] - idx[m][0]).days < 365 * 3:
            continue
        s, h = run["ret"][m], hold["ret"][m]
        out[f"{dec}s"] = {"start": str(idx[m][0].date()), "end": str(idx[m][-1].date()),
                          "strat_cagr": cagr_of(s), "hold_cagr": cagr_of(h),
                          "strat_mdd": max_drawdown(np.r_[1.0, (1 + s).cumprod()]),
                          "hold_mdd": max_drawdown(np.r_[1.0, (1 + h).cumprod()])}
    return out


def rolling(run, hold, years):
    """years 년 창을 한 달씩 밀며: 연수익·낙폭이 사서 보유보다 나았던 비율."""
    idx = run["ret"].index
    eq_s = np.r_[1.0, (1 + run["ret"]).cumprod().to_numpy()]
    eq_h = np.r_[1.0, (1 + hold["ret"]).cumprod().to_numpy()]
    ts = idx.to_numpy()
    starts = [i for i in range(len(idx)) if i == 0 or idx[i].month != idx[i - 1].month]
    dc, dm_, n = [], [], 0
    for i in starts:
        j = int(np.searchsorted(ts, (idx[i] + pd.DateOffset(years=years)).to_datetime64(), side="right")) - 1
        if j >= len(idx) or (idx[j] - idx[i]).days < years * 365.25 - 10:
            break
        a, b = i, j + 1
        cs = (eq_s[b] / eq_s[a]) ** (1 / years) - 1
        ch = (eq_h[b] / eq_h[a]) ** (1 / years) - 1
        ms = max_drawdown(eq_s[a:b + 1] / eq_s[a])
        mh = max_drawdown(eq_h[a:b + 1] / eq_h[a])
        dc.append(cs - ch)
        dm_.append(ms - mh)
        n += 1
    if not n:
        return None
    dc, dm_ = np.array(dc), np.array(dm_)
    return {"window_years": years, "windows": n, "share_cagr_beats_hold": float(np.mean(dc > 0)),
            "share_mdd_better": float(np.mean(dm_ > 0)), "median_cagr_diff": float(np.median(dc)),
            "worst_cagr_diff": float(dc.min()), "median_mdd_diff": float(np.median(dm_))}


def crisis(run, hold, market):
    out = {}
    idx = run["ret"].index
    for name, (a, b) in CRISES.get(market, {}).items():
        m = (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))
        if m.sum() < 20:
            continue
        cover = float(m.sum() / ((pd.Timestamp(b) - pd.Timestamp(a)).days * 252 / 365.25))
        s, h = run["ret"][m], hold["ret"][m]
        out[name] = {"strat": float((1 + s).prod() - 1), "hold": float((1 + h).prod() - 1),
                     "strat_mdd": max_drawdown(np.r_[1.0, (1 + s).cumprod()]),
                     "hold_mdd": max_drawdown(np.r_[1.0, (1 + h).cumprod()]),
                     "from": str(idx[m][0].date()), "partial": bool(cover < 0.85 and idx[m][0] > pd.Timestamp(a) + pd.Timedelta(days=30))}
    return out


# ───────────────────────── 통계 검정 ─────────────────────────
def stationary_indices(n, mean_block, B, rng):
    restart = rng.random((B, n)) < 1.0 / mean_block
    restart[:, 0] = True
    starts = rng.integers(0, n, (B, n))
    idx = np.empty((B, n), dtype=np.int64)
    idx[:, 0] = starts[:, 0]
    for t in range(1, n):
        idx[:, t] = np.where(restart[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def sharpe_arr(x):
    s = x.std(axis=-1, ddof=1)
    return np.where(s > 0, x.mean(axis=-1) / np.where(s > 0, s, 1) * np.sqrt(52), 0.0)


def boot_pvalue(ex_s, ex_h, idx):
    """H0: 전략 샤프 ≤ 사서 보유 샤프. 단측 p (차이를 0 기준으로 가운데 맞춤)."""
    d = sharpe_arr(ex_s) - sharpe_arr(ex_h)
    ds = sharpe_arr(ex_s[idx]) - sharpe_arr(ex_h[idx])
    return float(d), float((1 + np.sum(ds - d >= d)) / (len(ds) + 1))


def holm(ps):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    out = np.empty_like(ps)
    run_max, m = 0.0, len(ps)
    for rank, i in enumerate(order):
        run_max = max(run_max, min(1.0, (m - rank) * ps[i]))
        out[i] = run_max
    return out


# ───────────────────────── 본 실행 ─────────────────────────
def check_lock():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    assert list(lock["variants"]) == list(VARIANTS), "변형 목록이 잠금 파일과 다름"
    assert lock["cost_levels_bps_per_side"] == COSTS_BP and lock["primary_variant"] == PRIMARY
    assert lock["headline_cost_bps_per_side"] == {"equity": HEADLINE_COST["equity"], "BTC": HEADLINE_COST["BTC"]}
    assert lock["split"]["default"]["holdout_start"] == "2015-01-01" and lock["split"]["BTC"]["holdout_start"] == "2020-01-01"
    return lock


def split_for(key, lock):
    s = lock["split"]["BTC" if key == "BTC" else "default"]
    return s["dev_end"], s["holdout_start"]


def headline_bp(key):
    return HEADLINE_COST["BTC" if key == "BTC" else "equity"]


def run_series(key, cfg, irx, lock, B, refresh, rng):
    df = load_prices(cfg["ticker"], refresh)
    wants, firsts = {}, []
    for v in VARIANTS:
        wants[v], f = build_signal(df["sig"], v)
        firsts.append(f)
    first_valid = max(firsts)
    start_ts = max(first_valid, pd.Timestamp(cfg["start"]))
    start = int(df.index.searchsorted(start_ts))
    cash = cash_daily(df.index, cfg["cash"], irx)
    cash_alt = cash_daily(df.index, "usd", irx) if cfg["cash"] == "zero" else None
    dev_end, hold_start = split_for(key, lock)
    hb = headline_bp(key)
    ones = pd.Series(1.0, index=df.index)
    idx = df.index[start:]
    cash_s = cash.iloc[start:]
    out = {"info": {k: cfg[k] for k in ("ticker", "market", "kind")}, "eval_start": str(idx[0].date()),
           "eval_end": str(idx[-1].date()), "signal_ready": str(first_valid.date()),
           "dev_end": dev_end, "holdout_start": hold_start, "cash_mode": cfg["cash"],
           "variants": {}, "hold": {}}
    runs = {}
    for mode in EXECS:
        for bp in COSTS_BP:
            runs[("hold", mode, bp)] = run_one(df, ones, cash, mode, bp / 1e4, start)
            for v in VARIANTS:
                runs[(v, mode, bp)] = run_one(df, wants[v], cash, mode, bp / 1e4, start)
    all_mask = np.ones(len(idx), bool)
    dev_mask = idx <= pd.Timestamp(dev_end)
    ho_mask = idx >= pd.Timestamp(hold_start)
    hold_main = runs[("hold", "open", hb)]
    hold_info = {}
    for mode in EXECS:
        hold_info[mode] = {str(bp): full_metrics(runs[("hold", mode, bp)], cash_s, all_mask, idx) for bp in COSTS_BP}
    out["hold"] = {"grid": hold_info, "headline": full_metrics(hold_main, cash_s, all_mask, idx),
                   "dev": full_metrics(hold_main, cash_s, dev_mask, idx), "holdout": full_metrics(hold_main, cash_s, ho_mask, idx),
                   "years": {str(k): v for k, v in calendar_year_returns(hold_main["ret"]).items()}}
    roll_years = 3 if key == "BTC" else 10
    # 부트스트랩용 주간 초과수익
    wk_h = weekly_returns(hold_main["ret"]) - weekly_returns(cash_s)
    for v in VARIANTS:
        main = runs[(v, "open", hb)]
        rec = {"grid": {mode: {str(bp): full_metrics(runs[(v, mode, bp)], cash_s, all_mask, idx) for bp in COSTS_BP} for mode in EXECS},
               "headline": full_metrics(main, cash_s, all_mask, idx), "dev": full_metrics(main, cash_s, dev_mask, idx),
               "holdout": full_metrics(main, cash_s, ho_mask, idx),
               "crisis": crisis(main, hold_main, cfg["market"]),
               "decades": decades(main, cash_s, hold_main, int(idx[0].year)),
               "rolling": rolling(main, hold_main, roll_years),
               "years": {str(k): x for k, x in calendar_year_returns(main["ret"]).items()}}
        if cash_alt is not None:
            alt = run_one(df, wants[v], cash_alt, "open", hb / 1e4, start)
            alt_h = run_one(df, ones, cash_alt, "open", hb / 1e4, start)
            rec["cash_sensitivity_us_rate"] = {"strat": full_metrics(alt, cash_alt.iloc[start:], all_mask, idx),
                                               "hold": full_metrics(alt_h, cash_alt.iloc[start:], all_mask, idx)}
        if key in TAX["series"]:
            rec["tax"] = {"strat_after_tax_cagr": after_tax_cagr(main), "hold_after_tax_cagr": after_tax_cagr(hold_main)}
        # 검정
        wk_s = weekly_returns(main["ret"]) - weekly_returns(cash_s)
        rec["_wk"] = (wk_s, wk_h)
        out["variants"][v] = rec
    # 부트스트랩 (전체·봉인 구간), 변형끼리 같은 표본 추출 사용
    for name, mask_fn in (("full", lambda w: np.ones(len(w), bool)),
                          ("holdout", lambda w: w.index.map(lambda p: p.end_time >= pd.Timestamp(hold_start)).to_numpy(bool))):
        w_h = wk_h[mask_fn(wk_h)]
        if len(w_h) < 100:
            continue
        ix = stationary_indices(len(w_h), 10, B, rng)
        for v in VARIANTS:
            wk_s, wk_hh = out["variants"][v]["_wk"]
            ws = wk_s.reindex(w_h.index).fillna(0.0).to_numpy()
            d, p = boot_pvalue(ws, w_h.to_numpy(), ix)
            out["variants"][v].setdefault("test", {})[name] = {"sharpe_diff": d, "p": p, "weeks": int(len(w_h))}
    for v in VARIANTS:
        out["variants"][v].pop("_wk")
    # 개발 최고 변형 (개발 구간 샤프) → 봉인 구간 확인
    dev_sh = {v: (out["variants"][v]["dev"] or {}).get("sharpe", float("nan")) for v in VARIANTS}
    ok = {v: s for v, s in dev_sh.items() if np.isfinite(s)}
    best = max(ok, key=ok.get) if ok else None
    out["selection"] = {"dev_sharpe": dev_sh, "dev_best": best,
                        "holdout_of_best": out["variants"][best]["holdout"] if best else None,
                        "holdout_hold": out["hold"]["holdout"]}
    return out


def add_multiple_comparison(res):
    rows = [(k, v) for k, s in res["series"].items() for v in VARIANTS if "test" in s["variants"][v]]
    for part in ("full", "holdout"):
        sel = [(k, v) for k, v in rows if part in res["series"][k]["variants"][v]["test"]]
        ps = [res["series"][k]["variants"][v]["test"][part]["p"] for k, v in sel]
        hp = holm(ps)
        for (k, v), p, h in zip(sel, ps, hp):
            t = res["series"][k]["variants"][v]["test"][part]
            t["p_holm"], t["p_bonf"] = float(h), float(min(1.0, p * len(ps)))
        res["tests_" + part] = {"n_tests": len(sel), "n_significant_holm_5pct": int(sum(h < 0.05 for h in hp)),
                                "n_raw_p_below_5pct": int(sum(p < 0.05 for p in ps))}
    # 기본 규칙(sma40w)만, 시장별 긴 역사 계열 4개
    prim = [("SP500_IDX"), ("NASDAQ_IDX"), ("KOSPI_IDX"), ("BTC")]
    for part in ("full", "holdout"):
        ps = [res["series"][k]["variants"][PRIMARY]["test"][part]["p"] for k in prim if part in res["series"][k]["variants"][PRIMARY].get("test", {})]
        hp = holm(ps)
        res["primary_" + part] = {"series": prim[:len(ps)], "p": ps, "p_holm": [float(x) for x in hp]}


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_ma40w.json"))
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args(argv)
    lock = check_lock()
    irx = load_cash_yield(a.refresh)
    rng = np.random.default_rng(SEED)
    res = {"meta": {"variants": list(VARIANTS), "costs_bp": COSTS_BP, "headline_cost_bp": HEADLINE_COST, "boot": a.boot,
                    "seed": SEED, "whipsaw_days": WHIPSAW_DAYS, "tax": TAX, "lock": lock,
                    "generated_on": time.strftime("%Y-%m-%d")}, "series": {}}
    for key, cfg in SERIES.items():
        print(key, flush=True)
        res["series"][key] = run_series(key, cfg, irx, lock, a.boot, a.refresh, rng)
    add_multiple_comparison(res)
    Path(a.out).write_text(json.dumps(clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", a.out)


if __name__ == "__main__":
    main()
