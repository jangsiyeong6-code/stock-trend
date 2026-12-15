"""유명한 알고리즘 매매 전략 과거 시험 — 실제 주문·증권사 연결 없이, 과거 가격으로만 '그 규칙을 따랐다면' 을 계산한다.

공통 틀 (research/backtest_algo.py, PR #10 과 같은 정직한 틀):
  - 판단은 그날 종가로, 거래는 '다음 거래일 종가'에 한다. 미래 자료는 쓰지 않는다.
  - 비용은 한쪽 0.15% (거래한 금액 기준, 현금·단기국채 쪽은 0). 해외주식 양도세 근사(연 250만 원 공제 후 22%)는 backtest_algo.tax_after 를 그대로 쓴다.
  - 회전율(연, 한쪽 기준)을 같이 낸다. 레버리지 없음(비중 합 ≤ 1). 공매도는 짝매매 한 가지에만 쓴다.
  - 규칙은 원 출처에서 가져와 결과를 보기 전에 고정했다 (아래 STRATEGIES 에 출처·발표 연도). 시험 구간에서 값을 맞추지 않았다.

자료는 무료만: yfinance 일별 수정종가, FRED 3개월 국채(DTB3), SEC 재무제표. ETF 가 생기기 전은 뮤추얼펀드·지수로 이었다(famous_data.ASSETS).

    python research/famous_data.py all            # 자료 받기 (끊겨도 이어서)
    python research/backtest_famous.py [--out research/results_famous.json] [--fresh]
"""
import argparse
import bisect
import json
import math
import pickle
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Callable

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import backtest_algo as ba  # noqa: E402
import famous_data as fd  # noqa: E402

CACHE = HERE / "cache"
SIMS = CACHE / "famous_sims"
COST = 0.0015                       # 한쪽 0.15% (PR #10 과 같다: 수수료 0.1% + 슬리피지 0.05%)
DAYS = 252
COMMON_A = "2002-01-01"             # 긴 공통 구간: 금 선물(2000-08~)과 12개월 되돌아보기가 모두 갖춰진 뒤
COMMON_B = "2017-01-01"             # 짧은 공통 구간: 재무제표·실적 자료 전략도 포함
KEY_YEARS = (2008, 2020, 2022)
BOOT, BLOCK = 2000, 20              # 부트스트랩 횟수, 평균 블록 길이(거래일)
SEED = 20260101


def log(msg, path=None):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ================================================================ 자료 조립

@dataclass
class Data:
    px: pd.DataFrame                 # ETF·대용 지수 가격(이어 붙인 총수익 지수), 날짜 x 자산
    R: pd.DataFrame                  # 일별 수익률 (상장 전은 NaN)
    cash: pd.Series                  # 일별 현금(3개월 국채) 수익률
    ohlc: pd.DataFrame               # SPY 시가·고가·저가·종가
    vix: pd.Series
    sp: pd.DataFrame = None          # 종목 가격 (날짜 x 종목)
    spR: pd.DataFrame = None
    old: list = field(default_factory=list)       # '옛 S&P 1500 안팎' 종목 (종목 횡단면 전략용)
    mcap: pd.Series = None                        # 오늘 시가총액 (짝매매 후보 거르기용)
    extra: dict = field(default_factory=dict)     # 재무제표·배당·실적 자료 등

    @property
    def idx(self):
        return self.px.index


def splice_returns(close, main, proxies, cash=None):
    """main 의 일별 수익률. main 이 시작되기 전은 proxies 의 수익률로 채운다 (하루 수익률만 이어 붙인다)."""
    r = close[main].pct_change(fill_method=None) if main in close else pd.Series(np.nan, index=close.index)
    for p in proxies:
        if p not in close:
            continue
        rp = close[p].pct_change(fill_method=None)
        if p == "^SPGSCI" and cash is not None:
            rp = rp + cash.reindex(rp.index).fillna(0.0)             # 원자재 지수는 담보 이자가 빠진 값이라 현금 수익을 더한다
        fv = r.first_valid_index()
        r = rp if fv is None else r.where(r.index >= fv, rp)
    return r


def cash_returns(rates, idx):
    """3개월 국채 수익률(%) -> 일별 수익률 (달력일수/365)."""
    rate = rates.reindex(idx.union(rates.index)).ffill().reindex(idx)
    gap = pd.Series(idx, index=idx).diff().dt.days.fillna(1)
    return (rate / 100 * gap / 365).fillna(0.0)


def load_data(with_stocks=True):
    """캐시된 자료 -> Data. 캐시가 없으면 famous_data 를 먼저 돌리라고 알린다."""
    prices = pickle.load(open(CACHE / "famous_prices.pkl", "rb"))
    close, ohlc = prices["close"], prices["spy_ohlc"]
    idx = ohlc.index
    close = close.reindex(idx).ffill(limit=5)
    tb = pd.read_csv(CACHE / "dtb3.csv", parse_dates=["date"]).set_index("date")["rate"]
    cash = cash_returns(tb, idx)
    R = pd.DataFrame({a: splice_returns(close, v[0], v[1], cash) for a, v in fd.ASSETS.items()}, index=idx)
    R = R.where(R.abs() < 0.5)
    px = (1 + R.fillna(0.0)).cumprod().where(R.ffill().notna())
    vix = close["^VIX"]
    D = Data(px=px, R=R, cash=cash, ohlc=ohlc, vix=vix)
    if with_stocks:
        sp_all = pickle.load(open(CACHE / "daily_long.pkl", "rb"))["Close"].sort_index().astype("float32")
        u = pd.read_csv(ROOT / "data" / "universe_300m.csv", encoding="utf-8-sig")
        syms = [s for s in u["symbol"] if s in sp_all.columns and not s.startswith("^")]
        sp = sp_all[syms].reindex(idx).ffill(limit=5)
        sp = sp.where(sp > 0)
        spR = sp.pct_change(fill_method=None)
        spR = spR.where(spR.abs() < 1.5)
        D.sp, D.spR = sp, spR
        D.old = [s for s in u.loc[u["target"] == "old", "symbol"] if s in sp.columns]
        D.mcap = u.set_index("symbol")["market_cap"]
    return D


# ================================================================ 시뮬레이션 엔진

def simulate(W, R, cash, cost=COST):
    """W: 목표 비중(판단일 x 자산). 행 전체가 NaN 이면 그날은 판단 없음(들고 있는 것이 가격 따라 흐른다).
    판단일 i 의 목표는 i+1 종가에 거래되고 i+2 의 수익부터 반영된다. 비중 합이 1 보다 작은 만큼은 현금(3개월 국채).
    거래한 만큼(|목표 − 흘러간 비중| 합)에 cost. 반환 DataFrame[gross, net, turnover, cash(현금 비중)] (R 의 날짜 전체)."""
    cols = list(W.columns)
    Rn = R[cols].to_numpy(dtype="float64", na_value=np.nan)
    Rn = np.nan_to_num(Rn)
    cn = cash.reindex(R.index).to_numpy(float)
    Wf = W.reindex(R.index)
    has = Wf.notna().any(axis=1).to_numpy()
    Wn = np.nan_to_num(Wf.to_numpy(dtype="float64", na_value=np.nan))
    n, m = Rn.shape
    gross, net, turn, cashw = np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n)
    w = np.zeros(m)
    for j in range(n):
        g = float(w @ Rn[j]) + (1.0 - w.sum()) * cn[j]
        gross[j] = g
        cashw[j] = 1.0 - w.sum()
        w = w * (1.0 + Rn[j]) / (1.0 + g)
        c = 0.0
        if j >= 1 and has[j - 1]:
            tgt = Wn[j - 1]
            t = float(np.abs(tgt - w).sum())
            turn[j], c = t, t * cost
            w = tgt.copy()
        net[j] = (1.0 - c) * (1.0 + g) - 1.0
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turn, "cash": cashw}, index=R.index)


def month_end_mask(idx):
    nxt = pd.Series(idx, index=idx).shift(-1)
    return (nxt.dt.to_period("M") != idx.to_period("M")).to_numpy()


def week_end_mask(idx):
    nxt = pd.Series(idx, index=idx).shift(-1)
    return (nxt.dt.to_period("W") != idx.to_period("W")).to_numpy()


def year_end_mask(idx):
    nxt = pd.Series(idx, index=idx).shift(-1)
    return (nxt.dt.year != idx.year).to_numpy()


def make_W(idx, columns, rows):
    """rows: {날짜 -> {자산: 비중}} -> 목표 비중 표 (다른 날은 NaN)."""
    cols = list(columns)
    pos = {a: i for i, a in enumerate(cols)}
    arr = np.full((len(idx), len(cols)), np.nan)
    ix = pd.Series(np.arange(len(idx)), index=idx)
    for t, d in rows.items():
        i = ix[t]
        arr[i] = 0.0
        for a, v in d.items():
            arr[i, pos[a]] = v
    return pd.DataFrame(arr, index=idx, columns=cols)


def signal_W(sig, col):
    """0/1 신호(Series, NaN=아직 계산 불가) -> 한 자산 목표 비중 표. 신호가 NaN 인 날은 판단 없음."""
    return pd.DataFrame({col: sig.astype(float)})


# ================================================================ 전략 도구

def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def monthly(D):
    me = month_end_mask(D.idx)
    return D.idx[me]


def month_prices(D, cols):
    return D.px[cols].loc[monthly(D)]


def mom_k(mp, k):
    return mp / mp.shift(k) - 1


def cash_month_index(D):
    return (1 + D.cash).cumprod().loc[monthly(D)]


def best_of(scores, names):
    sc = {a: scores[a] for a in names if np.isfinite(scores[a])}
    return max(sc, key=sc.get) if sc else None


def score_13612(mp):
    """Keller 의 13612W: 1·3·6·12개월 수익률에 12·4·2·1 을 곱해 더한 값."""
    return 12 * mom_k(mp, 1) + 4 * mom_k(mp, 3) + 2 * mom_k(mp, 6) + mom_k(mp, 12)


def rsi(close, n=2):
    d = close.diff()
    up, dn = d.clip(lower=0), (-d).clip(lower=0)
    au = up.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    ad = dn.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    with np.errstate(divide="ignore", invalid="ignore"):
        return 100 - 100 / (1 + au / ad)                           # 하락이 한 번도 없으면 100


def state_machine(enter, leave):
    """enter/leave: 같은 길이의 bool 배열. 들어가는 조건이면 1, 나가는 조건이면 0, 아니면 그대로."""
    out, s = np.zeros(len(enter)), 0.0
    for i in range(len(enter)):
        if enter[i]:
            s = 1.0
        elif leave[i]:
            s = 0.0
        out[i] = s
    return out


# ================================================================ 추세 추종

def faber_10m(D):
    """Faber(2007): 월말 SPY 가 10개월 단순이동평균 위면 SPY, 아니면 현금."""
    mp = month_prices(D, ["SPY"])["SPY"]
    on = (mp > sma(mp, 10)).astype(float).where(sma(mp, 10).notna())
    return make_W(D.idx, ["SPY"], {t: {"SPY": v} for t, v in on.dropna().items()})


def sma200_daily(D):
    """200일 이동평균 시장 타이밍 (Faber 2007 의 일 단위 판): 종가가 200일 평균 위면 SPY, 아니면 현금."""
    c = D.px["SPY"]
    return signal_W((c > sma(c, 200)).astype(float).where(sma(c, 200).notna()), "SPY")


def golden_cross(D):
    """50일/200일 골든크로스: 50일 평균이 200일 평균 위면 SPY, 아니면 현금."""
    c = D.px["SPY"]
    s2 = sma(c, 200)
    return signal_W((sma(c, 50) > s2).astype(float).where(s2.notna()), "SPY")


def tsmom_spy(D):
    """시계열 모멘텀 12개월 (Moskowitz-Ooi-Pedersen 2012), 개인용 판: 지난 12개월 SPY 수익이 현금보다 높으면 SPY, 아니면 현금."""
    mp, cm = month_prices(D, ["SPY"])["SPY"], cash_month_index(D)
    ex = mom_k(mp, 12) - mom_k(cm, 12)
    return make_W(D.idx, ["SPY"], {t: {"SPY": float(v > 0)} for t, v in ex.dropna().items()})


TSMOM_ASSETS = ["SPY", "EFA", "EEM", "IEF", "VNQ", "DBC", "GLD"]


def tsmom_multi(D):
    """시계열 모멘텀 12개월, 7개 자산(주식 3·채권·리츠·원자재·금): 12개월 초과수익이 +인 자산을 같은 비중(1/7)으로, 나머지는 현금."""
    mp, cm = month_prices(D, TSMOM_ASSETS), cash_month_index(D)
    ex = mom_k(mp, 12).sub(mom_k(cm, 12), axis=0)
    rows = {}
    for t, r in ex.iterrows():
        if r.notna().all():
            rows[t] = {a: 1 / len(TSMOM_ASSETS) for a in TSMOM_ASSETS if r[a] > 0}
    return make_W(D.idx, TSMOM_ASSETS, rows)


def _donchian(D, n_in, n_out):
    o = D.ohlc
    hi_in = o["High"].rolling(n_in).max().shift(1)
    lo_out = o["Low"].rolling(n_out).min().shift(1)
    ok = (hi_in.notna() & lo_out.notna()).to_numpy()
    s = state_machine((o["Close"] > hi_in).to_numpy(), (o["Close"] < lo_out).to_numpy())
    return signal_W(pd.Series(s, index=D.idx).where(ok), "SPY")


def donchian_20_10(D):
    """터틀 시스템 1: 20일 최고가를 넘으면 매수, 10일 최저가 아래로 내려가면 청산 (SPY, 매수만)."""
    return _donchian(D, 20, 10)


def donchian_55_20(D):
    """터틀 시스템 2: 55일 최고가 돌파 매수, 20일 최저가 이탈 청산."""
    return _donchian(D, 55, 20)


def macd_cross(D):
    """MACD (Appel 1979; 12-26-9): MACD 선이 신호선 위면 SPY, 아니면 현금."""
    c = D.px["SPY"]
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    sig = macd.ewm(span=9, adjust=False).mean()
    return signal_W((macd > sig).astype(float).where(c.index >= c.index[40]), "SPY")


# ================================================================ 모멘텀·자산배분

def gem_dual_momentum(D):
    """듀얼 모멘텀 GEM (Antonacci 2014): 월말, SPY 12개월 수익이 현금보다 높으면 SPY·EFA 중 12개월 수익이 더 높은 쪽, 아니면 AGG."""
    mp, cm = month_prices(D, ["SPY", "EFA", "AGG"]), cash_month_index(D)
    r12, c12 = mom_k(mp, 12), mom_k(cm, 12)
    rows = {}
    for t in mp.index:
        if not (r12.loc[t].notna().all() and np.isfinite(c12[t])):
            continue
        if r12.loc[t, "SPY"] > c12[t]:
            rows[t] = {"SPY": 1.0} if r12.loc[t, "SPY"] >= r12.loc[t, "EFA"] else {"EFA": 1.0}
        else:
            rows[t] = {"AGG": 1.0}
    return make_W(D.idx, ["SPY", "EFA", "AGG"], rows)


def accel_dual_momentum(D):
    """가속 듀얼 모멘텀 (Engineered Portfolio 2018): 1·3·6개월 수익 평균이 점수. SPY·EFA 중 점수 높은 쪽이 현금 점수보다 높으면 보유, 아니면 AGG."""
    mp, cm = month_prices(D, ["SPY", "EFA", "AGG"]), cash_month_index(D)
    score = lambda m: (mom_k(m, 1) + mom_k(m, 3) + mom_k(m, 6)) / 3
    s, sc = score(mp), score(cm)
    rows = {}
    for t in mp.index:
        if not (s.loc[t].notna().all() and np.isfinite(sc[t])):
            continue
        top = "SPY" if s.loc[t, "SPY"] >= s.loc[t, "EFA"] else "EFA"
        rows[t] = {top: 1.0} if s.loc[t, top] > sc[t] else {"AGG": 1.0}
    return make_W(D.idx, ["SPY", "EFA", "AGG"], rows)


IVY5 = ["SPY", "EFA", "AGG", "VNQ", "DBC"]


def ivy5_gtaa(D):
    """Faber 아이비 5 자산 (2007/2009): 미국주식·해외주식·채권·리츠·원자재 각 20%, 월말 종가가 10개월 평균 위인 자산만 보유(나머지 20%는 현금)."""
    mp = month_prices(D, IVY5)
    on = mp > mp.rolling(10, min_periods=10).mean()
    ok = mp.rolling(10, min_periods=10).mean().notna().all(axis=1)
    return make_W(D.idx, IVY5, {t: {a: 0.2 for a in IVY5 if on.loc[t, a]} for t in mp.index[ok]})


PAA_RISKY = ["SPY", "QQQ", "IWM", "VGK", "EWJ", "EEM", "VNQ", "DBC", "GLD", "HYG", "LQD", "TLT"]


def keller_paa(D):
    """보호 자산배분 PAA (Keller & Keuning 2016), 보호 수준 a=2, 상위 6개: 모멘텀=가격/13개월 평균−1. 모멘텀 + 인 자산 수 n 이 적을수록 채권(IEF, 모멘텀이 − 이면 현금) 비중 BF=(12−n)/6 (최대 1)."""
    mp = month_prices(D, PAA_RISKY + ["IEF"])
    mom = mp / mp.rolling(13, min_periods=13).mean() - 1
    rows = {}
    for t in mp.index:
        r = mom.loc[t]
        if not r.notna().all():
            continue
        n = int((r[PAA_RISKY] > 0).sum())
        bf = min(1.0, (len(PAA_RISKY) - n) / (len(PAA_RISKY) - 2 * len(PAA_RISKY) / 4))
        top = r[PAA_RISKY].sort_values(ascending=False).index[:6]
        row = {a: (1 - bf) / 6 for a in top}
        if r["IEF"] > 0:
            row["IEF"] = bf
        rows[t] = row
    return make_W(D.idx, PAA_RISKY + ["IEF"], rows)


VAA_OFF, VAA_DEF = ["SPY", "EFA", "EEM", "AGG"], ["LQD", "IEF", "SHY"]


def keller_vaa(D):
    """경계 자산배분 VAA-G4 (Keller & Keuning 2017): 공격 4개(SPY·EFA·EEM·AGG)의 13612W 모멘텀이 모두 + 이면 가장 센 공격 자산 100%, 하나라도 − 이면 방어(LQD·IEF·SHY) 중 가장 센 것 100%."""
    cols = VAA_OFF + VAA_DEF
    sc = score_13612(month_prices(D, cols))
    rows = {}
    for t in sc.index:
        s = sc.loc[t]
        if not s.notna().all():
            continue
        rows[t] = {best_of(s, VAA_OFF): 1.0} if (s[VAA_OFF] > 0).all() else {best_of(s, VAA_DEF): 1.0}
    return make_W(D.idx, cols, rows)


DAA_RISKY = ["SPY", "IWM", "QQQ", "VGK", "EWJ", "EEM", "VNQ", "DBC", "GLD", "TLT", "HYG", "LQD"]
DAA_CANARY, DAA_CASH = ["EEM", "AGG"], ["SHY", "IEF", "LQD"]


def keller_daa(D):
    """방어 자산배분 DAA-G12 (Keller & Keuning 2018): 카나리아(신흥국 EEM·종합채권 AGG) 둘 다 모멘텀 + 이면 위험자산 12개 중 상위 6개 100%, 하나만 + 면 50%, 둘 다 − 면 0%. 나머지는 현금성 채권(SHY·IEF·LQD 중 가장 센 것)."""
    cols = sorted(set(DAA_RISKY + DAA_CANARY + DAA_CASH))
    sc = score_13612(month_prices(D, cols))
    rows = {}
    for t in sc.index:
        s = sc.loc[t]
        if not s.notna().all():
            continue
        bad = int((s[DAA_CANARY] <= 0).sum())
        risky_frac = {0: 1.0, 1: 0.5, 2: 0.0}[bad]
        row = {a: risky_frac / 6 for a in s[DAA_RISKY].sort_values(ascending=False).index[:6]} if risky_frac else {}
        row[best_of(s, DAA_CASH)] = row.get(best_of(s, DAA_CASH), 0) + 1 - risky_frac
        rows[t] = row
    return make_W(D.idx, cols, rows)


def stock_month_panel(D, universe):
    """월말 종목 가격 표와 그 날짜."""
    me = D.idx[month_end_mask(D.idx)]
    return D.sp[universe].loc[me], me


def top_frac(score, frac, ascending=False, min_n=10):
    """점수 Series 에서 상위(또는 하위) frac 종목. 유효 종목이 min_n*5 보다 적으면 빈 목록."""
    s = score.dropna()
    if len(s) < min_n * 5:
        return []
    k = max(min_n, int(round(len(s) * frac)))
    return list(s.sort_values(ascending=ascending).index[:k])


def stock_mom_12_1(D):
    """종목 12-1 모멘텀 (Jegadeesh & Titman 1993): 월말, 최근 1개월을 뺀 지난 12개월 수익률 상위 10% 종목을 같은 비중으로 한 달 보유 (매수만)."""
    smp, me = stock_month_panel(D, D.old)
    mom = smp.shift(1) / smp.shift(12) - 1
    rows = {}
    for t in me:
        pick = top_frac(mom.loc[t].where(smp.loc[t].notna()), 0.10)
        if pick:
            rows[t] = {a: 1 / len(pick) for a in pick}
    return make_W(D.idx, D.old, rows)


def ew_universe(D):
    """참고 기준선: 같은 종목 전체를 매달 같은 비중으로 (생존 종목만이라 실제보다 좋게 나온다)."""
    smp, me = stock_month_panel(D, D.old)
    rows = {}
    for t in me:
        ok = smp.loc[t].dropna().index
        if len(ok) >= 50 and t >= smp.index[12]:
            rows[t] = {a: 1 / len(ok) for a in ok}
    return make_W(D.idx, D.old, rows)


def low_volatility(D):
    """저변동성 (Haugen-Heins 1975; Ang et al. 2006; Baker-Bradley-Wurgler 2011): 월말, 지난 1년 일별 변동성이 가장 낮은 20% 종목을 같은 비중으로 한 달 보유."""
    vol = D.spR[D.old].rolling(252, min_periods=200).std()
    smp, me = stock_month_panel(D, D.old)
    rows = {}
    for t in me:
        pick = top_frac(vol.loc[t].where(smp.loc[t].notna()), 0.20, ascending=True, min_n=20)
        if pick:
            rows[t] = {a: 1 / len(pick) for a in pick}
    return make_W(D.idx, D.old, rows)


# ================================================================ 평균 회귀

def connors_rsi2(D):
    """코너스 RSI(2) (Connors & Alvarez 2008): SPY 종가가 200일 평균 위이고 RSI(2) < 10 이면 매수, 종가가 5일 평균 위로 올라오면 청산."""
    c = D.px["SPY"]
    r2, s200, s5 = rsi(c, 2), sma(c, 200), sma(c, 5)
    s = state_machine(((c > s200) & (r2 < 10)).to_numpy(), (c > s5).to_numpy())
    return signal_W(pd.Series(s, index=D.idx).where(s200.notna()), "SPY")


def bollinger_reversion(D):
    """볼린저 밴드 되돌림 (Bollinger 2001; 20일, 2표준편차): 종가가 아래 밴드 밑이면 매수, 20일 평균 위로 올라오면 청산 (매수만)."""
    c = D.px["SPY"]
    m, sd = sma(c, 20), c.rolling(20, min_periods=20).std()
    s = state_machine((c < m - 2 * sd).to_numpy(), (c > m).to_numpy())
    return signal_W(pd.Series(s, index=D.idx).where(m.notna()), "SPY")


def weekly_loser_reversal(D):
    """1주 패자 반전 (Lehmann 1990; Jegadeesh 1990): 매주 마지막 거래일, 지난 한 주 수익률 하위 10% 종목을 같은 비중으로 한 주 보유 (매수만)."""
    we = D.idx[week_end_mask(D.idx)]
    wp = D.sp[D.old].loc[we]
    ret = wp / wp.shift(1) - 1
    rows = {}
    for t in we:
        pick = top_frac(ret.loc[t].where(wp.loc[t].notna()), 0.10, ascending=True)
        if pick:
            rows[t] = {a: 1 / len(pick) for a in pick}
    return make_W(D.idx, D.old, rows)


# ================================================================ 위험 기반·고정 배분

def vol_target(D, target=0.10):
    """변동성 목표 (Moreira & Muir 2017): 월말, SPY 비중 = min(1, 연 10% / 지난 21일 변동성). 나머지는 현금 (레버리지 없음)."""
    vol = D.R["SPY"].rolling(21, min_periods=21).std() * np.sqrt(DAYS)
    me = D.idx[month_end_mask(D.idx)]
    return make_W(D.idx, ["SPY"], {t: {"SPY": min(1.0, target / vol[t])} for t in me if np.isfinite(vol[t]) and vol[t] > 0})


RP_ASSETS = ["SPY", "EFA", "TLT", "IEF", "GLD", "DBC"]


def risk_parity(D):
    """위험 균형 (Qian 2005; Asness-Frazzini-Pedersen 2012), 개인용 레버리지 없는 판: 월말, 6개 자산을 최근 63일 변동성의 역수 비중으로."""
    vol = D.R[RP_ASSETS].rolling(63, min_periods=63).std()
    me = D.idx[month_end_mask(D.idx)]
    rows = {}
    for t in me:
        v = vol.loc[t]
        if v.notna().all() and (v > 0).all():
            inv = 1 / v
            rows[t] = (inv / inv.sum()).to_dict()
    return make_W(D.idx, RP_ASSETS, rows)


def fixed_alloc(D, weights, cash_w=0.0):
    """고정 비중, 해마다 마지막 거래일에 다시 맞춤. 모든 자산 자료가 생기는 첫 날부터 시작. cash_w 는 처음부터 현금으로 남기는 비중."""
    cols = list(weights)
    ok = D.R[cols].notna().all(axis=1)
    first = ok.idxmax() if ok.any() else None
    if first is None:
        return make_W(D.idx, cols, {})
    ye = D.idx[year_end_mask(D.idx)]
    dates = [first] + [t for t in ye if t > first]
    return make_W(D.idx, cols, {t: dict(weights) for t in dates})


def all_weather(D):
    """올웨더 (Dalio, Tony Robbins 2014 가 소개한 배분): 주식 30% · 장기국채 40% · 중기국채 15% · 금 7.5% · 원자재 7.5%, 해마다 다시 맞춤."""
    return fixed_alloc(D, {"SPY": 0.30, "TLT": 0.40, "IEF": 0.15, "GLD": 0.075, "DBC": 0.075})


def sixty_forty(D):
    """60/40 (고전적 배분): 주식(SPY) 60% · 종합채권(AGG) 40%, 해마다 다시 맞춤. 비교 기준선."""
    return fixed_alloc(D, {"SPY": 0.60, "AGG": 0.40})


def permanent_portfolio(D):
    """영구 포트폴리오 (Harry Browne 1981): 주식 25% · 장기국채 25% · 금 25% · 현금 25%, 해마다 다시 맞춤."""
    return fixed_alloc(D, {"SPY": 0.25, "TLT": 0.25, "GLD": 0.25})


def golden_butterfly(D):
    """골든 버터플라이 (Tyler, 2015년 무렵 온라인 공개): 주식 20% · 소형 가치주 20% · 장기국채 20% · 단기국채 20% · 금 20%, 해마다 다시 맞춤."""
    return fixed_alloc(D, {"SPY": 0.2, "IWN": 0.2, "TLT": 0.2, "SHY": 0.2, "GLD": 0.2})


def spy_buy_hold(D):
    """SPY 사서 계속 보유 (비교 기준선)."""
    return make_W(D.idx, ["SPY"], {D.idx[0]: {"SPY": 1.0}})


# ================================================================ 달력

def _calendar_W(D, hold):
    """hold[j]=True 인 날의 수익을 얻도록: 달력은 미리 아니까 (j-1 종가에 사려면) 판단일은 j-2."""
    return signal_W(pd.Series(hold, index=D.idx).astype(float).shift(-2), "SPY")


def sell_in_may(D):
    """5월에 팔고 떠나라 (Bouman & Jacobsen 2002): 11~4월은 SPY, 5~10월은 현금."""
    return _calendar_W(D, np.isin(D.idx.month, [11, 12, 1, 2, 3, 4]))


def turn_of_month(D):
    """월말·월초 효과 (Ariel 1987; Lakonishok & Smidt 1988): 달의 마지막 거래일과 다음 달 첫 3 거래일의 수익만 SPY, 나머지는 현금."""
    s = pd.Series(D.idx, index=D.idx)
    ym = s.dt.to_period("M")
    pos = s.groupby(ym).cumcount()
    last = month_end_mask(D.idx)
    return _calendar_W(D, (pos.to_numpy() < 3) | last)


def pre_holiday(D):
    """휴일 전 효과 (Ariel 1990; Lakonishok & Smidt 1988): 증시 휴일(주말 제외) 바로 전 거래일의 수익만 SPY, 나머지는 현금."""
    nxt = pd.Series(D.idx, index=D.idx).shift(-1)
    days = np.array([np.busday_count(a.date(), b.date()) if pd.notna(b) else 1 for a, b in zip(D.idx, nxt)])
    return _calendar_W(D, days > 1)


# ================================================================ 그 밖의 시장 전략

def vix_spike_buy(D):
    """공포지수 급등 매수 (Whaley 2000 'fear gauge' 의 통상적 활용): VIX 종가가 30 이상이면 SPY 매수, 20 아래로 내려오면 청산, 평소는 현금."""
    v = D.vix
    s = state_machine((v >= 30).to_numpy(), (v < 20).to_numpy())
    return signal_W(pd.Series(s, index=D.idx).where(v.notna()), "SPY")


# ================================================================ 재무제표·배당·실적 전략

def dogs_of_the_dow(D, n=10):
    """다우의 개들 (O'Higgins 1991): 해마다 마지막 거래일, 다우 30 종목 중 배당률(지난 12개월 배당 ÷ 주가) 상위 10개를 같은 비중으로 1년 보유. 다우 구성은 '현재' 30개(생존 편향)."""
    div, raw = D.extra.get("dow_div"), D.extra.get("dow_raw")
    if not div:
        return None
    ye = D.idx[year_end_mask(D.idx)]
    names = [a for a in div if a in D.sp.columns]
    rows = {}
    for t in ye:
        if t < D.idx[300]:
            continue
        y = {}
        for a in names:
            p = raw[a].get(t, np.nan) if a in raw else np.nan
            d = div[a]
            if np.isfinite(p) and p > 0 and D.sp[a].loc[:t].notna().sum() > 252:
                y[a] = float(d[(d.index > t - pd.Timedelta(days=365)) & (d.index <= t)].sum()) / p
        if len(y) >= n:
            top = sorted(y, key=y.get, reverse=True)[:n]
            rows[t] = {a: 1 / n for a in top}
    return make_W(D.idx, names, rows)


FIN_SIC = [(6000, 6999), (4900, 4999)]          # 금융·공익은 마법공식에서 뺀다 (Greenblatt)


def fundamentals_panel(sec, cik2tick):
    """SEC 10-K 표 -> 공시 하나당 한 줄 (현재 값과 전년 값). cik2tick: {cik: 종목}."""
    if sec.empty:
        return pd.DataFrame()
    flows = {"NetIncomeLoss", "GrossProfit", "CostOfRevenue", "CostOfGoodsAndServicesSold", "Revenues",
             "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet", "NetCashProvidedByUsedInOperatingActivities",
             "OperatingIncomeLoss", "WeightedAverageNumberOfDilutedSharesOutstanding"}
    s = sec[sec["fp"].eq("FY")].copy()
    s["cik"] = pd.to_numeric(s["cik"], errors="coerce")
    s = s[s["cik"].isin(list(cik2tick))].copy()
    s["cik"] = s["cik"].astype("int64")
    isf = s["tag"].isin(flows)
    s = s[(isf & s["qtrs"].eq(4)) | (~isf & s["qtrs"].eq(0))]
    out = {}
    for prior, suf in ((False, ""), (True, "_p")):
        d = s[s["prior"].eq(prior)]
        p = d.groupby(["cik", "period", "filed", "tag"])["value"].last().unstack("tag")
        out[suf] = p
    cur, pri = out[""], out["_p"]

    def pick(df, *tags):
        r = pd.Series(np.nan, index=df.index)
        for t in tags:
            if t in df:
                r = r.fillna(df[t])
        return r

    def build(df, suf):
        rev = pick(df, "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet")
        cogs = pick(df, "CostOfRevenue", "CostOfGoodsAndServicesSold")
        gp = pick(df, "GrossProfit").fillna(rev - cogs)
        ltd = pick(df, "LongTermDebtNoncurrent", "LongTermDebt")
        return pd.DataFrame({f"assets{suf}": pick(df, "Assets"), f"ni{suf}": pick(df, "NetIncomeLoss"),
                             f"cfo{suf}": pick(df, "NetCashProvidedByUsedInOperatingActivities"), f"rev{suf}": rev, f"gp{suf}": gp,
                             f"ltd{suf}": ltd, f"ca{suf}": pick(df, "AssetsCurrent"), f"cl{suf}": pick(df, "LiabilitiesCurrent"),
                             f"shares{suf}": pick(df, "CommonStockSharesOutstanding", "WeightedAverageNumberOfDilutedSharesOutstanding"),
                             f"equity{suf}": pick(df, "StockholdersEquity")}, index=df.index)

    a = build(cur, "")
    a["ebit"] = pick(cur, "OperatingIncomeLoss")
    a["ppe"] = pick(cur, "PropertyPlantAndEquipmentNet")
    a["cash"] = pick(cur, "CashAndCashEquivalentsAtCarryingValue")
    a["debt"] = a["ltd"].fillna(0) + pick(cur, "LongTermDebtCurrent", "DebtCurrent").fillna(0)
    a["cover_shares"] = pick(cur, "EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding")
    b = build(pri, "_p")
    z = a.join(b[[c for c in b.columns]], how="left").reset_index()
    z["ticker"] = z["cik"].map(cik2tick)
    sic = s.drop_duplicates(["cik", "period", "filed"])[["cik", "period", "filed", "sic"]]
    sic["sic"] = pd.to_numeric(sic["sic"], errors="coerce")
    return z.merge(sic, on=["cik", "period", "filed"], how="left")


def _div(a, b):
    a, b = float(a), float(b)
    return a / b if b != 0 and np.isfinite(a) and np.isfinite(b) else float("nan")


def piotroski_f(r):
    """Piotroski(2000) 의 F 점수 9점 (수익성 4 + 재무 안정 3 + 효율 2). 필요한 값이 없으면 NaN."""
    roa, roa_p = _div(r["ni"], r["assets"]), _div(r["ni_p"], r["assets_p"])
    lev, lev_p = _div(r["ltd"], r["assets"]), _div(r["ltd_p"], r["assets_p"])
    cr, cr_p = _div(r["ca"], r["cl"]), _div(r["ca_p"], r["cl_p"])
    gm, gm_p = _div(r["gp"], r["rev"]), _div(r["gp_p"], r["rev_p"])
    at, at_p = _div(r["rev"], r["assets"]), _div(r["rev_p"], r["assets_p"])
    lev, lev_p = np.nan_to_num(lev), np.nan_to_num(lev_p)          # 장기부채가 없으면 0
    if not np.all(np.isfinite([roa, float(r["cfo"])])):
        return np.nan
    ok = lambda *v: bool(np.all(np.isfinite(np.array(v, dtype=float))))               # 자료가 없는 항목은 '통과 못함'으로 센다
    parts = [roa > 0, r["cfo"] > 0, ok(roa_p) and roa > roa_p, r["cfo"] > r["ni"], ok(lev_p) and lev < lev_p,
             ok(cr, cr_p) and cr > cr_p, ok(r["shares"], r["shares_p"]) and r["shares"] <= r["shares_p"] * 1.0001,
             ok(gm, gm_p) and gm > gm_p, ok(at, at_p) and at > at_p]
    return float(sum(bool(p) for p in parts))


def _annual_fund_W(D, picker):
    """매년 3월 마지막 거래일에 그때까지 공시된 최근 10-K 로 종목을 뽑아 1년 보유."""
    fp = D.extra.get("fund")
    if fp is None or len(fp) == 0:
        return None
    me = D.idx[month_end_mask(D.idx)]
    rows = {}
    for t in me:
        if t.month != 3 or t.year < 2011:
            continue
        f = fp[(fp["filed"] <= t) & (fp["period"] >= t - pd.Timedelta(days=450)) & fp["ticker"].isin(D.sp.columns)]
        f = f.sort_values("period").groupby("ticker").tail(1).set_index("ticker")
        price = D.sp.loc[t, f.index].astype(float)
        sh = f["cover_shares"].fillna(f["shares"])
        f = f.assign(mcap=price * sh)
        f = f[(f["mcap"] >= 3e8)]
        pick = picker(f)
        rows[t] = {a: 1 / len(pick) for a in pick}                  # 뽑은 게 없으면 1년 현금
    return make_W(D.idx, D.sp.columns, rows)


def magic_formula(D):
    """마법공식 (Greenblatt 2005): 해마다 3월 말, 금융·공익 제외, 이익수익률(영업이익÷기업가치)과 투하자본수익률(영업이익÷(순운전자본+순고정자산)) 순위를 합쳐 상위 30개를 같은 비중으로 1년."""
    def pick(f):
        if f.empty:
            return []
        sic = f["sic"].fillna(0)
        f = f[~(((sic >= 6000) & (sic <= 6999)) | ((sic >= 4900) & (sic <= 4999)))]
        ev = f["mcap"] + f["debt"] - f["cash"].fillna(0)
        cap = (f["ca"] - f["cl"]) + f["ppe"]
        ok = (ev > 0) & (cap > 0) & f["ebit"].notna()
        f, ev, cap = f[ok], ev[ok], cap[ok]
        if len(f) < 100:
            return []
        score = (f["ebit"] / ev).rank(ascending=False) + (f["ebit"] / cap).rank(ascending=False)
        return list(score.sort_values().index[:30])
    return _annual_fund_W(D, pick)


PIO_MIN_F = 7        # 원문은 8~9점. 시가총액 3억 달러 이상으로 한정하면 해마다 2~5개뿐이라, 결과를 보기 전에 7점 이상으로 정했다


def piotroski_fscore(D):
    """피오트로스키 F 점수 (Piotroski 2000): 해마다 3월 말, 장부가치÷시가총액 상위 20% 종목 중 F 점수 7점 이상(원문 8~9점)을 같은 비중으로 1년. (5개 미만이면 현금)"""
    def pick(f):
        f = f[(f["equity"] > 0) & f["assets"].gt(0)]
        if len(f) < 100:
            return []
        f = f.assign(bm=f["equity"] / f["mcap"])
        hi = f[f["bm"] >= f["bm"].quantile(0.8)]
        sc = hi.apply(piotroski_f, axis=1)
        names = list(sc[sc >= PIO_MIN_F].index)
        return names if len(names) >= 5 else []
    return _annual_fund_W(D, pick)


def post_earnings_drift(D, hold_days=60):
    """실적 발표 후 drift (Bernard & Thomas 1989): 예상 대비 실적 서프라이즈(%)가 그때까지 모든 발표의 상위 10% 이상이면, 반응일 종가에 판단해 다음 거래일부터 60 거래일 보유(같은 비중). 자료는 우리가 모은 1,500여 종목의 2017년 이후 발표."""
    ev = D.extra.get("earnings")
    if ev is None or ev.empty:
        return None
    ev = ev[ev["symbol"].isin(D.sp.columns)].sort_values("reaction_date")
    hist, picks = [], []                               # hist: 정렬된 지난 서프라이즈 (그 시점까지 알려진 것만)
    for r in ev.itertuples():
        if len(hist) >= 1000 and r.surprise_pct >= hist[int(0.9 * len(hist))]:
            picks.append((r.reaction_date, r.symbol))
        bisect.insort(hist, r.surprise_pct)
    pos = {d: i for i, d in enumerate(D.idx)}
    active = {}                                    # 날짜 위치 -> 종목 집합
    for d, a in picks:
        i = D.idx.searchsorted(d)
        if i >= len(D.idx):
            continue
        for k in range(i, min(i + hold_days, len(D.idx))):
            active.setdefault(k, set()).add(a)
    rows, prev = {}, None
    for k in sorted(set(active) | {k + 1 for k in active}):
        if k >= len(D.idx):
            break
        s = frozenset(active.get(k, ()))
        if s != prev:
            rows[D.idx[k]] = {a: 1 / len(s) for a in s}
            prev = s
    cols = sorted({a for _, a in picks})
    return make_W(D.idx, cols, rows) if rows else None


def _adf_t(e):
    """잔차 e 에 단위근 검정 t 값 (절편 없음, 시차 없음: Δe = γ e_{t-1})."""
    y, x = np.diff(e), e[:-1]
    g = (x @ y) / (x @ x)
    res = y - g * x
    se = np.sqrt(res @ res / (len(y) - 1) / (x @ x))
    return g / se


def pairs_cointegration(D, n_pairs=10, universe_n=150, z_in=2.0, z_stop=4.0):
    """짝매매 (Gatev-Goetzmann-Rouwenhorst 2006; 공적분 판은 Vidyamurthy 2004): 6개월마다 지난 252일로 가격이 가장 비슷하게 움직인 쌍을 찾고, 그중 Engle-Granger 공적분 검정을 통과한 상위 10쌍을 다음 126일 동안 거래.
    잔차 z 점수가 ±2 를 넘으면 (싼 쪽 매수, 비싼 쪽 공매도) 0 으로 돌아오거나 ±4 가 되면 청산. 공매도 비용·대여료는 넣지 않아 낙관적이다."""
    big = D.mcap.reindex(D.old).dropna().sort_values(ascending=False).index[:universe_n]
    lp = np.log(D.sp[list(big)].astype("float64"))
    idx = D.idx
    form_ends = [i for i in range(len(idx)) if (idx[i].month in (6, 12)) and (i + 1 == len(idx) or idx[i + 1].month != idx[i].month)]
    rows, prev_row = {}, {}
    for i in form_ends:
        if i < 252:
            continue
        win = lp.iloc[i - 251: i + 1].dropna(axis=1)
        if win.shape[1] < 60:
            continue
        P = win.to_numpy()
        norm = np.exp(P - P[0])
        G = norm.T @ norm
        dg = np.diag(G)
        ssd = dg[:, None] + dg[None, :] - 2 * G
        iu = np.triu_indices(len(dg), 1)
        order = np.argsort(ssd[iu])[:60]
        cands = []
        for o in order:
            a, b = iu[0][o], iu[1][o]
            X = np.column_stack([np.ones(len(P)), P[:, b]])
            coef, *_ = np.linalg.lstsq(X, P[:, a], rcond=None)
            e = P[:, a] - X @ coef
            t = _adf_t(e)
            if t < -3.37:                       # Engle-Granger 5% 근사 임계값
                cands.append((t, a, b, coef, float(e.std())))
        cands.sort(key=lambda c: c[0])
        pairs = cands[:n_pairs]
        if not pairs:
            continue
        names = list(win.columns)
        end = min(i + 126, len(idx) - 1)
        state = [0] * len(pairs)
        dead = [False] * len(pairs)                  # 손절(±4)로 닫힌 쌍은 이번 거래 기간에는 다시 열지 않는다
        for j in range(i + 1, end + 1):
            changed = False
            for k, (t, a, b, coef, sd) in enumerate(pairs):
                la, lb = lp[names[a]].iloc[j], lp[names[b]].iloc[j]
                if not (np.isfinite(la) and np.isfinite(lb)):
                    continue
                z = (la - coef[0] - coef[1] * lb) / sd
                new = state[k]
                if dead[k]:
                    continue
                if state[k] == 0 and abs(z) > z_in:
                    new = -1 if z > 0 else 1       # z>0: a 가 비싸다 -> a 공매도, b 매수
                elif state[k] != 0 and (z * state[k] >= 0 or abs(z) > z_stop):
                    new = 0
                    dead[k] = abs(z) > z_stop
                if j == end:
                    new = 0
                if new != state[k]:
                    state[k], changed = new, True
            if changed or j == i + 1:
                row = {}
                for k, (t, a, b, coef, sd) in enumerate(pairs):
                    if state[k]:
                        gross = 1.0 / n_pairs
                        wb = abs(coef[1]) / (1 + abs(coef[1]))
                        row[names[a]] = row.get(names[a], 0) + state[k] * gross * (1 - wb)
                        row[names[b]] = row.get(names[b], 0) - state[k] * gross * wb
                if row != prev_row:
                    rows[idx[j]] = row
                    prev_row = row
    return make_W(idx, list(big), rows)


# ================================================================ 전략 목록 (규칙·출처는 결과를 보기 전에 고정)

@dataclass
class Strat:
    key: str
    name: str                 # 쉬운 한글 이름
    group: str
    fn: Callable
    source: str
    pub_year: int
    universe: str = "etf"     # etf | stock
    note: str = ""
    benchmark: bool = False


def _doc(fn):
    return (fn.__doc__ or "").strip().split("\n")[0]


STRATS = [
    Strat("spy_bh", "SPY 사서 보유", "기준선", spy_buy_hold, "비교 기준선", 1993, benchmark=True),
    Strat("sixty_forty", "60/40 (주식 60·채권 40)", "기준선", sixty_forty, "고전적 배분 (Markowitz 1952 이후 통용)", 1952, benchmark=True),
    Strat("ew_universe", "종목 전체 같은 비중 (참고)", "기준선", ew_universe, "종목 횡단면 전략의 비교 기준선", 1993, "stock", benchmark=True),
    Strat("faber_10m", "10개월 이동평균 (Faber)", "추세 추종", faber_10m, "Faber (2007) A Quantitative Approach to Tactical Asset Allocation, J. Wealth Management", 2007),
    Strat("sma200", "200일 이동평균 (일 단위)", "추세 추종", sma200_daily, "Faber (2007) 의 일 단위 판; Siegel 'Stocks for the Long Run' 에도 소개", 2007),
    Strat("golden_cross", "50/200 골든크로스", "추세 추종", golden_cross, "Brock, Lakonishok & LeBaron (1992) 이동평균 규칙, J. Finance", 1992),
    Strat("tsmom_spy", "시계열 모멘텀 12개월 (SPY)", "추세 추종", tsmom_spy, "Moskowitz, Ooi & Pedersen (2012) Time Series Momentum, J. Financial Economics", 2012),
    Strat("tsmom_multi", "시계열 모멘텀 12개월 (7개 자산)", "추세 추종", tsmom_multi, "Moskowitz, Ooi & Pedersen (2012); 원문은 선물 58개·공매도·변동성 조정, 우리는 ETF 7개·매수/현금", 2012),
    Strat("donchian_20", "터틀 20/10 돌파", "추세 추종", donchian_20_10, "Donchian 채널; 터틀 시스템 1 (Faith, 'Way of the Turtle' 2007, 규칙은 1996 년경 공개)", 1996),
    Strat("donchian_55", "터틀 55/20 돌파", "추세 추종", donchian_55_20, "터틀 시스템 2", 1996),
    Strat("macd", "MACD 교차", "추세 추종", macd_cross, "Appel (1979) MACD, 12-26-9", 1979),
    Strat("gem", "듀얼 모멘텀 GEM", "모멘텀·자산배분", gem_dual_momentum, "Antonacci (2014) Dual Momentum Investing; 원문은 해외주식 ACWX, 우리는 EFA", 2014),
    Strat("adm", "가속 듀얼 모멘텀", "모멘텀·자산배분", accel_dual_momentum, "Engineered Portfolio (2018) Accelerating Dual Momentum (블로그); 원문 SCZ 대신 EFA", 2018),
    Strat("ivy5", "Faber 아이비 5", "모멘텀·자산배분", ivy5_gtaa, "Faber (2007/2009) The Ivy Portfolio; 5개 자산 10개월 평균", 2007),
    Strat("paa", "보호 자산배분 PAA (Keller)", "모멘텀·자산배분", keller_paa, "Keller & Keuning (2016) Protective Asset Allocation, SSRN 2759734", 2016),
    Strat("vaa", "경계 자산배분 VAA-G4 (Keller)", "모멘텀·자산배분", keller_vaa, "Keller & Keuning (2017) Vigilant Asset Allocation, SSRN 3002624", 2017),
    Strat("daa", "방어 자산배분 DAA-G12 (Keller)", "모멘텀·자산배분", keller_daa, "Keller & Keuning (2018) Defensive Asset Allocation, SSRN 3212862", 2018),
    Strat("mom12_1", "종목 12-1 모멘텀 상위 10%", "모멘텀·자산배분", stock_mom_12_1, "Jegadeesh & Titman (1993), J. Finance", 1993, "stock", "종목이 '지금까지 살아남은' 것들이라 실제보다 좋게 나옴 (생존 편향)"),
    Strat("rsi2", "코너스 RSI(2)", "평균 회귀", connors_rsi2, "Connors & Alvarez (2008) Short Term Trading Strategies That Work", 2008),
    Strat("bollinger", "볼린저 밴드 되돌림", "평균 회귀", bollinger_reversion, "Bollinger (2001) Bollinger on Bollinger Bands (20일, 2표준편차)", 2001),
    Strat("reversal_1w", "1주 패자 반전", "평균 회귀", weekly_loser_reversal, "Lehmann (1990) QJE; Jegadeesh (1990) J. Finance", 1990, "stock", "생존 편향 (망한 종목이 빠져 있음)"),
    Strat("vol_target", "변동성 목표 (연 10%)", "위험 기반", vol_target, "Moreira & Muir (2017) Volatility-Managed Portfolios, J. Finance (레버리지 없는 판)", 2017),
    Strat("risk_parity", "위험 균형 (레버리지 없음)", "위험 기반", risk_parity, "Qian (2005) Risk Parity Portfolios; Asness, Frazzini & Pedersen (2012)", 2005),
    Strat("all_weather", "올웨더", "위험 기반", all_weather, "Dalio 의 개념, Robbins (2014) Money: Master the Game 의 배분", 2014),
    Strat("permanent", "영구 포트폴리오", "위험 기반", permanent_portfolio, "Browne (1981) Fail-Safe Investing", 1981),
    Strat("golden_butterfly", "골든 버터플라이", "위험 기반", golden_butterfly, "Tyler (온라인, 2015년 무렵); 소형 가치주는 IWN", 2015),
    Strat("low_vol", "저변동성 하위 20%", "요인·재무", low_volatility, "Haugen & Heins (1975); Ang, Hodrick, Xing & Zhang (2006); Baker, Bradley & Wurgler (2011)", 2006, "stock", "생존 편향"),
    Strat("dogs", "다우의 개들", "요인·재무", dogs_of_the_dow, "O'Higgins (1991) Beating the Dow", 1991, "stock", "다우 구성원이 '현재 30개'라 생존 편향이 큼; 배당은 yfinance"),
    Strat("magic", "마법공식 (Greenblatt)", "요인·재무", magic_formula, "Greenblatt (2005) The Little Book That Beats the Market", 2005, "stock", "SEC 재무제표(2011~), 주가는 배당 반영 수정주가라 시가총액이 조금 낮게 잡힘, 생존 편향"),
    Strat("piotroski", "피오트로스키 F 점수", "요인·재무", piotroski_fscore, "Piotroski (2000) Value Investing: The Use of Historical Financial Statement Information, J. Accounting Research", 2000, "stock", "SEC 재무제표(2011~), 생존 편향"),
    Strat("sell_in_may", "5월에 팔고 떠나라", "달력", sell_in_may, "Bouman & Jacobsen (2002) The Halloween Indicator, AER", 2002),
    Strat("turn_of_month", "월말·월초 효과", "달력", turn_of_month, "Ariel (1987) J. Financial Economics; Lakonishok & Smidt (1988)", 1987),
    Strat("pre_holiday", "휴일 전 효과", "달력", pre_holiday, "Ariel (1990) J. Finance; Lakonishok & Smidt (1988)", 1990),
    Strat("vix_spike", "공포지수 급등 때 매수", "기타", vix_spike_buy, "Whaley (2000) The Investor Fear Gauge (통상적 활용: VIX 30 이상 매수, 20 미만 청산)", 2000),
    Strat("pairs", "짝매매 (공적분)", "기타", pairs_cointegration, "Gatev, Goetzmann & Rouwenhorst (2006) RFS; Vidyamurthy (2004)", 2006, "stock", "공매도 필요 — 개인 해외주식 계좌로는 어렵다. 공매도 비용 미반영"),
    Strat("pead", "실적 발표 후 drift", "기타", post_earnings_drift, "Bernard & Thomas (1989) J. Accounting Research", 1989, "stock", "우리가 모은 1,500여 종목, 2017년 이후 실적 자료"),
]
BY_KEY = {s.key: s for s in STRATS}

# 원문과 다르게 시험한 점 (정직하게 적어 둔다)
DEVIATIONS = {
    "tsmom_spy": "원문은 선물 58개를 공매도까지 하며 변동성에 맞춰 비중을 정한다. 여기서는 SPY 하나, 매수 또는 현금",
    "tsmom_multi": "원문과 달리 ETF 7개, 공매도·변동성 조정 없음, 같은 비중",
    "donchian_20": "터틀의 변동성(ATR) 기준 포지션 크기, 추가 매수, 직전 돌파가 이겼으면 건너뛰는 규칙은 넣지 않음. SPY 매수만",
    "donchian_55": "위와 같음",
    "gem": "원문의 해외주식 지수(ACWX) 대신 EFA, 미국 종합채권은 AGG (상장 전엔 뱅가드 펀드로 이음)",
    "adm": "원문의 SCZ(해외 소형주) 대신 EFA",
    "paa": "논문 규칙(a=2, 상위 6, 13개월 평균)을 우리가 이해한 대로 구현. 안전자산은 IEF(모멘텀이 − 이면 현금)",
    "vaa": "VAA-G4 (논문의 12개 자산 판이 아님)",
    "daa": "DAA-G12 를 우리가 이해한 대로 구현 (카나리아 EEM·AGG, 현금성 SHY·IEF·LQD)",
    "mom12_1": "종목은 오늘 기준 옛 S&P 1500 안팎 1,440개 (생존 편향), 매수만",
    "reversal_1w": "생존 편향, 매수만, 호가 차이·체결 어려움 미반영",
    "vol_target": "원문은 레버리지 허용·분산 기준. 여기서는 변동성 기준 비중, 최대 100%",
    "risk_parity": "레버리지 없는 판. 실제 위험 균형 펀드는 채권에 레버리지를 쓴다",
    "all_weather": "달리오의 실제 운용 방식(레버리지·선물)이 아니라 소개된 ETF 비중표",
    "golden_butterfly": "소형 가치주는 IWN (2000-07 이전은 IWM)",
    "low_vol": "생존 편향. 변동성은 지난 1년 일별 수익률 표준편차",
    "dogs": "다우 구성은 '현재' 30종목(과거 구성 자료는 무료로 구하지 못함). 배당은 yfinance (SEC 자료는 2011년부터라 짧음)",
    "magic": "SEC 재무제표 2011년~. 기업가치는 시가총액+부채−현금, 투하자본은 순운전자본+순고정자산. 시가총액은 배당 반영 주가로 계산해 조금 낮게 잡힘",
    "piotroski": "SEC 재무제표 2011년~. 원문은 F 8~9점, 여기서는 7점 이상(큰 종목만 보면 8~9점이 해마다 2~5개뿐). 자료가 없는 항목은 '통과 못함'",
    "sell_in_may": "11~4월 SPY, 5~10월 현금(국채)",
    "turn_of_month": "마지막 거래일 + 다음 달 첫 3거래일",
    "pre_holiday": "증시 휴일 바로 전 거래일 하루",
    "vix_spike": "30·20 기준은 통상적 활용에서 가져온 것, 시험 구간에서 바꾸지 않음",
    "pairs": "공매도 필요(개인 해외주식 계좌로는 어려움). 공매도 대여료·세금 미반영, 현금 이자는 전체 자금에 받는다고 가정. 후보는 오늘 시총 상위 150개",
    "pead": "예상 대비 실적 서프라이즈(%) 상위 10%(그때까지의 발표 기준), 우리가 모은 1,500여 종목·2017년 이후 발표만",
}
BY_KEY = {s.key: s for s in STRATS}
TRIALS = [s for s in STRATS if not s.benchmark]         # 다중비교 보정에 넣는 '시도한 전략' 수


def attach_fundamentals(D):
    """SEC·배당·실적 자료를 읽어 D.extra 에 넣는다 (없으면 해당 전략은 '시험 불가')."""
    ex = D.extra
    try:
        div = pickle.load(open(CACHE / "dow_dividends.pkl", "rb"))
        raw = pickle.load(open(CACHE / "dow_raw_close.pkl", "rb")).reindex(D.idx)
        ex["dow_div"], ex["dow_raw"] = div, raw
    except Exception:
        pass
    sec = fd.load_sec()
    if not sec.empty and (CACHE / "tickers.csv").exists():
        tk = pd.read_csv(CACHE / "tickers.csv")
        tk = tk[tk["ticker"].isin(D.sp.columns)].drop_duplicates("cik")
        ex["fund"] = fundamentals_panel(sec, dict(zip(tk["cik"].astype(int), tk["ticker"])))
    p = ROOT / "data" / "earnings_results.csv"
    if p.exists():
        e = pd.read_csv(p, encoding="utf-8-sig", parse_dates=["reaction_date"]).dropna(subset=["surprise_pct", "reaction_date"])
        ex["earnings"] = e[e["reaction_date"] <= D.idx[-1]]


# ================================================================ 지표

def yearly(net):
    return (1 + net).groupby(net.index.year).prod() - 1


def metrics(net, gross, turn, cash, start=None, end=None):
    """한 구간의 지표. net/gross/turn/cash: 일별 Series. 반환 dict (구간이 너무 짧으면 None)."""
    sl = slice(start, end)
    net, gross, turn, cash = net.loc[sl], gross.loc[sl], turn.loc[sl], cash.reindex(net.index).loc[sl]
    if len(net) < 60:
        return None
    years = (net.index[-1] - net.index[0]).days / 365.25
    yr = yearly(net)
    full = yr[net.groupby(net.index.year).size().reindex(yr.index) >= 240]
    worst = (full if len(full) else yr)
    after, final = ba.tax_after(yr)
    vol = float(net.std() * np.sqrt(DAYS))
    ex = net - cash
    eq = (1 + net).cumprod()
    cg = lambda r: float((1 + r).prod() ** (1 / years) - 1)
    out = {"시작": str(net.index[0].date()), "끝": str(net.index[-1].date()), "연수(년)": round(years, 2),
           "연수익률(비용 전)": cg(gross), "연수익률(비용 후)": cg(net),
           "연수익률(세금 후)": float((final / ba.START_KRW) ** (1 / years) - 1),
           "최대낙폭": float((eq / eq.cummax() - 1).min()), "변동성": vol,
           "샤프": float(ex.mean() * DAYS / vol) if vol > 0 else float("nan"),
           "최악의 해": {"연도": int(worst.idxmin()), "수익률": float(worst.min())},
           "연 회전율": float(turn.sum() / 2 / years)}
    out["특정 해"] = {str(y): float(yr[y]) for y in KEY_YEARS if y in full.index}
    out["2000~2002 누적"] = float((1 + net.loc["2000-01-01":"2002-12-31"]).prod() - 1) if net.index[0] <= pd.Timestamp("2000-03-31") and net.index[-1] > pd.Timestamp("2002-12-31") else None
    return out


def run_strategy(D, s, cache_dir=SIMS, fresh=False, log_path=None):
    """전략 하나를 돌려 일별 표를 캐시에 저장(이어 하기). 시험 불가면 None."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{s.key}.pkl"
    if path.exists() and not fresh:
        return pickle.load(open(path, "rb"))
    t0 = time.time()
    W = s.fn(D)
    if W is None or not np.isfinite(W.to_numpy(dtype="float64", na_value=np.nan)).any():
        log(f"{s.key}: 시험 불가 (자료 없음)", log_path)
        pickle.dump(None, open(path, "wb"))
        return None
    R = D.spR if s.universe == "stock" else D.R
    first = W.dropna(how="all").index[0]
    W = W.loc[first:]
    sim = simulate(W, R.loc[first:], D.cash.loc[first:])
    sim = sim.iloc[1:]                                     # 첫 판단일 자신은 수익 없음
    pickle.dump(sim, open(path, "wb"))
    log(f"{s.key}: {len(sim)}일, {first.date()}~, {time.time() - t0:.1f}초", log_path)
    return sim


# ================================================================ 통계 (여러 전략 중 우연히 좋아 보이는 것 가려내기)

def sharpe_pp(x):
    """기간당 샤프 (평균/표준편차)."""
    sd = np.std(x, ddof=1)
    return float(np.mean(x) / sd) if sd > 0 else float("nan")


def deflated_sharpe(x, n_trials, sr_var):
    """Bailey & López de Prado (2014) 디플레이티드 샤프: 시도한 전략이 n_trials 개일 때 가장 좋은 샤프가 우연일 확률을 보정한 '진짜 샤프가 0 보다 클 확률'.
    x: 한 전략의 (월간) 초과수익, sr_var: 시도한 전략들의 기간당 샤프 분산."""
    x = np.asarray(x, float)
    T = len(x)
    sr = sharpe_pp(x)
    if T < 24 or not np.isfinite(sr) or n_trials < 2 or not sr_var > 0:
        return float("nan")
    z = (x - x.mean()) / x.std(ddof=1)
    skew, kurt = float(np.mean(z ** 3)), float(np.mean(z ** 4))
    nd, g = NormalDist(), 0.5772156649
    sr0 = math.sqrt(sr_var) * ((1 - g) * nd.inv_cdf(1 - 1 / n_trials) + g * nd.inv_cdf(1 - 1 / (n_trials * math.e)))
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return float(nd.cdf((sr - sr0) * math.sqrt(T - 1) / denom))


def stationary_bootstrap_idx(T, B, mean_block, rng):
    """Politis-Romano 정상 부트스트랩 색인 (B x T)."""
    p = 1.0 / mean_block
    idx = np.empty((B, T), dtype=np.int64)
    idx[:, 0] = rng.integers(0, T, B)
    jump = rng.random((B, T)) < p
    new = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(jump[:, t], new[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def bootstrap_vs_benchmark(M, bench, B=BOOT, block=BLOCK, seed=SEED):
    """M: 전략별 일별 (비용 후) 초과수익(현금 대비) 표 (날짜 x 전략), bench: 같은 기간 기준선(SPY) 초과수익.
    샤프 차이와 연 초과수익에 대해 (1) 전략별 한쪽 p 값 (귀무: 기준선보다 나을 게 없다), (2) 홀름 보정 p, (3) White 의 Reality Check
    (전략 전체 중 가장 좋은 것이 우연히 이만큼 나올 확률)을 낸다."""
    X = np.column_stack([M.to_numpy(float), np.asarray(bench, float)])
    T, K = X.shape[0], X.shape[1] - 1
    rng = np.random.default_rng(seed)
    idx = stationary_bootstrap_idx(T, B, block, rng)

    def stats(Z):
        mu, sd = Z.mean(axis=0), Z.std(axis=0, ddof=1)
        return mu * DAYS, mu / sd * np.sqrt(DAYS)

    ex0, sr0 = stats(X)
    d_ex, d_sr = ex0[:K] - ex0[K], sr0[:K] - sr0[K]
    b_ex, b_sr = np.empty((B, K)), np.empty((B, K))
    for b in range(B):
        e, s = stats(X[idx[b]])
        b_ex[b], b_sr[b] = e[:K] - e[K], s[:K] - s[K]
    out = {}
    for name, d, bd in (("샤프차이", d_sr, b_sr), ("초과수익", d_ex, b_ex)):
        c = bd - d                                          # 귀무(차이=0) 아래로 가운데 맞춤
        p = (c >= d).mean(axis=0)
        mx = c.max(axis=1)
        rc = float((mx >= d.max()).mean())
        order = np.argsort(p)
        holm = np.empty(K)
        run = 0.0
        for rank, i in enumerate(order):
            run = max(run, min(1.0, p[i] * (K - rank)))
            holm[i] = run
        out[name] = {"차이": d, "p": p, "holm": holm, "reality_check_p": rc}
    return out


# ================================================================ 전체 실행

def run_b50(log_path=None):
    """참고: PR #10 의 B50 (SPY 절반 현금 스위치) 과 그 기준선 A 를 같은 비용으로. 주간·2005~. 실패하면 None."""
    try:
        daily, macro = ba.load_inputs()
        daily = daily.loc["1999-01-01":]
        cw, ex, last_day, exec_day = ba.week_tables(daily[["SPY"]])
        spy_w = cw["SPY"]
        import drop_model as dm
        mk = dm.market_features(daily["SPY"], daily["^VIX"], macro["credit"].dropna()).reindex(cw.index)
        ym = ba.tail_flag(spy_w.to_frame("SPY"), ba.H, ba.MKT_CUT)["SPY"].to_numpy(float)
        pm, thr = ba.walk_forward_market(mk, ym)
        R = ex["SPY"].shift(-1) / ex["SPY"] - 1
        irx = macro["irx"].ffill().reindex(daily.index, method="ffill")
        days = (exec_day.shift(-1) - exec_day).dt.days
        ld = last_day.dropna()
        cash = pd.Series(irx.reindex(ld.to_numpy()).to_numpy() / 100 * days.reindex(ld.index).to_numpy() / 365, index=ld.index).reindex(cw.index)
        valid = cw.index[(cw.index >= pd.Timestamp("2005-01-01")) & R.notna().to_numpy() & cash.notna().to_numpy()]
        two = pd.DataFrame({"SPY": R.loc[valid], "CASH": cash.loc[valid]})
        res = {}
        for name in ("A", "B50"):
            Wm = pd.DataFrame(0.0, index=valid, columns=["SPY", "CASH"])
            for t in valid:
                s, c = (1.0, 0.0) if name == "A" else ba.market_weights("B50", pm.get(t, np.nan), thr.get(t.year))
                Wm.loc[t] = [s, c]
            res[name] = ba.summarize(ba.simulate(Wm, two, cash.loc[valid], cash_col="CASH"), cash.loc[valid])
        return res
    except Exception as e:                                        # noqa: BLE001
        log(f"B50 참고 계산 실패: {type(e).__name__}: {e}", log_path)
        return None


def relative_to(net, ref, cash, start):
    """같은 기간 기준선 대비 연 수익 차이와 샤프 차이 (비용 후)."""
    a, b = net.loc[start:], ref.reindex(net.index).loc[start:]
    ok = a.notna() & b.notna()
    a, b = a[ok], b[ok]
    if len(a) < 250:
        return None
    c = cash.reindex(a.index)
    sh = lambda x: float((x - c).mean() * DAYS / (x.std() * np.sqrt(DAYS)))
    cg = lambda x: float((1 + x).prod() ** (DAYS / len(x)) - 1)
    return {"구간": f"{a.index[0].date()}~", "연수익률 차이": cg(a) - cg(b), "샤프 차이": sh(a) - sh(b)}


BASE_KEYS = {"SPY": "spy_bh", "60/40": "sixty_forty"}


def baseline_block(start, base, cash):
    """같은 시작일부터의 SPY·60/40 핵심 지표 (비교용)."""
    out = {}
    for name, k in BASE_KEYS.items():
        sim = base.get(k)
        m = metrics(sim["net"], sim["gross"], sim["turnover"], cash, start) if sim is not None else None
        out[name] = m and {x: m[x] for x in ("연수익률(비용 후)", "연수익률(세금 후)", "최대낙폭", "변동성", "샤프")}
    return out


def strategy_report(s, sim, D, ew=None, base=None):
    """전략 하나의 지표 모음 (전체 / 긴 공통 구간 / 짧은 공통 구간 / 발표 후)."""
    net, gross, turn = sim["net"], sim["gross"], sim["turnover"]
    cash = D.cash
    rep = {"key": s.key, "이름": s.name, "묶음": s.group, "출처": s.source, "발표 연도": s.pub_year, "한 줄": _doc(s.fn), "주의": s.note,
           "시작": str(net.index[0].date()), "끝": str(net.index[-1].date()),
           "전체": metrics(net, gross, turn, cash)}
    rep["공통A(2002~)"] = metrics(net, gross, turn, cash, COMMON_A) if net.index[0] <= pd.Timestamp(COMMON_A) else None
    rep["공통B(2017~)"] = metrics(net, gross, turn, cash, COMMON_B) if net.index[0] <= pd.Timestamp(COMMON_B) else None
    if s.universe == "stock" and ew is not None and s.key != "ew_universe":
        rep["같은 종목 전체 대비(공통 구간)"] = relative_to(net, ew["net"], cash, COMMON_B if net.index[0] > pd.Timestamp(COMMON_A) else COMMON_A)
    post = f"{s.pub_year + 1}-01-01"
    if net.index[0] >= pd.Timestamp(post):
        rep["발표 후"] = dict(rep["전체"] or {}, 비고="표본 전체가 발표 뒤")
    else:
        rep["발표 후"] = metrics(net, gross, turn, cash, post)
        if rep["발표 후"]:
            rep["발표 후"]["비고"] = f"{s.pub_year + 1}년부터"
    if base:
        t0 = net.index[0]
        post_start = max(t0, pd.Timestamp(post))
        rep["기준선(같은 구간)"] = {"전체": baseline_block(t0, base, cash), "공통A": baseline_block(COMMON_A, base, cash),
                              "공통B": baseline_block(COMMON_B, base, cash), "발표 후": baseline_block(post_start, base, cash)}
    return rep


def pool_stats(sims, D, start, label, n_trials):
    """start 이후 구간을 모두 가진 전략들에 대해 SPY 대비 부트스트랩·디플레이티드 샤프·Reality Check."""
    keys = [k for k, v in sims.items() if v is not None and v.index[0] <= pd.Timestamp(start) and not BY_KEY[k].benchmark]
    if "spy_bh" not in sims or not keys:
        return {}
    net = pd.DataFrame({k: sims[k]["net"] for k in keys + ["spy_bh"]}).loc[start:].dropna()
    ex = net.sub(D.cash.reindex(net.index), axis=0)
    boot = bootstrap_vs_benchmark(ex[keys], ex["spy_bh"])
    mon = ex.add(1).resample("ME").prod() - 1
    srs = {k: sharpe_pp(mon[k].to_numpy()) for k in keys}
    var = float(np.nanvar(list(srs.values()), ddof=1))
    res = {"구간": f"{start}~{net.index[-1].date()}", "일 수": len(net), "시도한 전략 수": n_trials, "전략 간 월 샤프 분산": var,
           "Reality Check p (샤프 차이)": boot["샤프차이"]["reality_check_p"], "Reality Check p (초과수익)": boot["초과수익"]["reality_check_p"],
           "전략": {}}
    for i, k in enumerate(keys):
        res["전략"][k] = {"샤프": float((ex[k].mean() * DAYS) / (ex[k].std() * np.sqrt(DAYS))),
                        "SPY 와 샤프 차이": float(boot["샤프차이"]["차이"][i]), "p(샤프 차이)": float(boot["샤프차이"]["p"][i]),
                        "홀름 보정 p(샤프 차이)": float(boot["샤프차이"]["holm"][i]),
                        "SPY 와 연 초과수익 차이": float(boot["초과수익"]["차이"][i]), "p(초과수익)": float(boot["초과수익"]["p"][i]),
                        "홀름 보정 p(초과수익)": float(boot["초과수익"]["holm"][i]),
                        "디플레이티드 샤프(진짜 샤프>0 확률)": deflated_sharpe(mon[k].to_numpy(), n_trials, var)}
    res["SPY 샤프"] = float((ex["spy_bh"].mean() * DAYS) / (ex["spy_bh"].std() * np.sqrt(DAYS)))
    res["SPY 디플레이티드 샤프(같은 기준)"] = deflated_sharpe(mon["spy_bh"].to_numpy(), n_trials, var)
    return res


def ranking(reports, st, window_key):
    """공통 구간 순위 (비용 후 샤프 순). 우연 보정 지표를 붙인다. 기준선(SPY·60/40)도 같이 보인다."""
    rows = []
    for k, v in (st.get("전략") or {}).items():
        r, m = reports[k], reports[k][window_key]
        rows.append({"key": k, "이름": r["이름"], "묶음": r["묶음"], "연수익률(비용 후)": m["연수익률(비용 후)"], "연수익률(세금 후)": m["연수익률(세금 후)"],
                     "최대낙폭": m["최대낙폭"], "샤프": m["샤프"], "연 회전율": m["연 회전율"], "SPY 와 샤프 차이": v["SPY 와 샤프 차이"],
                     "p(샤프 차이)": v["p(샤프 차이)"], "홀름 보정 p(샤프 차이)": v["홀름 보정 p(샤프 차이)"], "p(초과수익)": v["p(초과수익)"],
                     "홀름 보정 p(초과수익)": v["홀름 보정 p(초과수익)"], "디플레이티드 샤프": v["디플레이티드 샤프(진짜 샤프>0 확률)"],
                     "발표 후 샤프": (r["발표 후"] or {}).get("샤프"), "발표 후 연수익률(비용 후)": (r["발표 후"] or {}).get("연수익률(비용 후)")})
    rows.sort(key=lambda x: -x["샤프"])
    base = next(iter(reports.values()))["기준선(같은 구간)"]["공통A" if window_key.startswith("공통A") else "공통B"] if reports else {}
    return {"기준선": base, "전략": rows}


def clean(o):
    """NaN/무한대 -> None, numpy 숫자 -> 파이썬 숫자 (JSON 으로 저장할 수 있게)."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def run(out_path, log_path=None, fresh=False):
    D = load_data()
    attach_fundamentals(D)
    log(f"자료: ETF·지수 {D.R.shape[1]}개 {D.idx[0].date()}~{D.idx[-1].date()}, 종목 {D.sp.shape[1]}개 (옛 {len(D.old)}개)", log_path)
    sims, reports, untested = {}, {}, {}
    for s in STRATS:
        try:
            sim = run_strategy(D, s, fresh=fresh, log_path=log_path)
        except Exception as e:                                    # noqa: BLE001
            log(f"{s.key}: 오류 {type(e).__name__}: {e}", log_path)
            sim = None
            untested[s.key] = f"오류: {type(e).__name__}: {e}"
        sims[s.key] = sim
        if sim is None:
            untested.setdefault(s.key, "필요한 자료가 없어 시험하지 못함")
    for s in STRATS:                                              # 기준선(SPY·60/40·종목 전체)이 다 돌아간 뒤에 보고서를 만든다
        if sims.get(s.key) is not None:
            reports[s.key] = strategy_report(s, sims[s.key], D, sims.get("ew_universe"), sims)
    n = len(TRIALS)
    stats = {"긴 공통 구간": pool_stats(sims, D, COMMON_A, "A", n), "짧은 공통 구간": pool_stats(sims, D, COMMON_B, "B", n)}
    rank = {"긴 공통 구간": ranking(reports, stats["긴 공통 구간"], "공통A(2002~)"), "짧은 공통 구간": ranking(reports, stats["짧은 공통 구간"], "공통B(2017~)")}
    out = {"가정": {"비용(한쪽)": COST, "시작 자금(원)": ba.START_KRW, "양도세": ba.TAX_RATE, "공제(원/년)": ba.TAX_FREE_KRW,
                  "판단·거래": "그날 종가로 판단, 다음 거래일 종가에 거래", "레버리지": "없음 (비중 합 ≤ 1), 공매도는 짝매매만",
                  "긴 공통 구간": COMMON_A, "짧은 공통 구간": COMMON_B, "부트스트랩": f"정상 부트스트랩 {BOOT}회, 평균 블록 {BLOCK}거래일",
                  "세금 근사": "해마다 연 수익에서 250만 원 공제 후 22% 를 연말에 낸다고 가정 (backtest_algo.tax_after 와 같다)"},
           "대용 자료": {a: v[2] for a, v in fd.ASSETS.items()},
           "원문과 다른 점": DEVIATIONS, "순위": rank, "전략": reports, "시험 못한 전략": untested, "통계": stats,
           "참고(PR #10, 주간, 2005~)": run_b50(log_path),
           "생존 편향": "종목 전략(12-1 모멘텀, 저변동성, 1주 반전, 마법공식, F 점수, 짝매매, 실적 drift)은 '오늘 시가총액 3억 달러 이상'으로 살아남은 종목만 쓴다. 망하거나 상장폐지된 종목이 빠져 수익이 실제보다 좋게 나온다. 다우의 개들은 '현재' 다우 30종목."}
    Path(out_path).write_text(json.dumps(clean(out), ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    log(f"저장: {out_path}", log_path)
    return out


NL = chr(10)


def render_tables(r):
    """results_famous.json(dict) -> 문서에 붙일 마크다운 표 모음 {이름: 문자열}."""
    pc = lambda x, d=1: "—" if x is None else f"{x * 100:.{d}f}%"
    f2 = lambda x: "—" if x is None else f"{x:.2f}"
    out = {}
    for tag, wk, bk in (("A", "긴 공통 구간", "공통A"), ("B", "짧은 공통 구간", "공통B")):
        rk = r["순위"][wk]
        lines = ["| 순위 | 전략 | 연수익(비용 후) | 연수익(세금 후) | 최대 낙폭 | 샤프 | 연 회전율 | SPY 대비 샤프 차이 | p 값 | 보정 p 값 | 우연 아닐 확률 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, b in rk["기준선"].items():
            if b:
                lines.append(f"| 기준 | **{name} 보유** | {pc(b['연수익률(비용 후)'])} | {pc(b['연수익률(세금 후)'])} | {pc(b['최대낙폭'], 0)} | {f2(b['샤프'])} | — | — | — | — | — |")
        for i, x in enumerate(rk["전략"], 1):
            lines.append(f"| {i} | {x['이름']} | {pc(x['연수익률(비용 후)'])} | {pc(x['연수익률(세금 후)'])} | {pc(x['최대낙폭'], 0)} | {f2(x['샤프'])} | {x['연 회전율']:.1f} | {x['SPY 와 샤프 차이']:+.2f} | {x['p(샤프 차이)']:.2f} | {x['홀름 보정 p(샤프 차이)']:.2f} | {pc(x['디플레이티드 샤프'], 0)} |")
        out[f"순위{tag}"] = NL.join(lines)
    lines = ["| 전략 | 시작 | 비용 전 | 비용 후 | 세금 후 | 변동성 | 최악의 해 | 2000~02 | 2008 | 2020 | 2022 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["전략"].items():
        m = v["전체"]
        ky = m["특정 해"]
        lines.append(f"| {v['이름']} | {v['시작'][:7]} | {pc(m['연수익률(비용 전)'])} | {pc(m['연수익률(비용 후)'])} | {pc(m['연수익률(세금 후)'])} | {pc(m['변동성'], 0)} | "
                     f"{m['최악의 해']['연도']} {pc(m['최악의 해']['수익률'], 0)} | {pc(m['2000~2002 누적'], 0)} | {pc(ky.get('2008'), 0)} | {pc(ky.get('2020'), 0)} | {pc(ky.get('2022'), 0)} |")
    out["상세"] = NL.join(lines)
    lines = ["| 전략 | 발표 | 발표 후 구간 | 연수익(비용 후) | 샤프 | 같은 구간 SPY 샤프 | 전체 기간 샤프 |", "|---|---|---|---|---|---|---|"]
    for k, v in r["전략"].items():
        if BY_KEY[k].benchmark:
            continue
        p = v["발표 후"]
        if not p:
            continue
        lines.append(f"| {v['이름']} | {v['발표 연도']} | {p['시작'][:4]}~ ({p['연수(년)']:.0f}년){' *' if '전체' in p.get('비고', '') else ''} | {pc(p['연수익률(비용 후)'])} | {f2(p['샤프'])} | {f2(v['기준선(같은 구간)']['발표 후']['SPY']['샤프'])} | {f2(v['전체']['샤프'])} |")
    out["발표후"] = NL.join(lines)
    return out


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:                                             # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_famous.json"))
    ap.add_argument("--log", default=str(CACHE / "famous.log"))
    ap.add_argument("--fresh", action="store_true", help="캐시된 일별 결과를 무시하고 다시 계산")
    ap.add_argument("--tables", action="store_true", help="계산 없이 results JSON 에서 문서용 마크다운 표만 출력")
    a = ap.parse_args()
    if a.tables:
        for name, t in render_tables(json.loads(Path(a.out).read_text(encoding="utf-8"))).items():
            print(f"{NL}### {name}{NL}{t}")
    else:
        run(a.out, a.log, a.fresh)
