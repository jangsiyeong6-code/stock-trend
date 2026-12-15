"""전략 연구실 — 장기 개인 투자자용 '위험 대비 성과가 좋은 포트폴리오 규칙'을 스스로 점검하며 발전시키는 틀.

실제 주문·증권사·거래소 연결, API 키 없음. 과거 가격으로 '그 규칙을 따랐다면'만 계산한다.

핵심 약속 (과적합을 막는 장치)
  - 마지막 3년(2024-01 ~ 최신)은 '봉인'. 개발 구간(2005-01 ~ 2023-12)에서만 만지고, 봉인 구간은 holdout_report() 로 단 한 번만 열 수 있다
    (research/holdout_lock.json 이 있으면 다시 열기를 거부한다).
  - 개발 구간 안에서는 걸어가며 검증(walk-forward)만 쓴다: 시장 위험 확률은 해마다 그 해 이전 자료로만 다시 맞추고(backtest_algo),
    '여러 후보 중 고르기'는 walk_forward_pick() 처럼 그때까지의 자료로만 고른 뒤 다음 해 성과를 이어 붙여 본다.
  - 시도한 변형은 전부 Lab.register() 로 센다 (lab_log.json). 디플레이티드 샤프·부트스트랩은 이 개수로 보정한다.
  - 비용: 한쪽 0.15% (거래액 기준). 세금은 거래로 실현된 이익만 따로 추적해 계산한다(해외 직접투자 22%·연 250만 원 공제, 국내 상장 ETF 15.4%).

사용:
    python research/strategy_lab.py --round 1 --log research/cache/lab.log     # 라운드 하나 (lab_rounds.py 에 정의)
    python research/strategy_lab.py --holdout                                  # 마지막에 단 한 번
"""
import argparse
import hashlib
import json
import math
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import backtest_algo as ba  # noqa: E402
import backtest_famous as bf  # noqa: E402
import drop_model as dm  # noqa: E402

CACHE = HERE / "cache"
SIMS = CACHE / "lab_sims"
LOG_PATH = HERE / "lab_log.json"
RESULTS_PATH = HERE / "results_lab.json"
LOCK_PATH = HERE / "holdout_lock.json"
DEV_START, DEV_END = "2005-01-03", "2023-12-31"
HOLD_START = "2024-01-01"
COST = 0.0015
ENGINE_VERSION = 4               # 계산 방식이 바뀌면 올려서 옛 캐시를 버린다
DAYS = 252
START_KRW, FREE_KRW = 100_000_000, 2_500_000
TAX_OVERSEAS, TAX_KR_ETF = 0.22, 0.154
KR_ETF_EXTRA_FEE = 0.003            # 국내 상장 해외 ETF 는 보수가 조금 더 비싸다고 보고 연 0.3% 를 더 뺀다 (가정)
FOLDS = [("2005-01-03", "2009-12-31"), ("2010-01-01", "2014-12-31"), ("2015-01-01", "2019-12-31"), ("2020-01-01", "2023-12-31")]
EQUITY_LIKE = ["SPY", "QQQ", "IWM", "IWN", "EFA", "VGK", "EWJ", "EEM", "VNQ", "HYG", "EWG", "EWU", "EWY", "EWA", "EWC", "EWQ", "EWH"]
# 신선한 시장 (라운드 11 전에, 결과를 보기 전에 고정; research/fresh_lock.json): 지금까지 규칙 선택에 쓰지 않은 나라 주식 ETF.
# 같은 규칙에서 '미국 주식(SPY)'만 이 시장으로 바꾸고 나머지(장기채·중기채·금·코인)는 그대로 둔다 (달러 기준).
FRESH_MARKETS = ["EWJ", "EWG", "EWU", "EWY", "EWA", "EWC", "EWQ", "EWH"]
FRESH_LOCK = HERE / "fresh_lock.json"
SECTORS = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB"]


def log(msg, path=None):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ================================================================ 자료

def load_lab_data():
    """famous 자료(ETF + 대용 이어붙이기) + 코인·섹터·신용 스프레드. 날짜는 SPY 거래일 기준. 반환: (Data, credit Series)."""
    D = bf.load_data(with_stocks=False)
    ex = pickle.load(open(CACHE / "lab_extras.pkl", "rb"))
    close = ex["close"].reindex(D.idx).ffill(limit=5)
    for a in ["BTC-USD", "ETH-USD"] + SECTORS + ["MTUM", "USMV", "QUAL", "IEI", "VTV", "EWY"]:
        if a in close:
            name = a.replace("-USD", "")
            r = close[a].pct_change(fill_method=None)
            D.R[name] = r.where(r.abs() < 0.6)
    fp = CACHE / "lab_fresh.pkl"
    if fp.exists():                                   # 새 시장·원화·국내 ETF 자료 (2라운드 11~)
        fr = pickle.load(open(fp, "rb"))
        fr = fr.reindex(D.idx.union(fr.index)).ffill(limit=5).reindex(D.idx)
        for a in FRESH_MARKETS + ["EWT", "EWZ", "EWS", "TIP"]:
            if a in fr:
                r = fr[a].pct_change(fill_method=None)
                D.R[a] = r.where(r.abs() < 0.5)
        D.extra["fx"] = fr["KRW=X"]
        D.extra["kr"] = fr[[c for c in fr.columns if c.endswith(".KS")]]
    D.px = (1 + D.R.fillna(0.0)).cumprod().where(D.R.ffill().notna())
    return D, ex["credit"]


def cut(D, end):
    """end 까지만 보이는 자료 (봉인 장치: 개발 때는 항상 DEV_END 로 자른 자료만 쓴다)."""
    e = pd.Timestamp(end)
    extra = {k: (v.loc[:e] if hasattr(v, "loc") else v) for k, v in D.extra.items()}
    return replace(D, px=D.px.loc[:e], R=D.R.loc[:e], cash=D.cash.loc[:e], ohlc=D.ohlc.loc[:e], vix=D.vix.loc[:e], extra=extra)


# ================================================================ 신호

def week_last_days(idx):
    s = pd.Series(idx, index=idx)
    return s.groupby(idx.to_period("W-SAT")).max().to_numpy()


def b50_flag(D, credit):
    """B50 시장 위험 신호 (PR #10): 주간 판단. '4주 안에 시장이 6% 넘게 빠질 확률'이 그 해 기준값 이상이면 True.
    해마다 그 해 이전에 결과가 끝난 주로만 모델을 다시 맞춘다. 판단일(주 마지막 거래일) 종가로 알 수 있는 값이며 일별로 이어 붙인다."""
    spy = D.px["SPY"].dropna()
    mk = dm.market_features(spy, D.vix.reindex(spy.index).ffill(), credit.dropna())
    wk = mk.index
    ym = ba.tail_flag(dm.weekly_close(spy).to_frame("SPY"), ba.H, ba.MKT_CUT)["SPY"].reindex(wk).to_numpy(float)
    pm, thr = ba.walk_forward_market(mk, ym, last_year=D.idx[-1].year)
    high = pd.Series([bool(np.isfinite(p) and thr.get(t.year) is not None and p >= thr[t.year]) for t, p in pm.items()], index=wk)
    days = week_last_days(spy.index)
    # 주 시작(일요일) 라벨 -> 그 주 마지막 거래일
    lab = pd.Series(days, index=pd.DatetimeIndex([p.start_time for p in sorted(set(spy.index.to_period("W-SAT")))]))
    flag = pd.Series(np.nan, index=D.idx)
    for t, h in high.items():
        d = lab.get(t)
        if d is not None and d in flag.index:
            flag.loc[d] = float(h)
    return flag.ffill().fillna(0.0).astype(bool), pm


def trend_flags(px, months=10):
    """월말 종가가 최근 `months` 개월 평균 위인가 (일별로 이어 붙임, 계산 전은 False)."""
    me = px.index[bf.month_end_mask(px.index)]
    mp = px.loc[me]
    on = (mp > mp.rolling(months, min_periods=months).mean())
    return on.reindex(px.index).ffill().fillna(False).astype(bool)


def trend_flags_daily(px, days=200):
    on = px > px.rolling(days, min_periods=days).mean()
    return on.fillna(False)


# ================================================================ 규칙 -> 목표 비중

def rotation_W(D, cfg):
    """모멘텀 갈아타기 (월말): 후보 중 (최근 lb 개월 수익 − 최근 skip 개월 수익) 상위 top 개를 같은 비중으로. abs=True 면 수익이 현금(단기국채)보다 낮은 후보는 빼고 그 몫은 현금.
    cfg: {"universe":[...], "top":k, "lb":12, "skip":1, "abs":True}"""
    u = cfg["universe"]
    mp = bf.month_prices(D, u)
    cm = bf.cash_month_index(D)
    lb, sk = cfg.get("lb", 12), cfg.get("skip", 1)
    sc = mp.shift(sk) / mp.shift(lb) - 1 if sk else mp / mp.shift(lb) - 1
    cash_r = cm.shift(sk) / cm.shift(lb) - 1 if sk else cm / cm.shift(lb) - 1
    rows = {}
    for t in mp.index:
        r = sc.loc[t]
        if not r.notna().all():
            continue
        pick = list(r.sort_values(ascending=False).index[:cfg["top"]])
        if cfg.get("abs", True):
            pick = [a for a in pick if r[a] > cash_r.loc[t]]
        rows[t] = {a: 1.0 / cfg["top"] for a in pick}
    return bf.make_W(D.idx, u, rows)


def invvol_W(D, cfg, swap=None):
    """같은 위험 비중 (역변동성): 월말, 후보 자산을 최근 lb 일 변동성의 역수 비중으로 (레버리지 없음, 합 1). cfg: {"assets":[...], "lb":126}"""
    cols = [(swap or {}).get(a, a) for a in cfg["assets"]]
    vol = D.R[cols].rolling(cfg.get("lb", 126), min_periods=cfg.get("lb", 126)).std()
    rows = {}
    for t in D.idx[bf.month_end_mask(D.idx)]:
        v = vol.loc[t]
        if v.notna().all() and (v > 0).all():
            inv = 1 / v
            rows[t] = (inv / inv.sum()).to_dict()
    return bf.make_W(D.idx, cols, rows)


def _norm(spec):
    s = {"base": None, "trend": None, "b50": None, "vt": None, "crypto": None, "rebal": "M", "dec": "M", "band": 0.0,
         "ensemble": None, "swap": None}
    s.update(spec)
    return s


def spec_key(spec):
    return hashlib.sha1(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:12]


def n_params(spec):
    """복잡도 벌점용 '조절 가능한 숫자' 개수: 규칙 각 부품이 갖는 값의 수."""
    s = _norm(spec)
    if s["ensemble"]:
        return sum(n_params(e) for e in s["ensemble"]) + len(s["ensemble"]) - 1
    n = 0
    if isinstance(s["base"], dict) and "invvol" in s["base"]:
        n += 1                                   # 변동성 되돌아보는 기간
    elif isinstance(s["base"], dict) and "rot" in s["base"]:
        n += 3                                   # 갈아타기: 후보 묶음, 상위 개수, 되돌아보는 기간
    elif isinstance(s["base"], str):
        n += 2                                   # PAA: 보호 수준, 상위 개수
    elif s["base"]:
        n += max(0, len(s["base"]) - 1)
    for k, c in (("trend", 1), ("b50", 1), ("vt", 2), ("crypto", 2)):
        if s[k]:
            n += c
    if s["band"]:
        n += 1
    if s["rebal"] != "M":
        n += 1
    return n


def _swap(w, swap):
    if not swap:
        return w
    out = {}
    for a, v in w.items():
        b = swap.get(a, a)
        out[b] = out.get(b, 0.0) + v
    return out


def build_W(D, spec, credit=None, flag_cache=None, start=DEV_START):
    """규칙 하나 -> 목표 비중 표 (판단일 행만 값). 판단일 = 월말(또는 주말) + 시험 첫날."""
    s = _norm(spec)
    if s["crypto"]:
        s["rebal"] = "M"             # 코인 칸은 '전체의 w%' 로 정의: 오른 만큼 매달 도로 줄인다 (안 그러면 한 번 크게 오른 코인이 포트폴리오를 지배한다)
    if s["ensemble"]:
        Ws = [build_W(D, dict(e, dec="M", rebal="M", swap=s["swap"]), credit, flag_cache, start) for e in s["ensemble"]]
        cols = sorted(set().union(*[w.columns for w in Ws]))
        idx = Ws[0].index
        acc = np.zeros((len(idx), len(cols)))
        have = np.zeros(len(idx), bool)
        for w in Ws:
            w = w.reindex(columns=cols)
            h = w.notna().any(axis=1).to_numpy()
            acc += np.nan_to_num(w.to_numpy(float))
            have |= h
        acc /= len(Ws)
        out = pd.DataFrame(np.where(have[:, None], acc, np.nan), index=idx, columns=cols)
        return out
    idx = D.idx
    me = bf.month_end_mask(idx)
    we = bf.week_end_mask(idx)
    dec_mask = we if s["dec"] == "W" else me
    t0 = idx[idx >= pd.Timestamp(start)][0]
    dates = [t for t, m in zip(idx, dec_mask) if m and t >= t0]
    if not dates or dates[0] != t0:
        dates = [t0] + dates
    R = D.R
    # 기본 비중
    dyn_rows = None
    if isinstance(s["base"], dict) and "invvol" in s["base"]:
        Wd = invvol_W(D, s["base"]["invvol"], s["swap"])
        dyn_rows = Wd.dropna(how="all")
        base_cols = list(Wd.columns)
    elif isinstance(s["base"], dict) and "rot" in s["base"]:
        Wd = rotation_W(D, s["base"]["rot"])
        dyn_rows = Wd.dropna(how="all")
        base_cols = list(Wd.columns)
    elif isinstance(s["base"], str):
        Wd = bf.keller_paa(D)
        dyn_rows = Wd.dropna(how="all")
        base_cols = list(Wd.columns)
    else:
        base_cols = list(_swap(s["base"], s["swap"]))
    cols = list(base_cols)
    if s["crypto"]:
        cols = cols + [s["crypto"].get("asset", "BTC")]
    cols = sorted(set(cols), key=cols.index)
    tf = None
    tcols = base_cols
    if s["trend"]:
        tcols = [(s["swap"] or {}).get(c, c) for c in (s["trend"].get("assets") or base_cols)]
        tcols = [c for c in tcols if c in base_cols]
        tf = trend_flags(D.px[tcols], s["trend"]["months"]) if s["trend"].get("kind", "M") == "M" else trend_flags_daily(D.px[tcols], s["trend"]["days"])
    b50 = None
    if s["b50"]:
        b50 = flag_cache if flag_cache is not None else b50_flag(D, credit)[0]
    cf = None
    if s["crypto"]:
        asset = s["crypto"].get("asset", "BTC")
        cf = trend_flags(D.px[[asset]], s["crypto"]["months"])[asset] if s["crypto"].get("months", 10) else D.px[asset].notna()
        if s["crypto"].get("confirm", 1) > 1:                       # 신호가 켜지려면 월말 n번 연속 위여야 함 (잦은 켜짐·꺼짐 줄이기), 꺼지는 건 바로
            me_i = D.idx[bf.month_end_mask(D.idx)]
            m = cf.loc[me_i].astype(int)
            conf = m.rolling(s["crypto"]["confirm"]).min().fillna(0).astype(bool) & m.astype(bool)
            cf = (conf.reindex(D.idx).ffill().fillna(False)).astype(bool)
    rows, prev_state = {}, None
    ok_static = None
    if dyn_rows is None:
        ok = R[base_cols].notna().all(axis=1)
        ok_static = ok
    last_year_emit = None
    for t in dates:
        if dyn_rows is not None:
            prior = dyn_rows.loc[:t]
            if not len(prior):
                continue
            w = {a: float(v) for a, v in prior.iloc[-1].items() if v and v > 0}
        else:
            if not ok_static.loc[t]:
                continue
            w = dict(_swap(s["base"], s["swap"]))
        state = []
        if tf is not None:
            for a in list(w):
                if a in tf.columns and not tf.loc[t, a]:
                    w.pop(a)
            state.append(tuple(bool(tf.loc[t, a]) for a in tcols))
        if b50 is not None:
            hi = bool(b50.loc[t])
            state.append(hi)
            if hi:
                cutf = s["b50"]["cut"]
                for a in list(w):
                    if a in s["b50"].get("assets", EQUITY_LIKE):
                        w[a] *= (1 - cutf)
        if cf is not None:
            on = bool(cf.loc[t])
            state.append(on)
            if on:
                sw = s["crypto"]["w"]
                eq = sum(v for a, v in w.items() if a in EQUITY_LIKE)
                if s["crypto"].get("fund") == "equity" and eq >= sw:          # 코인 칸을 주식 몫에서만 떼어 온다
                    w = {a: (v * (1 - sw / eq) if a in EQUITY_LIKE else v) for a, v in w.items()}
                else:
                    w = {a: v * (1 - sw) for a, v in w.items()}
                w[s["crypto"].get("asset", "BTC")] = sw
        if s["vt"]:
            wv = pd.Series(w)
            if len(wv):
                port = (R[wv.index].fillna(0.0).loc[:t].iloc[-s["vt"].get("lb", 63):] * wv).sum(axis=1)
                vol = float(port.std() * np.sqrt(DAYS))
                if vol > 0:
                    w = {a: v * min(1.0, s["vt"]["target"] / vol) for a, v in w.items()}
        # 다시 맞추는 시기: 정해진 주기가 되었거나 상태(추세·위험 신호)가 바뀌었거나, 비중이 계속 변하는 규칙이면 매번
        yr, q = t.year, (t.month - 1) // 3
        due = True
        if s["rebal"] == "A":
            due = (t.month == 12) and last_year_emit != yr
        elif s["rebal"] == "Q":
            due = t.month in (3, 6, 9, 12) and last_year_emit != (yr, q)
        elif s["rebal"] == "M" and s["dec"] == "W":
            due = bool(me[idx.get_loc(t)])
        dynamic = dyn_rows is not None or bool(s["vt"])
        first = not rows
        change = prev_state is not None and tuple(state) != prev_state
        prev_state = tuple(state)
        if first or dynamic or change or due:
            if due and s["rebal"] == "A":
                last_year_emit = yr
            if due and s["rebal"] == "Q":
                last_year_emit = (yr, q)
            rows[t] = w
    return bf.make_W(D.idx, cols, rows)


# ================================================================ 시뮬레이션 (세금 추적 포함)

def simulate(W, R, cash, cost=COST, band=0.0, start=DEV_START):
    """bf.simulate 와 같은 규칙(판단일 종가에 정하고 다음 거래일 종가에 거래, 거래액 x cost)에 두 가지를 더했다:
    (1) band: 목표와 흘러간 비중의 차이(절반 L1)가 band 이하면 거래하지 않는다 (비용 아끼기).
    (2) 자산별 평균 매입가를 추적해 판 만큼의 '실현 이익'을 낸다 (세금 계산용, 단위: 시작 자산 = 1).
    반환 dict: df(gross, net, turnover, cash), realized(날짜 x 자산, 실현 순이익), realized_pos(날짜별 이익 난 매도의 합), unreal(자산별 미실현, 끝)."""
    cols = list(W.columns)
    R = R.loc[start:]
    Rn = np.nan_to_num(R[cols].to_numpy(float, na_value=np.nan))
    cn = cash.reindex(R.index).to_numpy(float)
    Wf = W.reindex(R.index)
    has = Wf.notna().any(axis=1).to_numpy()
    Wn = np.nan_to_num(Wf.to_numpy(float, na_value=np.nan))
    n, m = Rn.shape
    gross, net, turn, cashw = np.zeros(n), np.zeros(n), np.zeros(n), np.ones(n)
    real, realpos = np.zeros((n, m)), np.zeros(n)
    w = np.zeros(m)
    B = np.zeros(m)                      # 자산별 매입 원가 (시작 자산 = 1 단위)
    u = 1.0
    wsum = np.zeros(m)
    for j in range(n):
        wsum += w
        g = float(w @ Rn[j]) + (1.0 - w.sum()) * cn[j]
        gross[j] = g
        cashw[j] = 1.0 - w.sum()
        w = w * (1.0 + Rn[j]) / (1.0 + g)
        u *= 1.0 + g
        c = 0.0
        if j >= 1 and has[j - 1]:
            tgt = Wn[j - 1]
            t = float(np.abs(tgt - w).sum())
            if 0.5 * t > band or (band > 0 and w.sum() == 0 and tgt.sum() > 0):
                turn[j], c = t, t * cost
                v, tv = w * u, tgt * u
                sell = np.clip(v - tv, 0, None)
                buy = np.clip(tv - v, 0, None)
                frac = np.divide(sell, v, out=np.zeros(m), where=v > 1e-15)
                gain = sell - B * frac
                real[j] = gain
                realpos[j] = float(np.clip(gain, 0, None).sum())
                B = B * (1 - frac) + buy
                w = tgt.copy()
        u *= 1.0 - c
        net[j] = (1.0 - c) * (1.0 + g) - 1.0
    V = w * u
    df = pd.DataFrame({"gross": gross, "net": net, "turnover": turn, "cash": cashw}, index=R.index)
    return {"df": df, "realized": pd.DataFrame(real, index=R.index, columns=cols), "realized_pos": pd.Series(realpos, index=R.index),
            "avg_w": pd.Series(wsum / n, index=cols), "unreal": float((V - B).sum()), "unreal_pos": float(np.clip(V - B, 0, None).sum()), "u_end": u}


DIV_YIELD = {"SPY": .018, "EFA": .025, "TLT": .028, "IEF": .022, "TIP": .02, "GLD": 0.0, "BTC": 0.0, "AGG": .03, "SHY": .02, "VNQ": .04,
             "EWJ": .02, "EWG": .025, "EWU": .035, "EWY": .02, "EWA": .04, "EWC": .025, "EWQ": .028, "EWH": .035}   # 대략적인 배당률 (가정)
US_DIV_WITHHOLDING = 0.15


def after_tax_cagr(sim, mode="overseas", extra_fee=0.0, start_krw=START_KRW, div_tax=False):
    """세후 연수익률(청산 가정 포함). mode: 'overseas'(해외 직접투자: 한 해 실현 순이익에서 250만 원 공제 후 22%, 연말 납부, 손실 이월 없음)
    / 'kr_etf'(국내 상장 해외 ETF: 이익 난 매도마다 15.4%, 공제 없음, 손실 상계 없음, 보수 extra_fee 만큼 더 낮게).
    마지막에 전부 팔아 미실현 이익에도 같은 세금을 낸다고 본다. 시작 자산 1억 원 가정."""
    df = sim["df"]
    net = df["net"] - extra_fee / DAYS
    if div_tax and mode == "overseas":                  # 미국 ETF 배당에서 미국이 먼저 15% 를 뗀다 (근사: 평균 비중 x 배당률)
        net = net - US_DIV_WITHHOLDING * float(sum(DIV_YIELD.get(a, 0.0) * w for a, w in sim["avg_w"].items())) / DAYS
    u = (1 + net).cumprod()
    k = 1.0
    years = (df.index[-1] - df.index[0]).days / 365.25
    ys = df.index.year
    for y in sorted(set(ys)):
        m = ys == y
        uy = u[m]
        if mode == "overseas":
            r = float(sim["realized"].sum(axis=1)[m].sum())
            tax = TAX_OVERSEAS * max(0.0, r * start_krw * k - FREE_KRW)
        else:
            tax = TAX_KR_ETF * float(sim["realized_pos"][m].sum()) * start_krw * k
        end = start_krw * k * float(uy.iloc[-1])
        k = (end - tax) / (start_krw * float(uy.iloc[-1]))
    end = start_krw * k * float(u.iloc[-1])
    if mode == "overseas":
        tax_f = TAX_OVERSEAS * max(0.0, sim["unreal"] * start_krw * k - FREE_KRW)
    else:
        tax_f = TAX_KR_ETF * max(0.0, sim["unreal_pos"]) * start_krw * k
    end -= tax_f
    return float((end / start_krw) ** (1 / years) - 1)


# ================================================================ 지표

def window_metrics(df, cash, start=None, end=None):
    net, gross, turn = df["net"].loc[start:end], df["gross"].loc[start:end], df["turnover"].loc[start:end]
    c = cash.reindex(net.index)
    years = (net.index[-1] - net.index[0]).days / 365.25
    eq = (1 + net).cumprod()
    vol = float(net.std() * np.sqrt(DAYS))
    yr = (1 + net).groupby(net.index.year).prod() - 1
    full = yr[net.groupby(net.index.year).size().reindex(yr.index) >= 240]
    cg = float(eq.iloc[-1] ** (1 / years) - 1)
    mdd = float((eq / eq.cummax() - 1).min())
    return {"cagr": cg, "cagr_gross": float((1 + gross).prod() ** (1 / years) - 1), "vol": vol,
            "sharpe": float((net - c).mean() * DAYS / vol) if vol > 0 else float("nan"),
            "mdd": mdd, "calmar": cg / abs(mdd) if mdd < 0 else float("nan"),
            "worst_year": float((full if len(full) else yr).min()), "turnover": float(turn.sum() / 2 / years), "years": round(years, 2)}


def monthly_excess(df, cash):
    m = (1 + df["net"]).groupby(df.index.to_period("M")).prod() - 1
    cm = (1 + cash.reindex(df.index)).groupby(df.index.to_period("M")).prod() - 1
    return m - cm


def sharpe_pp(x):
    return bf.sharpe_pp(np.asarray(x, float))


def paired_bootstrap(a, b, B=2000, block=20, seed=20260101):
    """일별 순수익률 a, b (같은 날짜) 의 샤프 차이(a-b)에 대한 정상 부트스트랩: 신뢰구간과 'a 가 b 보다 나을 확률'(차이>0 비율)."""
    X = np.column_stack([np.asarray(a, float), np.asarray(b, float)])
    T = len(X)
    idx = bf.stationary_bootstrap_idx(T, B, block, np.random.default_rng(seed))
    d = np.empty(B)
    for i in range(B):
        Z = X[idx[i]]
        mu, sd = Z.mean(axis=0), Z.std(axis=0, ddof=1)
        s = mu / sd * np.sqrt(DAYS)
        d[i] = s[0] - s[1]
    return {"p_better": float((d > 0).mean()), "lo": float(np.quantile(d, 0.05)), "hi": float(np.quantile(d, 0.95)), "mean": float(d.mean())}


# ================================================================ 연구실 (시도 기록, 캐시)

class Lab:
    """자료를 한 번 읽고, 변형을 돌려 기록한다. 같은 이름·같은 규칙·같은 비용이면 캐시를 쓴다 (이어 하기)."""

    def __init__(self, D=None, credit=None, log_path=None, state_path=LOG_PATH):
        if D is None:
            D, credit = load_lab_data()
        self.full = D
        self.credit = credit
        self.D = cut(D, DEV_END)                      # 개발 때는 이 자료만 본다
        self.log_path = log_path
        self.state_path = Path(state_path)
        self.state = json.loads(self.state_path.read_text(encoding="utf-8")) if self.state_path.exists() else \
            {"holdout": {"start": HOLD_START, "opened": False}, "variants": {}, "rounds": []}
        self._flag = None
        SIMS.mkdir(parents=True, exist_ok=True)

    # ---- 신호 캐시
    def flag(self):
        if self._flag is None:
            p = SIMS / f"b50flag_{self.D.idx[-1].date()}.pkl"
            if p.exists():
                self._flag = pickle.load(open(p, "rb"))
            else:
                self._flag = b50_flag(self.D, self.credit)[0]
                pickle.dump(self._flag, open(p, "wb"))
        return self._flag

    # ---- 시뮬레이션
    def sim(self, spec, cost=COST, D=None, start=DEV_START):
        D = self.D if D is None else D
        key = spec_key({"v": ENGINE_VERSION, "spec": spec, "cost": cost, "end": str(D.idx[-1].date()), "start": start})
        p = SIMS / f"{key}.pkl"
        if p.exists():
            return pickle.load(open(p, "rb"))
        s = _norm(spec)
        fl = None
        if _has_b50(spec):
            fl = self.flag() if D is self.D else b50_flag(D, self.credit)[0]
        W = build_W(D, spec, self.credit, fl, start)
        res = simulate(W, D.R, D.cash, cost=cost, band=s["band"], start=start)
        pickle.dump(res, open(p, "wb"))
        return res

    def evaluate(self, spec, cost=COST, folds=True):
        sim = self.sim(spec, cost)
        df = sim["df"]
        m = window_metrics(df, self.D.cash, DEV_START, DEV_END)
        m["cagr_tax_overseas"] = after_tax_cagr(sim, "overseas")
        m["cagr_tax_kr_etf"] = after_tax_cagr(sim, "kr_etf", KR_ETF_EXTRA_FEE)
        if folds:
            fw = [window_metrics(df, self.D.cash, a, b) for a, b in FOLDS]
            m["folds"] = [x["sharpe"] for x in fw]
            m["fold_mdd"] = [x["mdd"] for x in fw]
        return m, sim

    # ---- 기록
    def register(self, rnd, name, spec, why, note=""):
        """변형 하나를 돌리고 시도 목록에 넣는다. 반환 (metrics, sim). 이미 같은 이름이 있으면 개수를 늘리지 않는다."""
        m, sim = self.evaluate(spec)
        ex = monthly_excess(sim["df"], self.D.cash)
        rec = {"round": rnd, "name": name, "spec": spec, "why": why, "params": n_params(spec), "metrics": m,
               "monthly_sharpe_pp": sharpe_pp(ex.to_numpy()), "decision": None, "decision_reason": note}
        old = self.state["variants"].get(name)
        if old and old.get("decision"):
            rec["decision"], rec["decision_reason"] = old["decision"], old["decision_reason"]
        self.state["variants"][name] = rec
        self.save()
        return m, sim

    def decide(self, name, decision, reason):
        self.state["variants"][name]["decision"] = decision
        self.state["variants"][name]["decision_reason"] = reason
        self.save()

    def n_trials(self):
        return len(self.state["variants"])

    def sr_var(self):
        v = [r["monthly_sharpe_pp"] for r in self.state["variants"].values() if np.isfinite(r["monthly_sharpe_pp"])]
        return float(np.var(v, ddof=1)) if len(v) > 2 else float("nan")

    def dsr(self, spec):
        sim = self.sim(spec)
        ex = monthly_excess(sim["df"], self.D.cash).to_numpy()
        return bf.deflated_sharpe(ex, max(2, self.n_trials()), self.sr_var())

    def save(self):
        self.state["n_trials"] = self.n_trials()
        self.state_path.write_text(json.dumps(clean(self.state), ensure_ascii=False, indent=1), encoding="utf-8")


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


# ================================================================ 점검 (이 개선이 진짜인가)

KEEP_MIN_DSHARPE = 0.03        # 샤프가 이만큼은 올라야 하고
KEEP_PER_PARAM = 0.02          # 숫자(조절값)가 하나 늘 때마다 0.02 씩 더 올라야 한다 (복잡도 벌점)
KEEP_MAX_CAGR_LOSS = 0.0075    # 연수익률(비용 후)이 0.75%p 넘게 줄면 안 된다 (샤프가 많이 오르지 않았다면)
KEEP_MAX_MDD_WORSE = 0.02      # 최대낙폭이 2%p 넘게 나빠지면 안 된다
TIE_SHARPE = 0.02              # 구간 비교에서 샤프 차이가 이 안쪽이면 비긴 것으로 센다
KEEP_BOOT_P = 0.70             # 샤프가 더 나을 확률(부트스트랩) 최소값


def neighbors(spec):
    """작은 값 변화: 추세 ±2개월, 위험 감축 ±0.25, 변동성 목표 ±2%p, 구간 ±21일, 코인 비중 x0.5·x1.5, 띠 x0.5·x2."""
    out = []
    s = json.loads(json.dumps(spec))
    if s.get("trend") and s["trend"].get("months"):
        for d in (-2, 2):
            t = json.loads(json.dumps(s)); t["trend"]["months"] += d; out.append(t)
    if s.get("b50"):
        for d in (-0.25, 0.25):
            t = json.loads(json.dumps(s)); t["b50"]["cut"] = min(1.0, max(0.1, t["b50"]["cut"] + d)); out.append(t)
    if s.get("vt"):
        for d in (-0.02, 0.02):
            t = json.loads(json.dumps(s)); t["vt"]["target"] += d; out.append(t)
        for d in (-21, 21):
            t = json.loads(json.dumps(s)); t["vt"]["lb"] = t["vt"].get("lb", 63) + d; out.append(t)
    if s.get("crypto"):
        for f in (0.5, 1.5):
            t = json.loads(json.dumps(s)); t["crypto"]["w"] *= f; out.append(t)
    if s.get("band"):
        for f in (0.5, 2.0):
            t = json.loads(json.dumps(s)); t["band"] *= f; out.append(t)
    return out


def swap_assets(spec):
    """다른 자산으로 같은 아이디어를 시험: 주식 SPY->EFA(해외), 채권 TLT->IEF (그 자산이 규칙에 있을 때만)."""
    s = json.loads(json.dumps(spec))
    s["swap"] = {"SPY": "EFA", "TLT": "IEF"}
    return s


def shifted_start_sharpes(df, cash, starts=("2005-01-03", "2008-01-02", "2011-01-03", "2014-01-02")):
    return [window_metrics(df, cash, a, DEV_END)["sharpe"] for a in starts]


MDD_BOX = -0.25                # '위험 다이얼' 시험에서 허용하는 최대낙폭 (SPY 의 절반 아래)
DD_MIN_GAIN, DD_MAX_CAGR_LOSS = 0.04, 0.015   # '낙폭 줄이기' 시험: 낙폭이 4%p 이상 줄고 연수익 손실은 1.5%p 이내 (샤프는 유지)
TAX_MIN_DCAGR = 0.0015        # '세금 줄이기' 시험: 세후 연수익이 0.15%p 는 늘어야 한다
DIAL_MIN_DCAGR = 0.005         # 다이얼을 올려 연수익이 이만큼은 늘어야 하고 (샤프는 0.03 넘게 내려가면 안 됨)


def check_improvement(lab, name, spec, best_name, best_spec, mode="sharpe"):
    """후보(name)가 현재 최선(best)보다 '진짜' 나은지 여러 방법으로 본다. 모두 통과해야 채택."""
    cm, csim = lab.evaluate(spec)
    bm, bsim = lab.evaluate(best_spec)
    dp = n_params(spec) - n_params(best_spec)
    need = KEEP_MIN_DSHARPE + KEEP_PER_PARAM * max(0, dp)
    r = {"d_sharpe": cm["sharpe"] - bm["sharpe"], "need": need, "d_cagr": cm["cagr"] - bm["cagr"], "d_mdd": cm["mdd"] - bm["mdd"]}
    chk = {}
    if mode == "dd":
        need = DD_MIN_GAIN
        r["need"] = need
        chk["최대낙폭이 충분히 줄었나(4%p 이상)"] = r["d_mdd"] >= DD_MIN_GAIN
        chk["샤프가 나빠지지 않았나(-0.01 이내)"] = r["d_sharpe"] >= -0.01
        chk["연수익 손실이 1.5%p 이내인가"] = r["d_cagr"] >= -DD_MAX_CAGR_LOSS
        fm = [(a, b) for a, b in zip(cm["fold_mdd"], bm["fold_mdd"])]
        r["fold_mdd_better"] = sum(1 for a, b in fm if a >= b - 0.01)
        chk["4구간 중 3구간 이상에서 낙폭이 같거나 작나"] = r["fold_mdd_better"] >= 3
    elif mode == "tax":
        need = TAX_MIN_DCAGR
        r["need"] = need
        r["d_tax_overseas"] = cm["cagr_tax_overseas"] - bm["cagr_tax_overseas"]
        r["d_tax_kr_etf"] = cm["cagr_tax_kr_etf"] - bm["cagr_tax_kr_etf"]
        chk["세후 연수익이 늘었나(해외 직접·국내 ETF 중 낮은 쪽 기준)"] = min(r["d_tax_overseas"], r["d_tax_kr_etf"]) >= need
        chk["샤프가 나빠지지 않았나(-0.02 이내)"] = r["d_sharpe"] >= -0.02 and r["d_mdd"] >= -KEEP_MAX_MDD_WORSE
    elif mode == "dial":
        need = DIAL_MIN_DCAGR + 0.002 * max(0, dp)
        r["need"] = need
        chk["연수익이 충분히 늘었나(샤프 -0.03 이내)"] = r["d_cagr"] >= need and r["d_sharpe"] >= -0.03
        chk["최대낙폭이 상자(-25%) 안인가"] = cm["mdd"] >= MDD_BOX
    else:
        chk["샤프가 충분히 올랐나"] = r["d_sharpe"] >= need
        chk["수익 손실·낙폭 악화가 허용 안인가"] = (r["d_cagr"] >= -KEEP_MAX_CAGR_LOSS or r["d_sharpe"] >= 3 * need) and r["d_mdd"] >= -KEEP_MAX_MDD_WORSE
    bt = paired_bootstrap(csim["df"]["net"].loc[DEV_START:DEV_END] - lab.D.cash.reindex(csim["df"].index).loc[DEV_START:DEV_END],
                          bsim["df"]["net"].loc[DEV_START:DEV_END] - lab.D.cash.reindex(bsim["df"].index).loc[DEV_START:DEV_END])
    r["bootstrap"] = bt
    chk["부트스트랩: 더 나을 확률"] = bt["p_better"] >= (KEEP_BOOT_P if mode == "sharpe" else 0.0) if mode != "dd" else bt["lo"] > -0.15
    chk["4구간 중 3구간 이상에서 낫나"] = True
    # 비용 2배
    c2, _ = lab.evaluate(spec, cost=2 * COST, folds=False)
    b2, _ = lab.evaluate(best_spec, cost=2 * COST, folds=False)
    r["d_sharpe_cost2"] = c2["sharpe"] - b2["sharpe"]
    chk["비용 2배에도 샤프가 더 높나"] = r["d_sharpe_cost2"] >= (0.5 * need if mode == "sharpe" else -0.02)
    # 한 해에 기댄 개선인가: 후보가 최선보다 가장 크게 앞선 한 해를 빼고 다시 비교
    cn, bn = csim["df"]["net"].loc[DEV_START:DEV_END], bsim["df"]["net"].loc[DEV_START:DEV_END]
    yd = ((1 + cn).groupby(cn.index.year).prod() - (1 + bn).groupby(bn.index.year).prod())
    top = int(yd.idxmax())
    keep = cn.index.year != top
    cc = lab.D.cash.reindex(cn.index)

    def _sh(x):
        e = (x - cc)[keep]
        return float(e.mean() / x[keep].std() * np.sqrt(DAYS))

    def _cg(x):
        z = x[keep]
        return float((1 + z).prod() ** (DAYS / len(z)) - 1)
    r["top_year"] = top
    r["d_sharpe_without_top_year"] = _sh(cn) - _sh(bn)
    r["d_cagr_without_top_year"] = _cg(cn) - _cg(bn)
    if mode == "sharpe":
        chk["가장 크게 앞선 한 해를 빼도 샤프가 더 높나"] = r["d_sharpe_without_top_year"] >= 0.5 * need
    elif mode == "dd":
        chk["가장 크게 앞선 한 해를 빼도 샤프가 나빠지지 않나"] = r["d_sharpe_without_top_year"] >= -0.03
    else:
        chk["가장 크게 앞선 한 해를 빼도 연수익이 더 높나"] = r["d_cagr_without_top_year"] >= (0.5 * need if mode == "dial" else -0.002)
    # 구간(4덩이) 따로, 시작일 바꾸기
    pairs = [(a, b) for a, b in zip(cm["folds"], bm["folds"]) if abs(a - b) > TIE_SHARPE]      # 둘이 같은 덩이(코인 자료가 없는 구간 등)는 세지 않는다
    wins = sum(1 for a, b in pairs if a > b)
    r["folds_win"], r["folds_informative"] = wins, len(pairs)
    chk["4구간 중 3구간 이상에서 낫나"] = (len(pairs) >= 2 and wins >= math.ceil(0.75 * len(pairs))) if mode == "sharpe" else True
    cs, bs = shifted_start_sharpes(csim["df"], lab.D.cash), shifted_start_sharpes(bsim["df"], lab.D.cash)
    r["shifted_starts"] = [round(a - b, 3) for a, b in zip(cs, bs)]
    chk["시작일을 바꿔도 더 높나(4개 중 3)"] = sum(a > b for a, b in zip(cs, bs) if abs(a - b) > TIE_SHARPE) >= math.ceil(0.75 * max(1, sum(abs(a - b) > TIE_SHARPE for a, b in zip(cs, bs)))) if mode == "sharpe" else True
    # 작은 값 변화
    nb = neighbors(spec)
    if nb:
        sh = []
        for t in nb:
            mm, _ = lab.evaluate(t, folds=False)
            sh.append(mm["sharpe"])
        r["neighbor_sharpe"] = [round(x, 3) for x in sh]
        chk["이웃 값에서도 현재 최선보다 높나"] = min(sh) >= bm["sharpe"] + (0.5 * need if mode == "sharpe" else -0.02)
    # 다른 자산
    try:
        cx, _ = lab.evaluate(swap_assets(spec), folds=False)
        bx, _ = lab.evaluate(swap_assets(best_spec), folds=False)
        r["d_sharpe_other_assets"] = cx["sharpe"] - bx["sharpe"]
        chk["다른 자산(해외주식·중기채)에서도 같은 방향인가"] = (r["d_sharpe_other_assets"] > (0 if mode == "sharpe" else -0.02)) if mode != "dd" else (cx["mdd"] - bx["mdd"] > 0.02)
    except Exception as e:  # noqa: BLE001
        r["other_assets_error"] = str(e)
    r["dsr"] = lab.dsr(spec)
    r["checks"] = chk
    r["pass"] = all(chk.values())
    return r


def lock_fresh():
    """신선한 시장 목록을 결과를 보기 전에 파일로 못 박는다 (이미 있으면 그대로)."""
    if not FRESH_LOCK.exists():
        FRESH_LOCK.write_text(json.dumps({"locked": time.strftime("%Y-%m-%d %H:%M:%S"), "markets": FRESH_MARKETS,
                                          "how": "같은 규칙에서 SPY 만 이 시장 ETF 로 바꿔 개발 구간(2005~2023)에서 비교. 봉인 구간은 쓰지 않는다."},
                                         ensure_ascii=False, indent=1), encoding="utf-8")
    assert json.loads(FRESH_LOCK.read_text(encoding="utf-8"))["markets"] == FRESH_MARKETS


FRESH_MIN_MEAN, FRESH_MIN_WINS = 0.01, 5      # 신선한 시장 8곳에서 평균 샤프가 0.01 이상 오르고 5곳 이상에서 올라야 한다


def fresh_check(lab, spec, best_spec, loose=False):
    """같은 규칙에서 SPY 를 신선한 시장 ETF 로 바꿔 후보와 현재 최선을 견준다 (개발 구간, 비용 후)."""
    lock_fresh()
    rows, ds = {}, []
    for m in FRESH_MARKETS:
        res = {}
        for tag, sp in (("cand", spec), ("best", best_spec)):
            t = json.loads(json.dumps(sp))
            t["swap"] = dict(t.get("swap") or {}, SPY=m)
            res[tag], _ = lab.evaluate(t, folds=False)
        d = res["cand"]["sharpe"] - res["best"]["sharpe"]
        rows[m] = {"sharpe": res["cand"]["sharpe"], "sharpe_best": res["best"]["sharpe"], "d_sharpe": d,
                   "d_cagr": res["cand"]["cagr"] - res["best"]["cagr"], "d_mdd": res["cand"]["mdd"] - res["best"]["mdd"]}
        ds.append(d)
    out = {"markets": rows, "mean_d_sharpe": float(np.mean(ds)), "wins": int(sum(x > 0 for x in ds))}
    out["pass"] = bool(out["mean_d_sharpe"] >= FRESH_MIN_MEAN and out["wins"] >= FRESH_MIN_WINS) if not loose else bool(out["mean_d_sharpe"] >= -0.03)
    return out


def run_round(lab, n, previous, weakest, proposals, mode="sharpe", log_path=None, fresh=False):
    """한 라운드: 현재 최선(lab.state['best'])과 제안들을 견주어 기록하고, 통과한 것 중 가장 나은 하나(또 합쳐 본 것)를 채택한다.
    proposals: [(이름, 규칙, 이유)]. 반환: 채택 결과 dict."""
    prior = [x for x in lab.state["rounds"] if x["round"] == n]
    if prior and prior[0].get("best_before") in lab.state["variants"]:       # 같은 라운드를 다시 돌리면 그 라운드 시작 때의 최선으로 되돌아가서 시작
        bb = lab.state["variants"][prior[0]["best_before"]]
        lab.state["best"] = {"name": bb["name"], "spec": bb["spec"]}
    best = lab.state["best"]
    rec = {"round": n, "previous": previous, "weakest": weakest, "best_before": best["name"], "mode": mode, "proposals": []}
    passed = []
    for prop in proposals:
        name, spec, why = prop[:3]
        ref = prop[3] if len(prop) > 3 else None      # 비교 대상을 따로 줄 수 있다 (예: 다시 맞추는 주기까지 같게 한 대조군)
        m, _ = lab.register(n, name, spec, why)
        r = check_improvement(lab, name, spec, best["name"], ref or best["spec"], mode)
        if fresh:
            fc = fresh_check(lab, spec, ref or best["spec"], loose=mode != "sharpe")
            r["fresh"] = fc
            r["checks"]["신선한 시장 8곳에서도 나은가"] = fc["pass"]
            r["pass"] = all(r["checks"].values())
        if ref:
            r["vs_control"] = True
            bm, _ = lab.evaluate(best["spec"], folds=False)
            r["d_sharpe_vs_best"] = m["sharpe"] - bm["sharpe"]
            r["checks"]["대조군뿐 아니라 현재 최선보다도 샤프가 높나"] = r["d_sharpe_vs_best"] >= r["need"]
            r["pass"] = all(r["checks"].values())
        log(f"[R{n}] {name}: 샤프 {m['sharpe']:.3f} (현재 최선 대비 {r['d_sharpe']:+.3f}) 연수익 {m['cagr']:.3%} 낙폭 {m['mdd']:.1%} -> {'통과' if r['pass'] else '탈락'}"
            + ("" if r["pass"] else " [" + ", ".join(k for k, v in r["checks"].items() if not v) + "]"), log_path)
        rec["proposals"].append({"name": name, "why": why, "metrics": m, "check": r, "kept": False})
        if r["pass"]:
            passed.append((name, spec, m, r))
    sel = None
    if passed:
        key = {"dd": lambda t: t[3]["d_mdd"], "dial": lambda t: t[3]["d_cagr"], "tax": lambda t: min(t[3]["d_tax_overseas"], t[3]["d_tax_kr_etf"])}.get(mode, lambda t: t[3]["d_sharpe"])
        passed.sort(key=key, reverse=True)
        sel = passed[0]
        for p in rec["proposals"]:
            p["kept"] = p["name"] == sel[0]
            lab.decide(p["name"], "채택" if p["kept"] else "되돌림", "모든 점검 통과, 통과한 것 중 최고" if p["kept"] else ("통과했지만 더 나은 것이 있음" if p["name"] in [x[0] for x in passed] else "점검 탈락: " + ", ".join(k for k, v in p["check"]["checks"].items() if not v)))
        lab.state["best"] = {"name": sel[0], "spec": sel[1]}
    else:
        for p in rec["proposals"]:
            lab.decide(p["name"], "되돌림", "점검 탈락: " + ", ".join(k for k, v in p["check"]["checks"].items() if not v))
    rec["best_after"] = lab.state["best"]["name"]
    rec["improved"] = sel is not None
    rec["n_trials_so_far"] = lab.n_trials()
    lab.state["rounds"] = [x for x in lab.state["rounds"] if x["round"] != n] + [rec]
    lab.save()
    log(f"[R{n}] 최선: {best['name']} -> {rec['best_after']}  (지금까지 시도 {lab.n_trials()}개)", log_path)
    return rec


# ================================================================ 둘째 트랙: 보유보다 '더 버는' 규칙이 있나

SPY_BH = {"base": {"SPY": 1.0}, "rebal": "A"}


def alpha_check(lab, name, spec, n_family):
    """후보를 SPY 보유와 같은 구간(후보가 처음 투자하는 날부터)에서 견준다. 반환: 연수익·샤프 차이, 부트스트랩 한쪽 p 값(후보가 낫다는 증거),
    시도한 '더 버는 후보' 전체 개수로 곱한 보정 p(본페로니), 디플레이티드 샤프(전체 시도 개수 기준), 세후 연수익."""
    m, sim = lab.evaluate(spec, folds=False)
    df = sim["df"]
    live = df.index[df["cash"] < 0.999]
    t0 = live[0] if len(live) else df.index[0]
    bm, bsim = lab.evaluate(SPY_BH, folds=False)
    c = lab.D.cash.reindex(df.index)
    a = df["net"].loc[t0:DEV_END]
    b = bsim["df"]["net"].loc[t0:DEV_END]
    wa, wb = window_metrics(df, lab.D.cash, str(t0.date()), DEV_END), window_metrics(bsim["df"], lab.D.cash, str(t0.date()), DEV_END)
    bt = paired_bootstrap(a - c.loc[t0:DEV_END], b - c.loc[t0:DEV_END])
    p = 1 - bt["p_better"]
    out = {"window_start": str(t0.date()), "cagr": wa["cagr"], "cagr_spy": wb["cagr"], "d_cagr": wa["cagr"] - wb["cagr"],
           "sharpe": wa["sharpe"], "sharpe_spy": wb["sharpe"], "d_sharpe": wa["sharpe"] - wb["sharpe"], "mdd": wa["mdd"], "mdd_spy": wb["mdd"],
           "p_one_sided": p, "p_adjusted": min(1.0, p * n_family), "bootstrap": bt, "tax_overseas": m["cagr_tax_overseas"], "tax_overseas_spy": bm["cagr_tax_overseas"],
           "dsr": lab.dsr(spec)}
    # 한 해·한 시기에 기댄 것인가: 가장 크게 앞선 해를 뺀 값, 2018 이후(코인 첫 폭등 뒤)만 본 값
    yd = (1 + a).groupby(a.index.year).prod() - (1 + b).groupby(b.index.year).prod()
    top = int(yd.idxmax())
    ka = a.index.year != top
    cc = c.loc[t0:DEV_END]

    def _stats(x, mask):
        z, cz = x[mask], cc[mask]
        return float((1 + z).prod() ** (DAYS / len(z)) - 1), float((z - cz).mean() / z.std() * np.sqrt(DAYS))
    ca, sa = _stats(a, ka)
    cb, sb = _stats(b, ka)
    out["top_year"], out["d_cagr_without_top_year"], out["d_sharpe_without_top_year"] = top, ca - cb, sa - sb
    late = a.index >= pd.Timestamp("2018-01-01")
    if late.sum() > 500:
        ca2, sa2 = _stats(a, late)
        cb2, sb2 = _stats(b, late)
        out["d_cagr_since_2018"], out["d_sharpe_since_2018"] = ca2 - cb2, sa2 - sb2
    else:
        out["d_cagr_since_2018"] = out["d_sharpe_since_2018"] = None
    out["beats_spy"] = bool(out["d_cagr"] > 0 and out["d_sharpe"] > 0 and out["p_adjusted"] < 0.05 and (out["dsr"] or 0) >= 0.95
                            and out["d_cagr_without_top_year"] > 0 and out["d_sharpe_without_top_year"] > 0
                            and out["d_sharpe_since_2018"] is not None and out["d_sharpe_since_2018"] > 0)
    return out


def run_alpha_round(lab, n, previous, weakest, proposals, log_path=None):
    """둘째 트랙 라운드: '보유보다 정말 더 버나'. 후보마다 알파 점검표를 만들고 보정 p 값으로 판정한다. 채택은 '이겼다고 말할 수 있는가' 뿐 (이 트랙은 최선 규칙을 바꾸지 않는다)."""
    tb = lab.state.setdefault("track_b", {})
    rec = {"round": n, "previous": previous, "weakest": weakest, "proposals": []}
    for name, spec, why in proposals:
        lab.register(n, name, spec, why)
        lab.decide(name, "알파 시험", "보유 대비 비교 (트랙 B)")
        tb[name] = {"spec": spec}
    fam = len(tb)
    for name, spec, why in proposals:
        r = alpha_check(lab, name, spec, fam)
        tb[name].update(r)
        lab.decide(name, "이김" if r["beats_spy"] else "못 이김",
                   f"SPY 대비 연수익 {r['d_cagr']:+.2%}p, 샤프 {r['d_sharpe']:+.2f}, 보정 p {r['p_adjusted']:.2f}")
        rec["proposals"].append({"name": name, "why": why, "alpha": r, "kept": r["beats_spy"]})
        log(f"[R{n}] {name}: 연수익 {r['cagr']:.2%} vs SPY {r['cagr_spy']:.2%}, 샤프 {r['sharpe']:.2f} vs {r['sharpe_spy']:.2f}, 보정 p {r['p_adjusted']:.2f}, DSR {r['dsr']:.2f} -> {'이김' if r['beats_spy'] else '못 이김'}", log_path)
    for k in tb:                                     # 후보가 늘면 이전 후보의 보정 p 도 다시 계산
        if "p_one_sided" in tb[k]:
            tb[k]["p_adjusted"] = min(1.0, tb[k]["p_one_sided"] * fam)
    rec["track"] = "B"
    lab.state["rounds"] = [x for x in lab.state["rounds"] if x["round"] != n] + [rec]
    lab.save()
    return rec


# ================================================================ 걸어가며 고르기 (골라 쓰는 과정 자체를 시험)

def walk_forward_pick(sims, cash, first_test=2010, min_years=5, score="sharpe"):
    """해마다 그해 이전 자료로만 후보 중 최고를 골라 그 해 일별 수익률을 이어 붙인다. sims: {이름: net 일별 수익률}. 반환: (이어 붙인 net, 고른 이름들)."""
    names = list(sims)
    idx = sims[names[0]].index
    out, picks = [], {}
    for y in range(first_test, idx[-1].year + 1):
        past = {n: s.loc[:f"{y - 1}-12-31"] for n, s in sims.items()}
        if (len(past[names[0]]) / DAYS) < min_years:
            continue
        sc = {n: (s - cash.reindex(s.index)).mean() / s.std() for n, s in past.items()}
        best = max(sc, key=sc.get)
        picks[y] = best
        out.append(sims[best].loc[f"{y}-01-01":f"{y}-12-31"])
    return pd.concat(out), picks


def finalize_track_b(lab):
    """둘째 트랙 전체 후보 수로 보정 p 와 '이겼나' 판정을 다시 계산한다 (후보가 늘면 기준이 엄격해진다)."""
    tb = lab.state.get("track_b", {})
    fam = len(tb)
    for k, v in tb.items():
        if "p_one_sided" not in v:
            continue
        v["p_adjusted"] = min(1.0, v["p_one_sided"] * fam)
        v["beats_spy"] = bool(v["d_cagr"] > 0 and v["d_sharpe"] > 0 and v["p_adjusted"] < 0.05 and (v["dsr"] or 0) >= 0.95
                              and v["d_cagr_without_top_year"] > 0 and v["d_sharpe_without_top_year"] > 0
                              and v["d_sharpe_since_2018"] is not None and v["d_sharpe_since_2018"] > 0)
        lab.state["variants"][k]["decision"] = "이김" if v["beats_spy"] else "못 이김"
        lab.state["variants"][k]["decision_reason"] = f"SPY 대비 연수익 {v['d_cagr']:+.2%}p, 샤프 {v['d_sharpe']:+.2f}, 보정 p {v['p_adjusted']:.2f} (후보 {fam}개)"
    lab.save()
    return tb


# ================================================================ 봉인 구간 (단 한 번)

def holdout_report(lab, finals, baselines, out_path=RESULTS_PATH, lock=LOCK_PATH):
    """마지막 3년을 처음이자 마지막으로 연다. finals / baselines: {이름: spec}. 이미 열었다면 거부한다."""
    if Path(lock).exists():
        raise RuntimeError("봉인 구간은 이미 한 번 열었습니다 (holdout_lock.json). 다시 열 수 없습니다.")
    full = lab.full
    res = {}
    for grp, items in (("final", finals), ("baseline", baselines)):
        for name, spec in items.items():
            W = build_W(full, spec, lab.credit, b50_flag(full, lab.credit)[0] if _norm(spec)["b50"] or _has_b50(spec) else None, DEV_START)
            sim = simulate(W, full.R, full.cash, band=_norm(spec)["band"], start=DEV_START)
            df = sim["df"]
            res[name] = {"group": grp, "hold": window_metrics(df, full.cash, HOLD_START, None),
                         "dev": window_metrics(df, full.cash, DEV_START, DEV_END),
                         "all": window_metrics(df, full.cash, DEV_START, None),
                         "yearly_hold": {str(y): float(v) for y, v in ((1 + df["net"].loc[HOLD_START:]).groupby(df.loc[HOLD_START:].index.year).prod() - 1).items()}}
    Path(lock).write_text(json.dumps({"opened": time.strftime("%Y-%m-%d %H:%M:%S"), "n_trials": lab.n_trials(),
                                      "specs": clean({**finals, **baselines})}, ensure_ascii=False, indent=1), encoding="utf-8")
    Path(out_path).write_text(json.dumps(clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def _has_b50(spec):
    s = _norm(spec)
    if s["b50"]:
        return True
    return any(_has_b50(e) for e in (s["ensemble"] or []))


# ================================================================ 한국 투자자 판 (원화)

def krw_data(D):
    """달러 수익률을 원화 수익률로: (1+r)(1+환율변화)-1. 현금(미국 단기국채)도 원화로 환산."""
    fx = D.extra["fx"].reindex(D.idx).ffill()
    fr = fx.pct_change(fill_method=None).fillna(0.0)
    R = (1 + D.R).mul(1 + fr, axis=0) - 1
    cash = (1 + D.cash) * (1 + fr) - 1
    px = (1 + R.fillna(0.0)).cumprod().where(R.ffill().notna())
    return replace(D, R=R, cash=cash, px=px)


SIZES_KRW = (10_000_000, 30_000_000, 100_000_000, 300_000_000)


def korean_report(lab, spec_final, spec_base):
    """같은 규칙을 원화로, 두 가지 보유 방식의 세후 수익을 비교한다.
    (가) 미국 상장 ETF 직접(해외주식): 양도차익 연 250만 원 공제 후 22%, 배당은 미국이 15% 먼저 뗌.
    (나) 국내 상장 ETF: 매매차익·분배금 15.4% (공제 없음), 보수 연 0.3% 더 (가정).
    구간: 개발(2005~2023)과 지금까지(2005~최신, 참고용 — 규칙 선택에 쓰지 않음)."""
    out = {"sizes_krw": list(SIZES_KRW), "periods": {}}
    for tag, D0, end in (("개발 2005~2023", lab.D, DEV_END), ("지금까지 2005~최신", lab.full, None)):
        Dk = krw_data(D0)
        res = {}
        for name, sp in (("최종 규칙(R6b)", spec_final), ("기본형(R2a)", spec_base), ("SPY 보유", SPY_BH)):
            W = build_W(Dk, sp, lab.credit, None, DEV_START)
            sim = simulate(W, Dk.R, Dk.cash, band=_norm(sp)["band"], start=DEV_START)
            m = window_metrics(sim["df"], Dk.cash, DEV_START, end)
            m["tax_overseas"] = {str(sz): after_tax_cagr(sim, "overseas", 0.0, sz, div_tax=True) for sz in SIZES_KRW}
            m["tax_kr_etf"] = {str(sz): after_tax_cagr(sim, "kr_etf", KR_ETF_EXTRA_FEE, sz) for sz in SIZES_KRW}
            res[name] = m
        out["periods"][tag] = res
    # 진짜 국내 상장 ETF 가 대용(미국 ETF 원화 환산)을 얼마나 따라가는지
    kr = lab.full.extra["kr"]
    Dk = krw_data(lab.full)
    pairs = {"TIGER 미국S&P500 (360750) vs SPY": ("360750.KS", "SPY"), "KODEX 미국S&P500TR (379800) vs SPY": ("379800.KS", "SPY"),
             "TIGER 미국채10년선물 (305080) vs IEF": ("305080.KS", "IEF"), "ACE KRX금현물 (411060) vs GLD": ("411060.KS", "GLD"),
             "KODEX 골드선물(H) (132030) vs GLD(환헤지라 환율 차이 있음)": ("132030.KS", "GLD")}
    tr = {}
    for k, (kt, ut) in pairs.items():
        a = kr[kt].pct_change(fill_method=None)
        b = Dk.R[ut]
        d = pd.concat([a, b], axis=1).dropna().loc[kr[kt].first_valid_index():]
        d = d[(d.iloc[:, 0].abs() < 0.2)]
        yrs = len(d) / DAYS
        tr[k] = {"start": str(d.index[0].date()), "cagr_etf": float((1 + d.iloc[:, 0]).prod() ** (1 / yrs) - 1), "cagr_proxy": float((1 + d.iloc[:, 1]).prod() ** (1 / yrs) - 1),
                 "corr_monthly": float(((1 + d).groupby(d.index.to_period("M")).prod() - 1).corr().iloc[0, 1])}
    out["tracking"] = tr
    return out


def final_specs(lab):
    v = lab.state["variants"]
    pick = lambda n: v[n]["spec"]
    finals = {"최종 규칙 (코인 위성형, R6b)": pick("R6b 비트코인 5% (10개월 추세일 때만, 매달 5%로 맞춤)"),
              "기본형 (코인 없음, R2a)": pick("R2a 주식40·장기채20·금20·중기채20")}
    base = {n: pick(n) for n in ("SPY 보유", "60/40", "영구 포트폴리오", "PAA", "B50 (SPY)")}
    extra = {"낙폭 최소 대안 (R7a: 고정 비중+PAA 반반)": pick("R7a 고정 비중(R6b)과 PAA 를 반반"),
             "보유보다 더 버나? 최선 후보 (T9e: SPY80+코인20)": pick("T9e SPY 80% + 비트코인 20% (추세일 때)"),
             "나스닥100 보유 (T10a)": pick("T10a 나스닥100(QQQ) 보유")}
    return finals, base, extra


def dev_summary(lab, out_path=RESULTS_PATH, holdout=None):
    """개발 구간(2005~2023) 결과 모음 + 걸어가며 고르기 시험 + 통계. results_lab.json 에 저장."""
    finals, base, extra = final_specs(lab)
    allspec = {**finals, **base, **extra}
    res = {"dev_period": [DEV_START, DEV_END], "holdout_start": HOLD_START, "n_trials": lab.n_trials(), "table": {}, "yearly": {}}
    sims = {}
    for n, sp in allspec.items():
        m, sim = lab.evaluate(sp)
        m2, _ = lab.evaluate(sp, cost=2 * COST, folds=False)
        m["sharpe_cost2"], m["cagr_cost2"] = m2["sharpe"], m2["cagr"]
        m["dsr"] = lab.dsr(sp)
        res["table"][n] = m
        sims[n] = sim["df"]["net"]
        res["yearly"][n] = {str(y): float(x) for y, x in ((1 + sim["df"]["net"]).groupby(sim["df"].index.year).prod() - 1).items()}
    spy = sims["SPY 보유"]
    cash = lab.D.cash
    res["vs_spy"] = {}
    for n in list(finals) + ["영구 포트폴리오", "PAA"]:
        res["vs_spy"][n] = paired_bootstrap(sims[n] - cash.reindex(spy.index), spy - cash.reindex(spy.index))
    # 코인 위성 효과를 시기별로 (코인 자료가 있는 구간)
    f1, f0 = sims["최종 규칙 (코인 위성형, R6b)"], sims["기본형 (코인 없음, R2a)"]
    res["crypto_sleeve_by_period"] = {}
    for a, b in (("2015-01-01", DEV_END), ("2018-01-01", DEV_END), ("2021-01-01", DEV_END)):
        x, y = window_metrics(pd.DataFrame({"net": f1, "gross": f1, "turnover": 0 * f1}), cash, a, b), window_metrics(pd.DataFrame({"net": f0, "gross": f0, "turnover": 0 * f0}), cash, a, b)
        res["crypto_sleeve_by_period"][f"{a[:4]}~"] = {"with": {k: x[k] for k in ("cagr", "sharpe", "mdd")}, "without": {k: y[k] for k in ("cagr", "sharpe", "mdd")}}
    # 걸어가며 고르기: 후보 묶음에서 해마다 과거 샤프 최고를 고름 (첫 시험 2012)
    v = lab.state["variants"]
    cands = {n: lab.sim(v[n]["spec"])["df"]["net"] for n in ("영구 포트폴리오", "PAA", "B50 (SPY)", "60/40", "SPY 보유",
             "R2a 주식40·장기채20·금20·중기채20", "R3a 장기채20+중기채20 → 중기채40", "R3d 단기채(SHY) 20% 추가: 주식35·TLT15·금20·IEF15·SHY15",
             "R6b 비트코인 5% (10개월 추세일 때만, 매달 5%로 맞춤)", "R7a 고정 비중(R6b)과 PAA 를 반반")}
    wf, picks = walk_forward_pick(cands, cash, first_test=2012)
    wm = window_metrics(pd.DataFrame({"net": wf, "gross": wf, "turnover": 0 * wf}), cash)
    fixed = {n: window_metrics(pd.DataFrame({"net": s.loc[wf.index[0]:], "gross": s.loc[wf.index[0]:], "turnover": 0 * s.loc[wf.index[0]:]}), cash)
             for n, s in cands.items()}
    res["walk_forward_pick"] = {"period": [str(wf.index[0].date()), str(wf.index[-1].date())], "metrics": wm, "picks": {str(k): x for k, x in picks.items()},
                                "same_period_fixed": {n: {k: m[k] for k in ("cagr", "sharpe", "mdd")} for n, m in fixed.items()}}
    res["track_b"] = lab.state.get("track_b", {})
    res["rounds"] = [{"round": r["round"], "best_after": r.get("best_after"), "improved": r.get("improved"), "track": r.get("track", "A")} for r in sorted(lab.state["rounds"], key=lambda r: r["round"])]
    res["fresh_baseline"] = lab.state.get("fresh_baseline", {})
    res["fresh_rounds"] = {str(r["round"]): {p["name"]: {"mean_d_sharpe": p["check"]["fresh"]["mean_d_sharpe"], "wins": p["check"]["fresh"]["wins"], "kept": p["kept"]}
                                              for p in r["proposals"] if "fresh" in p["check"]} for r in lab.state["rounds"] if r["round"] >= 11}
    res["korean"] = korean_report(lab, v["R6b 비트코인 5% (10개월 추세일 때만, 매달 5%로 맞춤)"]["spec"], v["R2a 주식40·장기채20·금20·중기채20"]["spec"])
    res["n_trials_at_holdout"] = json.loads(LOCK_PATH.read_text(encoding="utf-8"))["n_trials"] if LOCK_PATH.exists() else None
    if holdout is None and Path(out_path).exists():                  # 봉인 구간 결과는 한 번 연 것을 그대로 보존
        holdout = json.loads(Path(out_path).read_text(encoding="utf-8")).get("holdout")
    if holdout is not None:
        res["holdout"] = holdout
    Path(out_path).write_text(json.dumps(clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int)
    ap.add_argument("--log", default=str(CACHE / "lab.log"))
    ap.add_argument("--summary", action="store_true", help="개발 구간 결과를 results_lab.json 에 저장")
    ap.add_argument("--holdout", action="store_true", help="봉인 구간을 연다 (단 한 번)")
    a = ap.parse_args()
    if a.summary or a.holdout:
        lab = Lab(log_path=a.log)
        finalize_track_b(lab)
        hold = None
        if a.holdout:
            finals, base, extra = final_specs(lab)
            hold = holdout_report(lab, finals, {**base, **extra}, out_path=CACHE / "holdout_raw.json")
        dev_summary(lab, holdout=hold)
        return
    if a.round is not None:
        import lab_rounds
        lab = Lab(log_path=a.log)
        getattr(lab_rounds, f"round_{a.round}")(lab)


if __name__ == "__main__":
    main()
