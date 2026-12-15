"""알고리즘 매매 과거 시험 (1단계) — 실제 주문·증권사 연결·API 키 없이, 과거 가격으로만 '그 규칙을 따랐다면' 을 계산한다.

미리 정한 규칙 (결과를 보기 전에 고정, 변형은 아래 11개가 전부):
  A   SPY 사서 계속 보유 (기준선)
  B50 SPY 보유, '시장이 4주 안에 6% 넘게 빠질 확률'(1단계 모델)이 높으면 SPY 를 절반만 들고 나머지는 단기국채(현금)
  B0  같은 조건에서 SPY 를 전부 팔고 현금
      '높다' = 그 해 훈련 구간(해당 연도 이전 전부)에서 모델이 낸 확률의 상위 15% 기준값(해마다 훈련 자료만으로 다시 정함)
  C0  종목 동일 비중 (매주 다시 맞춤)
  C1  C0 에서 '4주 안에 10% 넘게 빠질 확률'(2단계 모델)이 그 주 상위 10% 인 종목을 뺌
  C2  C0 에서 상위 10% 종목의 비중을 절반으로 줄임 (나머지 비중은 합이 1이 되게 다시 맞춤)
  D   비중 ∝ 1 / 하락 확률 (확률 하한 1%)
  C0~D 는 종목 범위 둘로 따로: 'old'(옛 S&P 1500 안팎, 1,440개) 와 'wide'(시총 3억 달러 이상 전체, 2,690개)
시험 규칙: 해마다 그 해 시작 전에 결과가 끝난 자료만으로 모델을 다시 맞추고(2000년 자료부터) 2005~최근을 시험.
주간: 금요일(주 마지막 거래일) 종가로 판단, 다음 거래일 종가에 거래, 다음 판단일 다음 거래일 종가까지 보유. 미래 자료 사용 없음.
비용: 한쪽 0.1% + 슬리피지 0.05% (거래한 금액에 대해). 현금(단기국채) 쪽은 비용 없음.

    python research/backtest_algo.py [--out research/results_algo.json] [--log research/cache/backtest.log]
"""
import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
import drop_model as dm  # noqa: E402

CACHE = HERE / "cache"
H = 4                                   # 4주
STOCK_DROP, MKT_CUT = -0.10, -0.06      # 종목 10% 하락, 시장 6% 하락 (앱의 1개월 목표와 같다)
MIN_MOVE = 0.03                         # 2단계 모델은 앱과 같이 '한 주에 3% 넘게 움직인 종목-주' 로 맞춘다
FIRST_TEST, FIRST_FIT_YEAR = 2005, 2003 # 시장 확률을 바깥 표본으로 처음 낼 수 있는 해 (학습 150주 이상 필요)
THRESH_Q = 0.85                         # B 의 '확률이 높다' 기준: 훈련 구간 확률의 상위 15%
TOP_FRAC = 0.10
P_FLOOR = 0.01
COST = 0.001 + 0.0005                   # 한쪽 수수료 0.1% + 슬리피지 0.05%
WEEKS_PER_YEAR = 52
TAX_RATE, TAX_FREE_KRW, START_KRW = 0.22, 2_500_000, 100_000_000   # 해외주식 양도세 22%, 연 250만 원 공제, 시작 자금 1억 원 가정
STRATEGIES = ["A", "B50", "B0"] + [f"{s}_{u}" for u in ("old", "wide") for s in ("C0", "C1", "C2", "D")]
KEY_YEARS = (2008, 2020, 2022)


def log(msg, path=None):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


# ---------------------------------------------------------------- 자료 → 주간 표

def week_tables(daily):
    """일별 종가(날짜 x 종목) -> (주간 마지막 종가 표, 거래 체결가 표(다음 거래일 종가), 판단일, 체결일).
    주는 일요일 시작 (drop_model.weekly_close 와 같다). 마지막 주(다음 거래일이 아직 없음)는 체결가가 없다."""
    daily = daily.sort_index()
    grp = daily.groupby(daily.index.to_period("W-SAT").start_time)
    wk = grp.last()
    wk = wk.reindex(pd.date_range(wk.index.min(), wk.index.max(), freq="7D"))
    last_day = pd.Series(daily.index, index=daily.index).groupby(daily.index.to_period("W-SAT").start_time).max()
    last_day = last_day.reindex(wk.index)
    pos = daily.index.searchsorted(last_day.dropna().to_numpy(), side="right")        # 판단일 다음 거래일
    exec_day = pd.Series(pd.NaT, index=wk.index, dtype="datetime64[ns]")
    ok = pos < len(daily.index)
    exec_day.loc[last_day.dropna().index[ok]] = daily.index[pos[ok]]
    filled = daily.ffill(limit=5)
    ex = filled.reindex(exec_day.dropna().index.map(exec_day)).set_axis(exec_day.dropna().index)
    return wk, ex.reindex(wk.index), last_day, exec_day


def stock_feature_matrices(cw, spy):
    """drop_model.stock_features 와 같은 정의를 종목 전체에 한 번에 (주간 x 종목)."""
    ret = cw / cw.shift(1) - 1
    sret = spy / spy.shift(1) - 1
    var_s = sret.rolling(52, min_periods=40).var()
    beta = ret.rolling(52, min_periods=40).cov(sret).div(var_s, axis=0)
    idio = (ret.rolling(52, min_periods=40).var() - beta.pow(2).mul(var_s, axis=0)).clip(lower=1e-8)
    return {"move": ret, "lvol": np.log(ret.rolling(26, min_periods=20).std().clip(lower=1e-4)), "beta": beta,
            "ivol": np.log(np.sqrt(idio)), "max4": ret.rolling(4, min_periods=3).max(),
            "low52": cw / cw.rolling(52, min_periods=40).min() - 1, "mom": cw.shift(4) / cw.shift(52) - 1}


def tail_flag(close, h, cut):
    """h주 안(주간 종가 기준)에 한 번이라도 cut 이하로 떨어졌나 (1/0, 결과가 아직이면 NaN). research/predict_experiments6.tail_flag 와 같다."""
    path = np.fmin.reduce([(close.shift(-k) / close - 1).to_numpy() for k in range(1, h + 1)])
    flag = (path <= cut).astype(float)
    flag[~np.isfinite(path) | ~np.isfinite(close.shift(-h).to_numpy())] = np.nan
    return pd.DataFrame(flag, index=close.index, columns=close.columns)


def week_end(weeks, h=H):
    """그 주의 결과가 끝나는 날."""
    return weeks + pd.Timedelta(days=7 * h)


# ---------------------------------------------------------------- 걸어가며 다시 맞추기 (해마다 그 해 이전 자료만)

def walk_forward_market(mk, y, feats=dm.MARKET_FEATURES, first_year=FIRST_FIT_YEAR, last_year=2026, lam=10.0):
    """1단계: 해마다 그 해 시작 전에 결과가 끝난 주로 맞춘 '시장이 크게 빠질 확률'(그 해 주들의 바깥 표본 값)과
    그 해 훈련 구간 확률의 상위 THRESH_Q 분위값(B 의 기준값). 반환: (확률 Series, {연도: 기준값})."""
    wk = mk.index
    X = mk[feats].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    ends = week_end(wk)
    out = pd.Series(np.nan, index=wk)
    thr = {}
    for Y in range(first_year, last_year + 1):
        tr = (ends < pd.Timestamp(year=Y, month=1, day=1)) & ok & np.isfinite(y)
        sel = ok & (wk.year == Y)
        if tr.sum() < 150 or not sel.any():
            continue
        m = dm.fit_logit(X[tr], y[tr], lam=lam)
        out[sel] = dm.predict_logit(m, X[sel])
        thr[Y] = float(np.quantile(dm.predict_logit(m, X[tr]), THRESH_Q))
    return out, thr


def walk_forward_stock(F, drop, pm, first_year=FIRST_FIT_YEAR, last_year=2026, lam=1.0, log_path=None):
    """2단계: 해마다 그 해 시작 전에 결과가 끝난 행(한 주 3% 넘게 움직인 종목-주, first_year~)으로 맞추고, 그 해의 모든 종목-주 확률을 낸다.
    F: {특성: 주간 x 종목}, drop: 하락 표지, pm: 주간 시장 확률 Series(바깥 표본). 반환: 확률 표(주간 x 종목)."""
    weeks = drop.index
    lp_all = dm.logit(pm.reindex(weeks).to_numpy(float))
    ends = week_end(weeks)
    Pv = np.full(drop.shape, np.nan)
    move = F["move"].to_numpy(float)
    arrs = {c: F[c].to_numpy(float) for c in dm.STOCK_FEATURES}
    ok_feat = np.isfinite(lp_all)[:, None] & np.all([np.isfinite(a) for a in arrs.values()], axis=0)
    yv = drop.to_numpy(float)
    for Y in range(first_year, last_year + 1):
        cut = pd.Timestamp(year=Y, month=1, day=1)
        wmask = (ends < cut) & (weeks >= pd.Timestamp(year=first_year, month=1, day=1))
        sel_w = weeks.year == Y
        if not sel_w.any() or wmask.sum() == 0:
            continue
        tr = ok_feat & np.isfinite(yv) & (np.abs(move) >= MIN_MOVE) & wmask[:, None]
        if tr.sum() < 5000:
            continue
        ti, tj = np.nonzero(tr)
        S = dm.stock_matrix(lp_all[ti], {c: arrs[c][ti, tj] for c in dm.STOCK_FEATURES})
        model = dm.fit_logit(S, yv[ti, tj], lam=lam)
        pi, pj = np.nonzero(ok_feat & sel_w[:, None])
        Sp = dm.stock_matrix(lp_all[pi], {c: arrs[c][pi, pj] for c in dm.STOCK_FEATURES})
        Pv[pi, pj] = dm.predict_logit(model, Sp)
        log(f"2단계 {Y}: 학습 {len(ti):,}행, 예측 {len(pi):,}행", log_path)
    return pd.DataFrame(Pv, index=weeks, columns=drop.columns)


# ---------------------------------------------------------------- 규칙 → 목표 비중

def top_decile_mask(p_row, frac=TOP_FRAC):
    """한 주의 종목 확률(NaN 제외)에서 상위 frac 비중에 드는 종목. 최소 1개."""
    ok = np.isfinite(p_row)
    n = int(ok.sum())
    mask = np.zeros(len(p_row), bool)
    if n == 0:
        return mask
    k = max(1, int(round(n * frac)))
    idx = np.where(ok)[0]
    top = idx[np.argsort(-p_row[idx], kind="stable")[:k]]
    mask[top] = True
    return mask


def stock_weights(rule, p_row, elig):
    """종목 규칙별 목표 비중(합 1). elig: 거래 가능(가격 있음) 종목. 확률이 없는 종목은 대상이 아니다."""
    ok = elig & np.isfinite(p_row)
    w = np.zeros(len(p_row))
    if ok.sum() == 0:
        return w
    if rule == "C0":
        w[ok] = 1.0
    elif rule == "C1":
        keep = ok & ~top_decile_mask(np.where(ok, p_row, np.nan))
        w[keep] = 1.0
    elif rule == "C2":
        w[ok] = 1.0
        w[ok & top_decile_mask(np.where(ok, p_row, np.nan))] = 0.5
    elif rule == "D":
        w[ok] = 1.0 / np.clip(p_row[ok], P_FLOOR, None)
    else:
        raise ValueError(rule)
    s = w.sum()
    return w / s if s > 0 else w


def market_weights(rule, p_mkt, thr):
    """(SPY 비중, 현금 비중). 확률이 기준값 이상이면 B50 은 절반, B0 은 전부 현금. 확률·기준값이 없으면 SPY 100%."""
    high = np.isfinite(p_mkt) and thr is not None and p_mkt >= thr
    cut = {"B50": 0.5, "B0": 1.0}[rule] if high else 0.0
    return 1.0 - cut, cut


# ---------------------------------------------------------------- 시뮬레이션

def simulate(W, R, cash_ret, cost=COST, cash_col=None):
    """주간 다시 맞춤. W: 목표 비중(주 x 자산, 행 합 1, 행이 전부 0이면 전량 현금), R: 그 주기 자산 수익률(체결가→다음 체결가),
    cash_ret: 현금 주간 수익률. 비중은 한 주 동안 그대로 두면 가격 따라 흐른다(drift); 다시 맞출 때 바뀐 만큼(매수+매도)에 비용.
    cash_col: 현금 자산 열(비용 없음). 반환 DataFrame[gross, net, turnover(매수+매도 합 비중), cash]."""
    Wn, Rn = np.nan_to_num(W.to_numpy(float)), np.nan_to_num(R.to_numpy(float))
    n, m = Wn.shape
    gross, net, turn, cashw = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    prev = np.zeros(m)
    ci = list(W.columns).index(cash_col) if cash_col is not None else None
    first = True
    for t in range(n):
        w = Wn[t].copy()
        if w.sum() <= 0 and ci is not None:
            w[ci] = 1.0
        diff = np.abs(w - prev)
        if ci is not None:
            diff[ci] = 0.0
        if first:                                         # 처음에는 전액 현금에서 시작
            diff = np.abs(w).copy()
            if ci is not None:
                diff[ci] = 0.0
            first = False
        turn[t] = diff.sum()
        g = float((w * Rn[t]).sum())
        gross[t] = g
        net[t] = (1 - turn[t] * cost) * (1 + g) - 1
        cashw[t] = w[ci] if ci is not None else 0.0
        after = w * (1 + Rn[t])
        prev = after / after.sum() if after.sum() > 0 else w
    return pd.DataFrame({"gross": gross, "net": net, "turnover": turn, "cash": cashw}, index=W.index)


# ---------------------------------------------------------------- 성과 지표

def yearly_returns(r):
    """주간 수익률 Series(index=주) -> 달력 연도 수익률(복리)."""
    return (1 + r).groupby(r.index.year).prod() - 1


def max_drawdown(r):
    eq = (1 + r).cumprod()
    return float((eq / eq.cummax() - 1).min())


def tax_after(yearly, start_krw=START_KRW, rate=TAX_RATE, free=TAX_FREE_KRW):
    """연 수익률 → 세후. 매년 번 돈(연초 자산 기준 원화 이익)에서 연 250만 원을 뺀 만큼에 22% 를 연말에 낸다고 단순 가정
    (손실은 다음 해로 넘기지 않음, 환율 변화·실제 매도 시점·거래 단위별 계산은 무시). 반환: (세후 연수익률 Series, 최종 자산(원))."""
    wealth, out = float(start_krw), {}
    for yr, r in yearly.items():
        gain = wealth * r
        tax = rate * max(0.0, gain - free)
        out[yr] = (gain - tax) / wealth
        wealth += gain - tax
    return pd.Series(out), wealth


def tax_deferred(total_return, years, start_krw=START_KRW, rate=TAX_RATE, free=TAX_FREE_KRW):
    """사서 끝까지 보유하다 마지막에 한 번 파는 경우(A 용): 총 이익에서 250만 원만 공제하고 22%. 연 수익률로 환산."""
    end = start_krw * (1 + total_return)
    gain = end - start_krw
    end -= rate * max(0.0, gain - free)
    return (end / start_krw) ** (1 / years) - 1


def cagr(r):
    n = len(r)
    return float((1 + r).prod() ** (WEEKS_PER_YEAR / n) - 1) if n else float("nan")


def summarize(sim, cash_ret, extra_years=KEY_YEARS):
    """한 전략의 지표 모음 (비용 반영 기준, 총수익도 같이)."""
    net, gross = sim["net"], sim["gross"]
    yr = yearly_returns(net)
    after, final = tax_after(yr)
    vol = float(net.std() * np.sqrt(WEEKS_PER_YEAR))
    ex = net - cash_ret.reindex(net.index)
    n_years = len(net) / WEEKS_PER_YEAR
    return {"연수익률(비용 전)": cagr(gross), "연수익률(비용 후)": cagr(net),
            "연수익률(세금 후)": float((final / START_KRW) ** (1 / n_years) - 1),
            "최대낙폭": max_drawdown(net), "변동성": vol,
            "샤프": float(ex.mean() * WEEKS_PER_YEAR / vol) if vol > 0 else float("nan"),
            "최악의 해": {"연도": int(yr.idxmin()), "수익률": float(yr.min())},
            "특정 해": {str(y): float(yr[y]) for y in extra_years if y in yr.index},
            "연 회전율": float(sim["turnover"].mean() * WEEKS_PER_YEAR / 2),
            "현금 비중 평균": float(sim["cash"].mean()),
            "연도별": {str(y): float(v) for y, v in yr.items()},
            "연도별(세금 후)": {str(y): float(v) for y, v in after.items()}}


def excess_stats(net, ref):
    """주간 초과수익(전략 − 기준)의 연환산 평균과 t 값 (대략적인 유의성)."""
    d = (net - ref.reindex(net.index)).dropna()
    se = d.std() / np.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"연 초과수익": float(d.mean() * WEEKS_PER_YEAR), "t": float(d.mean() / se) if se and se > 0 else float("nan")}


def rank_check(p, drop, ret, frac=TOP_FRAC):
    """모델이 위험한 종목을 실제로 가려내나: 매주 확률 상위 frac 와 나머지의 (실제 4주 하락 비율, 다음 주 평균 수익) 평균.
    p, drop, ret: 같은 모양의 배열(주 x 종목). 하락 표지·수익이 없는 칸은 건너뛴다."""
    top_d, rest_d, top_r, rest_r = [], [], [], []
    for i in range(p.shape[0]):
        ok = np.isfinite(p[i])
        if ok.sum() < 20:
            continue
        top = top_decile_mask(p[i], frac)
        for mask, dl, rl in ((top, top_d, top_r), (ok & ~top, rest_d, rest_r)):
            d, r = drop[i][mask], ret[i][mask]
            if np.isfinite(d).any():
                dl.append(np.nanmean(d))
            if np.isfinite(r).any():
                rl.append(np.nanmean(r))
    f = lambda v: float(np.mean(v)) if v else float("nan")
    return {"확률 상위 10% 의 실제 하락 비율": f(top_d), "나머지의 실제 하락 비율": f(rest_d),
            "확률 상위 10% 의 주간 평균 수익": f(top_r), "나머지의 주간 평균 수익": f(rest_r)}


def market_check(pm, thr, y, valid):
    """1단계: 기준값을 넘은 주와 아닌 주의 실제 '시장 4주 안 -6%' 비율."""
    hi, lo = [], []
    for t in valid:
        if t.year in thr and np.isfinite(pm.get(t, np.nan)) and np.isfinite(y[pm.index.get_loc(t)]):
            (hi if pm[t] >= thr[t.year] else lo).append(y[pm.index.get_loc(t)])
    return {"기준값 넘은 주": len(hi), "그때 실제 비율": float(np.mean(hi)) if hi else float("nan"),
            "아닌 주": len(lo), "그때 실제 비율 ": float(np.mean(lo)) if lo else float("nan")}


# ---------------------------------------------------------------- 전체 실행

def load_inputs():
    with open(CACHE / "daily_long.pkl", "rb") as f:
        daily = pickle.load(f)["Close"].sort_index().astype("float64")
    macro = pd.read_csv(CACHE / "macro_daily.csv", parse_dates=["date"]).set_index("date")
    return daily, macro


def universes():
    u = pd.read_csv(ROOT / "data" / "universe_300m.csv", encoding="utf-8-sig")
    return {"old": set(u.loc[u["target"] == "old", "symbol"]), "wide": set(u["symbol"])}


def run(out_path, log_path=None):
    daily, macro = load_inputs()
    daily = daily.loc["1999-01-01":]
    tick = [c for c in daily.columns if not c.startswith("^") and c != "SPY"]
    log(f"종목 {len(tick)}개, 일별 {daily.index.min().date()}~{daily.index.max().date()}", log_path)
    cw, ex, last_day, exec_day = week_tables(daily[tick + ["SPY"]])
    spy_w = cw["SPY"]
    cw = cw[tick]
    credit = macro["credit"].dropna()
    mk = dm.market_features(daily["SPY"], daily["^VIX"], credit).reindex(cw.index)
    ym = tail_flag(spy_w.to_frame("SPY"), H, MKT_CUT)["SPY"].to_numpy(float)
    pm, thr = walk_forward_market(mk, ym)
    log(f"1단계 완료: 기준값 {len(thr)}년, 2005 {thr.get(2005, float('nan')):.3f}, 2022 {thr.get(2022, float('nan')):.3f}", log_path)
    F = stock_feature_matrices(cw, spy_w)
    drop = tail_flag(cw, H, STOCK_DROP)
    P = walk_forward_stock(F, drop, pm, log_path=log_path)

    # 체결 가격 → 주기 수익률 (이번 체결가 → 다음 체결가). 체결 가격이 없는 주(마지막 주)는 뺀다.
    ex_all = ex[tick + ["SPY"]]
    R_all = ex_all.shift(-1) / ex_all - 1
    R_all = R_all.where(R_all.abs() < 20)                              # 자료 오류(2000% 넘는 주간 수익)는 무시
    irx = macro["irx"].ffill().reindex(daily.index, method="ffill")
    days = (exec_day.shift(-1) - exec_day).dt.days
    cash_ret = (irx.reindex(last_day.dropna().index.map(last_day)).to_numpy() / 100 * days.reindex(last_day.dropna().index).to_numpy() / 365)
    cash_ret = pd.Series(cash_ret, index=last_day.dropna().index).reindex(cw.index)
    valid = cw.index[(cw.index >= pd.Timestamp(f"{FIRST_TEST}-01-01")) & R_all["SPY"].notna().to_numpy() & cash_ret.notna().to_numpy()]
    log(f"시험 {len(valid)}주 ({valid.min().date()}~{valid.max().date()})", log_path)

    sims, checks = {}, {}
    spy_R = R_all.loc[valid, "SPY"]
    cash_v = cash_ret.loc[valid]
    two = pd.DataFrame({"SPY": spy_R, "CASH": cash_v})
    for name in ("A", "B50", "B0"):
        Wm = pd.DataFrame(0.0, index=valid, columns=["SPY", "CASH"])
        for t in valid:
            if name == "A":
                s, c = 1.0, 0.0
            else:
                s, c = market_weights(name, pm.get(t, np.nan), thr.get(t.year))
            Wm.loc[t] = [s, c]
        sims[name] = simulate(Wm, two, cash_v, cash_col="CASH")
    for uname, members in universes().items():
        cols = [c for c in tick if c in members]
        Pu, Ru, Eu = P[cols].loc[valid].to_numpy(float), R_all.loc[valid, cols].to_numpy(float), ex.loc[valid, cols].notna().to_numpy()
        for rule in ("C0", "C1", "C2", "D"):
            Wm = np.vstack([stock_weights(rule, Pu[i], Eu[i]) for i in range(len(valid))])
            full = pd.DataFrame(np.column_stack([Wm, np.zeros(len(valid))]), index=valid, columns=cols + ["CASH"])
            R2 = pd.DataFrame(np.column_stack([Ru, cash_v.to_numpy()]), index=valid, columns=cols + ["CASH"])
            sims[f"{rule}_{uname}"] = simulate(full, R2, cash_v, cash_col="CASH")
            log(f"{rule}_{uname} 완료", log_path)
        checks[uname] = rank_check(Pu, drop.loc[valid, cols].to_numpy(float), Ru)
    checks["시장"] = market_check(pm, thr, ym, valid)
    return build_report(sims, cash_v, thr, len(valid), valid, out_path, checks)


def build_report(sims, cash_v, thr, n_weeks, valid, out_path, checks=None):
    refs = {"A": None, "B50": "A", "B0": "A"}
    for u in ("old", "wide"):
        refs.update({f"C0_{u}": "A", f"C1_{u}": f"C0_{u}", f"C2_{u}": f"C0_{u}", f"D_{u}": f"C0_{u}"})
    res = {}
    for name, sim in sims.items():
        r = summarize(sim, cash_v)
        if refs.get(name):
            r["기준 대비"] = {"기준": refs[name], **excess_stats(sim["net"], sims[refs[name]]["net"])}
        res[name] = r
    res["A"]["세금 후(끝까지 보유, 마지막에 한 번 팖)"] = tax_deferred((1 + sims["A"]["net"]).prod() - 1, n_weeks / WEEKS_PER_YEAR)
    out = {"규칙": {"가정": {"비용(한쪽)": COST, "시작 자금(원)": START_KRW, "양도세": TAX_RATE, "공제(원/년)": TAX_FREE_KRW, "B 기준 분위": THRESH_Q,
                           "상위 비율": TOP_FRAC, "확률 하한": P_FLOOR, "모델 목표": f"종목 {H}주 {STOCK_DROP:.0%}, 시장 {H}주 {MKT_CUT:.0%}"},
                 "전략": STRATEGIES},
           "시험 기간": [str(valid.min().date()), str(valid.max().date())], "주 수": n_weeks,
           "B 기준값(연도별)": {str(k): v for k, v in thr.items()}, "결과": res, "모델 확인": checks or {},
           "생존 편향": "종목은 '지금' 시총 3억 달러 이상으로 살아남은 것들이다. 그동안 망하거나 상장폐지된 종목이 없어 C·D 수익이 실제보다 좋게 나온다."}
    Path(out_path).write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False, default=lambda x: None if x != x else x), encoding="utf-8")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_algo.json"))
    ap.add_argument("--log", default=str(CACHE / "backtest.log"))
    a = ap.parse_args()
    run(a.out, a.log)
