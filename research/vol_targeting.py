"""변동성 목표(volatility targeting) 포지션 크기 시험 — "예상 변동성이 크면 덜 들고, 작으면 더 든다". 규칙 기반, AI 호출 없음. 앱·모델 파일은 바꾸지 않는다(연구만).
결과: research/results_vol_targeting.json, 설명: docs/VOL_TARGETING.md, 시험 설계 잠금: research/holdout_lock_voltarget.json (결과를 보기 전에 올려 둠)

    python -W ignore research/vol_targeting.py [--out research/results_vol_targeting.json] [--boot 2000] [--tables]

규칙(매주 금요일 종가에 판단, 그 종가까지의 자료만 사용, 다음 한 주 동안 보유):
    비중 w = min(상한, 목표변동성 / (예상변동성 x 루트52)),  예상변동성 = docs/PRICE_RANGES.md 의 섞기(최근 13주와 52주 변동성 반반)
    남는 돈은 단기국채(현금) 수익. 상한 100% = 빌리지 않음, 150% = 따로 표시한 빌리는 변형(빌린 몫에 국채금리 + 연 1%).
비교: 사서 보유(B&H), 40주 이동평균(종가가 40주 평균 위면 100%, 아니면 현금, docs/MA40W.md 와 같은 규칙).
계열: S&P 500 지수(1928–, 가격만), 미국 전체시장 총수익(Fama-French, 1926–), SPY 총수익(1993–), 나스닥(1971–, 가격만),
      CRSP 동일비중 25칸 평균(상장폐지 포함, 1926–), 시점 정확 동일비중 종목 바구니(상장폐지 종목 포함, 2017–).
운에 대한 점검: 시험 설계 잠금, 걸어가며 목표 고르기, 정상 부트스트랩 p 값 + Holm 보정, 시간을 섞은 가짜(placebo), 비용·실행 지연 민감도.
"""
import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import price_ranges as pr  # noqa: E402  (변동성 섞기 sigma_mats 를 그대로 쓴다)
import backtest_ma40w as ma  # noqa: E402  (정상 부트스트랩 색인, Holm)

OUT = HERE / "results_vol_targeting.json"
LOCK = HERE / "holdout_lock_voltarget.json"
WORLD = HERE / "cache" / "rise_signals_world.pkl"

PPY = 52
TARGETS = (0.08, 0.10, 0.12, 0.15)
CAPS = {"C100": 1.0, "C150": 1.5}                    # 100% = 빌리지 않음, 150% = 빌리는 변형(따로 표시)
PRIMARY_TARGET = 0.12
BORROW_SPREAD = 0.01                                 # 빌린 몫에 국채금리 + 연 1%
COST_BP = {"index": 10, "ew": 25}                    # 한쪽 비용(bp). 지수·ETF 10, 동일비중 바구니 25
COST_SENS = (0, 5, 10, 25, 50)
BOOT = 2000
MEAN_BLOCK = 26                                      # 정상 부트스트랩 평균 덩어리(주)
SEED = 20261227
PLACEBO_DRAWS = 1000
PLACEBO_BLOCK = 13
WF_MIN_YEARS = {"long": 10, "EW_PIT": 3}
MIN_DECADE_YEARS = 5
# 사전 성공 기준 (잠금 파일과 같다)
K_DECADE_SHARE_RET = 0.70
K_MDD_RELATIVE = 0.20                                # 최대낙폭이 20% 이상 얕아야
K_CRASH_MIN = 3                                      # 급락 4구간 중 3구간 이상(짧은 계열은 가능한 구간 전부)
K_SHARPE_LIFT = 0.05
K_DECADE_SHARE_SHARPE = 0.60
ALPHA = 0.05
CRASHES = {"2000-02": ("2000-01-01", "2002-12-31"), "2008": ("2008-01-01", "2008-12-31"),
           "2020": ("2020-01-01", "2020-12-31"), "2022": ("2022-01-01", "2022-12-31")}
SERIES = {
    "SP500_PRICE": dict(ko="S&P 500 지수(가격만)", kind="index"),
    "USMKT_TR": dict(ko="미국 전체시장 총수익(FF, 1926–)", kind="index"),
    "SPY_TR": dict(ko="SPY 총수익(1993–)", kind="index"),
    "NASDAQ": dict(ko="나스닥 종합(가격만, 1971–)", kind="index"),
    "EW25_CRSP": dict(ko="CRSP 동일비중 25칸 평균(폐지 포함, 1926–)", kind="ew"),
    "EW_PIT": dict(ko="동일비중 시점정확 바구니(폐지 포함, 2017–)", kind="ew"),
}


# ---------------------------------------------------------------- 순수 함수 (tests/test_vol_targeting.py)

def friday_label(idx):
    """날짜 -> 그 주(금요일로 끝나는 주)의 금요일 날짜."""
    return idx.to_period("W-FRI").end_time.normalize()


def weekly_last(s):
    """일별 값 Series -> 주(금요일 끝)별 마지막 값, 인덱스는 금요일."""
    s = s.dropna().sort_index()
    out = s.groupby(s.index.to_period("W-FRI")).last()
    out.index = out.index.end_time.normalize()
    return out


def weekly_compound(daily_ret):
    """일별 수익률 -> 주별 복리 수익률 (금요일 인덱스)."""
    r = daily_ret.dropna().sort_index()
    out = (1 + r).groupby(r.index.to_period("W-FRI")).prod() - 1
    out.index = out.index.end_time.normalize()
    return out


def level_from_returns(ret):
    return (1 + ret).cumprod()


def blend_sigma(ret):
    """PRICE_RANGES 의 변동성 섞기(주간 로그수익률, 최근 13주·52주 반반). 시험 결과를 그대로 쓴다."""
    lvl = pd.DataFrame({"x": level_from_returns(ret)})
    return pr.sigma_mats(lvl)[2]["x"]


def vt_weight(sigma, target, cap):
    """목표 변동성 / (예상 주간 변동성 x 루트52), 0..상한. 예상 변동성이 없으면 NaN."""
    w = target / (sigma * np.sqrt(PPY))
    return np.minimum(w, cap).where(sigma.notna())


def ma_weight(ret, n=40):
    """주 종가가 n주 단순평균보다 위면 1, 아니면 0 (평균이 아직 없으면 NaN). 판단은 그 주 종가까지만."""
    lvl = level_from_returns(ret)
    sma = lvl.rolling(n, min_periods=n).mean()
    return (lvl > sma).astype(float).where(sma.notna())


def shift_exposure(w, extra_delay=0):
    """주 t 종가에 정한 비중은 주 t+1 수익에 적용(미래 정보 금지). extra_delay 주만큼 더 늦춘다."""
    return w.shift(1 + extra_delay)


def simulate(ret, cash, e, cost_bp, spread=BORROW_SPREAD, basket_turn=None, basket_cost_bp=0.0):
    """주간 순수익률. e = 그 주 보유 비중(0..상한), ret = 자산 수익, cash = 현금 수익.
    순수익 = 현금 + e x (자산 - 현금) - 빌린 몫 x 연 1%/52 - |비중 변화| x 비용 - e x 바구니 회전율 x 바구니 비용. 첫 주 매수 비용은 모두에게 없다."""
    e = np.asarray(e, float)
    r = np.asarray(ret, float)
    c = np.asarray(cash, float)
    turn = np.abs(np.diff(e, prepend=e[0]))
    net = c + e * (r - c) - np.maximum(e - 1.0, 0.0) * spread / PPY - turn * cost_bp / 1e4
    if basket_turn is not None:
        net = net - e * np.asarray(basket_turn, float) * basket_cost_bp / 1e4
    return net, turn


def max_drawdown(net):
    eq = np.r_[1.0, np.cumprod(1.0 + np.asarray(net, float))]
    return float((eq / np.maximum.accumulate(eq) - 1.0).min())


def drawdown_stats(net):
    """최대낙폭, 바닥에서 이전 고점을 되찾기까지 주(못 찾으면 None), 가장 긴 물속(고점 아래) 기간(주)."""
    eq = np.r_[1.0, np.cumprod(1.0 + np.asarray(net, float))]
    peak = np.maximum.accumulate(eq)
    dd = eq / peak - 1.0
    i = int(dd.argmin())
    rec = None
    if dd[i] < 0:
        after = np.flatnonzero(eq[i:] >= peak[i] - 1e-12)
        rec = int(after[0]) if len(after) else None
    under = dd < -1e-12
    longest = run = 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    return float(dd[i]), rec, int(longest), int(i)


def sharpe(net, cash):
    ex = np.asarray(net, float) - np.asarray(cash, float)
    s = ex.std(ddof=1)
    return float(ex.mean() / s * np.sqrt(PPY)) if len(ex) > 10 and s > 0 else float("nan")


def metrics(net, cash, dates, e=None):
    net = np.asarray(net, float)
    yrs = max((dates[-1] - dates[0]).days / 365.25, 1e-9)
    tot = float(np.prod(1 + net) - 1)
    cagr = float((1 + tot) ** (1 / yrs) - 1) if tot > -1 else -1.0
    vol = float(net.std(ddof=1) * np.sqrt(PPY))
    mdd, rec, longest, trough = drawdown_stats(net)
    out = {"total_return": tot, "cagr": cagr, "vol": vol, "sharpe": sharpe(net, cash), "mdd": mdd,
           "ret_per_vol": cagr / vol if vol > 0 else float("nan"), "calmar": cagr / abs(mdd) if mdd < 0 else float("nan"),
           "recover_weeks": rec, "longest_underwater_weeks": longest, "years": float(yrs)}
    if rec is None and mdd < 0:
        out["recover_weeks"] = None
        out["not_recovered_weeks_after_trough"] = int(len(net) - trough)
    if e is not None:
        e = np.asarray(e, float)
        out["avg_exposure"] = float(e.mean())
        out["turnover_per_year"] = float(np.abs(np.diff(e)).sum() / yrs)
    return out


def slice_net(net, dates, lo, hi):
    m = (dates >= pd.Timestamp(lo)) & (dates <= pd.Timestamp(hi))
    return m


def holm_dict(pvals):
    return ma.holm(np.array(list(pvals.values()), float))


def stationary(n, B, seed):
    return ma.stationary_indices(n, MEAN_BLOCK, B, np.random.default_rng(seed))


def sharpe_rows(x):
    s = x.std(axis=-1, ddof=1)
    return np.where(s > 0, x.mean(axis=-1) / np.where(s > 0, s, 1) * np.sqrt(PPY), 0.0)


def mdd_rows(net_rows):
    eq = np.cumprod(1.0 + net_rows, axis=1)
    eq = np.concatenate([np.ones((eq.shape[0], 1)), eq], axis=1)
    return (eq / np.maximum.accumulate(eq, axis=1) - 1.0).min(axis=1)


def boot_tests(net_s, net_b, cash, idx):
    """사서 보유보다 낫다는 단측 부트스트랩 p 값 세 가지(가운데 맞춤): 샤프 차이, 연 평균수익 차이, 최대낙폭 개선(덜 깊은 정도)."""
    def pval(d, ds):
        return float((1 + np.sum(ds - d >= d)) / (len(ds) + 1))
    ex_s, ex_b = net_s - cash, net_b - cash
    d_sh = sharpe_rows(ex_s) - sharpe_rows(ex_b)
    ds_sh = sharpe_rows(ex_s[idx]) - sharpe_rows(ex_b[idx])
    d_ret = (net_s.mean() - net_b.mean()) * PPY
    ds_ret = (net_s[idx].mean(axis=1) - net_b[idx].mean(axis=1)) * PPY
    d_dd = max_drawdown(net_s) - max_drawdown(net_b)
    ds_dd = mdd_rows(net_s[idx]) - mdd_rows(net_b[idx])
    return {"sharpe_diff": float(d_sh), "p_sharpe": pval(d_sh, ds_sh), "ret_diff_per_year": float(d_ret), "p_return": pval(d_ret, ds_ret),
            "mdd_improvement": float(d_dd), "p_mdd": pval(d_dd, ds_dd)}


def placebo(ret, cash, e, cost_bp, basket_turn, basket_cost_bp, draws=PLACEBO_DRAWS, block=PLACEBO_BLOCK, seed=SEED):
    """비중 경로를 덩어리(13주)째 시간 순서만 섞은 가짜 1,000개: 비중 분포·평균은 같고 '언제 줄였나' 정보만 사라진다. 진짜 샤프보다 높은 가짜의 비율."""
    rng = np.random.default_rng(seed)
    n = len(e)
    nb = int(np.ceil(n / block))
    starts = np.arange(nb) * block
    sharpes, mdds, cagrs = [], [], []
    for _ in range(draws):
        order = rng.permutation(nb)
        idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts[order]])[:n]
        net, _ = simulate(ret, cash, np.asarray(e)[idx], cost_bp, basket_turn=basket_turn, basket_cost_bp=basket_cost_bp)
        sharpes.append(sharpe(net, cash))
        mdds.append(max_drawdown(net))
        cagrs.append(float(np.prod(1 + net) ** (PPY / n) - 1))
    return np.array(sharpes), np.array(mdds), np.array(cagrs)


def decade_of(dates):
    return (dates.year // 10) * 10


def share(flags):
    flags = [f for f in flags if f is not None]
    return float(np.mean(flags)) if flags else float("nan")


# ---------------------------------------------------------------- 자료

def wh_load(name, **kw):
    from data_warehouse.loader import load
    return load(name, **kw)


def daily_close(ticker, col="close"):
    d = wh_load("etf_index_daily", where=f"ticker = '{ticker}'", columns=["date", col])
    s = d.set_index(pd.to_datetime(d["date"]))[col].sort_index()
    return s[s > 0]


def cash_weekly(dates):
    """금요일 날짜 목록 -> 그 주 현금(단기국채) 수익률. 1954년부터 FRED DTB3(3개월물, 지난 금요일 금리 x 일수/365), 그 전은 Fama-French RF(일별 복리)."""
    d = wh_load("fred_series", where="series_id = 'DTB3'", columns=["date", "value"])
    y = d.set_index(pd.to_datetime(d["date"]))["value"].astype(float).sort_index().dropna()
    ff = wh_load("fama_french", where="file = 'F-F_Research_Data_Factors_daily' and name = 'RF'", columns=["date", "value"])
    rf = ff.set_index(pd.to_datetime(ff["date"]))["value"].astype(float).sort_index() / 100.0
    rf_w = weekly_compound(rf)
    dates = pd.DatetimeIndex(dates)
    prev = dates.to_series().shift(1)
    yy = y.reindex(y.index.union(dates)).ffill()
    rate = yy.reindex(prev.fillna(dates[0]).to_numpy()).to_numpy()
    days = (dates.to_series() - prev).dt.days.fillna(7).to_numpy()
    c_dtb = pd.Series(rate / 100.0 * days / 365.0, index=dates)
    c_ff = rf_w.reindex(dates)
    out = c_dtb.where(dates >= pd.Timestamp("1954-01-08"), c_ff)
    return out.fillna(c_ff).fillna(0.0)


def load_series():
    """계열 이름 -> DataFrame(ret, cash [, bturn]). 인덱스는 금요일, 수익은 그 전 금요일 종가부터 그 금요일 종가까지."""
    out = {}
    wk = {"SP500_PRICE": weekly_last(daily_close("^GSPC")), "NASDAQ": weekly_last(daily_close("^IXIC")),
          "SPY_TR": weekly_last(daily_close("SPY", "adj_close"))}
    for k, s in wk.items():
        out[k] = pd.DataFrame({"ret": s.pct_change()}).dropna()
    ff = wh_load("fama_french", where="file = 'F-F_Research_Data_Factors_daily' and name in ('Mkt-RF', 'RF')", columns=["date", "name", "value"])
    p = ff.pivot_table(index=pd.to_datetime(ff["date"]), columns="name", values="value", aggfunc="last").sort_index() / 100.0
    out["USMKT_TR"] = pd.DataFrame({"ret": weekly_compound(p["Mkt-RF"] + p["RF"])})
    q = wh_load("fama_french", where="file = '25_Portfolios_5x5_Daily' and block = 1", columns=["date", "name", "value"])
    pv = q.pivot_table(index=pd.to_datetime(q["date"]), columns="name", values="value", aggfunc="last").sort_index()
    pv = pv.where(pv > -99.0) / 100.0                                         # -99.99 는 값 없음
    out["EW25_CRSP"] = pd.DataFrame({"ret": weekly_compound(pv.mean(axis=1, skipna=True))})
    for k in out:
        out[k]["cash"] = cash_weekly(out[k].index)
    out["EW_PIT"] = pit_basket()
    return out


def basket_returns(C, min_names=60):
    """동일비중 바구니 주간 수익률(상장폐지 종목은 마지막 가격 + 규칙값까지 그대로 따라감). 그 주 마지막 종가에 '목록에 있던' 종목만(미래 정보 금지),
    다음 주 수익 = cff 다음 주 / cff - 1. 반환: DataFrame(ret, bturn=주간 한쪽 회전율, n). 인덱스는 수익이 확정되는 주(금요일)."""
    cff, tm, el = C["cff"], C["tmask"], C["elig"]
    fwd = cff.shift(-1) / cff - 1.0
    M = (el & tm & fwd.notna()).to_numpy()
    f = np.where(M, fwd.to_numpy(), 0.0)
    n = M.sum(axis=1)
    ret = np.where(n >= min_names, (f * M).sum(axis=1) / np.maximum(n, 1), np.nan)
    # 회전율: 이번 주 비중(1/N)이 수익 따라 흘러간 뒤, 다음 주 목록(1/N')으로 바꾸는 데 드는 한쪽 거래량
    Mn = np.vstack([M[1:], np.zeros((1, M.shape[1]), bool)])
    drift = np.where(M, (1.0 + f) / np.maximum(n, 1)[:, None], 0.0)
    drift = drift / np.maximum(drift.sum(axis=1, keepdims=True), 1e-12)
    nn = Mn.sum(axis=1)
    new = np.where(Mn, 1.0 / np.maximum(nn, 1)[:, None], 0.0)
    turn = 0.5 * np.abs(new - drift).sum(axis=1)
    weeks = pd.DatetimeIndex(cff.index)
    # 수익은 다음 주(금요일)에 확정, 비중은 그 주 종가에 정한 것
    lab = weeks + pd.Timedelta(days=5)
    nxt = lab.to_series().shift(-1)
    df = pd.DataFrame({"ret": ret, "bturn": turn, "n": n}, index=weeks)
    df.index = lab
    df = df.iloc[:-1].copy()                                                    # 마지막 주는 다음 주 값이 없다
    df.index = nxt.iloc[:-1].to_numpy()
    return df.dropna(subset=["ret"])


def pit_basket():
    with open(WORLD, "rb") as f:
        C = pickle.load(f)
    df = basket_returns(C)
    df["cash"] = cash_weekly(df.index)
    df["drag"] = pit_missing_failure_drag(C)
    return df


def pit_missing_failure_drag(C):
    """가격 기록이 아예 없어 바구니에 못 넣은 상장폐지 종목(실패)의 연 손실 추정(주간 환산): 실패 건수 x 규칙값 / (연 수 x 평균 종목 수). 민감도에만 쓴다."""
    term = C["terminal"]
    cnt = C["synth_reason"]
    loss = sum(cnt.get(k, 0) * -term[k] for k in ("파산", "상장 요건 미달·자진", "기타(사유 불명)") if k in cnt)
    yrs = (C["weeks"][-1] - C["weeks"][0]).days / 365.25
    names = float((C["elig"] & C["tmask"]).sum(axis=1).mean())
    return loss / yrs / names / PPY


# ---------------------------------------------------------------- 한 계열 시험

def variant_table(df, name):
    """계열 하나의 모든 변형 비중(결정 시점 비중 w)과 보유 비중 e."""
    ret = df["ret"]
    sig = blend_sigma(ret)
    w = {"BH": pd.Series(1.0, index=ret.index).where(sig.notna()), "MA40W": ma_weight(ret).where(sig.notna())}
    for t in TARGETS:
        for cname, cap in CAPS.items():
            w[f"VT{int(round(t * 100))}_{cname}"] = vt_weight(sig, t, cap)
    return sig, w


def run_series(name, df, rng_seed, B, with_extras=True):
    kind = SERIES[name]["kind"]
    cost_bp = COST_BP[kind]
    sig, w = variant_table(df, name)
    ok = sig.notna() & w["MA40W"].notna()                     # 모든 규칙이 준비된 주만(공통 표본) — 이 주들의 '다음 주'부터 평가
    first = ok.to_numpy().argmax()
    E = {k: shift_exposure(v).iloc[first + 1:] for k, v in w.items()}
    d = df.iloc[first + 1:]
    dates = d.index
    ret, cash = d["ret"].to_numpy(), d["cash"].to_numpy()
    bt = d["bturn"].to_numpy() if "bturn" in d else None
    bcost = COST_BP["ew"] if bt is not None else 0.0
    nets, turns = {}, {}
    for k, e in E.items():
        nets[k], turns[k] = simulate(ret, cash, e.to_numpy(), cost_bp, basket_turn=bt, basket_cost_bp=bcost)
    res = {"name": name, "ko": SERIES[name]["ko"], "first": str(dates[0].date()), "last": str(dates[-1].date()), "weeks": int(len(dates)),
           "cost_bp": cost_bp, "basket_cost_bp": bcost, "variants": {}}
    for k in E:
        res["variants"][k] = metrics(nets[k], cash, dates, E[k].to_numpy())
    # --- 부트스트랩 검정(모든 변형 대 사서 보유)
    idx = stationary(len(dates), B, rng_seed)
    tests = {}
    for k in E:
        if k == "BH":
            continue
        tests[k] = boot_tests(nets[k], nets["BH"], cash, idx)
    res["tests"] = tests
    prim = [f"VT{int(PRIMARY_TARGET * 100)}_C100", f"VT{int(PRIMARY_TARGET * 100)}_C150"]
    # --- 같은 평균 비중의 고정 혼합(사서 보유 + 현금): '변동성 맞춤'이 아니라 그냥 덜 들었기 때문인지
    res["static_mix"] = {}
    for pk in prim:
        avg = float(E[pk].mean())
        net, _ = simulate(ret, cash, np.full(len(dates), avg), cost_bp, basket_turn=bt, basket_cost_bp=bcost)
        res["static_mix"][pk] = {"avg_exposure": avg, **metrics(net, cash, dates, np.full(len(dates), avg)),
                                 "tests_vs_vt": boot_tests(nets[pk], net, cash, idx)}
    # --- 10년 단위·연 단위·급락
    res["decades"], res["years"], res["crashes"] = {}, {}, {}
    show = ["BH", "MA40W"] + prim
    dec = decade_of(dates)
    for dd in sorted(set(dec)):
        m = dec == dd
        if m.sum() < MIN_DECADE_YEARS * PPY * 0.9:
            continue
        res["decades"][str(dd)] = {k: metrics(nets[k][m], cash[m], dates[m]) for k in show}
        res["decades"][str(dd)]["years"] = float((dates[m][-1] - dates[m][0]).days / 365.25)
    for yy in sorted(set(dates.year)):
        m = dates.year == yy
        if m.sum() < 40:
            continue
        res["years"][str(yy)] = {k: {"ret": float(np.prod(1 + nets[k][m]) - 1), "mdd": max_drawdown(nets[k][m])} for k in show}
    for cn, (lo, hi) in CRASHES.items():
        m = slice_net(nets["BH"], dates, lo, hi)
        if m.sum() < 40 or dates[m][0] > pd.Timestamp(lo) + pd.Timedelta(days=40) or dates[m][-1] < pd.Timestamp(hi) - pd.Timedelta(days=40):
            continue
        res["crashes"][cn] = {k: {"ret": float(np.prod(1 + nets[k][m]) - 1), "mdd": max_drawdown(nets[k][m]),
                                  "avg_exposure": float(E[k].to_numpy()[m].mean())} for k in show}
    # --- 안정성: 10년 단위·연 단위에서 VT 가 BH 를 이긴 비율, 앞·뒤 절반
    res["stability"] = {}
    for pk in prim:
        dr = [res["decades"][x][pk]["cagr"] > res["decades"][x]["BH"]["cagr"] for x in res["decades"]]
        dm = [res["decades"][x][pk]["mdd"] > res["decades"][x]["BH"]["mdd"] for x in res["decades"]]
        ds = [res["decades"][x][pk]["sharpe"] > res["decades"][x]["BH"]["sharpe"] for x in res["decades"]]
        yr = [res["years"][x][pk]["ret"] > res["years"][x]["BH"]["ret"] for x in res["years"]]
        ym = [res["years"][x][pk]["mdd"] > res["years"][x]["BH"]["mdd"] for x in res["years"]]
        half = len(dates) // 2
        h1 = sharpe(nets[pk][:half], cash[:half]) > sharpe(nets["BH"][:half], cash[:half])
        h2 = sharpe(nets[pk][half:], cash[half:]) > sharpe(nets["BH"][half:], cash[half:])
        res["stability"][pk] = {"decades_n": len(dr), "decade_share_return": share(dr), "decade_share_mdd": share(dm), "decade_share_sharpe": share(ds),
                                "year_share_return": share(yr), "year_share_mdd": share(ym), "sharpe_first_half_higher": bool(h1), "sharpe_second_half_higher": bool(h2)}
    if not with_extras:
        return res, (dates, nets, cash, E)
    # --- 걸어가며 목표 고르기 (그 해 1월 1일 전 자료로 샤프가 가장 높았던 목표, 상한 1.0)
    res["walk_forward"] = {cn: walk_forward(name, dates, nets, cash, cn) for cn in CAPS}
    # --- 비용·실행 지연 민감도(주 변형)
    res["cost_sens"], res["delay"] = {}, {}
    for pk in prim + ["MA40W"]:
        res["cost_sens"][pk] = {}
        for c in COST_SENS:
            net_p, _ = simulate(ret, cash, E[pk].to_numpy(), c, basket_turn=bt, basket_cost_bp=c if bt is not None else 0.0)
            net_b, _ = simulate(ret, cash, E["BH"].to_numpy(), c, basket_turn=bt, basket_cost_bp=c if bt is not None else 0.0)
            res["cost_sens"][pk][str(c)] = {"cagr": metrics(net_p, cash, dates)["cagr"], "sharpe": sharpe(net_p, cash),
                                           "bh_cagr": metrics(net_b, cash, dates)["cagr"], "bh_sharpe": sharpe(net_b, cash)}
        e_d = shift_exposure(w[pk], 1).iloc[first + 1:].fillna(1.0 if pk != "MA40W" else 0.0)
        net_d, _ = simulate(ret, cash, e_d.to_numpy(), cost_bp, basket_turn=bt, basket_cost_bp=bcost)
        md = metrics(net_d, cash, dates, e_d.to_numpy())
        res["delay"][pk] = {"cagr": md["cagr"], "sharpe": md["sharpe"], "mdd": md["mdd"], "bh_sharpe": res["variants"]["BH"]["sharpe"]}
    # --- 시간을 섞은 가짜
    for pk in prim:
        ps, pm, pc = placebo(ret, cash, E[pk].to_numpy(), cost_bp, bt, bcost, seed=rng_seed)
        real = res["variants"][pk]
        res.setdefault("placebo", {})[pk] = {"p_sharpe": float((1 + np.sum(ps >= real["sharpe"])) / (len(ps) + 1)),
                                            "p_mdd": float((1 + np.sum(pm >= real["mdd"])) / (len(pm) + 1)),
                                            "placebo_sharpe_mean": float(ps.mean()), "placebo_sharpe_p95": float(np.quantile(ps, 0.95)),
                                            "placebo_mdd_mean": float(pm.mean()), "placebo_cagr_mean": float(pc.mean())}
    # --- 가격 없는 실패 종목 손실 민감도(바구니만)
    if "drag" in d:
        drag = float(d["drag"].iloc[0])
        res["missing_failure_sens"] = {}
        for k in ["BH", "MA40W"] + prim:
            net_k = nets[k] - E[k].to_numpy() * drag
            res["missing_failure_sens"][k] = {"cagr": metrics(net_k, cash, dates)["cagr"], "sharpe": sharpe(net_k, cash), "mdd": max_drawdown(net_k)}
        res["missing_failure_sens"]["drag_per_year"] = drag * PPY
    return res, (dates, nets, cash, E)


def walk_forward(name, dates, nets, cash, cname):
    """해마다: 그 해 1월 1일 전 자료로 샤프가 가장 높았던 목표(상한 1.0)의 그 해 수익을 이어 붙인다. 목표 전환 비용은 따로 넣지 않았다(전환 주마다 비중이 거의 같다)."""
    minyrs = WF_MIN_YEARS["EW_PIT" if name == "EW_PIT" else "long"]
    keys = [f"VT{int(round(t * 100))}_{cname}" for t in TARGETS]
    yrs = sorted(set(dates.year))
    pieces, picks, mask_all = [], {}, np.zeros(len(dates), bool)
    for y in yrs:
        past = dates < pd.Timestamp(f"{y}-01-01")
        if past.sum() < minyrs * 52:
            continue
        best = max(keys, key=lambda k: sharpe(nets[k][past], cash[past]))
        m = dates.year == y
        pieces.append(nets[best][m])
        picks[str(y)] = best
        mask_all |= m
    if not pieces:
        return None
    wf = np.concatenate(pieces)
    out = {"first": str(dates[mask_all][0].date()), "weeks": int(mask_all.sum()), "picks": picks,
           "wf": metrics(wf, cash[mask_all], dates[mask_all]), "bh": metrics(nets["BH"][mask_all], cash[mask_all], dates[mask_all]),
           "ma40w": metrics(nets["MA40W"][mask_all], cash[mask_all], dates[mask_all]),
           "primary": metrics(nets[f"VT{int(PRIMARY_TARGET * 100)}_{cname}"][mask_all], cash[mask_all], dates[mask_all])}
    pick_counts = pd.Series(list(picks.values())).value_counts().to_dict()
    out["pick_counts"] = pick_counts
    return out


# ---------------------------------------------------------------- 판정 (사전 기준)

def verdicts(allres, holm_family):
    """계열 x 주 변형(C100, C150)마다 세 가지 '이겼나'를 사전 기준으로 판정한다."""
    out = {}
    for name, res in allres.items():
        out[name] = {}
        for pk in (f"VT{int(PRIMARY_TARGET * 100)}_C100", f"VT{int(PRIMARY_TARGET * 100)}_C150"):
            v, b = res["variants"][pk], res["variants"]["BH"]
            st = res["stability"][pk]
            hp = holm_family[(name, pk)]
            crash = res["crashes"]
            n_better = sum(1 for c in crash.values() if c[pk]["mdd"] > c["BH"]["mdd"])
            need = min(K_CRASH_MIN, len(crash))
            ret_ok = (v["cagr"] > b["cagr"]) and hp["p_return"] < ALPHA and st["decade_share_return"] >= K_DECADE_SHARE_RET
            dd_ok = (v["mdd"] >= b["mdd"] * (1 - K_MDD_RELATIVE)) and hp["p_mdd"] < ALPHA and n_better >= need and len(crash) > 0
            wf = res.get("walk_forward", {}).get(pk[-4:])
            wf_ok = bool(wf and wf["wf"]["sharpe"] > wf["bh"]["sharpe"])
            dly = res["delay"][pk]
            sh_ok = ((v["sharpe"] - b["sharpe"]) >= K_SHARPE_LIFT and hp["p_sharpe"] < ALPHA and st["decade_share_sharpe"] >= K_DECADE_SHARE_SHARPE
                     and wf_ok and dly["sharpe"] > dly["bh_sharpe"])
            out[name][pk] = {"beats_return": bool(ret_ok), "beats_drawdown": bool(dd_ok), "beats_risk_adjusted": bool(sh_ok),
                             "crashes_better": n_better, "crashes_total": len(crash), "walk_forward_sharpe_higher": wf_ok,
                             "holm": hp}
    return out


def check_lock():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    assert lock["targets_annual_vol"] == list(TARGETS) and lock["caps"]["no_borrowing"] == 1.0 and lock["caps"]["leveraged_variant"] == 1.5
    assert lock["primary"]["target"] == PRIMARY_TARGET
    assert lock["headline_cost_bps_per_side"] == {"index_series": COST_BP["index"], "equal_weight_series": COST_BP["ew"]}
    assert lock["cost_sensitivity_bps"] == list(COST_SENS) and lock["borrow_spread_per_year_over_tbill"] == BORROW_SPREAD
    assert lock["bootstrap"]["mean_block_weeks"] == MEAN_BLOCK and lock["bootstrap"]["seed"] == SEED
    assert lock["placebo"]["draws"] == PLACEBO_DRAWS and lock["placebo"]["block_weeks"] == PLACEBO_BLOCK
    assert lock["crash_windows"] == {k: list(v) for k, v in CRASHES.items()}
    return lock


# ---------------------------------------------------------------- 문서용 표 (python research/vol_targeting.py --tables)

def pct(x, d=1):
    return "-" if x is None else f"{x * 100:.{d}f}%"


def make_tables(res):
    S = res["series"]
    P, L = "VT12_C100", "VT12_C150"
    nm = {"BH": "사서 보유", "MA40W": "40주 이동평균", P: "변동성 목표 12% (빌리지 않음)", L: "변동성 목표 12% (최대 150%, 빌림)"}
    out = []
    out.append("### 표 A: 전체 기간 (비용·현금수익 반영)\n\n| 계열(기간) | 규칙 | 총수익 | 연평균 | 변동성 | 샤프 | 연수익/변동성 | 최악 낙폭 | 바닥에서 회복 | 평균 비중 |\n|---|---|---|---|---|---|---|---|---|---|")
    for n, r in S.items():
        for k in ("BH", "MA40W", P, L):
            v = r["variants"][k]
            rec = "못 되찾음" if v["recover_weeks"] is None and v["mdd"] < 0 else (f"{v['recover_weeks']}주" if v["recover_weeks"] is not None else "-")
            out.append(f"| {r['ko']} {r['first'][:4]}–{r['last'][:4]} | {nm[k]} | {v['total_return'] * 100:,.0f}% | {pct(v['cagr'])} | {pct(v['vol'])} | {v['sharpe']:.2f} | {v['ret_per_vol']:.2f} | {pct(v['mdd'], 0)} | {rec} | {pct(v.get('avg_exposure'), 0)} |")
    out.append("\n### 표 B: 같은 평균 비중으로 그냥 덜 들고 있었다면 (고정 혼합) 대비\n\n| 계열 | 평균 비중 | 변동성 목표 연평균 / 샤프 / 최대낙폭 | 같은 비중 고정 연평균 / 샤프 / 최대낙폭 | 샤프 차이 p |\n|---|---|---|---|---|")
    for n, r in S.items():
        v, m = r["variants"][P], r["static_mix"][P]
        out.append(f"| {r['ko']} | {pct(m['avg_exposure'], 0)} | {pct(v['cagr'])} / {v['sharpe']:.2f} / {pct(v['mdd'], 0)} | {pct(m['cagr'])} / {m['sharpe']:.2f} / {pct(m['mdd'], 0)} | {m['tests_vs_vt']['p_sharpe']:.3f} |")
    out.append("\n### 표 C: 급락 구간 (그 구간의 총수익 / 구간 안 최대낙폭)\n\n| 계열 | 구간 | 사서 보유 | 40주 이동평균 | 변동성 목표 12% | 그때 평균 비중 |\n|---|---|---|---|---|---|")
    for n, r in S.items():
        for c, d in r["crashes"].items():
            f = lambda k: f"{pct(d[k]['ret'], 0)} / {pct(d[k]['mdd'], 0)}"
            out.append(f"| {r['ko']} | {c} | {f('BH')} | {f('MA40W')} | {f(P)} | {pct(d[P]['avg_exposure'], 0)} |")
    out.append("\n### 표 D: 10년 단위 (연평균 수익 / 최대낙폭 / 샤프) — 사서 보유 대 변동성 목표 12%(빌리지 않음) 대 40주 이동평균\n")
    for n, r in S.items():
        if len(r["decades"]) < 2:
            continue
        out.append(f"\n**{r['ko']}**\n\n| 10년 | 사서 보유 | 변동성 목표 12% | 40주 이동평균 |\n|---|---|---|---|")
        for dd, d in r["decades"].items():
            f = lambda k: f"{pct(d[k]['cagr'])} / {pct(d[k]['mdd'], 0)} / {d[k]['sharpe']:.2f}"
            out.append(f"| {dd}년대 | {f('BH')} | {f(P)} | {f('MA40W')} |")
    out.append("\n### 표 E: 얼마나 꾸준히 이겼나 (변동성 목표 12%, 빌리지 않음, 사서 보유 대비)\n\n| 계열 | 10년 단위 수 | 수익이 더 큰 10년 | 낙폭이 얕은 10년 | 샤프가 높은 10년 | 수익이 더 큰 해 | 낙폭이 얕은 해 | 샤프(앞 절반 / 뒤 절반) 더 높음 |\n|---|---|---|---|---|---|---|---|")
    for n, r in S.items():
        s = r["stability"][P]
        out.append(f"| {r['ko']} | {s['decades_n']} | {pct(s['decade_share_return'], 0)} | {pct(s['decade_share_mdd'], 0)} | {pct(s['decade_share_sharpe'], 0)} | {pct(s['year_share_return'], 0)} | {pct(s['year_share_mdd'], 0)} | {'예' if s['sharpe_first_half_higher'] else '아니오'} / {'예' if s['sharpe_second_half_higher'] else '아니오'} |")
    out.append("\n### 표 F: 운 점검 — 사서 보유보다 낫다는 단측 부트스트랩 p (Holm 보정 뒤, 36개 검정)\n\n| 계열 | 규칙 | 샤프 차이 | p(샤프) 원값 → Holm | 연 수익 차이 | p(수익) 원값 → Holm | 최대낙폭 개선 | p(낙폭) 원값 → Holm |\n|---|---|---|---|---|---|---|---|")
    for n, r in S.items():
        for k in (P, L):
            t = r["tests"][k]
            out.append(f"| {r['ko']} | {'변동성 목표 12% 빌리지 않음' if k == P else '변동성 목표 12% 최대 150%(빌림)'} | {t['sharpe_diff']:+.2f} | {t['p_sharpe']:.3f} → {t['p_sharpe_holm']:.3f} | {pct(t['ret_diff_per_year'])} | {t['p_return']:.3f} → {t['p_return_holm']:.3f} | {t['mdd_improvement'] * 100:+.0f}%p | {t['p_mdd']:.4f} → {t['p_mdd_holm']:.3f} |")
    out.append("\n40주 이동평균(참고, 같은 부트스트랩, 원값 p만; 162개 검정 Holm 뒤 값은 괄호):\n\n| 계열 | 샤프 차이 | p(샤프) | 연 수익 차이 | p(수익) | 최대낙폭 개선 | p(낙폭) |\n|---|---|---|---|---|---|---|")
    for n, r in S.items():
        t = r["tests"]["MA40W"]
        out.append(f"| {r['ko']} | {t['sharpe_diff']:+.2f} | {t['p_sharpe']:.3f} ({t['p_sharpe_holm_all']:.2f}) | {pct(t['ret_diff_per_year'])} | {t['p_return']:.3f} ({t['p_return_holm_all']:.2f}) | {t['mdd_improvement'] * 100:+.0f}%p | {t['p_mdd']:.4f} ({t['p_mdd_holm_all']:.2f}) |")
    out.append("\n### 표 G: 시간을 섞은 가짜(placebo)와 걸어가며 목표 고르기\n\n| 계열 | 가짜가 샤프 이상일 비율 | 가짜가 낙폭 이상으로 얕을 비율 | 걸어가며 고른 목표 샤프 | 사서 보유 샤프(같은 기간) | 고정 12% 샤프(같은 기간) |\n|---|---|---|---|---|---|")
    for n, r in S.items():
        pl, wf = r["placebo"][P], r["walk_forward"]["C100"]
        w = f"{wf['wf']['sharpe']:.2f} / {wf['bh']['sharpe']:.2f} / {wf['primary']['sharpe']:.2f}" if wf else "- / - / -"
        out.append(f"| {r['ko']} | {pl['p_sharpe']:.3f} | {pl['p_mdd']:.3f} | {w.split(' / ')[0]} | {w.split(' / ')[1]} | {w.split(' / ')[2]} |")
    out.append("\n### 표 H: 비용·한 주 늦게 체결·가격 없는 실패 종목 민감도 (변동성 목표 12%, 빌리지 않음; 연평균 / 샤프)\n\n| 계열 | 비용 0bp | 10bp | 25bp | 50bp | 사서 보유(50bp) | 한 주 늦게 체결 | 사서 보유(원래) |\n|---|---|---|---|---|---|---|---|")
    for n, r in S.items():
        c = r["cost_sens"][P]
        f = lambda x: f"{pct(x['cagr'])} / {x['sharpe']:.2f}"
        dl = r["delay"][P]
        out.append(f"| {r['ko']} | {f(c['0'])} | {f(c['10'])} | {f(c['25'])} | {f(c['50'])} | {pct(c['50']['bh_cagr'])} / {c['50']['bh_sharpe']:.2f} | {pct(dl['cagr'])} / {dl['sharpe']:.2f} | {pct(r['variants']['BH']['cagr'])} / {r['variants']['BH']['sharpe']:.2f} |")
    out.append("\n### 표 I: 목표 변동성별 (빌리지 않음; 연평균 / 샤프 / 최대낙폭 / 평균 비중)\n\n| 계열 | 8% | 10% | 12% | 15% |\n|---|---|---|---|---|")
    for n, r in S.items():
        cells = []
        for t in (8, 10, 12, 15):
            v = r["variants"][f"VT{t}_C100"]
            cells.append(f"{pct(v['cagr'])} / {v['sharpe']:.2f} / {pct(v['mdd'], 0)} / {pct(v['avg_exposure'], 0)}")
        out.append(f"| {r['ko']} | " + " | ".join(cells) + " |")
    if "missing_failure_sens" in S.get("EW_PIT", {}):
        m = S["EW_PIT"]["missing_failure_sens"]
        out.append(f"\n가격 기록이 전혀 없는 실패 종목의 손실(연 {m['drag_per_year'] * 100:.2f}%를 비중만큼 더 뺌) 민감도, 동일비중 바구니: 사서 보유 {pct(m['BH']['cagr'])}, 변동성 목표 12% {pct(m[P]['cagr'])}, 40주 이동평균 {pct(m['MA40W']['cagr'])}.")
    return "\n".join(out)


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
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--tables", action="store_true", help="저장된 결과 json 에서 문서용 표만 출력")
    ap.add_argument("--only", default=None, help="쉼표로 구분한 계열 이름만(시험용)")
    a = ap.parse_args(argv)
    if a.tables:
        print(make_tables(json.loads(Path(a.out).read_text(encoding="utf-8"))))
        return
    check_lock()
    data = load_series()
    names = [n for n in SERIES if (a.only is None or n in a.only.split(","))]
    allres = {}
    for i, n in enumerate(names):
        print(f"[{i + 1}/{len(names)}] {n} ...", flush=True)
        allres[n], _ = run_series(n, data[n], SEED + i, a.boot)
        r = allres[n]
        print("   ", r["first"], "-", r["last"], {k: round(v["cagr"], 4) for k, v in r["variants"].items() if k in ("BH", "MA40W", "VT12_C100", "VT12_C150")}, flush=True)
    prim = (f"VT{int(PRIMARY_TARGET * 100)}_C100", f"VT{int(PRIMARY_TARGET * 100)}_C150")
    # Holm 가족 1: 계열 x 주 변형 2 x 지표 3 (판정에 쓰임), 가족 2: 계열 x 모든 변형 x 3
    fam1 = {(n, k, m): allres[n]["tests"][k][m] for n in allres for k in prim for m in ("p_sharpe", "p_return", "p_mdd")}
    h1 = dict(zip(fam1, ma.holm(np.array(list(fam1.values()), float))))
    fam2 = {(n, k, m): allres[n]["tests"][k][m] for n in allres for k in allres[n]["tests"] for m in ("p_sharpe", "p_return", "p_mdd")}
    h2 = dict(zip(fam2, ma.holm(np.array(list(fam2.values()), float))))
    for n in allres:
        for k in allres[n]["tests"]:
            for m in ("p_sharpe", "p_return", "p_mdd"):
                allres[n]["tests"][k][m + "_holm_all"] = h2[(n, k, m)]
                if k in prim:
                    allres[n]["tests"][k][m + "_holm"] = h1[(n, k, m)]
    holm_family = {(n, k): {m: h1[(n, k, m)] for m in ("p_sharpe", "p_return", "p_mdd")} for n in allres for k in prim}
    res = {"design": json.loads(LOCK.read_text(encoding="utf-8")), "series": allres, "verdicts": verdicts(allres, holm_family),
           "n_tests_family1": len(fam1), "n_tests_family2": len(fam2)}
    Path(a.out).write_text(json.dumps(clean(res), ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", a.out)


if __name__ == "__main__":
    main()
