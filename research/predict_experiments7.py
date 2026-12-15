"""예측력 개선 실험 7차 — 큰 하락 확률의 정확도 (앱의 공식은 바꾸지 않는다).

목표: 1주 -5% / 1개월 -10% / 12주 -20% / 6개월 -20% (다음 h주 안 주간 종가가 한 번이라도 기준 이하).
6차 진단: 틀리는 건 종목 사이 순서가 아니라 '시장 전체의 수준'(예: 1개월 -10% 실제 2022년 25% vs 2024년 13.5%)이다.
그래서 이번에는 (1) 2000년부터의 긴 학습(여러 약세장), (2) 보정 층만 매달 다시 맞추기(온라인), (3) 2단계(시장이 크게 빠질
확률 x 종목 민감도), (4) 분포 기반(변동성 -> 두꺼운 꼬리 분포에서 낙폭 확률), (5) 평균(앙상블)을 비교한다.

규칙: 그 날짜 전에 결과가 끝난 행만으로 맞추고, 설정은 2018~2021 검증(2018-01-01 전 학습)으로만 고르고(규칙은 미리 정함),
2022 이후로만 채점한다. 비교는 전부 센다(1~6차 674개 + 이번).

    python research/data_sources.py daily_long   # 1999~ 일별 종가 (한 번, 캐시)
    python research/predict_experiments7.py [--out research/results7.json]
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import predict_experiments as px  # noqa: E402
import predict_experiments3 as p3  # noqa: E402
import predict_experiments5 as p5  # noqa: E402
import predict_experiments6 as p6  # noqa: E402

CACHE = HERE / "cache"
SPLIT = px.SPLIT
VAL_CUT = pd.Timestamp("2018-01-01")
LONG_START = pd.Timestamp("2000-07-01")
BASE_START = pd.Timestamp("2018-01-01")                  # 5차 모델이 학습한 시작
PRIOR_COMPARISONS = 674
DROP = {1: -0.05, 4: -0.10, 12: -0.20, 26: -0.20}
HS = (1, 4, 12, 26)
MKT_CUT = {1: -0.03, 4: -0.06, 12: -0.10, 26: -0.12}   # 시장(SPY)이 크게 빠졌다고 보는 기준 (2단계 모델 1단계 목표)
R5 = ["lvol", "ivol", "beta", "max4", "low52", "mom"]
TALLY = []
SEED = 0


# ---------------------------------------------------------------- 자료: 긴 일별 -> 주간 패널

def load_long():
    with open(CACHE / "daily_long.pkl", "rb") as f:
        return pickle.load(f)["Close"].sort_index().astype("float64")


def weekly_from_daily(daily):
    last = p6.week_end_dates(daily.index)
    w = daily.loc[last.to_numpy()].set_axis(last.index)
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="7D"))


def market_table(daily, weeks):
    """주간 시장 상태 (그 주 마지막 거래일 값): VIX, 기간구조, 신용 스프레드, SPY 추세·낙폭·변동성."""
    last = p6.week_end_dates(daily.index)
    pick = lambda s: s.loc[last.to_numpy()].set_axis(last.index).reindex(weeks)
    spy_d, vix = daily["SPY"], daily["^VIX"]
    spy = pick(spy_d)
    sr = spy_d.pct_change(fill_method=None)
    mk = pd.DataFrame(index=weeks)
    mk["vix_l"] = np.log(pick(vix).clip(lower=5))
    mk["ts3"] = np.log(pick(daily["^VIX3M"]) / pick(vix))                    # 2006-07 부터
    mk["ts9"] = np.log(pick(daily["^VIX9D"]) / pick(vix))                    # 2011-01 부터
    cr = pd.read_csv(CACHE / "macro_daily.csv", parse_dates=["date"]).set_index("date")["credit"].ffill()
    mk["credit"] = cr.reindex(daily.index, method="ffill").loc[last.to_numpy()].set_axis(last.index).reindex(weeks)
    mk["spy_tr"] = spy / spy.rolling(40, min_periods=30).mean() - 1
    mk["spy_dd"] = spy / spy.rolling(52, min_periods=40).max() - 1
    mk["spy13"] = spy / spy.shift(13) - 1
    mk["spy_rv"] = np.log(sr.rolling(21, min_periods=15).std().loc[last.to_numpy()].set_axis(last.index).reindex(weeks).clip(lower=1e-4))
    for h, c in MKT_CUT.items():
        mk[f"m{h}"] = p6.tail_flag(spy.to_frame("SPY"), h, c)["SPY"]
    return mk, spy


def build_panel7(refresh=False):
    """(A, mk, weeks). A = 현재 S&P 1500 종목 중 |그 주 변동| >= 3% 인 종목-주 (2000-07 ~). 특성은 5차와 같은 정의, 목표는 주간 종가 기준."""
    f = CACHE / "panel7.pkl"
    if f.exists() and not refresh:
        with open(f, "rb") as fh:
            return pickle.load(fh)
    daily = load_long()
    tick = [c for c in daily.columns if not c.startswith("^") and c != "SPY"]
    C = daily[tick]
    cw = weekly_from_daily(C)
    weeks = cw.index
    mk, spy = market_table(daily, weeks)
    ret = cw / cw.shift(1) - 1
    sret = spy / spy.shift(1) - 1
    var_s = sret.rolling(52, min_periods=40).var()
    beta = ret.rolling(52, min_periods=40).cov(sret).div(var_s, axis=0)
    idio = (ret.rolling(52, min_periods=40).var() - beta ** 2 * var_s.to_numpy()[:, None]).clip(lower=1e-8)
    feats = {"move": ret, "lvol": np.log(ret.rolling(26, min_periods=20).std().clip(lower=1e-4)), "beta": beta, "ivol": np.log(np.sqrt(idio)),
             "max4": ret.rolling(4, min_periods=3).max(), "low52": cw / cw.rolling(52, min_periods=40).min() - 1,
             "mom": cw.shift(4) / cw.shift(52) - 1}
    # 일별: EWMA, GARCH(h주 평균 분산 예측). alpha·beta 는 6차에서 2022 전 자료로 고른 값
    g = json.loads((HERE / "results6.json").read_text(encoding="utf-8"))["garch"]
    r = C.pct_change(fill_method=None)
    r = r.where(r.abs() < 1.0)
    lrv = r.rolling(252, min_periods=126).var()
    s2 = pd.DataFrame(p6.garch_filter(r.to_numpy(), lrv.to_numpy(), g["alpha"], g["beta"]), index=C.index, columns=C.columns)
    phi = g["alpha"] + g["beta"]
    last = p6.week_end_dates(C.index)
    wk = lambda d: d.loc[last.to_numpy()].set_axis(last.index).reindex(weeks)
    lg = lambda x: np.log(x.clip(lower=1e-6))
    feats["lg_ewma"] = lg(np.sqrt(wk((r ** 2).ewm(alpha=0.06, min_periods=40).mean())))
    for h in HS:
        feats[f"lg_garch{h}"] = lg(np.sqrt(wk(p6.avg_var_ahead(s2, lrv, phi, 5 * h))))
    feats["nret1"] = cw.shift(-1) / cw - 1                                    # 다음 주 수익 (분포 기반 부트스트랩용)
    cols = {k: v.stack(future_stack=True) for k, v in feats.items()}
    for h, cut in DROP.items():
        cols[f"drop{h}"] = p6.tail_flag(cw, h, cut).stack(future_stack=True)
    A = pd.DataFrame(cols)
    A.index.names = ["week", "ticker"]
    A = A.reset_index()
    A = A[(A["move"].abs() >= px.MIN_MOVE) & (A["week"] >= LONG_START)]
    A = A.dropna(subset=R5 + ["lg_ewma", "lg_garch1", "lg_garch4", "lg_garch12", "lg_garch26"]).reset_index(drop=True)
    for c in mk.columns:
        if not c.startswith("m"):
            A[c] = A["week"].map(mk[c])
    out = (A, mk, weeks)
    with open(f, "wb") as fh:
        pickle.dump(out, fh)
    return out


# ---------------------------------------------------------------- 평가 도구

def jan1(y):
    return pd.Timestamp(year=int(y), month=1, day=1)


def end_date(A, h):
    """행의 결과가 끝나는 날(그 주 시작 + 7h일)."""
    return A["week"] + pd.Timedelta(days=7 * h)


def train_mask(A, h, cut, start=LONG_START):
    return ((end_date(A, h) < cut) & (A["week"] >= start) & A[f"drop{h}"].notna()).to_numpy()


def fit_pred_logit(A, h, cut, feats, start=LONG_START, lam=1.0, needs=None):
    """cut 전에 결과가 끝난 행(start~)으로 로지스틱을 맞추고 모든 행의 확률을 돌려준다(학습 행은 표본 안 값). 결측 특성 행은 NaN."""
    return fit_pred_X(A, h, cut, A[feats].to_numpy(float), start, lam)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def period_rows(A, h, cut, end, finish_by=None):
    """평가 행: cut <= 주 < end, 결과가 끝난 행. finish_by 가 있으면 결과 종료일이 그 전인 행만(검증에서 2022 이후 결과를 안 보려고)."""
    m = (A["week"] >= cut) & (A["week"] < end) & A[f"drop{h}"].notna()
    if finish_by is not None:
        m &= end_date(A, h) < finish_by
    return m.to_numpy()


def yearly(A, h, p, rows, base_p, years):
    ycol = f"drop{h}"
    y = A[ycol].to_numpy(float)
    yr = A["week"].dt.year.to_numpy()
    out = []
    for Y in years:
        m = rows & (yr == Y) & np.isfinite(p)
        if m.sum() < 500:
            continue
        out.append({"연도": int(Y), "건수": int(m.sum()), "실제": float(y[m].mean()), "예측 평균": float(p[m].mean()),
                    "수준 오차": float(p[m].mean() - y[m].mean()), "ECE": p5.ece(p[m], y[m]), "Brier": float(np.mean((p[m] - y[m]) ** 2)),
                    "기준선 Brier": float(np.mean((base_p[m] - y[m]) ** 2)), "AUC": p6.auc(p[m], y[m])})
    return out


def phase_score(A, h, p, cut, end, base_p, years, finish_by=None):
    """한 단계(검증 또는 시험)의 점수: 연도별 ECE·수준 오차, 최악 연도, 전체 ECE·Brier·AUC, 확률 범위, 기준선 대비 군집 검정."""
    rows = period_rows(A, h, cut, end, finish_by) & np.isfinite(p)
    ycol = f"drop{h}"
    y = A[ycol].to_numpy(float)
    yrs = yearly(A, h, p, rows, base_p, years)
    eces = [r["ECE"] for r in yrs if r["연도"] in years[:4]]
    lv = [r["수준 오차"] for r in yrs if r["연도"] in years[:4]]
    pr, yr_, br = p[rows], y[rows], base_p[rows]
    m, se, g, pv = p6.t_vs(p3.block_ids(A.loc[rows, "week"], h), (pr - yr_) ** 2 - (br - yr_) ** 2)
    sel = float(np.mean(eces) + np.max(eces)) if eces else float("nan")        # 선택 규칙: 연도별 ECE 평균 + 최악 연도
    return {"연도별": yrs, "연도별 ECE 평균": float(np.mean(eces)) if eces else None, "최악 연도 ECE": float(np.max(eces)) if eces else None,
            "연도별 수준 오차 표준편차": float(np.std(lv)) if lv else None, "선택 점수": sel,
            "ECE": p5.ece(pr, yr_), "Brier": float(np.mean((pr - yr_) ** 2)), "기준선 Brier": float(np.mean((br - yr_) ** 2)),
            "AUC": p6.auc(pr, yr_), "기준선 대비": m, "p(개선)": pv, "군집": g,
            "범위": {"최소": float(pr.min()), "1%": float(np.percentile(pr, 1)), "99%": float(np.percentile(pr, 99)), "최대": float(pr.max())}}


# ---------------------------------------------------------------- 온라인 보정 (보정 층만 매달 다시 맞춤)

def fit_platt(l, y, mode, lam=1.0, iters=30):
    """로짓 l 에 대한 보정. mode 'int' = 절편만(평균 일치), 'platt' = 절편+기울기(기울기는 1 쪽으로 약하게 당김). 반환 (a, b)."""
    if mode == "int":
        lo, hi = -4.0, 4.0
        t = float(y.mean())
        for _ in range(40):
            mid = (lo + hi) / 2
            if float(sigmoid(l + mid).mean()) > t:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2, 1.0
    w = np.array([0.0, 1.0])
    Z = np.column_stack([np.ones(len(l)), l])
    pen = np.diag([1e-6, lam])
    for _ in range(iters):
        p = sigmoid(Z @ w)
        s = np.clip(p * (1 - p), 1e-6, None)
        step = np.linalg.solve(Z.T @ (Z * s[:, None]) + pen, Z.T @ (y - p) - pen @ (w - np.array([0.0, 1.0])))
        w += step
        if np.abs(step).max() < 1e-7:
            break
    return float(w[0]), float(w[1])


def online_recal(A, h, p_base, cut, end, months, mode, min_rows=3000):
    """cut 이후 매달 1일: '그 날 이전에 결과가 끝난' 행 중 결과 종료일이 최근 months 개월인 행으로 보정(절편 또는 절편+기울기)을 다시 맞춰
    그 달의 행에 적용한다. 순위 모델(p_base)은 그대로. 반환 = 보정된 확률(cut 전 행은 원래 값)."""
    ycol = f"drop{h}"
    y = A[ycol].to_numpy(float)
    e = end_date(A, h)
    ok = np.isfinite(p_base) & A[ycol].notna().to_numpy()
    lg = logit(p_base)
    out = p_base.copy()
    wk = A["week"]
    starts = pd.date_range(cut, end, freq="MS")
    for i, s in enumerate(starts):
        nxt = starts[i + 1] if i + 1 < len(starts) else end
        win = ok & (e < s).to_numpy() & (e >= s - pd.DateOffset(months=months)).to_numpy()
        tgt = ((wk >= s) & (wk < nxt)).to_numpy() & np.isfinite(p_base)
        if win.sum() < min_rows or y[win].min() == y[win].max():
            continue
        a, b = fit_platt(lg[win], y[win], mode)
        out[tgt] = sigmoid(a + b * lg[tgt])
    return out


# ---------------------------------------------------------------- 변형들

MKT_FEATS = ["vix_l", "credit", "spy_tr", "spy_dd", "spy13"]
MKT_FEATS_TS = MKT_FEATS + ["ts3"]


def fit_pred_X(A, h, cut, X, start=LONG_START, lam=1.0):
    tm = train_mask(A, h, cut, start)
    ok = np.isfinite(X).all(axis=1)
    p = np.full(len(A), np.nan)
    if (tm & ok).sum() < 1000:                               # 학습 행이 없으면(예: 검증 단계의 2018~ 학습) 예측하지 않는다
        return p
    m = px.fit_logit(X[tm & ok], A[f"drop{h}"].to_numpy(float)[tm & ok], lam=lam)
    p[ok] = px.predict_logit(m, X[ok])
    return p


def pmkt_weekly(mk, h, feats, cut, mode, lam=10.0, first_year=2005):
    """1단계: 'SPY 가 h주 안에 크게(MKT_CUT) 빠질 확률'. 해마다 그 해 시작 전에 결과가 끝난 주로 다시 맞춘 바깥 표본 값(mode 'roll'),
    또는 cut 이후는 cut 에서 한 번만 맞춘 값(mode 'fixed'). cut 전 해는 두 방식 모두 해마다 다시 맞춘 값."""
    wk = mk.index
    y = mk[f"m{h}"].to_numpy(float)
    X = mk[feats].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    ends = wk + pd.Timedelta(days=7 * h)
    out = pd.Series(np.nan, index=wk)
    for Y in range(first_year, 2027):
        fit_cut = cut if (mode == "fixed" and jan1(Y) >= cut) else jan1(Y)
        tr = (ends < fit_cut) & ok & np.isfinite(y)
        sel = ok & (wk.year == Y)
        if tr.sum() < 150 or not sel.any():
            continue
        m = px.fit_logit(X[tr], y[tr], lam=lam)
        out[sel] = px.predict_logit(m, X[sel])
    return out


def two_part(A, mk, h, cut, mode, feats=MKT_FEATS, with_ts=False):
    pm = pmkt_weekly(mk, h, feats, cut, mode)
    lp = logit(A["week"].map(pm).to_numpy(float))
    X = np.column_stack([lp, A[R5].to_numpy(float), A["beta"].to_numpy(float) * lp, A["ivol"].to_numpy(float) * lp])
    return fit_pred_X(A, h, cut, X, start=jan1(2005))


_SIM = {}


def sim_min(h, nu, seed=SEED, n=200000):
    """h 걸음 랜덤워크(표준화 분산 1)의 최저 누적값 분포(정렬). nu = t 분포 자유도(None 이면 정규)."""
    key = (h, nu)
    if key not in _SIM:
        rng = np.random.default_rng(seed)
        e = rng.standard_normal((n, h)) if nu is None else rng.standard_t(nu, (n, h)) * np.sqrt((nu - 2) / nu)
        _SIM[key] = np.sort(np.cumsum(e, axis=1).min(axis=1))
    return _SIM[key]


def boot_min(h, pool, seed=SEED, n=200000):
    rng = np.random.default_rng(seed)
    e = pool[rng.integers(0, len(pool), (n, h))]
    return np.sort(np.cumsum(e, axis=1).min(axis=1))


def dist_raw(A, h, cut, nu):
    """분포 기반 원확률: GARCH 변동성 예측 -> 주간 로그수익 랜덤워크(두꺼운 꼬리 t 또는 학습 구간 표준화 잔차 부트스트랩) -> P(최저 <= ln(1+기준))."""
    sig = np.exp(A[f"lg_garch{h}"].to_numpy(float)) * np.sqrt(5.0)
    z = np.log1p(DROP[h]) / sig
    if nu == "boot":
        tr = (A["week"] + pd.Timedelta(days=7) < cut).to_numpy() & np.isfinite(A["nret1"].to_numpy(float))
        s1 = np.exp(A["lg_garch1"].to_numpy(float)) * np.sqrt(5.0)
        pool = np.log1p(A["nret1"].to_numpy(float)[tr]) / s1[tr]
        pool = pool[np.isfinite(pool)]
        pool = (pool - pool.mean()) / pool.std()
        M = boot_min(h, pool)
    else:
        M = sim_min(h, nu)
    return np.searchsorted(M, z, side="right") / len(M)


def dist_cal(A, h, cut, nu):
    """분포 기반 + Platt 보정(cut 전 결과가 끝난 행으로 logit(원확률)에 대해)."""
    p0 = dist_raw(A, h, cut, nu)
    X = logit(np.clip(p0, 1e-4, 1 - 1e-4))[:, None]
    return fit_pred_X(A, h, cut, np.where(np.isfinite(p0)[:, None], X, np.nan), start=LONG_START)


# 변형 이름 -> (가족, 만드는 함수). 가족은 앙상블에서 같은 가족을 두 번 뽑지 않기 위한 표시.
def base_variants(A, mk, h, cut):
    v = {}
    v["기준비율(긴 학습)"] = ("기준", np.full(len(A), float(A[f"drop{h}"].to_numpy(float)[train_mask(A, h, cut)].mean())))
    v["5차 모델, 2018~ 학습(기준선)"] = ("5차", fit_pred_logit(A, h, cut, R5, start=BASE_START))
    v["5차 변수, 2000~ 긴 학습"] = ("긴학습", fit_pred_logit(A, h, cut, R5))
    v["5차 변수 + GARCH 변동성, 긴 학습"] = ("긴학습", fit_pred_logit(A, h, cut, R5 + [f"lg_garch{h}"]))
    v["한 덩어리: 5차 변수 + 시장(VIX·신용·SPY), 긴 학습"] = ("한덩어리", fit_pred_logit(A, h, cut, R5 + MKT_FEATS))
    v["한 덩어리 + VIX 기간구조(2006~)"] = ("한덩어리", fit_pred_logit(A, h, cut, R5 + MKT_FEATS_TS))
    v["2단계: 시장 확률 고정 x 종목 민감도"] = ("2단계", two_part(A, mk, h, cut, "fixed"))
    v["2단계: 시장 확률 매년 다시 맞춤"] = ("2단계", two_part(A, mk, h, cut, "roll"))
    v["2단계(+VIX 기간구조) 매년"] = ("2단계", two_part(A, mk, h, cut, "roll", MKT_FEATS_TS))
    for nu in (3, 5, 8, "boot"):
        v[f"분포 기반 원확률(ν={nu})"] = ("분포", dist_raw(A, h, cut, nu))
        v[f"분포 기반 + Platt 보정(ν={nu})"] = ("분포", dist_cal(A, h, cut, nu))
    return v


ONLINE_BASES = ["5차 모델, 2018~ 학습(기준선)", "5차 변수, 2000~ 긴 학습", "2단계: 시장 확률 매년 다시 맞춤", "분포 기반 + Platt 보정(ν=5)"]
ONLINE_SETTINGS = [(m, k) for m in (6, 12, 24) for k in ("int", "platt")]


# ---------------------------------------------------------------- 여러 시작점 점검 (2022 이전만)

ORIGINS = (2010, 2014, 2018)
ORIGIN_SKIP = ("온라인",)


def run_origins(A, mk, h):
    """시험 전 점검: 학습 마감을 2010·2014·2018년으로 옮겨 가며 그 뒤 4년씩(결과가 2022 전에 끝난 행만) 같은 변형들을 채점한다.
    '시장 확률 x 종목 민감도'가 한 번(2022)만 운 좋게 맞은 게 아닌지 보려는 것이라 선택에는 쓰지 않는다. 온라인 변형은 제외."""
    out = {}
    for o in ORIGINS:
        cut, end = jan1(o), jan1(o + 4)
        years = tuple(range(o, o + 4))
        bv = base_variants(A, mk, h, cut)
        bv["5차 방식(직전 4년 학습)"] = ("5차", fit_pred_logit(A, h, cut, R5, start=jan1(o - 4)))
        bp = base_rate_p(A, h, cut, len(A))
        for n, (fam, p) in bv.items():
            if not np.isfinite(p).any() or (n.startswith("5차 모델, 2018~")):
                continue
            sc = phase_score(A, h, p, cut, end, bp, years, SPLIT)
            out.setdefault(n, {})[str(o)] = {k: sc[k] for k in ("연도별 ECE 평균", "최악 연도 ECE", "연도별 수준 오차 표준편차", "ECE", "Brier", "AUC")}
    return out


# ---------------------------------------------------------------- 한 목표 실행

PHASES = {"val": (VAL_CUT, SPLIT, (2018, 2019, 2020, 2021), SPLIT), "test": (SPLIT, jan1(2027), (2022, 2023, 2024, 2025, 2026), None)}


def online_name(base, months, kind):
    return f"{base} + 온라인({months}개월, {'절편' if kind == 'int' else '절편+기울기'})"


def build_phase(A, mk, h, ph):
    cut, end, years, fb = PHASES[ph]
    bv = base_variants(A, mk, h, cut)
    out = dict(bv)
    for b in ONLINE_BASES:
        fam, pb = bv[b]
        if not np.isfinite(pb).any():
            continue
        for months, kind in ONLINE_SETTINGS:
            out[online_name(b, months, kind)] = (fam, online_recal(A, h, pb, cut, end, months, kind))
    return out


def base_rate_p(A, h, cut, n):
    tm = train_mask(A, h, cut)
    return np.full(n, float(A[f"drop{h}"].to_numpy(float)[tm].mean()))


def ensemble_p(parts):
    return np.mean(np.vstack(parts), axis=0)


def run_target(A, mk, h):
    ycol = f"drop{h}"
    V = {ph: build_phase(A, mk, h, ph) for ph in PHASES}
    bp = {ph: base_rate_p(A, h, PHASES[ph][0], len(A)) for ph in PHASES}
    score = {ph: {} for ph in PHASES}
    for ph, (cut, end, years, fb) in PHASES.items():
        for name, (fam, p) in V[ph].items():
            if np.isfinite(p).any():
                score[ph][name] = phase_score(A, h, p, cut, end, bp[ph], years, fb)
    # --- 검증 점수로 앙상블 구성 (가족별 최고 3개, 기준·5차 가족 제외)
    cand = {n: score["val"][n]["선택 점수"] for n in score["val"] if V["val"][n][0] not in ("기준", "5차")}
    fam_best = {}
    for n, sc in sorted(cand.items(), key=lambda kv: kv[1]):
        fam_best.setdefault(V["val"][n][0], n)
    top = [n for n, _ in sorted(((n, cand[n]) for n in fam_best.values()), key=lambda kv: kv[1])][:3]
    ens_parts = {ph: ensemble_p([V[ph][n][1] for n in top]) for ph in PHASES}
    ename = "앙상블(검증 상위 3 가족 평균)"
    for ph in PHASES:
        cut, end, years, fb = PHASES[ph]
        V[ph][ename] = ("앙상블", ens_parts[ph])
        score[ph][ename] = phase_score(A, h, ens_parts[ph], cut, end, bp[ph], years, fb)
    # 앙상블 + 온라인: 검증 점수가 가장 좋은 설정
    best_set = None
    for months, kind in ONLINE_SETTINGS:
        pv = online_recal(A, h, ens_parts["val"], VAL_CUT, SPLIT, months, kind)
        sc = phase_score(A, h, pv, VAL_CUT, SPLIT, bp["val"], PHASES["val"][2], SPLIT)["선택 점수"]
        if best_set is None or sc < best_set[0]:
            best_set = (sc, months, kind)
    _, months, kind = best_set
    oname = online_name(ename, months, kind)
    for ph in PHASES:
        cut, end, years, fb = PHASES[ph]
        p = online_recal(A, h, ens_parts[ph], cut, end, months, kind)
        V[ph][oname] = ("앙상블", p)
        score[ph][oname] = phase_score(A, h, p, cut, end, bp[ph], years, fb)
    # --- 새 최고 = 검증 선택 점수가 가장 낮은 변형(기준·5차 가족 제외)
    cand = {n: score["val"][n]["선택 점수"] for n in score["val"] if V["val"][n][0] not in ("기준", "5차")}
    best = min(cand, key=cand.get)
    base5 = "5차 모델, 2018~ 학습(기준선)"
    # 5차 대비 군집 검정 (시험)
    rows = period_rows(A, h, SPLIT, jan1(2027)) & np.isfinite(V["test"][base5][1])
    y = A[ycol].to_numpy(float)
    cl = p3.block_ids(A.loc[rows, "week"], h)
    p5v = V["test"][base5][1]
    for n, (fam, p) in V["test"].items():
        if n in score["test"]:
            m, se, g, pv = p6.t_vs(cl, (p[rows] - y[rows]) ** 2 - (p5v[rows] - y[rows]) ** 2)
            score["test"][n]["5차 대비 Brier"], score["test"][n]["5차 대비 p(개선)"] = m, pv
    TALLY.extend(f"{h}|{n}" for n in score["test"])
    hind = min((n for n in score["test"] if V["test"][n][0] not in ("기준", "5차")), key=lambda n: score["test"][n]["선택 점수"])
    out = {"h": h, "기준": f"{h}주 안에 {DROP[h]:.0%} 이하(주간 종가)", "시험 건수": int(rows.sum()), "변형 수": len(score["test"]),
           "새 최고(검증 선택)": best, "시험 후 최고(참고)": hind, "앙상블 구성": top, "앙상블 온라인 설정": [months, kind],
           "여러 시작점": run_origins(A, mk, h),
           "변형": {n: {"가족": V["test"][n][0], "검증": score["val"].get(n), "시험": score["test"][n]} for n in score["test"]}}
    return out


def run_all(hs=HS):
    A, mk, weeks = build_panel7()
    res = {"패널": {"행": int(len(A)), "종목 수": int(A["ticker"].nunique()), "기간": [str(A["week"].min().date()), str(A["week"].max().date())]}, "목표": {}}
    for h in hs:
        res["목표"][str(h)] = run_target(A, mk, h)
        print("target", h, "variants", res["목표"][str(h)]["변형 수"], "tally", len(TALLY), flush=True)
    res["tally7"] = len(TALLY)
    res["tally_total"] = PRIOR_COMPARISONS + len(TALLY)
    res["bonferroni_p"] = 0.05 / res["tally_total"]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results7.json"))
    ap.add_argument("--h", type=int, nargs="*", default=list(HS))
    a = ap.parse_args()
    out = run_all(tuple(a.h))
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done; round-7 variants", out["tally7"], "total", out["tally_total"])
