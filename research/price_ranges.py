"""종목별 '앞으로 1개월·6개월·1년 가격 범위'(50%·80% 범위)가 정직한지 시험한다. 규칙 기반, AI 호출 없음. 앱·모델 파일은 바꾸지 않는다(연구만).
결과: research/results_price_ranges.json, 설명: docs/PRICE_RANGES.md

    python -W ignore research/price_ranges.py [--out research/results_price_ranges.json] [--no-cache]

종목 목록: 그 주에 시가총액 3억 달러 이상이던 종목(오늘 목록 + 오늘은 작아진 살아 있는 종목 + 상장폐지 종목), research/rise_signals.py 와 같은 세계.
폐지 종목은 실제 결과로 센다(가격이 있으면 가격, 없으면 규칙값 — 가격 없는 종목은 범위를 만들 과거가 없어 본 분석에서 빠지고, 민감도로만 따로 낸다).
'범위가 정직하다' = 50% 범위에는 실제 가격이 약 50%, 80% 범위에는 약 80% 들어간다.

방법 (결과를 보기 전에 정함):
  M0 상수  : 모든 종목에 같은 범위(과거 전체 종목의 h주 수익률 분위수). 정직하지만 종목 차이를 못 본다는 기준선.
  M1 변동성: 지난 52주 주간 로그수익률 표준편차 x 루트(h주), 정규분포 분위수, 중심 0.
  M2 섞기  : 분산 = 0.5 x (최근 13주)^2 + 0.5 x (52주)^2 (최근 변동과 장기 변동 반반), 나머지는 M1.
  M3 자기 분위수: 그 종목 자신의 지난 최대 104주 안에서 끝난 h주 수익률의 25·75(10·90) 분위수 그대로(최소 30개).
  M4 보정   : M2 의 변동성으로 로그수익률을 나눈 값(z)의 분위수를, '해마다 1월 1일 전에 결과가 끝난 과거 전체'에서 걸어가며 구해 쓴다.
  M5 보정+크기·실적: M4 를 (시가총액 4칸) x (앞으로 h주 안에 실적 발표 예상 여부) 칸마다 따로.
  M6 M5 + 변동성 칸(그 주 변동성 상·중·하 3분의 1).
  M7 M5 + 시장 공포 칸(그 주 VIX 4칸: 15 미만, 15–20, 20–30, 30 이상).
미래 정보 금지: 변동성은 그 주 종가까지, 시가총액은 그때 알 수 있던 주식 수, 실적 예상은 과거 발표일만(작년 같은 분기 + 52주, 직전 + 13주),
보정 분위수는 걸어가며(그 해 1월 1일 전에 결과가 끝난 행만), VIX는 시장 가격이라 고쳐지지 않는다.
성공 기준은 아래 상수로 결과를 보기 전에 고정했다.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from statistics import NormalDist

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import rise_signals as rs  # noqa: E402  (세계 만들기·Holm 재사용)

OUT = HERE / "results_price_ranges.json"
EV_CACHE = HERE / "cache" / "price_ranges_events.pkl"
HORIZONS = rs.HORIZONS
LABEL = rs.LABEL
EVAL_START = rs.EVAL_START
LEVELS = (0.5, 0.8)
PROBS = {0.5: (0.25, 0.75), 0.8: (0.10, 0.90)}
METHODS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
METHOD_KO = {"M0": "상수 범위(기준선)", "M1": "52주 변동성 x 루트시간", "M2": "최근·장기 변동성 섞기", "M3": "종목 자신의 과거 분위수",
             "M4": "섞기 + 걸어가며 보정", "M5": "보정 + 크기·실적 칸", "M6": "보정 + 크기·실적·변동성 칸", "M7": "보정 + 크기·실적·시장공포 칸"}
SIGMA_FLOOR = 0.005                    # 주간 변동성 하한 (거래가 멈춘 듯한 종목 방지)
W_RECENT = 13
W_LONG = 52
OWN_WINDOW = 104                       # M3: 자기 과거 창(주)
OWN_MIN = 30                           # M3: 최소 관측 수
MIN_CAL_WEEKS = 26                     # 보정에 필요한 서로 다른 시작 주 수
MIN_CAL_ROWS = 20000
MIN_GROUP = 1500                       # 칸 하나에 이만큼 없으면 전체 분위수를 쓴다
MIN_NAMES_WEEK = 60
MIN_YEAR_WEEKS = 20
VIX_EDGES = [15.0, 20.0, 30.0]
SIZE_EDGES = rs.SIZE_EDGES[1:]         # 10억, 50억, 200억 (digitize 용)
CRASH_START = (pd.Timestamp("2020-02-09"), pd.Timestamp("2020-03-22"))   # 코로나 급락 직전·도중에 시작한 주들
BOOT = 2000
# ---- 성공 기준 (결과를 보기 전에 고정). 한 구간(1개월·6개월·1년)마다 모두 만족해야 '정직' ----
K1_POOLED_TOL = 0.03                   # 전체: 50%·80% 범위 적중률이 이름값에서 3%p 이내
K2_YEAR_TOL = 0.07                     # 해마다: 7%p 이내
K2_YEAR_SHARE = 0.70                   # 결과가 있는 해(20주 이상) 중 70% 이상이 7%p 이내
K3_GROUP_TOL = 0.07                    # 크기 4칸·변동성 3칸 모두 7%p 이내
K4_CRASH_80 = 0.70                     # 급락 해(2020, 2022)에도 80% 범위가 70% 이상
K4_CRASH_50 = 0.40                     # 50% 범위가 40% 이상
K5_TAIL = (0.05, 0.15)                 # 80% 범위의 위·아래 벗어남이 각각 5–15% (이름값 10%)
K6_WINKLER = 0.05                      # '쓸 만하다' = 80% 범위의 구간 점수(Winkler)가 상수 범위보다 5% 이상 좋음
NOMINAL_TAIL = {0.5: 0.25, 0.8: 0.10}


# ---------------------------------------------------------------- 순수 함수 (tests/test_price_ranges.py)

def normal_z(p):
    return NormalDist().inv_cdf(p)


def inside(ratio, lo, hi):
    """가격 비율(미래/지금)이 [exp(lo), exp(hi)] 안인가 (로그 경계)."""
    return (ratio >= np.exp(lo)) & (ratio <= np.exp(hi))


def winkler(ratio, lo, hi, alpha):
    """구간 점수(작을수록 좋음), 로그 수익률 단위: 폭 + (2/alpha) x 벗어난 만큼."""
    y = np.log(np.clip(ratio, 1e-6, None))
    w = hi - lo
    return w + (2.0 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))


def log_returns(close):
    return np.log(close / close.shift(1)).where(close.notna() & close.shift(1).notna())


def sigma_mats(close):
    r = log_returns(close)
    s52 = r.rolling(W_LONG, min_periods=40).std()
    s13 = r.rolling(W_RECENT, min_periods=10).std()
    s52 = s52.clip(lower=SIGMA_FLOOR)
    s13 = s13.clip(lower=SIGMA_FLOOR)
    blend = np.sqrt(0.5 * s13.fillna(s52) ** 2 + 0.5 * s52 ** 2)
    return s52, s13, blend


def normal_range(sigma, h, p):
    """중심 0 정규 범위: (lo, hi) 로그."""
    z = normal_z(p[1])
    return -z * sigma * np.sqrt(h), z * sigma * np.sqrt(h)


def group_quantiles(z, keys, probs, min_group=MIN_GROUP):
    """보정 행의 z 와 칸 키(Series, 같은 길이)에서 칸별 분위수 dict {키: [분위수...]} 와 전체 분위수. 행이 min_group 보다 적은 칸은 빠진다(전체로 대체)."""
    allq = np.quantile(z, probs)
    out = {}
    df = pd.DataFrame({"z": z, "k": keys})
    for k, g in df.groupby("k", sort=False):
        if len(g) >= min_group:
            out[k] = np.quantile(g["z"].to_numpy(), probs)
    return out, allq


def apply_group_quantiles(keys, qmap, allq):
    """칸 키 배열 -> (행 수 x 분위수 수) 배열, 칸이 없으면 전체 분위수."""
    res = np.tile(np.asarray(allq, float), (len(keys), 1))
    ks = pd.Series(keys)
    for k, q in qmap.items():
        m = (ks == k).to_numpy()
        if m.any():
            res[m] = q
    return res


def boot_ratio(num, den, nominal, block, B=BOOT, seed=0):
    """주별 (적중 수, 행 수)에서 적중률 = 합/합 의 순환 덩어리 부트스트랩. 반환 적중률, 95% 구간, 양쪽 p(이름값과 같다는 가설)."""
    num = np.asarray(num, float)
    den = np.asarray(den, float)
    n = len(num)
    cov = float(num.sum() / den.sum())
    if n < 2 * block:
        return {"cov": cov, "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(B, nb))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(B, -1)[:, :n]
    cs = num[idx].sum(axis=1) / den[idx].sum(axis=1)
    cen = cs - cov
    p = (1 + np.sum(np.abs(cen) >= abs(cov - nominal) - 1e-15)) / (B + 1)
    lo, hi = np.percentile(cs, [2.5, 97.5])
    return {"cov": cov, "lo": float(lo), "hi": float(hi), "p": float(p)}


def within(cov, nominal, tol):
    return bool(abs(cov - nominal) <= tol + 1e-12)


# ---------------------------------------------------------------- 자료

def load_events_cached(C):
    """실적 발표 사건(CIK 별). research/earnings_moves.py 의 함수를 그대로 쓴다(SEC 공시 색인, 폐지 회사 포함)."""
    import earnings_moves as em
    if EV_CACHE.exists():
        return pd.read_pickle(EV_CACHE)
    syms = {c[2:] for c in C["close"].columns if C["kind"][c] != "D"}
    cc = em.ticker_cik_map(syms)
    ciks = set(cc.values()) | {v for v in C["cik"].values() if v is not None}
    evs = em.load_events(ciks)
    out = {"evs": evs, "cc": cc}
    EV_CACHE.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(out, EV_CACHE)
    return out


def earnings_flags(C, ev, h):
    """(주 x 열) 불리언: 앞으로 h주 안에 실적 발표가 있을 것으로 '예상'(과거 발표일만 사용). 발표일을 못 구한 열은 False."""
    import earnings_moves as em
    weeks = C["weeks"]
    cols = list(C["close"].columns)
    out = np.zeros((len(weeks), len(cols)), bool)
    known = np.zeros(len(cols), bool)
    for j, c in enumerate(cols):
        cik = C["cik"].get(c) if C["kind"][c] == "D" else ev["cc"].get(c[2:])
        if cik is None:
            continue
        e = ev["evs"].get(int(cik))
        if e is None or len(e) < 4:
            continue
        known[j] = True
        out[:, j] = em.expected_flags(e["week"], weeks, h)
    return pd.DataFrame(out, index=weeks, columns=cols), known


def vix_weekly(weeks):
    from data_warehouse.loader import load
    d = load("etf_index_daily", where="ticker = '^VIX'", columns=["date", "adj_close"])
    s = d.set_index(pd.to_datetime(d["date"]))["adj_close"].sort_index()
    wk = s.groupby(s.index.to_period("W-SAT").start_time).last()
    return wk.reindex(weeks)


# ---------------------------------------------------------------- 행 만들기

def build_rows(C, h, s52, s13, blend, vixw, flags, known):
    close, cff, mcap, weeks = C["close"], C["cff"], C["mcap"], C["weeks"]
    ratio = cff.shift(-h) / cff
    univ = C["elig"] & C["tmask"] & s52.notna()
    univ.loc[univ.index < EVAL_START] = False
    ok = univ & ratio.notna() & (ratio > 0)
    ok.loc[ok.index > weeks[-1] - pd.Timedelta(weeks=h)] = False
    # 변동성 칸: 그 주의 목록(결과와 무관) 안에서 52주 변동성 3분의 1
    vr = s52.where(univ).rank(axis=1, pct=True)
    vg = pd.DataFrame(np.select([vr <= 1 / 3, vr <= 2 / 3, vr > 2 / 3], [0, 1, 2], default=-1), index=vr.index, columns=vr.columns).where(vr.notna())
    size = pd.DataFrame(np.digitize(np.nan_to_num(mcap.to_numpy(), nan=0.0), SIZE_EDGES), index=mcap.index, columns=mcap.columns)
    vixb = pd.Series(np.digitize(vixw.fillna(20.0).to_numpy(), VIX_EDGES), index=weeks)
    # 자기 과거 분위수 (M3): t 에서 이미 끝난 h주 수익률(t0 + h <= t), 최대 OWN_WINDOW 주
    Lh = np.log(close / close.shift(h)).where(close.notna() & close.shift(h).notna())      # t 에 끝난 h주 수익률
    win = OWN_WINDOW - h + 1
    own = {}
    for lv in LEVELS:
        for p in PROBS[lv]:
            own[p] = Lh.rolling(win, min_periods=OWN_MIN).quantile(p)
    stk = {"ratio": ratio, "s52": s52, "s13": s13, "blend": blend, "size": size, "vg": vg, "mcap": mcap}
    for p, m in own.items():
        stk[f"own{p}"] = m
    stk["earn"] = flags.astype(float)
    cols = {k: v.where(ok).stack(future_stack=True) for k, v in stk.items()}
    A = pd.DataFrame(cols).dropna(subset=["ratio"])
    A.index.names = ["week", "col"]
    A = A.reset_index()
    A["wi"] = weeks.get_indexer(A["week"])
    A["year"] = A["week"].dt.year
    A["vix"] = vixb.reindex(A["week"]).to_numpy()
    A["kind"] = A["col"].map(C["kind"])
    A["known"] = A["col"].map(dict(zip(close.columns, known)))
    A["size"] = A["size"].astype(int)
    A["vg"] = A["vg"].astype(int)
    A["earn"] = A["earn"].astype(int)
    A["logr"] = np.log(np.clip(A["ratio"], 0.01, None))
    return A


# ---------------------------------------------------------------- 범위 만들기

def make_ranges(A, h):
    """모든 방법의 (lo, hi) 로그 경계 열을 A 에 붙인다: 열 이름 {방법}_{50|80}_{lo|hi}."""
    sq = np.sqrt(h)
    for lv in LEVELS:
        tag = int(lv * 100)
        lp, hp = PROBS[lv]
        z = normal_z(hp)
        A[f"M1_{tag}_lo"], A[f"M1_{tag}_hi"] = -z * A["s52"] * sq, z * A["s52"] * sq
        A[f"M2_{tag}_lo"], A[f"M2_{tag}_hi"] = -z * A["blend"] * sq, z * A["blend"] * sq
        A[f"M3_{tag}_lo"], A[f"M3_{tag}_hi"] = A[f"own{lp}"], A[f"own{hp}"]
    return A


def calibrate(A, h, weeks, test_years):
    """M0, M4–M7 의 경계. 해마다 그 해 1월 1일 전에 결과가 끝난 행(시작 주 + h주 <= 1월 1일)만으로 분위수를 구한다."""
    probs = [PROBS[0.5][0], PROBS[0.5][1], PROBS[0.8][0], PROBS[0.8][1]]
    names = {0.25: "50_lo", 0.75: "50_hi", 0.10: "80_lo", 0.90: "80_hi"}
    ps = [0.10, 0.25, 0.75, 0.90]
    for m in ("M0", "M4", "M5", "M6", "M7"):
        for nm in names.values():
            A[f"{m}_{nm}"] = np.nan
    keysets = {"M4": lambda d: np.zeros(len(d), int),
               "M5": lambda d: (d["size"] * 2 + d["earn"]).to_numpy(),
               "M6": lambda d: ((d["size"] * 2 + d["earn"]) * 3 + d["vg"]).to_numpy(),
               "M7": lambda d: ((d["size"] * 2 + d["earn"]) * 4 + d["vix"].astype(int)).to_numpy()}
    z_all = A["logr"] / (A["blend"] * np.sqrt(h))
    info = {}
    sq = np.sqrt(h)
    for y in test_years:
        cut = pd.Timestamp(f"{y}-01-01")
        cal = (A["week"] + pd.Timedelta(weeks=h)) <= cut
        te = (A["year"] == y)
        n_cal, w_cal = int(cal.sum()), int(A.loc[cal, "wi"].nunique())
        info[int(y)] = {"보정 행": n_cal, "보정 주": w_cal}
        if n_cal < MIN_CAL_ROWS or w_cal < MIN_CAL_WEEKS or not te.any():
            continue
        # M0: 로그수익률 자체의 분위수 (종목 차이 무시)
        q0 = np.quantile(A.loc[cal, "logr"].to_numpy(), ps)
        for p, v in zip(ps, q0):
            A.loc[te, f"M0_{names[p]}"] = v
        zc = z_all[cal].to_numpy()
        for m, fn in keysets.items():
            kc = pd.Series(fn(A[cal]), index=A.index[cal])
            qmap, allq = group_quantiles(zc, kc.to_numpy(), ps)
            qte = apply_group_quantiles(fn(A[te]), qmap, allq)
            scale = (A.loc[te, "blend"] * sq).to_numpy()[:, None]
            vals = qte * scale
            for i, p in enumerate(ps):
                A.loc[te, f"{m}_{names[p]}"] = vals[:, i]
    return info


# ---------------------------------------------------------------- 평가

def eval_method(A, m, mask, h):
    """한 방법의 표본(mask) 요약: 적중률, 벗어남, 폭, 점수. 경계가 없는 행은 뺀다."""
    out = {}
    d = A[mask]
    cols = [f"{m}_{t}_{b}" for t in ("50", "80") for b in ("lo", "hi")]
    d = d.dropna(subset=cols)
    out["행 수"] = int(len(d))
    if len(d) == 0:
        return out, d
    for lv in LEVELS:
        t = int(lv * 100)
        lo, hi = d[f"{m}_{t}_lo"], d[f"{m}_{t}_hi"]
        y = np.log(np.clip(d["ratio"], 1e-6, None))
        ins = (d["ratio"] >= np.exp(lo)) & (d["ratio"] <= np.exp(hi))
        out[f"적중률{t}"] = float(ins.mean())
        out[f"아래로 벗어남{t}"] = float((d["ratio"] < np.exp(lo)).mean())
        out[f"위로 벗어남{t}"] = float((d["ratio"] > np.exp(hi)).mean())
        out[f"폭 중앙값{t}"] = float((hi - lo).median())
        out[f"아래 경계 중앙값{t}"] = float(np.exp(lo).median() - 1)
        out[f"위 경계 중앙값{t}"] = float(np.exp(hi).median() - 1)
        out[f"Winkler{t}"] = float(winkler(d["ratio"].to_numpy(), lo.to_numpy(), hi.to_numpy(), 1 - lv).mean())
        del y
    return out, d


def week_counts(d, m, t, nweeks):
    ins = ((d["ratio"] >= np.exp(d[f"{m}_{t}_lo"])) & (d["ratio"] <= np.exp(d[f"{m}_{t}_hi"]))).astype(float)
    g = pd.DataFrame({"wi": d["wi"], "ins": ins}).groupby("wi")["ins"].agg(["sum", "count"])
    g = g[g["count"] >= MIN_NAMES_WEEK]
    return g["sum"].to_numpy(), g["count"].to_numpy()


def breakdown(d, m, key, labels=None, min_rows=2000):
    out = {}
    for k, g in d.groupby(key):
        if len(g) < min_rows:
            continue
        lab = labels[int(k)] if labels else str(k)
        e = {"행 수": int(len(g))}
        for lv in LEVELS:
            t = int(lv * 100)
            e[f"적중률{t}"] = float(((g["ratio"] >= np.exp(g[f"{m}_{t}_lo"])) & (g["ratio"] <= np.exp(g[f"{m}_{t}_hi"]))).mean())
            e[f"아래 경계 중앙값{t}"] = float(np.exp(g[f"{m}_{t}_lo"]).median() - 1)
            e[f"위 경계 중앙값{t}"] = float(np.exp(g[f"{m}_{t}_hi"]).median() - 1)
        out[lab] = e
    return out


def by_year_stats(d, m):
    out = {}
    for y, g in d.groupby("year"):
        if g["wi"].nunique() < MIN_YEAR_WEEKS:
            continue
        e = {"주 수": int(g["wi"].nunique()), "행 수": int(len(g))}
        for lv in LEVELS:
            t = int(lv * 100)
            e[f"적중률{t}"] = float(((g["ratio"] >= np.exp(g[f"{m}_{t}_lo"])) & (g["ratio"] <= np.exp(g[f"{m}_{t}_hi"]))).mean())
        out[int(y)] = e
    return out


def judge(res_m, w0):
    """사전 기준 판정. res_m: 한 방법·구간의 결과 dict, w0: 상수 범위(M0)의 Winkler80 (같은 표본)."""
    pooled = all(within(res_m[f"적중률{int(lv * 100)}"], lv, K1_POOLED_TOL) for lv in LEVELS)
    ys = res_m["해별"]
    good_y = [all(within(v[f"적중률{int(lv * 100)}"], lv, K2_YEAR_TOL) for lv in LEVELS) for v in ys.values()]
    k2 = bool(len(good_y) > 0 and np.mean(good_y) >= K2_YEAR_SHARE)
    groups = list(res_m["크기별"].values()) + list(res_m["변동성별"].values())
    k3 = bool(len(groups) > 0 and all(within(g[f"적중률{int(lv * 100)}"], lv, K3_GROUP_TOL) for g in groups for lv in LEVELS))
    cr = [ys.get(y) for y in (2020, 2022)]
    k4 = bool(all(c is not None for c in cr) and all(c["적중률80"] >= K4_CRASH_80 and c["적중률50"] >= K4_CRASH_50 for c in cr))
    k5 = bool(K5_TAIL[0] <= res_m["아래로 벗어남80"] <= K5_TAIL[1] and K5_TAIL[0] <= res_m["위로 벗어남80"] <= K5_TAIL[1])
    honest = bool(pooled and k2 and k3 and k4 and k5)
    k6 = bool(w0 is not None and res_m["Winkler80"] <= (1 - K6_WINKLER) * w0)
    return {"K1 전체 3%p 이내": pooled, "K2 해마다 7%p 이내인 해 70%+": k2, "K3 크기·변동성 칸 7%p 이내": k3,
            "K4 급락 해(2020·2022)에도 버팀": k4, "K5 위·아래 벗어남 균형": k5, "정직(K1–K5 모두)": honest,
            "K6 상수 범위보다 점수 5%+ 좋음": k6, "보여줄 만함(정직 + K6)": bool(honest and k6)}


def dilution(C, h, d, m, test_years):
    """가격이 없는 폐지 종목(범위를 만들 과거가 없음)을 '실패 사건은 모두 아래로 벗어남, 인수합병은 모두 안'으로 넣어 본 80% 적중률(최악 쪽 민감도)."""
    wk = C["weeks"]
    fc = C["fail_cnt"][h].reindex(wk).fillna(0.0)
    mc = C["merge_cnt"][h].reindex(wk).fillna(0.0)
    yrs = pd.Series(wk.year, index=wk)
    sel = yrs.isin(test_years)
    ins = ((d["ratio"] >= np.exp(d[f"{m}_80_lo"])) & (d["ratio"] <= np.exp(d[f"{m}_80_hi"])))
    n, k = len(d), int(ins.sum())
    f, g = float(fc[sel].sum()), float(mc[sel].sum())
    return {"가격 있는 행": n, "가격 없는 실패 사건 행": f, "가격 없는 인수합병 행": g,
            "80% 적중률(가격 있는 행만)": k / n, "80% 적중률(실패는 벗어남, 인수합병은 안으로 넣음)": (k + g) / (n + f + g)}


# ---------------------------------------------------------------- 전체 실행

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    C = rs.build_cache(use_cache=not a.no_cache)
    weeks = C["weeks"]
    s52, s13, blend = sigma_mats(C["close"])
    ev = load_events_cached(C)
    vixw = vix_weekly(weeks)
    res = {"기준": {"구간": {LABEL[h]: h for h in HORIZONS}, "방법": METHOD_KO, "범위": {"50%": [0.25, 0.75], "80%": [0.10, 0.90]},
                  "성공 기준": {"K1 전체 허용 오차": K1_POOLED_TOL, "K2 해별 허용 오차": K2_YEAR_TOL, "K2 해 비율": K2_YEAR_SHARE, "K3 칸 허용 오차": K3_GROUP_TOL,
                            "K4 급락 해 80%·50% 최소 적중률": [K4_CRASH_80, K4_CRASH_50], "K5 위·아래 벗어남 범위": K5_TAIL, "K6 Winkler 개선": K6_WINKLER},
                  "보정 최소": {"주": MIN_CAL_WEEKS, "행": MIN_CAL_ROWS, "칸 최소 행": MIN_GROUP}},
           "구간": {}}
    allp = {}
    for h in HORIZONS:
        flags, known = earnings_flags(C, ev, h)
        A = build_rows(C, h, s52, s13, blend, vixw, flags, known)
        A = make_ranges(A, h)
        years = sorted(A["year"].unique())
        info = calibrate(A, h, weeks, years)
        have = A.dropna(subset=["M5_80_lo"])
        test_years = sorted(have["year"].unique())
        common_cols = [f"{m}_{t}_{b}" for m in METHODS for t in ("50", "80") for b in ("lo", "hi")]
        common = A.dropna(subset=common_cols)
        out_h = {"행 수(전체)": int(len(A)), "공통 표본 행 수": int(len(common)), "시험 연도": [int(y) for y in test_years], "보정 정보": info,
                 "종류별 행 수": common["kind"].value_counts().to_dict(),
                 "실적 발표일을 아는 종목 비율": float(common["known"].mean()), "방법": {}}
        wk_blk = max(h, 8)
        w0 = None
        for m in METHODS:
            r, d = eval_method(A, m, A.index.isin(common.index), h)
            r["해별"] = by_year_stats(d, m)
            r["크기별"] = breakdown(d, m, "size", rs.SIZE_LABELS)
            r["변동성별"] = breakdown(d, m, "vg", ["낮은 3분의 1", "가운데 3분의 1", "높은 3분의 1"])
            r["실적 예상별"] = breakdown(d, m, "earn", ["실적 발표 예상 없음", "실적 발표 예상 있음"])
            r["종류별"] = breakdown(d, m, "kind", None, min_rows=500)
            r["시장공포(VIX)별"] = breakdown(d, m, "vix", ["VIX<15", "VIX 15–20", "VIX 20–30", "VIX>=30"], min_rows=500)
            crash = d[(d["week"] >= CRASH_START[0]) & (d["week"] <= CRASH_START[1])]
            if len(crash):
                r["코로나 급락 시작 주(2020-02-09 – 03-22 시작)"] = {"행 수": int(len(crash)),
                    **{f"적중률{int(lv * 100)}": float(((crash["ratio"] >= np.exp(crash[f"{m}_{int(lv * 100)}_lo"])) & (crash["ratio"] <= np.exp(crash[f"{m}_{int(lv * 100)}_hi"]))).mean()) for lv in LEVELS}}
            for lv in LEVELS:
                t = int(lv * 100)
                num, den = week_counts(d, m, t, len(weeks))
                b = boot_ratio(num, den, lv, wk_blk, seed=7 * h + t)
                r[f"적중률{t} 95% 구간"] = [b["lo"], b["hi"]]
                r[f"p{t}(보정 전)"] = b["p"]
                allp[f"{LABEL[h]}|{m}|{t}"] = b["p"]
            r["가격 없는 폐지 종목 민감도"] = dilution(C, h, d, m, test_years)
            out_h["방법"][m] = r
            if m == "M0":
                w0 = r["Winkler80"]
        for m in METHODS:
            out_h["방법"][m]["판정"] = judge(out_h["방법"][m], w0)
        # 보정 없는 방법(M1, M2, M3)은 보정에 쓰이는 첫 해들도 포함한 전체 표본으로도 낸다
        full = {}
        for m in ("M1", "M2", "M3"):
            r, d = eval_method(A, m, np.ones(len(A), bool), h)
            full[m] = {k: v for k, v in r.items() if k.startswith("적중률") or k in ("행 수",)}
        out_h["보정 없는 방법의 전체 표본 적중률"] = full
        res["구간"][LABEL[h]] = out_h
        print(LABEL[h], {m: (round(out_h["방법"][m]["적중률50"], 3), round(out_h["방법"][m]["적중률80"], 3)) for m in METHODS}, flush=True)
    hp = rs.holm(allp)
    for h in HORIZONS:
        for m in METHODS:
            r = res["구간"][LABEL[h]]["방법"][m]
            for t in (50, 80):
                r[f"p{t}(Holm, {len(allp)}개)"] = hp[f"{LABEL[h]}|{m}|{t}"]
    res["Holm 검정 수"] = len(allp)
    res["정직한 방법"] = {LABEL[h]: [m for m in METHODS if res["구간"][LABEL[h]]["방법"][m]["판정"]["정직(K1–K5 모두)"]] for h in HORIZONS}
    res["보여줄 만한 방법"] = {LABEL[h]: [m for m in METHODS if res["구간"][LABEL[h]]["방법"][m]["판정"]["보여줄 만함(정직 + K6)"]] for h in HORIZONS}
    print("정직:", res["정직한 방법"])
    print("보여줄 만함:", res["보여줄 만한 방법"])
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float, allow_nan=True), encoding="utf-8")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
