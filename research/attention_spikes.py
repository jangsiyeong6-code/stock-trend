"""관심도 급증(구글 검색량·위키백과 조회수)이 앞으로의 수익률·큰 하락을 알려 주는가? (연구만. 앱 화면·모델 파일은 바꾸지 않는다. 규칙 기반, AI/LLM 없음.)
설명: docs/ATTENTION_SPIKES.md

    python -W ignore research/attention_spikes.py [--placebo 20] [--out research/results_attention_spikes.json]

설계 (결과를 보기 전에 정했다. CRITERIA, 아래 상수와 문서가 같다):
  * 종목 목록: 시점 정확 목록(data/pit_universe_spans.csv.gz, 그때 시가총액 3억 달러 이상) = 오늘 목록(S) + 폐지 종목(D, 가격이 있는 것). 가격은 research/drop_plus_failure_risk.py 의
    build_world 와 같다(자료 창고 읽기만). 낙오 종목 X 는 뺀다: 위키 연결표에 거의 없고(2종목) 구글 자료도 일부만 있어서 '있다/없다' 자체가 미래 정보(PR #37 에서 찾은 반칙)가 된다.
    분석 표본은 '그 신호 자료가 있는 종목-주'만이고, 급증 종목과 비교 종목(대조군)이 같은 표본에서 나온다. 그래서 자료가 있고 없고는 두 쪽에 똑같이 작용한다.
    티커가 다른 회사에 다시 쓰인 종목(data/ticker_reuse.csv 에서 판정 'different')은 신호에서 뺀다 (옛 회사에 새 회사의 검색·조회수가 붙는 것을 막는다).
  * 급증(그 주까지의 과거만, 같은 규칙을 두 신호에 똑같이): 이번 주 값이 직전 8주 평균의 2배 이상, 직전 8주 평균이 '지난 52주(알려진 만큼) 최고값의 5%' 이상이고 최소 눈금(구글 2, 위키 100) 이상.
    연속이면 첫 주만. 구글은 내려받는 창마다 0–100 으로 다시 맞춰지는데(창 안 최댓값 = 100, 그 최댓값은 미래에 생길 수 있다) 비율은 눈금과 무관하지만 앱 규칙의 '평소 수준 5 이상'은
    눈금에 달려 있어 미래 정보가 섞인다 -> 그 부분을 '과거 최고값 대비 5%'로 바꿨다. 앱 규칙 그대로는 민감도로 따로 낸다.
  * 결과: 그 주 종가에서 1주·4주(1개월)·12주(3개월)·26주(6개월) 뒤 수익률, 큰 하락(앱과 같은 정의: 그 기간 안 주간 종가가 한 번이라도 5%·10%·20%·20% 넘게 떨어짐), 앞으로의 변동성.
    비교 대상: 같은 주, 같은 크기 3분위, 같은 변동성 3분위, (본 분석에서는) 같은 그 주 수익률 구간 5개의 급증 없는 종목(최근 8주 급증 없음). 그 주 수익률까지 맞추는 것이 핵심이다:
    관심도 급증은 큰 가격 변동과 같이 오므로, 가격 변동만으로 설명되는 부분을 빼야 '관심도가 더 알려 주는 것'이 남는다.
  * 통계: 같은 주 묶음(13주 덩어리 부트스트랩), 홀름 보정. 사전 기준(CRITERIA): 주 시험 16칸(신호 2 x 구간 4 x 지표 2: 초과 수익률, 큰 하락 확률 차)에 홀름 p < 0.05,
    효과 크기 하한(초과 수익률 1.0%p, 큰 하락 확률 2.0%p), 해마다 방향이 같은 해가 3/4 이상.
  * 모델 시험: data/drop_model.json 의 앱 확률(그대로)을 기준으로, 급증 표시를 더하면 바깥 표본(해마다 앞으로 굴리기: 시험 연도 전에 결과가 끝난 행으로만 학습)에서 좋아지는가.
    사전 기준: Brier 상대 개선 0.5% 이상, 홀름 p < 0.05(신호 2 x 구간 4), 시험 해의 3/4 이상에서 개선, 같은 달이 아닌 같은 주 안에서 섞은 가짜 표시(위약) 95% 초과, 보정 오차(ECE) 악화 0.002 이하.
"""
import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

DATA = ROOT / "data"
OUT = HERE / "results_attention_spikes.json"

HORIZONS = (1, 4, 12, 26)
CUT = {1: 0.05, 4: 0.10, 12: 0.20, 26: 0.20}                # 앱의 큰 하락 정의 (drop_model.HORIZONS 와 같다)
HLABEL = {1: "1주", 4: "1개월(4주)", 12: "3개월(12주)", 26: "6개월(26주)"}
WINDOW, MULT = 8, 2.0
REL_FLOOR, MAX_HIST = 0.05, 52
ABS_FLOOR = {"gt": 2.0, "wiki": 100.0}                       # 구글: 정수 반올림 잡음, 위키: 주당 100회 미만의 문서는 잡음
MOVE_CUTS = (-0.05, -0.02, 0.02, 0.05)
MIN_CTRL = 5
MIN_WEEKS_TEST = 20
STRENGTH = ((2.0, 3.0, "2–3배"), (3.0, 5.0, "3–5배"), (5.0, np.inf, "5배 이상"))
GT_LAST_WEEK = pd.Timestamp("2026-12-06")                    # 앱과 같이 마지막 미완성 주는 쓰지 않는다
GT_FILES = ("weekly_us_stock_search", "weekly_us_stock_search_v3", "weekly_us_stock_search_v4", "weekly_us_stock_search_v5", "weekly_us_stock_search_v6")
MODEL_YEARS = (2023, 2024, 2025, 2026)
WIKI_LONG_YEARS = (2020, 2021, 2022, 2023, 2024, 2025, 2026)
SEED = 20261229
CRITERIA = {
    "주 시험 칸 수": 16, "홀름 p": 0.05, "초과 수익률 하한": 0.010, "큰 하락 확률 차 하한": 0.020, "해마다 같은 방향 비율": 0.75,
    "모델 Brier 상대 개선": 0.005, "모델 홀름 칸 수": 8, "모델 개선한 해 비율": 0.75, "모델 ECE 악화 한도": 0.002, "위약 95% 초과": True}


# ---------------------------------------------------------------- 순수 함수 (tests/test_attention_spikes.py)

def pit_spikes(df, abs_floor, window=WINDOW, mult=MULT, rel_floor=REL_FLOOR, max_hist=MAX_HIST):
    """주 x 종목 표 -> (급증 첫 주 bool, 배율, 직전 8주 평균, 급증 가능 표본 bool). 그 주까지의 과거만 쓴다: 직전 8주 평균, 지난 52주(알려진 만큼) 최고값.
    직전 8주가 모두 있어야 한다(없으면 급증도 비교 표본도 아님 = 배율 NaN)."""
    prev = df.shift(1)
    base = prev.rolling(window, min_periods=window).mean()
    runmax = prev.rolling(max_hist, min_periods=window).max()
    ratio = df / base.where(base > 0)
    atrisk = (base >= rel_floor * runmax) & (base >= abs_floor) & (base > 0)          # 급증이 될 수 있는 종목-주: 평소 관심도가 잡음 수준이 아님
    above = (ratio >= mult) & atrisk
    first = above & ~above.shift(1, fill_value=False)
    return first.where(base.notna()), ratio.where(base.notna()), base, atrisk

def app_spikes(df, floor=5.0, window=WINDOW, mult=MULT):
    """앱 규칙 그대로(analysis.detect_spikes): 값이 0–100 눈금으로 맞춰져 있다고 보고 평소 수준 5 이상. 눈금에 창 안 미래 최댓값이 들어 있다(민감도용)."""
    base = df.shift(1).rolling(window, min_periods=window).mean()
    above = (df >= base * mult) & (base >= floor) & (base > 0)
    return (above & ~above.shift(1, fill_value=False)).where(base.notna()), ((base >= floor) & (base > 0))


def recent_any(flag, n):
    """최근 n주(이번 주 포함)에 급증이 있었나. NaN(표본 아님)은 NaN."""
    f = flag.astype(float)
    return f.rolling(n, min_periods=1).max().where(flag.notna())


def holm(ps):
    """홀름 보정 p. 입력 순서대로 돌려준다. NaN 은 그대로 둔다."""
    p = np.asarray(ps, float)
    out = np.full(len(p), np.nan)
    idx = np.where(np.isfinite(p))[0]
    order = idx[np.argsort(p[idx])]
    m, run = len(order), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i]))
        out[i] = run
    return out


def cluster_mean_test(week_idx, x, block=13, B=2000, seed=SEED):
    """평균과 같은 주 묶음 덩어리 부트스트랩. 반환 {n, 주 수, 평균, 구간(부트스트랩 95%), p(양쪽, 부트스트랩 표준오차 정규 근사)}. 같은 주의 사건은 한 덩어리로 다룬다."""
    x = np.asarray(x, float)
    wk = np.asarray(week_idx)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return {"n": int(ok.sum()), "주": 0, "평균": float(np.nanmean(x)) if ok.any() else np.nan, "구간": [np.nan, np.nan], "p": np.nan}
    uw, inv = np.unique(wk[ok], return_inverse=True)
    s, c = np.bincount(inv, weights=x[ok]), np.bincount(inv).astype(float)
    n = len(uw)
    obs = s.sum() / c.sum()
    if n < MIN_WEEKS_TEST:                      # 주가 너무 적으면 덩어리 부트스트랩이 흉내만 내므로 p 를 내지 않는다 (예: 2017년 12월만 있는 위키 표본)
        return {"n": int(ok.sum()), "주": int(n), "평균": float(obs), "구간": [np.nan, np.nan], "p": np.nan}
    block = max(1, min(block, n // 4))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, (B, nb))
    idx = ((starts[:, :, None] + np.arange(block)[None, None, :]) % n).reshape(B, -1)[:, :n]
    means = s[idx].sum(1) / c[idx].sum(1)
    se = float(means.std())
    p = float(math.erfc(abs(obs) / se / math.sqrt(2))) if se > 0 else (1.0 if obs == 0 else 0.0)      # 덩어리 부트스트랩 표준오차로 낸 정규 근사 p (표본 수 3,000 이상이라 쓸 만하고, 0.0005 미만도 구분된다)
    return {"n": int(ok.sum()), "주": int(n), "평균": float(obs), "구간": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))], "p": p}


def bucket(values, cuts):
    """값 -> 0..len(cuts) 구간 번호 (NaN 은 -1)."""
    v = np.asarray(values, float)
    b = np.searchsorted(np.asarray(cuts, float), v, side="right")
    return np.where(np.isfinite(v), b, -1)


def excess_vs_controls(df, is_event, cell_cols, value_cols, min_ctrl=MIN_CTRL):
    """사건 행마다 '같은 칸(cell_cols)의 비교 종목(급증 아님) 평균'을 빼 초과값을 만든다. 비교 종목이 min_ctrl 개 미만인 칸은 NaN.
    df: 행 = 종목-주. is_event: 사건(True) / 비교 종목(False) 구분 bool 배열 (둘 다 아닌 행은 df 에서 미리 뺀다)."""
    key = np.zeros(len(df), dtype=np.int64)
    for c in cell_cols:
        v = df[c].to_numpy().astype(np.int64)
        key = key * (int(v.max()) + 2) + (v + 1)
    key = pd.Series(key, index=df.index)
    ctrl = df.loc[~is_event, value_cols].copy()
    ctrl["_k"] = key[~is_event].to_numpy()
    g = ctrl.groupby("_k")
    mean, cnt = g[value_cols].mean(), g[value_cols].count()
    ev = df.loc[is_event, value_cols].copy()
    ev["_k"] = key[is_event].to_numpy()
    out = pd.DataFrame(index=ev.index)
    for c in value_cols:
        m = ev["_k"].map(mean[c])
        n = ev["_k"].map(cnt[c])
        out[c] = (ev[c] - m).where(n >= min_ctrl)
    return out


def brier_of(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    return float(np.mean((p - y) ** 2))


# ---------------------------------------------------------------- 1. 자료 (세계, 신호)

def load_world():
    import drop_plus_failure_risk as dpfr
    W = dpfr.build_world()
    return dpfr, W


def reuse_bad_symbols():
    """티커가 다른 회사에 다시 쓰인 종목 (신호에서 뺀다)."""
    r = pd.read_csv(DATA / "ticker_reuse.csv")
    return set(r.loc[r["verdict"] == "different", "ticker"].astype(str))


def column_symbols(W):
    """세계 열 이름 -> 신호 자료의 종목 코드. S 는 그대로, D(D<cik>)는 시점 목록 표의 코드. 코드에 @ 가 붙은 것(같은 코드 충돌)은 없다."""
    sp = pd.read_csv(DATA / "pit_universe_spans.csv.gz")
    dmap = {f"D{int(r.cik)}": str(r.symbol) for r in sp[sp["kind"] == "D"].dropna(subset=["cik"]).itertuples()}
    bad = reuse_bad_symbols()
    out = {}
    for c in W.close.columns:
        s = dmap.get(c) if W.kind[c] == "D" else c
        if s and "@" not in s and s not in bad:
            out[c] = s
    return out


def load_gt(weeks):
    """구글 검색량 5개 파일 -> 주 x 종목 (한 종목이 여러 파일이면 빈칸이 적은 쪽). 앱처럼 마지막 미완성 주는 뺀다."""
    best = {}
    for f in GT_FILES:
        d = pd.read_csv(DATA / f"{f}.csv", index_col=0)
        d.index = pd.to_datetime(d.index)
        for c in d.columns:
            if c not in best or d[c].isna().sum() < best[c].isna().sum():
                best[c] = d[c]
    g = pd.DataFrame(best).reindex(weeks)
    return g.loc[:, :].where(pd.Series(g.index <= GT_LAST_WEEK, index=g.index), axis=0)


def load_wiki(weeks):
    w = pd.read_csv(DATA / "wikipedia_pageviews_weekly.csv.gz", index_col=0)
    w.index = pd.to_datetime(w.index)
    return w.reindex(weeks)


def to_world(sig, colsym, weeks, columns):
    """신호 표(종목 코드 열) -> 세계 열 순서의 표. 자료가 없는 열은 NaN."""
    out = pd.DataFrame(np.nan, index=weeks, columns=columns)
    for c, s in colsym.items():
        if s in sig.columns:
            out[c] = sig[s].to_numpy()
    return out


def build_signals(W):
    colsym = column_symbols(W)
    gt = to_world(load_gt(W.weeks), colsym, W.weeks, W.close.columns)
    wiki = to_world(load_wiki(W.weeks), colsym, W.weeks, W.close.columns)
    sig = {}
    for name, raw in (("gt", gt), ("wiki", wiki)):
        first, ratio, base, atrisk = pit_spikes(raw, ABS_FLOOR[name])
        sig[name] = {"raw": raw, "spike": first, "ratio": ratio, "base": base, "atrisk": atrisk.astype(float).where(base.notna()), "recent8": recent_any(first, 8), "recent4": recent_any(first, 4)}
    # 앱 규칙 그대로 (민감도): 구글은 파일 눈금 그대로, 위키는 종목별 전체 기간 최댓값 = 100 (앱 위키 급증 표와 같다)
    sig["gt"]["app"], ar = app_spikes(gt)
    sig["gt"]["app_atrisk"] = ar.astype(float).where(sig["gt"]["base"].notna())
    wmax = wiki.max()
    sig["wiki"]["app"], ar = app_spikes(wiki.div(wmax.where(wmax > 0)) * 100.0)
    sig["wiki"]["app_atrisk"] = ar.astype(float).where(sig["wiki"]["base"].notna())
    for n in sig:
        sig[n]["app_recent8"] = recent_any(sig[n]["app"], 8)
    return sig


def news_labels():
    """(종목, 주) -> 뉴스 원인 구분. 'none' = 조사했지만 뉴스 없음, 'earnings' = 실적·매출 전망, 'other' = 그 밖의 원인 뉴스. 표에 없으면 라벨 없음."""
    d = pd.read_csv(DATA / "news_classification_v3_v4.csv")
    wk = pd.to_datetime(d["급증한 주(일요일 시작)"], errors="coerce")
    cls = d["분류"].astype(str)
    lab = np.where(cls == "조사했지만 뉴스 없음", "none", np.where(cls == "실적·매출 전망", "earnings", np.where(cls.isin(["미확인", "nan"]), "", "other")))
    return {(t, w): l for t, w, l in zip(d["종목"], wk, lab) if l and pd.notna(w)}


# ---------------------------------------------------------------- 2. 긴 표 (종목-주 한 줄)

def build_long(dpfr, W, sig, lag=0, kinds=("S", "D")):
    """그 주에 목록에 있고 특성이 다 있는 종목-주. 결과(수익률, 큰 하락, 변동성)는 lag 주 늦춰 잰다(lag=1: 급증 주가 끝난 다음 주 종가에서 시작)."""
    import delisted_measure as dmz
    sf = dmz.stock_feature_frames(W.close, W.spy)
    cap = dpfr.shares_caps(W)
    fl = pd.read_csv(DATA / "delisted_events.csv").groupby("cik")["float_usd"].first()     # 폐지 종목의 크기: 사건표의 공개 유통 시가총액(고정값)
    for c in W.close.columns:
        if W.kind[c] == "D":
            cap[c] = float(fl.get(W.cik[c], np.nan))
    cap = cap.where(W.elig)
    size_b = np.floor(cap.rank(axis=1, pct=True) * 3).clip(upper=2)
    vol_rank = sf["lvol"].where(W.elig).rank(axis=1, pct=True)
    vol_b = np.floor(vol_rank * 3).clip(upper=2)
    ret = W.close / W.close.shift(1) - 1
    cols = {}
    for h in HORIZONS:
        fwd, _, drop = dmz.outcomes(W, h, CUT[h])
        vol = (ret.abs().shift(-1) if h == 1 else ret.rolling(h, min_periods=h).std().shift(-h))
        for nm, m in ((f"ret{h}", fwd), (f"drop{h}", drop), (f"vol{h}", vol.where(fwd.notna()))):
            cols[nm] = m.shift(-lag) if lag else m
    ok = W.elig & np.isfinite(sf["move"]) & np.isfinite(sf["lvol"]) & size_b.notna() & vol_b.notna()
    ok &= pd.DataFrame({c: W.kind[c] in kinds for c in W.close.columns}, index=W.weeks)
    mv = pd.DataFrame(bucket(sf["move"].to_numpy(), MOVE_CUTS), index=W.weeks, columns=W.close.columns)
    r, c = np.where(ok.to_numpy())
    L = pd.DataFrame({"wk": r, "week": W.weeks[r], "col": W.close.columns[c].to_numpy(), "move": sf["move"].to_numpy()[r, c], "size": size_b.to_numpy()[r, c].astype(int),
                      "vol": vol_b.to_numpy()[r, c].astype(int), "mvb": mv.to_numpy()[r, c], "kind": [W.kind[x] for x in W.close.columns[c]]})
    for nm, m in cols.items():
        L[nm] = m.to_numpy()[r, c]
    for name, s in sig.items():
        for k in ("spike", "recent8", "recent4", "ratio", "app", "app_recent8", "atrisk", "app_atrisk"):
            L[f"{name}_{k}"] = s[k].astype(float).to_numpy()[r, c]
    return L


# ---------------------------------------------------------------- 3. 사건 연구

def metric_frames(L, name, spike_col, schemes=("move", "plain")):
    """한 신호의 초과값 표: 구간 h 마다 ret, drop, vol 의 초과(사건 - 같은 칸 비교 종목 평균)."""
    S = L[L[f"{name}_atrisk" if spike_col == "spike" else f"{name}_app_atrisk"] == 1].reset_index(drop=True)      # 급증이 될 수 있는(평소 관심도가 잡음 수준이 아닌) 종목-주만: 비교 종목도 같은 조건
    ev = (S[f"{name}_{spike_col}"] == 1).to_numpy()
    ctrl_ok = (S[f"{name}_recent8" if spike_col == "spike" else f"{name}_app_recent8"] == 0).to_numpy()
    use = ev | ctrl_ok
    S = S[use].reset_index(drop=True)
    ev = ev[use]
    vals = [f"{k}{h}" for h in HORIZONS for k in ("ret", "drop", "vol")]
    out = {}
    for sc in schemes:
        cells = ["wk", "size", "vol"] + (["mvb"] if sc == "move" else [])
        out[sc] = excess_vs_controls(S, ev, cells, vals)
    return S, ev, out


def summarize(events, ex, mask, h, label=None):
    """사건 중 mask 인 것의 h 구간 지표 3개의 평균, 구간, p (같은 주 묶음)."""
    blk = 13 if h <= 12 else 26
    wk = events["wk"].to_numpy()[mask]
    res = {}
    for k, nm in (("ret", "초과 수익률"), ("drop", "큰 하락 확률 차"), ("vol", "초과 변동성")):
        x = ex[f"{k}{h}"].to_numpy()[mask]
        t = cluster_mean_test(wk, x, block=blk)
        if k == "ret":
            t["중앙값"] = float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan
        res[nm] = t
    return res


def event_study(L, name, spike_col="spike", scheme="move", splits=True, news=None, other=None):
    """한 신호의 사건 연구. 반환 dict: 전체(구간별), 쪼개기(상승·하락, 크기, 강도, 뉴스, 연도, 다른 신호 동시 여부)."""
    S, ev, exs = metric_frames(L, name, spike_col)
    ex = exs[scheme]
    E = S[ev].reset_index(drop=True)
    X = ex.reset_index(drop=True)
    res = {"사건 수": int(ev.sum()), "표본 종목-주": int(len(S)), "표본 종목 수": int(S["col"].nunique()),
           "원값 평균(사건)": {f"{h}": {"수익률": float(E[f"ret{h}"].mean()), "큰 하락": float(E[f"drop{h}"].mean())} for h in HORIZONS},
           "원값 평균(비교)": {f"{h}": {"수익률": float(S.loc[~ev, f"ret{h}"].mean()), "큰 하락": float(S.loc[~ev, f"drop{h}"].mean())} for h in HORIZONS}}
    res["전체"] = {str(h): summarize(E, X, np.ones(len(E), bool), h) for h in HORIZONS}
    if not splits:
        return res
    year = E["week"].dt.year.to_numpy()
    sp = {}
    sp["상승 주(그 주 수익률 0 이상)"] = (E["move"] >= 0).to_numpy()
    sp["하락 주(그 주 수익률 0 미만)"] = (E["move"] < 0).to_numpy()
    for b, nm in enumerate(("작은 종목(3분위)", "중간 종목", "큰 종목")):
        sp[f"크기: {nm}"] = (E["size"] == b).to_numpy()
    ratio = E[f"{name}_ratio"].to_numpy()
    for lo, hi, nm in STRENGTH:
        sp[f"강도: {nm}"] = (ratio >= lo) & (ratio < hi)
    for Y in sorted(set(year)):
        sp[f"연도: {Y}"] = year == Y
    if news is not None:
        lab = np.array([news.get((c, w), "") for c, w in zip(E["col"], E["week"])])
        sp["뉴스: 원인 뉴스 있음(실적 제외)"] = lab == "other"
        sp["뉴스: 실적·매출 전망"] = lab == "earnings"
        sp["뉴스: 조사했지만 뉴스 없음"] = lab == "none"
        sp["뉴스: 라벨 없음(앱 규칙 급증이 아님)"] = lab == ""
    if other is not None:
        sp["같은 주·앞뒤 1주에 다른 신호도 급증"] = (E[other] == 1).to_numpy()
        sp["다른 신호 급증 없음(다른 신호 자료는 있음)"] = (E[other] == 0).to_numpy()
    res["쪼개기"] = {k: {"사건 수": int(m.sum()), **{str(h): summarize(E, X, m, h) for h in HORIZONS}} for k, m in sp.items() if m.sum() >= 30}
    return res


def other_flag(L, name, other):
    """다른 신호가 앞뒤 1주 안에 급증했는지 (그 신호 자료가 있을 때만; 없으면 NaN)."""
    a = L.pivot(index="wk", columns="col", values=f"{other}_spike")
    near = a.rolling(3, center=True, min_periods=1).max()
    s = L.set_index(["wk", "col"]).index
    return near.stack().reindex(s).to_numpy()


def family_p(results):
    """주 시험 16칸의 홀름 보정 p 와 사전 기준 판정."""
    keys, ps = [], []
    for sg in ("gt", "wiki"):
        for h in HORIZONS:
            for m in ("초과 수익률", "큰 하락 확률 차"):
                keys.append((sg, h, m))
                ps.append(results[sg]["전체"][str(h)][m]["p"])
    adj = holm(ps)
    out = {}
    for (sg, h, m), p, a in zip(keys, ps, adj):
        r = results[sg]["전체"][str(h)][m]
        years = [results[sg]["쪼개기"][k][str(h)][m]["평균"] for k in results[sg]["쪼개기"] if k.startswith("연도: ") and results[sg]["쪼개기"][k]["사건 수"] >= 100
                 and np.isfinite(results[sg]["쪼개기"][k][str(h)][m]["평균"])]
        same = float(np.mean([np.sign(v) == np.sign(r["평균"]) for v in years])) if years else np.nan
        size_ok = abs(r["평균"]) >= (CRITERIA["초과 수익률 하한"] if m == "초과 수익률" else CRITERIA["큰 하락 확률 차 하한"])
        out[f"{sg}|{h}|{m}"] = {"평균": r["평균"], "p": p, "홀름 p": float(a), "해마다 같은 방향 비율": same, "연도 수": len(years), "효과 크기 충족": bool(size_ok),
                               "사전 기준 통과": bool(a < CRITERIA["홀름 p"] and size_ok and np.isfinite(same) and same >= CRITERIA["해마다 같은 방향 비율"])}
    return out


def family_vol(results):
    """앞으로의 변동성 차이 8칸(신호 2 x 구간 4)의 홀름 보정 p. 사전 기준에는 없는 보조 시험이다."""
    keys = [(sg, h) for sg in ("gt", "wiki") for h in HORIZONS]
    ps = [results[sg]["전체"][str(h)]["초과 변동성"]["p"] for sg, h in keys]
    adj = holm(ps)
    return {f"{sg}|{h}": {"평균": results[sg]["전체"][str(h)]["초과 변동성"]["평균"], "p": float(p), "홀름 p": float(a)} for (sg, h), p, a in zip(keys, ps, adj)}


def family_splits(results):
    """쪼개기 칸 전부(신호 x 쪼개기 x 구간 x {초과 수익률, 큰 하락 확률 차})의 홀름 보정. 몇 칸이 우연 수준을 넘는지 센다."""
    rows = []
    for sg in ("gt", "wiki"):
        for k, v in results[sg]["쪼개기"].items():
            for h in HORIZONS:
                for m in ("초과 수익률", "큰 하락 확률 차"):
                    t = v[str(h)][m]
                    if np.isfinite(t["p"]):
                        rows.append((f"{sg}|{k}|{h}|{m}", t["평균"], t["p"], v["사건 수"]))
    adj = holm([r[2] for r in rows])
    order = np.argsort([r[2] for r in rows])
    return {"칸 수": len(rows), "p < 0.05 (보정 전)": int(sum(r[2] < 0.05 for r in rows)), "홀름 p < 0.05": int((adj < 0.05).sum()),
            "가장 작은 p 10칸": [{"칸": rows[i][0], "평균": rows[i][1], "사건 수": rows[i][3], "p": rows[i][2], "홀름 p": float(adj[i])} for i in order[:10]]}


# ---------------------------------------------------------------- 4. 앱 큰 하락 확률에 급증 표시를 더하면?

def attach_flags(A, sig):
    """종목-주 표 A 에 신호별 표시를 붙인다: 자료 있음(cov), 이번 주 급증(t), 최근 4주 급증(w4), 상승/하락 주 급증, 강도(최근 4주 최대 배율의 로그)."""
    out = A[["week", "col"]].copy()
    wk = {w: i for i, w in enumerate(next(iter(sig.values()))["spike"].index)}
    r = A["week"].map(wk).to_numpy()
    cidx = {c: i for i, c in enumerate(next(iter(sig.values()))["spike"].columns)}
    c = A["col"].map(cidx).to_numpy()
    for name, s in sig.items():
        sp = s["spike"].astype(float)
        out[f"{name}_cov"] = s["ratio"].notna().to_numpy()[r, c]
        out[f"{name}_t"] = np.nan_to_num(sp.to_numpy()[r, c])
        out[f"{name}_w4"] = np.nan_to_num(s["recent4"].to_numpy()[r, c])
        lr = np.log(s["ratio"].where(s["spike"] == 1).clip(upper=10.0)).fillna(0.0)
        out[f"{name}_str"] = lr.rolling(4, min_periods=1).max().to_numpy()[r, c]
    return out


def fit_arms(A, F, h, arms, years, flag_sets, rows_mask):
    """해마다 앞으로 굴리기. 기준(앱 확률 작은 보정, V2)과 '기준 + 표시' 를 같은 행·같은 학습으로. 반환 {팔: 확률(시험 행만)}, 시험 해 배열."""
    import drop_model as dm
    y = A[f"drop{h}"].to_numpy(float)
    off = np.log(np.clip(A[f"app{h}"].to_numpy(float), 1e-6, 1 - 1e-6) / (1 - np.clip(A[f"app{h}"].to_numpy(float), 1e-6, 1 - 1e-6)))[:, None]
    base1 = dm.stock_matrix(A[f"lp{h}"].to_numpy(float), {k: A[k].to_numpy(float) for k in dm.STOCK_FEATURES})
    P = {a: np.full(len(A), np.nan) for a in arms}
    ty = np.zeros(len(A), int)
    for Y in years:
        tr = rows_mask & (A[f"end{h}"] < pd.Timestamp(f"{Y}-01-01")).to_numpy() & np.isfinite(y)
        te = rows_mask & (A["week"].dt.year == Y).to_numpy() & np.isfinite(y)
        ty[te] = Y
        for arm in arms:
            kind, flags = arm.split(":")[0], flag_sets[arm]
            B = off if kind == "V2" else base1
            X = np.hstack([B] + ([F[flags].to_numpy(float)] if flags else []))
            use, sel = tr & np.isfinite(X).all(1), te & np.isfinite(X).all(1)
            if use.sum() < 3000 or sel.sum() == 0:
                continue
            P[arm][sel] = fit_flag_logit(X[use], y[use], X[sel], B.shape[1])
    return P, ty


def fit_flag_logit(Xtr, ytr, Xte, n_base, lam=1.0, iters=50):
    """drop_model.fit_logit 과 같은 표준화 + L2 로지스틱이지만 1–99% 자르기를 앞의 n_base 열(앱 입력)에만 한다. 드문 0/1 표시(1% 미만)가 잘려 0 이 되는 것을 막는다."""
    X = np.asarray(Xtr, float)
    lo, hi = np.full(X.shape[1], -np.inf), np.full(X.shape[1], np.inf)
    lo[:n_base], hi[:n_base] = np.percentile(X[:, :n_base], [1, 99], axis=0)
    Xc = np.clip(X, lo, hi)
    mu, sd = Xc.mean(0), Xc.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = np.column_stack([np.ones(len(X)), (Xc - mu) / sd])
    w = np.zeros(Z.shape[1])
    pen = np.eye(Z.shape[1]) * lam
    pen[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        s = np.clip(p * (1 - p), 1e-6, None)
        step = np.linalg.solve(Z.T @ (Z * s[:, None]) + pen, Z.T @ (np.asarray(ytr, float) - p) - pen @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    Zt = np.column_stack([np.ones(len(Xte)), (np.clip(np.asarray(Xte, float), lo, hi) - mu) / sd])
    return 1 / (1 + np.exp(-Zt @ w))


def ece_of(p, y):
    import drop_plus_failure_risk as dpfr
    return dpfr.ece(p, y)


def model_test(A, F, sig_name, h, years, variant="w4", base_kind="V2", placebo=0, rows_mask=None, extra=None):
    """한 신호·구간의 시험. 기준 = 앱 확률 보정만, 비교 = 기준 + 급증 표시 하나(variant: t, w4, str, updown)."""
    cov = F[f"{sig_name}_cov"].to_numpy(bool)
    rows = cov if rows_mask is None else (cov & rows_mask)
    if variant == "updown":
        F = F.copy()
        up = (A["move"] >= 0).to_numpy()
        F[f"{sig_name}_up"] = F[f"{sig_name}_t"] * up
        F[f"{sig_name}_dn"] = F[f"{sig_name}_t"] * (~up)
        flags = [f"{sig_name}_up", f"{sig_name}_dn"]
    else:
        flags = [f"{sig_name}_{variant}"]
    arms = {f"{base_kind}:base": [], f"{base_kind}:flag": flags}
    P, ty = fit_arms(A, F, h, list(arms), years, arms, rows)
    y = A[f"drop{h}"].to_numpy(float)
    ok = np.isfinite(y) & (ty > 0) & np.isfinite(P[f"{base_kind}:base"]) & np.isfinite(P[f"{base_kind}:flag"])
    if ok.sum() < 2000:
        return None
    pa, pb = P[f"{base_kind}:base"], P[f"{base_kind}:flag"]
    import drop_plus_failure_risk as dpfr
    import failure_risk as fr
    t = dpfr.paired_week_test(A["week"].to_numpy()[ok], (pa[ok] - y[ok]) ** 2, (pb[ok] - y[ok]) ** 2, block=max(4, h))
    res = {"행": int(ok.sum()), "실제 비율": float(y[ok].mean()), "기준 Brier": brier_of(pa[ok], y[ok]), "표시 더함 Brier": brier_of(pb[ok], y[ok]),
           "상대 개선": float((brier_of(pa[ok], y[ok]) - brier_of(pb[ok], y[ok])) / brier_of(pa[ok], y[ok])), "AUC 기준": float(fr.auc(pa[ok], y[ok])), "AUC 표시": float(fr.auc(pb[ok], y[ok])),
           "ECE 기준": float(ece_of(pa[ok], y[ok])), "ECE 표시": float(ece_of(pb[ok], y[ok])), "p": t["p"], "개선(Brier 차)": t["개선"], "구간": t["구간"],
           "표시 있는 행": int((F.loc[ok, flags].to_numpy().sum(1) > 0).sum())}
    yy = {}
    for Y in years:
        s = ok & (ty == Y)
        if s.sum() >= 500:
            yy[str(Y)] = float(brier_of(pa[s], y[s]) - brier_of(pb[s], y[s]))
    res["해마다 개선(Brier 차)"] = yy
    res["개선한 해 비율"] = float(np.mean([v > 0 for v in yy.values()])) if yy else np.nan
    flagged = F.loc[:, flags].to_numpy().sum(1) > 0
    sel = ok & flagged
    if sel.sum() >= 200:
        res["표시 있는 행만"] = {"행": int(sel.sum()), "실제": float(y[sel].mean()), "기준 예측": float(pa[sel].mean()), "표시 예측": float(pb[sel].mean())}
    if placebo:
        gains = []
        w = A["week"].to_numpy()
        rng = np.random.default_rng(SEED + h)
        grp = pd.Series(np.arange(len(A))).groupby(w).indices
        arr0 = F[flags].to_numpy(float)
        for _ in range(placebo):
            arr = arr0.copy()
            for _, ix in grp.items():
                ix = ix[rows[ix]]
                if len(ix) > 1:
                    arr[ix] = arr0[rng.permutation(ix)]
            P2, _ty2 = fit_arms(A, pd.DataFrame(arr, columns=flags, index=F.index), h, [f"{base_kind}:flag"], years, arms, rows)
            ok2 = ok & np.isfinite(P2[f"{base_kind}:flag"])
            gains.append(brier_of(pa[ok2], y[ok2]) - brier_of(P2[f"{base_kind}:flag"][ok2], y[ok2]))
        res["위약"] = {"횟수": placebo, "95%": float(np.percentile(gains, 95)), "평균": float(np.mean(gains)), "진짜가 95% 초과": bool(t["개선"] > np.percentile(gains, 95))}
    return res


# ---------------------------------------------------------------- 5. 두 신호 비교

def overlap(L):
    """같은 종목-주 표본(두 신호 자료가 다 있는 곳)에서 구글 급증과 위키 급증이 얼마나 겹치나 (같은 주, 앞뒤 1주 안)."""
    S = L[L["gt_ratio"].notna() & L["wiki_ratio"].notna()].copy()
    g, w = (S["gt_spike"] == 1), (S["wiki_spike"] == 1)
    near = S.pivot(index="wk", columns="col", values="wiki_spike").rolling(3, center=True, min_periods=1).max().stack().reindex(S.set_index(["wk", "col"]).index).to_numpy() == 1
    return {"공통 종목-주": int(len(S)), "공통 종목 수": int(S["col"].nunique()), "구글 급증": int(g.sum()), "위키 급증": int(w.sum()), "같은 주 둘 다": int((g & w).sum()),
            "구글 급증 중 같은 주 위키도 급증": float((g & w).sum() / max(g.sum(), 1)), "위키 급증 비율(전체 표본, 우연)": float(w.mean()),
            "구글 급증 중 앞뒤 1주 안 위키 급증": float(near[g.to_numpy()].mean()) if g.sum() else np.nan,
            "배율": float((g & w).sum() / max(g.sum(), 1) / max(w.mean(), 1e-9))}


def sample_sizes(sig, W):
    out = {}
    for n, s in sig.items():
        cov = s["ratio"].notna() & W.elig
        spk = (s["spike"] == 1) & W.elig
        out[n] = {"자료 있는 종목 수(목록에 든 적 있는)": int(cov.any().sum()), "급증 수(목록 안)": int(spk.to_numpy().sum()),
                  "연도별 급증 수": {str(y): int(spk.loc[spk.index.year == y].to_numpy().sum()) for y in sorted(set(spk.index.year)) if y >= 2018},
                  "앱 규칙 급증 수(목록 안)": int(((s["app"] == 1) & W.elig).to_numpy().sum()),
                  "앱 규칙과 겹침": float(((s["app"] == 1) & (s["spike"] == 1) & W.elig).to_numpy().sum() / max(((s["app"] == 1) & W.elig).to_numpy().sum(), 1))}
    return out


# ---------------------------------------------------------------- 6. 실행

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--placebo", type=int, default=20)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--families-only", action="store_true", help="저장된 결과 파일에서 보정 묶음만 다시 계산한다 (무거운 계산 생략)")
    a = ap.parse_args(argv)
    warnings.filterwarnings("ignore")
    if a.families_only:
        res = json.loads(Path(a.out).read_text(encoding="utf-8"))
        ev = res["사건 연구"]
        res["주 시험(홀름)"], res["변동성 시험(홀름)"], res["쪼개기 시험(홀름)"] = family_p(ev), family_vol(ev), family_splits(ev)
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        print("보정 묶음 다시 계산:", a.out)
        return
    dpfr, W = load_world()
    sig = build_signals(W)
    news = news_labels()
    res = {"기준": CRITERIA, "표본 크기": sample_sizes(sig, W)}
    # --- 사건 연구
    L0 = build_long(dpfr, W, sig, lag=0)
    for name, other in (("gt", "wiki"), ("wiki", "gt")):
        L0[f"{name}_other"] = other_flag(L0, name, other)
    main_ev = {}
    for name in ("gt", "wiki"):
        main_ev[name] = event_study(L0, name, news=news if name == "gt" else None, other=f"{name}_other")
    res["사건 연구"] = main_ev
    res["주 시험(홀름)"] = family_p(main_ev)
    res["변동성 시험(홀름)"] = family_vol(main_ev)
    res["쪼개기 시험(홀름)"] = family_splits(main_ev)
    res["자료"] = {"주 끝": str(W.weeks[-1].date()), "구글 마지막 주": str(GT_LAST_WEEK.date()), "종목 열": {k: int(v) for k, v in pd.Series(W.kind).value_counts().items()}}
    # --- 민감도
    sens = {}
    for name in ("gt", "wiki"):
        sens[name] = {"비교 종목에 그 주 수익률은 맞추지 않음": event_study(L0, name, scheme="plain", splits=False),
                      "앱 규칙 그대로 급증(미래 눈금 섞임)": event_study(L0, name, spike_col="app", splits=False)}
    L1 = build_long(dpfr, W, sig, lag=1)
    for name in ("gt", "wiki"):
        sens[name]["급증 주 다음 주부터 재기(1주 늦춤)"] = event_study(L1, name, splits=False)
    Ls = L0[L0["kind"] == "S"].reset_index(drop=True)
    for name in ("gt", "wiki"):
        sens[name]["오늘 목록 종목(S)만"] = event_study(Ls, name, splits=False)
    # 공통 표본: 두 신호 자료가 다 있고 2022-06 이후
    Lc = L0[L0["gt_ratio"].notna() & L0["wiki_ratio"].notna()].reset_index(drop=True)
    for name in ("gt", "wiki"):
        sens[name]["두 신호 공통 표본"] = event_study(Lc, name, splits=False)
    res["민감도"] = sens
    res["겹침"] = overlap(L0)
    # --- 모델 시험
    dpfr.HORIZONS = HORIZONS                                       # 앞선 연구는 12주·26주만; 앱의 네 구간 모두
    dpfr.DROP.update({1: -0.05, 4: -0.10})
    dpfr.MKT_CUT.update({1: -0.03, 4: -0.06})
    A_all = dpfr.stock_week_table(W, dpfr.market_table(), json.load(open(DATA / "drop_model.json", encoding="utf-8")))
    A = A_all[A_all["kind"].isin(["S", "D"])].reset_index(drop=True)
    F = attach_flags(A, sig)
    mt = {}
    for name in ("gt", "wiki"):
        mt[name] = {}
        for h in HORIZONS:
            mt[name][str(h)] = {"V2 최근 4주 급증(주 시험)": model_test(A, F, name, h, MODEL_YEARS, "w4", "V2", placebo=a.placebo)}
            for v, lab in (("t", "이번 주 급증"), ("str", "강도"), ("updown", "상승·하락 주 구분")):
                mt[name][str(h)][f"V2 {lab}"] = model_test(A, F, name, h, MODEL_YEARS, v, "V2")
            mt[name][str(h)]["V1 최근 4주 급증"] = model_test(A, F, name, h, MODEL_YEARS, "w4", "V1")
    mt["위키 긴 구간(2020–2026)"] = {str(h): model_test(A, F, "wiki", h, WIKI_LONG_YEARS, "w4", "V2") for h in HORIZONS}
    both = np.ones(len(A), bool)
    cov2 = (F["gt_cov"] & F["wiki_cov"]).to_numpy()
    mt["두 신호 공통 표본"] = {}
    for name in ("gt", "wiki"):
        mt["두 신호 공통 표본"][name] = {str(h): model_test(A, F, name, h, MODEL_YEARS, "w4", "V2", rows_mask=cov2) for h in HORIZONS}
    res["모델 시험"] = mt
    # 주 시험 8칸 홀름
    keys, ps = [], []
    for name in ("gt", "wiki"):
        for h in HORIZONS:
            r = mt[name][str(h)]["V2 최근 4주 급증(주 시험)"]
            keys.append((name, h))
            ps.append(r["p"] if r else np.nan)
    adj = holm(ps)
    fam = {}
    for (name, h), p, ad in zip(keys, ps, adj):
        r = mt[name][str(h)]["V2 최근 4주 급증(주 시험)"]
        if not r:
            continue
        passed = bool(ad < CRITERIA["홀름 p"] and r["상대 개선"] >= CRITERIA["모델 Brier 상대 개선"] and r["개선한 해 비율"] >= CRITERIA["모델 개선한 해 비율"]
                      and r["ECE 표시"] - r["ECE 기준"] <= CRITERIA["모델 ECE 악화 한도"] and r.get("위약", {}).get("진짜가 95% 초과", False))
        fam[f"{name}|{h}"] = {"상대 개선": r["상대 개선"], "p": float(p), "홀름 p": float(ad), "개선한 해 비율": r["개선한 해 비율"], "위약 통과": r.get("위약", {}).get("진짜가 95% 초과"), "사전 기준 통과": passed}
    res["모델 주 시험(홀름)"] = fam
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=lambda o: None if (isinstance(o, float) and not np.isfinite(o)) else (float(o) if isinstance(o, (np.floating, np.integer)) else str(o))), encoding="utf-8")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
