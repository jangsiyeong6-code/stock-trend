"""예측력 5차 — '정확한 확률' 만들기 (보정, calibration). 새 신호를 찾는 게 아니라 숫자가 "60%라고 하면 실제로 60% 가량"이 되게 한다.

규칙은 1~4차와 같다: 2022-01-01 전에 결과가 끝난 행으로만 맞추고(고르는 것도 2018~19 학습 → 2020~21 검증으로만), 2022+ 시작 행으로만 채점.
앱 화면은 바꾸지 않는다 (연구 코드와 보고서만).

  1. 현재 앱 공식(old TIERS, 비슷한 과거 사례의 가중 비율)의 보정 상태: 신뢰도표, ECE, Brier 분해(신뢰도/해상도/불확실성)
  2. 앱 공식 숫자를 정확하게: (a) 사례 수에 따른 기준비율로의 수축 (b) Platt/등위회귀 (c) 조건부 기준비율 (d) 그룹 기준비율 + 수축한 보정
  3. 실제로 실력이 있던 '큰 하락(1개월 -10%, 6개월 -20%)' 확률의 보정
  4. 시험 연도별(2022·2023·2024·2025) 안정성
    python research/predict_experiments5.py   # 3·4차 자료 캐시 필요, 결과: research/results5.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import equity_history as eh  # noqa: E402
import prediction_eval as pe  # noqa: E402
import predict_experiments as px  # noqa: E402
import predict_experiments3 as p3  # noqa: E402
import predict_experiments4 as p4  # noqa: E402

SPLIT = px.SPLIT
VALID_START = pd.Timestamp("2020-01-01")
HORIZONS = (1, 4, 26, 52)
PRIOR_COMPARISONS = 446
TALLY = []
K_GRID = (0, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000)
CELL_K = 200.0                                  # 그룹별 기준비율을 전체 기준비율 쪽으로 당기는 세기 (고정)
OLD_W = p4.OLD_W
DROP_SPECS = {4: ("tail4", -0.10), 26: ("tail26", -0.20)}


# ---------------------------------------------------------------- 보정 지표

def quantile_bins(p, n_bins=10):
    """예측값의 분위수로 같은 크기의 구간 번호 (동점이 많으면 구간 수가 줄어든다)."""
    p = np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)[1:-1]))
    return np.searchsorted(edges, p, side="right")                 # 같은 값은 항상 같은 구간


def reliability(p, y, n_bins=10, mode="quantile"):
    if mode == "quantile":
        b = quantile_bins(p, n_bins)
    else:
        b = np.minimum((np.asarray(p) * n_bins).astype(int), n_bins - 1)
    rows = []
    for k in np.unique(b):
        m = b == k
        rows.append({"구간": int(k), "건수": int(m.sum()), "예측 평균": float(p[m].mean()), "실제 비율": float(y[m].mean())})
    return rows


def ece(p, y, n_bins=10, mode="quantile"):
    """기대 보정 오차 = 구간별 |예측 평균 − 실제 비율| 의 건수 가중 평균."""
    rows = reliability(np.asarray(p, float), np.asarray(y, float), n_bins, mode)
    n = sum(r["건수"] for r in rows)
    return float(sum(r["건수"] * abs(r["예측 평균"] - r["실제 비율"]) for r in rows) / n)


def murphy(p, y, n_bins=10):
    """Brier = 신뢰도 − 해상도 + 불확실성 (분위수 구간 기준; 구간 안 예측이 다르면 작은 잔차가 남는다)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    rows = reliability(p, y, n_bins)
    n, o = len(y), float(y.mean())
    rel = sum(r["건수"] * (r["예측 평균"] - r["실제 비율"]) ** 2 for r in rows) / n
    res = sum(r["건수"] * (r["실제 비율"] - o) ** 2 for r in rows) / n
    unc = o * (1 - o)
    return {"신뢰도(작을수록 좋음)": float(rel), "해상도(클수록 좋음)": float(res), "불확실성": float(unc),
            "Brier": float(np.mean((p - y) ** 2))}


# ---------------------------------------------------------------- 앱 공식(h주) 원료

def _events5(symbol, ret, beat):
    peers = pe.peers_of(symbol)
    members = [(symbol, 1)] + [(s, t) for t in (2, 3) for s in peers[t]]
    members = [(s, t) for s, t in members if s in ret.columns]
    vals = np.column_stack([ret[s].to_numpy() for s, _ in members])
    out = np.column_stack([beat[s].to_numpy() for s, _ in members])
    ok = np.isfinite(vals) & np.isfinite(out)
    wk, mem = np.nonzero(ok)
    order = np.lexsort((wk, mem))
    wk, mem = wk[order], mem[order]
    prev_same = np.zeros(len(wk), bool)
    prev_same[1:] = (mem[1:] == mem[:-1]) & (wk[1:] == wk[:-1] + 1)
    return {"v": vals[wk, mem], "w": wk, "tier": np.array([t for _, t in members])[mem], "prev_same": prev_same,
            "beat": out[wk, mem] > 0.5}


def formula_frame5(symbol, h, ret, beat, weeks, start="2018-01-01"):
    """앱 공식 원료: p_raw(가중 비율), den(가중 사례 수), n(사례 수), n_eff(Kish 유효 사례 수)."""
    if symbol not in ret.columns:
        return pd.DataFrame()
    cur_all = ret[symbol].to_numpy()
    keep = np.isfinite(cur_all) & (weeks >= pd.Timestamp(start)) & (np.abs(np.nan_to_num(cur_all)) >= eh.MIN_MOVE)
    tw = np.nonzero(keep)[0]
    if len(tw) == 0:
        return pd.DataFrame()
    ev = _events5(symbol, ret, beat)
    first = p4._match(ev, cur_all[tw], tw, h).astype(np.float32)
    w = np.array([0.0, OLD_W[1], OLD_W[2], OLD_W[3]])[ev["tier"]].astype(np.float32)
    den, den2 = first @ w, first @ (w * w)
    num = first @ (w * ev["beat"]).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.DataFrame({"ticker": symbol, "week": weeks[tw], "n": first.sum(1), "den": den,
                             "n_eff": np.where(den2 > 0, den ** 2 / den2, 0.0),
                             "p_raw": np.where(den > 0, num / den, np.nan)})


def all_formula5(h, ret, beat, weeks):
    frames = [formula_frame5(s, h, ret, beat, weeks) for s in ret.columns]
    return pd.concat([f for f in frames if len(f)], ignore_index=True)


# ---------------------------------------------------------------- 보정 방법들 (각각: 학습 df -> 예측 함수 df -> 확률)

def eb_shrink(p_raw, n_eff, prior, k):
    """경험적 베이즈(베타-이항) 수축: (n_eff·p_raw + k·prior)/(n_eff + k). k=0 이면 원래 값, k→∞ 이면 prior."""
    return (n_eff * p_raw + k * prior) / (n_eff + k)


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_k(p_raw, n_eff, prior, y):
    """학습 자료에서 로그손실이 가장 작은 수축 세기 k."""
    return min(K_GRID, key=lambda k: logloss(eb_shrink(p_raw, n_eff, prior, k), y))


def cell_means(keys, y, k=CELL_K):
    """그룹(칸)별 기준비율을 전체 평균 쪽으로 당겨서 (가장 작은 칸도 안정적으로)."""
    base = float(y.mean())
    df = pd.DataFrame({"key": keys, "y": y}).groupby("key")["y"].agg(["sum", "count"])
    return base, ((df["sum"] + k * base) / (df["count"] + k)).to_dict()


def lookup(cells, base, keys):
    return np.array([cells.get(k, base) for k in keys], float)


def tercile_edges(x):
    return np.nanpercentile(x, [33.3, 66.7])


def make_keys(df, kind, edges):
    band = df["band"].fillna("기타").to_numpy()
    reg = df["mkt_up"].fillna(0).astype(int).to_numpy()
    vol = np.searchsorted(edges, df["lvol"].to_numpy())
    if kind == "size":
        return band
    if kind == "sector":
        return df["sector"].fillna("기타").to_numpy()
    if kind == "regime":
        return reg
    if kind == "vol":
        return vol
    return np.array([f"{b}|{v}|{r}" for b, v, r in zip(band, vol, reg)])


def rolling_base(d, h, window=104, min_count=3000):
    """각 행(주 t)에 대해 'h주 전까지 결과가 끝난' 최근 window 주의 실제 비율. t 시점에 알 수 있는 정보만 쓴다
    (주 e 의 결과는 e+h 에 끝나므로 e <= t-h). 표본이 min_count 미만이면 NaN."""
    g = d.groupby("week")["y"].agg(["sum", "count"])
    idx = pd.date_range(g.index.min(), d["week"].max(), freq="7D")
    g = g.reindex(idx, fill_value=0)
    cs, cn = np.r_[0.0, g["sum"].cumsum().to_numpy()], np.r_[0.0, g["count"].cumsum().to_numpy()]
    pos = ((d["week"] - idx[0]).dt.days.to_numpy() // 7) - h + 1            # e = t-h 까지 (cs 는 한 칸 밀려 있음)
    hi = np.clip(pos, 0, len(idx))
    lo = np.clip(pos - window, 0, len(idx))
    num, cnt = cs[hi] - cs[lo], cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(cnt >= min_count, num / cnt, np.nan)


def fit_method(name, tr):
    """학습 행 tr (열: p_raw, n_eff, y, band, sector, mkt_up, lvol) 로 맞춘 예측 함수를 돌려준다."""
    y = tr["y"].to_numpy(float)
    base = float(y.mean())
    edges = tercile_edges(tr["lvol"].to_numpy())
    if name == "기준비율":
        return lambda d: np.full(len(d), base)
    if name == "원래 앱 공식":
        return lambda d: d["p_raw"].to_numpy(float)
    if name == "수축(사례 수 기준, 전체 기준비율 쪽으로)":
        k = fit_k(tr["p_raw"].to_numpy(), tr["n_eff"].to_numpy(), base, y)
        f = lambda d: eb_shrink(d["p_raw"].to_numpy(float), d["n_eff"].to_numpy(float), base, k)
        f.k = k
        return f
    if name == "Platt(로지스틱 보정)":
        lg = lambda d: np.log(np.clip(d["p_raw"].to_numpy(float), 0.02, 0.98) / (1 - np.clip(d["p_raw"].to_numpy(float), 0.02, 0.98)))[:, None]
        m = px.fit_logit(lg(tr), y)
        return lambda d: px.predict_logit(m, lg(d))
    if name == "등위회귀(isotonic)":
        from sklearn.isotonic import IsotonicRegression
        iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(tr["p_raw"].to_numpy(float), y)
        return lambda d: iso.predict(d["p_raw"].to_numpy(float))
    kinds = {"조건부 기준비율: 크기 구간": "size", "조건부 기준비율: 섹터": "sector", "조건부 기준비율: 시장 국면(SPY 40주선)": "regime",
             "조건부 기준비율: 변동성 3분위": "vol", "조건부 기준비율: 크기×변동성×국면": "all"}
    if name in kinds:
        cells, b = cell_means(make_keys(tr, kinds[name], edges), y)[1], base
        kk = kinds[name]
        return lambda d: lookup(cells, b, make_keys(d, kk, edges))
    if name == "결합: 그룹 기준비율 + 수축한 유사사례 비율":
        cells = cell_means(make_keys(tr, "all", edges), y)[1]
        prior_tr = lookup(cells, base, make_keys(tr, "all", edges))
        k = fit_k(tr["p_raw"].to_numpy(), tr["n_eff"].to_numpy(), prior_tr, y)

        def f(d):
            prior = lookup(cells, base, make_keys(d, "all", edges))
            raw, ne = d["p_raw"].to_numpy(float), d["n_eff"].to_numpy(float)
            return eb_shrink(np.where(np.isfinite(raw), raw, prior), np.where(np.isfinite(raw), ne, 0.0), prior, k)
        f.k = k
        return f
    if name in ROLL_METHODS:
        sizecells = cell_means(make_keys(tr, "size", edges), y)[1]

        def prior_of(d):
            roll = np.where(np.isfinite(d["roll"].to_numpy(float)), d["roll"].to_numpy(float), base)
            if name == ROLL_METHODS[2]:
                off = lookup(sizecells, base, make_keys(d, "size", edges)) - base
                roll = np.clip(roll + off, 0.03, 0.97)
            return roll

        if name == ROLL_METHODS[0]:
            return prior_of
        k = fit_k(tr["p_raw"].to_numpy(), tr["n_eff"].to_numpy(), prior_of(tr), y)

        def f(d):
            return eb_shrink(d["p_raw"].to_numpy(float), d["n_eff"].to_numpy(float), prior_of(d), k)
        f.k = k
        return f
    raise KeyError(name)


ROLL_METHODS = ["롤링 기준비율(최근 2년 완료분)", "결합 롤링: 롤링 기준비율 + 수축한 유사사례 비율",
                "결합 롤링+크기: 롤링 기준비율 + 크기 구간 차이 + 수축한 유사사례 비율"]
METHODS = ["기준비율", "원래 앱 공식", "수축(사례 수 기준, 전체 기준비율 쪽으로)", "Platt(로지스틱 보정)", "등위회귀(isotonic)",
           "조건부 기준비율: 크기 구간", "조건부 기준비율: 섹터", "조건부 기준비율: 시장 국면(SPY 40주선)", "조건부 기준비율: 변동성 3분위",
           "조건부 기준비율: 크기×변동성×국면", "결합: 그룹 기준비율 + 수축한 유사사례 비율"] + ROLL_METHODS
CALIBRATED = METHODS[2:]


def choose_by_validation(train_all, h):
    """2018~19(결과 2020 전) 학습 → 2020~21 검증 Brier 가 가장 낮은 보정 방법. 시험 자료는 보지 않는다."""
    early = train_all[train_all["week"] + pd.Timedelta(days=7 * h) < VALID_START]
    valid = train_all[train_all["week"] >= VALID_START]
    if len(early) < 3000 or len(valid) < 3000:
        return None, {}
    yv = valid["y"].to_numpy(float)
    scores = {}
    for m in CALIBRATED:
        try:
            scores[m] = float(np.mean((fit_method(m, early)(valid) - yv) ** 2))
        except Exception:
            continue
    return min(scores, key=scores.get), scores


# ---------------------------------------------------------------- 평가

def summarize(name, h, p, y, base, clusters, ref=None, tally=True):
    """한 방법의 시험 요약: Brier, 기준선 대비 차이(군집 t검정), ECE, Brier 분해, 확률 범위, 신뢰도표."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    pb = np.full(len(y), base)
    diff = (p - y) ** 2 - (pb - y) ** 2
    m, se, g, pv = p4.t_p_better(clusters, diff)
    out = {"이름": name, "h": h, "건수": int(len(y)), "시험 실제 비율": float(y.mean()), "예측 평균": float(p.mean()),
           "Brier": float(np.mean((p - y) ** 2)), "기준선 Brier": float(np.mean((pb - y) ** 2)),
           "기준선 대비": m, "SE": se, "군집": g, "p(개선)": pv,
           "ECE(분위수 10)": ece(p, y), "ECE(0.1 폭)": ece(p, y, mode="fixed"),
           "분해": murphy(p, y), "확률 범위": {"최소": float(p.min()), "1%": float(np.percentile(p, 1)), "중앙": float(np.median(p)),
                                         "99%": float(np.percentile(p, 99)), "최대": float(p.max())},
           "적중": float(np.mean((p > 0.5) == (y > 0.5))), "기준선 적중": float(np.mean((pb > 0.5) == (y > 0.5))),
           "신뢰도표": reliability(p, y)}
    if ref is not None:
        m2, _, _, p2v = p4.t_p_better(clusters, (p - y) ** 2 - (ref - y) ** 2)
        out["원래 대비"], out["원래 대비 p(개선)"] = m2, p2v
    if tally:
        TALLY.append(f"{name}|h{h}")
    return out


def by_year(te, p, y, base):
    rows = []
    for yr, idx in te.groupby(te["week"].dt.year).indices.items():
        pp, yy = p[idx], y[idx]
        if len(yy) < 500:
            continue
        rows.append({"연도": int(yr), "건수": int(len(yy)), "실제 비율": float(yy.mean()), "예측 평균": float(pp.mean()),
                     "Brier": float(np.mean((pp - yy) ** 2)), "기준선 Brier": float(np.mean((base - yy) ** 2)),
                     "ECE": ece(pp, yy), "예측 범위 1~99%": [float(np.percentile(pp, 1)), float(np.percentile(pp, 99))]})
    return rows


def by_band(te, p, y, base):
    rows = []
    for b in px.BANDS:
        m = (te["band"] == b).to_numpy()
        if m.sum() < 500:
            continue
        rows.append({"구간": b, "건수": int(m.sum()), "실제 비율": float(y[m].mean()), "예측 평균": float(p[m].mean()),
                     "Brier": float(np.mean((p[m] - y[m]) ** 2)), "기준선 Brier": float(np.mean((base - y[m]) ** 2)),
                     "ECE": ece(p[m], y[m])})
    return rows


def split5(A, h, ycol):
    d = A.dropna(subset=[ycol])
    end = d["week"] + pd.Timedelta(days=7 * h)
    return d[end < SPLIT], d[d["week"] >= SPLIT]


def run_beat(A, h, ret, fut_beat, weeks):
    """h주 뒤 SPY보다 더 오를 확률: 방법별 보정 상태."""
    fr = all_formula5(h, ret, fut_beat, weeks)
    d = A.merge(fr, on=["ticker", "week"], how="inner").dropna(subset=["p_raw", f"ex{h}"]).copy()
    d["y"] = (d[f"ex{h}"] > 0).astype(float)
    d["roll"] = rolling_base(d, h)
    train, test = split5(d, h, "y")
    res = {"h": h, "학습 건수": int(len(train)), "시험 건수": int(len(test)), "방법": [], "연도별": {}, "구간별": {}}
    if len(train) < 3000 or len(test) < 3000:
        return res, None
    base = float(train["y"].mean())
    y = test["y"].to_numpy(float)
    clusters = p3.block_ids(test["week"], h)
    chosen, vscores = choose_by_validation(train, h)
    res["검증으로 고른 방법"], res["검증 Brier"] = chosen, vscores
    raw_p = test["p_raw"].to_numpy(float)
    preds = {}
    for m in METHODS:
        f = fit_method(m, train)
        p = f(test)
        preds[m] = p
        r = summarize(m, h, p, y, base, clusters, ref=None if m in ("기준비율", "원래 앱 공식") else raw_p)
        if hasattr(f, "k"):
            r["수축 세기 k"] = float(f.k)
        res["방법"].append(r)
    for m in dict.fromkeys(["기준비율", "원래 앱 공식", chosen, ROLL_METHODS[1]]):
        if m is None:
            continue
        res["연도별"][m] = by_year(test, preds[m], y, base)
        res["구간별"][m] = by_band(test, preds[m], y, base)
    res["기준비율 값"] = base
    return res, (test, preds)


def run_drop(A, h):
    """큰 하락(중간에 한 번이라도) 확률. 학습=2022 전 결과 끝난 행. 방법: 기준비율 / 변동성 로지스틱 / 변동성+5 / +등위회귀 / 변동성 10분위 기준비율."""
    col, cut = DROP_SPECS[h]
    train, test = split5(A, h, col)
    base = float(train[col].mean())
    y, ytr = test[col].to_numpy(float), train[col].to_numpy(float)
    clusters = p3.block_ids(test["week"], h)
    res = {"h": h, "기준": f"{h}주 안에 {cut:.0%} 이하", "학습 건수": int(len(train)), "시험 건수": int(len(test)), "방법": [], "연도별": {},
           "구간별": {}}
    preds = {"기준비율": np.full(len(test), base)}
    feats1, feats6 = ["lvol"], ["lvol", "ivol", "beta", "max4", "low52", "mom"]
    t1, t6 = train.dropna(subset=feats1), train.dropna(subset=feats6)
    m1, m6 = px.fit_logit(t1[feats1].to_numpy(float), t1[col].to_numpy(float)), px.fit_logit(t6[feats6].to_numpy(float), t6[col].to_numpy(float))
    ok = test[feats6].notna().all(axis=1).to_numpy()
    preds["변동성 로지스틱(26주 변동성 1개)"] = px.predict_logit(m1, test[feats1].fillna(train["lvol"].median()).to_numpy(float))
    p6 = np.full(len(test), np.nan)
    p6[ok] = px.predict_logit(m6, test.loc[ok, feats6].to_numpy(float))
    preds["변동성+5개 로지스틱"] = np.where(ok, p6, preds["변동성 로지스틱(26주 변동성 1개)"])
    for label, extra in (("변동성+5개+시장 국면(SPY 40주선)", ["mkt_up"]), ("변동성+5개+시장 국면+SPY 13주 수익", ["mkt_up", "spy13"])):
        ff = feats6 + extra
        tt = train.dropna(subset=ff)
        mm = px.fit_logit(tt[ff].to_numpy(float), tt[col].to_numpy(float))
        okk = test[ff].notna().all(axis=1).to_numpy()
        pp = np.full(len(test), np.nan)
        pp[okk] = px.predict_logit(mm, test.loc[okk, ff].to_numpy(float))
        preds[label] = np.where(okk, pp, preds["변동성+5개 로지스틱"])
    from sklearn.isotonic import IsotonicRegression
    s_tr = px.predict_logit(m6, t6[feats6].to_numpy(float))
    iso = IsotonicRegression(y_min=0.005, y_max=0.95, out_of_bounds="clip").fit(s_tr, t6[col].to_numpy(float))
    preds["변동성+5개 → 등위회귀 보정"] = iso.predict(preds["변동성+5개 로지스틱"])
    edges = np.nanpercentile(train["lvol"], np.arange(10, 100, 10))
    cells = cell_means(np.searchsorted(edges, train["lvol"].fillna(train["lvol"].median()).to_numpy()), ytr, k=50.0)[1]
    preds["변동성 10분위 기준비율"] = lookup(cells, base, np.searchsorted(edges, test["lvol"].fillna(train["lvol"].median()).to_numpy()))
    for name, p in preds.items():
        res["방법"].append(summarize(name, h, p, y, base, clusters))
    for name in ("기준비율", "변동성+5개 로지스틱", "변동성+5개+시장 국면(SPY 40주선)", "변동성+5개 → 등위회귀 보정"):
        res["연도별"][name] = by_year(test, preds[name], y, base)
        res["구간별"][name] = by_band(test, preds[name], y, base)
    res["기준비율 값"] = base
    return res


def run_all():
    B, mac, fut, pweeks = p4.build_panel4()
    A = B[B["move"].abs() >= px.MIN_MOVE].reset_index(drop=True)
    prof = eh.load_profiles()
    A["band"] = A["ticker"].map({s: p.size for s, p in prof.items()})
    A["sector"] = A["ticker"].map({s: p.sector for s, p in prof.items()})
    ret = pe.panel()["ret"]
    res = {"universe_spike": int(len(A)), "beat": [], "drop": []}
    for h in HORIZONS:
        spy = pd.read_csv(p3.DATA / "spy_weekly.csv", parse_dates=["session"])
        spy = spy.set_index(spy["session"].dt.to_period("W-SAT").dt.start_time)["close"].reindex(pweeks)
        if h == 1:
            fwd = ret.shift(-1).sub(spy.pct_change().shift(-1), axis=0)
        else:
            fwd = fut[f"ex{h}"]
        beat = (fwd > 0).astype(float).where(fwd.notna())
        r, _ = run_beat(A, h, ret, beat, pweeks)
        res["beat"].append(r)
    for h in DROP_SPECS:
        res["drop"].append(run_drop(A, h))
    res["tally5"] = len(TALLY)
    res["tally_total"] = PRIOR_COMPARISONS + len(TALLY)
    res["bonferroni_p"] = 0.05 / res["tally_total"]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results5.json"))
    a = ap.parse_args()
    out = run_all()
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done; round-5 comparisons", out["tally5"], "total", out["tally_total"])
