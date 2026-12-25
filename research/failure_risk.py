"""실패(상장폐지) 위험 확률 — 규칙 기반 로지스틱 + 점수표 (AI/LLM 없음). 앱 화면은 바꾸지 않는 연구.

질문: "지금(월말 t) 이 종목이 앞으로 6개월 / 12개월 안에 '실패로 상장폐지'될 확률을, 그때 알 수 있던 값으로 얼마나 가려낼 수 있나?"
  * 실패 = 파산 · 상장 요건 미달 (엄격한 라벨). 넓은 라벨은 여기에 '기타(사유 불명)' 폐지를 더한다.
  * 인수합병으로 사라진 것은 실패가 아니다: 기본은 '0'(실패 아님)으로 두고, 합병 직전 구간 행을 아예 빼는(검열) 쪽도 민감도로 본다.
  * 자료: research/failure_panel.py (월말 x 종목 표, 폐지 회사 포함). 특성은 전부 t 에 공개된 값.
모델: 표준화 + L2 로지스틱(drop_model.fit_logit 과 같은 방식)과 3구간 점수표. 비교 기준: 가격 대용 변동성만 / 가격 대용 3개(변동성·고점 대비·처음 대비 = 앱 하락 모델의 변동성·52주·모멘텀에 해당)만.
시험: 결과가 2022-01-01 전에 끝난 행으로 학습, 2022+ 로 시험(고정 분할) + 해마다 앞으로 굴리는 방식(시간 기준 교차검증).
비교 수를 전부 세고 본페로니·홀름 보정을 함께 낸다.

    python research/failure_risk.py        # 결과: research/results_failure_risk.json
"""
import json
import sys
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import drop_model as dm  # noqa: E402
import failure_panel as fpn  # noqa: E402

OUT = HERE / "results_failure_risk.json"
PANEL_CACHE = HERE / "cache" / "failure_panel.pkl"
SPLIT = pd.Timestamp("2022-01-01")
HORIZONS = {"6개월": 182, "12개월": 365}
LABELS = {"엄격(파산·상장요건 미달)": True, "넓게(+기타 사유불명)": False}
LAM = 10.0
TOP_Q = (0.01, 0.05, 0.10)
PROB_THRESH = (0.02, 0.05, 0.10)
GROUPS = {
    "공매도": ["si_pct", "dtc", "sv_ratio"],
    "13F 보유 기관 수 변화": ["inst_chg"],
    "내부자 거래": ["ins_net_bp", "ins_sellers", "ins_cluster"],
    "공시 사건": ["f_nt", "f_audit", "f_listing", "f_exec", "f_offer"],
    "재무 부실": ["leverage", "intcov", "altman_z", "ohlson_o", "gc_proxy"],
}
ALL_NEW = [c for v in GROUPS.values() for c in v]
NO_FILING = [c for k, v in GROUPS.items() if k != "공시 사건" for c in v]
PRICE_VOL, PRICE_DROP = ["pvol"], ["pvol", "pdd", "pret"]
N_BOOT, SEED = 2000, 0
COMPACT_K = 6
SCORE_PTS_PER_DOUBLING = 10.0


# ---------------------------------------------------------------- 라벨

def make_labels(df, days, strict=True, censor_merger=False, end=fpn.DATA_END):
    """failure_panel.failure_label 의 행렬판 (같은 규칙). 반환 (y, usable) 두 배열."""
    t, d = df["t"], df["delist"]
    known = (t + pd.Timedelta(days=days)) <= end
    inside = d.notna() & (d <= t + pd.Timedelta(days=days))
    fail = df["outcome"].eq("failure")
    is_strict = df["reason"].isin(fpn.STRICT)
    y = (inside & fail & (is_strict | (not strict))).astype(float)
    usable = known.copy()
    usable &= ~(inside & fail & ~is_strict & strict)                 # 엄격 라벨에서 사유 불명 폐지는 실패인지 불확실 -> 뺀다
    if censor_merger:
        usable &= ~(inside & ~fail)
    return y.to_numpy(), usable.to_numpy()


# ---------------------------------------------------------------- 지표

def auc(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    n1, n0 = y.sum(), (1 - y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = pd.Series(p).rank().to_numpy()
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ece_bins(p, y, n_bins=10):
    """예측 확률 분위로 n_bins 개 묶음: (ECE, 표). 표 = 묶음별 평균 예측, 실제 비율, 행 수, 실패 수."""
    d = pd.DataFrame({"p": p, "y": y})
    d["b"] = pd.qcut(d["p"].rank(method="first"), n_bins, labels=False)
    g = d.groupby("b").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size"), pos=("y", "sum"))
    return float((g["n"] * (g["pred"] - g["obs"]).abs()).sum() / g["n"].sum()), g


def month_ranks(df, p):
    """각 행의 '그 달 안에서 위험 순위 비율'(0 = 가장 위험, 1 = 가장 안전)."""
    s = pd.Series(np.asarray(p, float), index=df.index)
    r = s.groupby(df["t"]).rank(ascending=False, method="first")
    n = s.groupby(df["t"]).transform("size")
    return ((r - 1) / n).to_numpy()


def metrics(df, p, y):
    """df: t, key 열이 있는 시험 행. p: 예측 확률, y: 라벨."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    base = float(y.mean())
    out = {"행 수": int(len(y)), "실패 행 수": int(y.sum()), "기본 비율": base, "AUC": auc(p, y), "Brier": float(np.mean((p - y) ** 2)),
           "Brier(항상 기본 비율)": float(np.mean((base - y) ** 2))}
    out["Brier 개선율(기본 비율 대비)"] = 1 - out["Brier"] / out["Brier(항상 기본 비율)"] if out["Brier(항상 기본 비율)"] > 0 else None
    e, tab = ece_bins(p, y, 10)
    out["ECE(10묶음)"] = e
    e5, tab5 = ece_bins(p, y, 5)
    out["보정표(5묶음)"] = [{"평균 예측": float(r.pred), "실제 비율": float(r.obs), "행 수": int(r.n), "실패 수": int(r.pos)} for r in tab5.itertuples()]
    rk = month_ranks(df, p)
    for q in TOP_Q:
        sel = rk < q
        k = int(sel.sum())
        pos = float(y[sel].sum())
        out[f"위험 상위 {int(q * 100)}%"] = {"뽑힌 행": k, "그중 실패": int(pos), "정밀도": pos / k if k else None, "재현율": pos / y.sum() if y.sum() else None,
                                          "배율(정밀도/기본 비율)": (pos / k) / base if k and base > 0 else None}
    for th in PROB_THRESH:
        sel = p >= th
        k = int(sel.sum())
        pos = float(y[sel].sum())
        out[f"확률 {int(th * 100)}% 이상"] = {"뽑힌 행": k, "그중 실패": int(pos), "정밀도": pos / k if k else None, "재현율": pos / y.sum() if y.sum() else None}
    bands, edges = {}, [0, 0.01, 0.05, 0.10, 1.01]
    for lo, hi, nm in zip(edges[:-1], edges[1:], ("상위 1%", "상위 1–5%", "상위 5–10%", "나머지 90%")):
        sel = (rk >= lo) & (rk < hi)
        bands[nm] = {"행": int(sel.sum()), "실패": int(y[sel].sum()), "비율": float(y[sel].mean()) if sel.any() else None}
    out["위험 구간별 실제 실패 비율"] = bands
    # 회사 단위: 시험 기간 중 한 번이라도 위험 상위 q% 에 든 회사 수와, 그중 (그 달 기준 h개월 안에) 실패한 회사 비율
    kk = pd.DataFrame({"key": df["key"].to_numpy(), "rk": rk, "y": y})
    for q in TOP_Q:
        fl = kk[kk["rk"] < q].groupby("key")["y"].max()
        out[f"회사 단위 상위 {int(q * 100)}%"] = {"한 번이라도 든 회사 수": int(len(fl)), "그중 실패한 회사": int(fl.sum()), "비율": float(fl.mean()) if len(fl) else None}
    # 사건 단위: 실패한 회사(실패 행이 있는 키)가 폐지 전 구간에서 한 번이라도 위험 상위 q 안에 들었나
    pos_rows = pd.DataFrame({"key": df["key"].to_numpy()[y == 1], "rk": rk[y == 1]})
    if len(pos_rows):
        best = pos_rows.groupby("key")["rk"].min()
        out["실패 회사 수(시험)"] = int(len(best))
        for q in TOP_Q:
            out[f"실패 회사 중 한 번이라도 상위 {int(q * 100)}%"] = float((best < q).mean())
    return out


def paired_test(df, p_a, p_b, y, n_boot=N_BOOT, seed=SEED):
    """B 가 A 보다 Brier 가 낮은가 (한쪽 검정). 회사(키) 단위 군집 부트스트랩. 반환 {개선(Brier A - B), 95% 구간, p}."""
    d = (np.asarray(p_a) - y) ** 2 - (np.asarray(p_b) - y) ** 2
    k = pd.Series(d).groupby(df["key"].to_numpy())
    s, n = k.sum().to_numpy(), k.size().to_numpy().astype(float)
    delta = float(s.sum() / n.sum())
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(s), np.full(len(s), 1.0 / len(s)), n_boot).astype(float)
    boot = (w @ s) / (w @ n)
    return {"개선(Brier A-B, 클수록 B 가 좋음)": delta, "95% 구간": [float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))],
            "p(B 가 더 좋다는 한쪽)": float(max((boot <= 0).mean(), 1.0 / n_boot))}


def paired_auc_test(df, p_a, p_b, y, n_boot=200, seed=SEED):
    """B 의 AUC 가 A 보다 높은가 (한쪽, 회사 군집 부트스트랩). 반환 {AUC A, AUC B, 차이, 95% 구간, p}."""
    p_a, p_b, y = np.asarray(p_a, float), np.asarray(p_b, float), np.asarray(y, float)
    groups = pd.Series(np.arange(len(y))).groupby(df["key"].to_numpy()).apply(lambda s: s.to_numpy()).tolist()
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        a, b = auc(p_a[idx], y[idx]), auc(p_b[idx], y[idx])
        if np.isfinite(a) and np.isfinite(b):
            diffs.append(b - a)
    diffs = np.array(diffs)
    a0, b0 = auc(p_a, y), auc(p_b, y)
    sd = float(diffs.std(ddof=1)) if len(diffs) > 2 else float("nan")
    z = (b0 - a0) / sd if sd and sd > 0 else 0.0
    p_norm = 0.5 * (1 - erf(z / sqrt(2)))                                      # 부트스트랩 표준오차로 낸 정규 근사 p (부트스트랩 횟수로 p 의 하한이 막히지 않게)
    return {"AUC A": a0, "AUC B": b0, "AUC 차이(B-A)": b0 - a0, "95% 구간": [float(np.quantile(diffs, 0.025)), float(np.quantile(diffs, 0.975))],
            "부트스트랩 표준오차": sd, "p(B 가 더 좋다는 한쪽)": float(max(p_norm, 1e-12)), "p(부트스트랩 비율)": float((diffs <= 0).mean())}


def holm(ps):
    """홀름 보정 p 목록 (입력 순서 유지)."""
    order = np.argsort(ps)
    m = len(ps)
    adj, run = np.empty(m), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        adj[i] = run
    return adj.tolist()


# ---------------------------------------------------------------- 모델

def impute(df, cols, med):
    return df[cols].fillna(med).to_numpy(float)


def fit_predict_logit(tr, te, cols, ytr):
    med = tr[cols].median()
    med = med.fillna(0.0)
    m = dm.fit_logit(impute(tr, cols, med), ytr, lam=LAM)
    return dm.predict_logit(m, impute(te, cols, med)), {"med": med, "model": m}


def _irls(Z, y, lam, iters=60):
    w = np.zeros(Z.shape[1])
    pen = np.eye(Z.shape[1]) * lam
    pen[0, 0] = 0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        s = np.clip(p * (1 - p), 1e-6, None)
        step = np.linalg.solve(Z.T @ (Z * s[:, None]) + pen, Z.T @ (y - p) - pen @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


def choose_compact(tr, ytr, k=COMPACT_K):
    """학습 구간에서 한 칸짜리 AUC 가 0.5 에서 가장 먼 특성 k 개 (규칙: |AUC-0.5| 순)."""
    sc = {}
    for c in ALL_NEW:
        v = tr[c].fillna(tr[c].median() if tr[c].notna().any() else 0.0)
        a = auc(v, ytr)
        sc[c] = abs(a - 0.5) if np.isfinite(a) else 0.0
    return sorted(sc, key=sc.get, reverse=True)[:k], sc


def fit_scorecard(tr, ytr, cols, lam=5.0):
    """3구간(학습 구간에서 값이 있는 행의 3분위; 거의 0/1 인 특성은 2구간 + 값이 없는 행은 '자료 없음' 구간) 더미 로지스틱
    -> 구간별 점수(10점 = 위험 2배) -> 점수 합 -> 확률(1차원 로지스틱)."""
    edges = {c: np.unique(np.quantile(tr[c].dropna(), [1 / 3, 2 / 3])) if tr[c].notna().sum() > 10 else np.array([]) for c in cols}
    has_na = {c: bool(tr[c].isna().any()) for c in cols}

    def bins(x, c):
        v = x[c].to_numpy(float)
        b = np.digitize(np.nan_to_num(v, nan=0.0), edges[c], right=True)
        return np.where(np.isnan(v), len(edges[c]) + 1, b)                       # 값이 없으면 마지막 번호(자료 없음)

    def nlev(c):
        return len(edges[c]) + 1 + (1 if has_na[c] else 0)

    def design(x):
        parts = [np.ones((len(x), 1))]
        for c in cols:
            b = bins(x, c)
            parts.append(np.column_stack([(b == j).astype(float) for j in range(1, nlev(c))]) if nlev(c) > 1 else np.zeros((len(x), 0)))
        return np.hstack(parts)

    def level_of(c, j):                                                           # 표시용 번호 -> 구간 번호(자료 없음은 len(edges)+1)
        return j if j <= len(edges[c]) else len(edges[c]) + 1

    w = _irls(design(tr), ytr, lam)
    per = SCORE_PTS_PER_DOUBLING / np.log(2)
    table, pos, pts = {}, 1, {}
    for c in cols:
        n = nlev(c)
        beta = np.concatenate([[0.0], w[pos:pos + n - 1]])
        pos += n - 1
        raw = beta * per
        pt = np.round(raw - raw.min()).astype(int)
        full = np.zeros(len(edges[c]) + 2, int)                                   # 번호별 점수 (자료 없음 구간이 없으면 0 점으로 두되 쓰이지 않는다)
        for j in range(n):
            full[level_of(c, j)] = pt[j]
        pts[c] = full
        lab = []
        for j in range(len(edges[c]) + 1):
            lo = "-∞" if j == 0 else f"{edges[c][j - 1]:.4g}"
            hi = "+∞" if j == len(edges[c]) else f"{edges[c][j]:.4g}"
            lab.append({"구간": f"({lo}, {hi}]", "점수": int(full[j])})
        if has_na[c]:
            lab.append({"구간": "자료 없음", "점수": int(full[len(edges[c]) + 1])})
        table[c] = lab

    def score(x):
        return sum(pts[c][bins(x, c)] for c in cols).astype(float)

    s0 = score(tr)
    mu, sd = s0.mean(), max(s0.std(), 1e-9)
    a = _irls(np.column_stack([np.ones(len(s0)), (s0 - mu) / sd]), ytr, 1.0)

    def predict(x):
        z = (score(x) - mu) / sd
        return 1 / (1 + np.exp(-(a[0] + a[1] * z)))

    return predict, {"_edges": {c: [float(x) for x in edges[c]] for c in cols}, "_points": {c: [int(x) for x in pts[c]] for c in cols},
                     "_has_na": has_na, "점수표": table, "점수→확률": {"절편": float(a[0]), "기울기(표준화 점수)": float(a[1]), "평균 점수": float(mu), "점수 표준편차": float(sd)},
                     "점수 범위(학습)": [float(s0.min()), float(s0.max())]}


# ---------------------------------------------------------------- 실험

def load_panel():
    if PANEL_CACHE.exists():
        return pd.read_pickle(PANEL_CACHE)
    g = fpn.build_panel()
    PANEL_CACHE.parent.mkdir(parents=True, exist_ok=True)
    g.to_pickle(PANEL_CACHE)
    return g


def folds(df, days, scheme):
    """[(이름, 학습 마스크, 시험 마스크)]. 학습 = 결과가 시험 시작 전에 끝난 행(t + days < 시험 시작)."""
    t = df["t"]
    if scheme == "고정":
        return [("2022+", (t + pd.Timedelta(days=days) < SPLIT).to_numpy(), (t >= SPLIT).to_numpy())]
    out = []
    for y in range(2022, 2027):
        start = pd.Timestamp(f"{y}-01-01")
        out.append((str(y), (t + pd.Timedelta(days=days) < start).to_numpy(), ((t >= start) & (t < start + pd.DateOffset(years=1))).to_numpy()))
    return out


TIER1 = {"공매도": GROUPS["공매도"], "13F": GROUPS["13F 보유 기관 수 변화"], "내부자": GROUPS["내부자 거래"], "공시": GROUPS["공시 사건"],
         "재무 부실": GROUPS["재무 부실"], "새 자료 전부": ALL_NEW, "새 자료 중 공시 사건 제외(늦은 신호 뺀 조기 경보형)": NO_FILING}
TIER2 = {"가격 대용: 변동성만": PRICE_VOL, "가격 대용: 하락 모델형(변동성+고점 대비+처음 대비)": PRICE_DROP, "새 자료 전부(같은 행)": ALL_NEW,
         "가격+새 자료 중 공시 제외": PRICE_DROP + NO_FILING,
         **{f"가격+{k}": PRICE_DROP + v for k, v in {"공매도": GROUPS["공매도"], "13F": GROUPS["13F 보유 기관 수 변화"], "내부자": GROUPS["내부자 거래"],
                                                       "공시": GROUPS["공시 사건"], "재무 부실": GROUPS["재무 부실"], "새 자료 전부": ALL_NEW}.items()}}
BASE_DROP, BASE_ALL = "가격 대용: 하락 모델형(변동성+고점 대비+처음 대비)", "가격+새 자료 전부"
ADD_SETS = ["가격+공매도", "가격+13F", "가격+내부자", "가격+공시", "가격+재무 부실", BASE_ALL]


def run_cell(df, label_name, strict, hz_name, days, scheme, censor_merger=False, tally=None, want_detail=False):
    """한 칸(라벨 x 기간 x 분할 방식)에서 모든 모델을 학습·시험해 지표를 모은다."""
    y, usable = make_labels(df, days, strict, censor_merger)
    use = df[usable].copy()
    use["y"] = y[usable]
    use = use.reset_index(drop=True)
    fl = folds(use, days, scheme)
    t2 = use[PRICE_COLS].notna().all(axis=1).to_numpy()
    res = {"tier1": {}, "tier2": {}}
    if scheme == "고정":
        trm0 = fl[0][1]
        res["학습(고정 분할)"] = {"행": int(trm0.sum()), "실패 행": int(use.loc[trm0, "y"].sum()), "실패 회사": int(use.loc[trm0 & (use["y"] == 1).to_numpy(), "key"].nunique()),
                              "가격 대용이 있는 행": int((trm0 & t2).sum()), "그중 실패 행": int(use.loc[trm0 & t2, "y"].sum())}
    preds = {"tier1": {}, "tier2": {}}
    detail = {}
    for tier, sets, rowmask in (("tier1", TIER1, np.ones(len(use), bool)), ("tier2", TIER2, t2)):
        for name, cols in sets.items():
            P = pd.Series(np.nan, index=use.index)
            for fname, trm, tem in fl:
                tr, te = use[trm & rowmask], use[tem & rowmask]
                if tr["y"].sum() < 5 or len(te) == 0:
                    continue
                P[te.index], info = fit_predict_logit(tr, te, cols, tr["y"].to_numpy())
                if want_detail and scheme == "고정" and name in ("새 자료 전부", "가격+새 자료 전부"):
                    detail[name] = {"특성": cols, "표준화 계수": dict(zip(cols, [float(x) for x in info["model"]["w"][1:]])), "절편": float(info["model"]["w"][0])}
            ok = P.notna().to_numpy()
            preds[tier][name] = P
            if ok.sum():
                res[tier][name] = metrics(use[ok], P[ok].to_numpy(), use.loc[ok, "y"].to_numpy())
                if scheme == "해마다 굴리기":
                    pf = {}
                    for fname, trm, tem in fl:
                        m = tem & rowmask & ok
                        if m.sum() and use.loc[m, "y"].sum() > 0:
                            pf[fname] = {"AUC": auc(P[m], use.loc[m, "y"]), "실패 행 수": int(use.loc[m, "y"].sum()), "행 수": int(m.sum())}
                    res[tier][name]["해마다"] = pf
            if tally is not None:
                tally.append((label_name, hz_name, scheme, tier, name))
    # 점수표 (새 자료, 압축 특성)
    for tier, rowmask in (("tier1", np.ones(len(use), bool)),):
        P = pd.Series(np.nan, index=use.index)
        info_all = None
        for fname, trm, tem in fl:
            tr, te = use[trm & rowmask], use[tem & rowmask]
            if tr["y"].sum() < 5 or len(te) == 0:
                continue
            comp, sc = choose_compact(tr, tr["y"].to_numpy())
            pred_fn, info = fit_scorecard(tr, tr["y"].to_numpy(), comp)
            P[te.index] = pred_fn(te)
            if info_all is None and scheme == "고정":
                info_all = {"고른 특성": comp, "한 칸 AUC 거리": {c: float(sc[c]) for c in comp}, **info}
            Pl, _ = fit_predict_logit(tr, te, comp, tr["y"].to_numpy())
            preds[tier].setdefault("_compact_lr", pd.Series(np.nan, index=use.index))
            preds[tier]["_compact_lr"][te.index] = Pl
        ok = P.notna().to_numpy()
        if ok.sum():
            preds[tier]["점수표"] = P
            res[tier]["점수표"] = metrics(use[ok], P[ok].to_numpy(), use.loc[ok, "y"].to_numpy())
            okc = preds[tier]["_compact_lr"].notna().to_numpy()
            res[tier]["압축 로지스틱(점수표와 같은 특성)"] = metrics(use[okc], preds[tier]["_compact_lr"][okc].to_numpy(), use.loc[okc, "y"].to_numpy())
            if tally is not None:
                tally += [(label_name, hz_name, scheme, tier, "점수표"), (label_name, hz_name, scheme, tier, "압축 로지스틱")]
        if info_all:
            detail["점수표"] = info_all
    # 가격 위에 더한 효과 (회사 군집 부트스트랩)
    paired = {}
    if scheme == "고정" and BASE_DROP in preds["tier2"]:
        base = preds["tier2"][BASE_DROP]
        for nm in ADD_SETS + ["새 자료 전부(같은 행)"]:
            if nm in preds["tier2"]:
                ok = base.notna().to_numpy() & preds["tier2"][nm].notna().to_numpy()
                if ok.sum() and use.loc[ok, "y"].sum() > 0:
                    paired[f"{BASE_DROP} -> {nm}"] = paired_test(use[ok], base[ok].to_numpy(), preds["tier2"][nm][ok].to_numpy(), use.loc[ok, "y"].to_numpy())
        ok = base.notna().to_numpy() & preds["tier2"][BASE_ALL].notna().to_numpy()
        paired[f"AUC: {BASE_DROP} -> {BASE_ALL}"] = paired_auc_test(use[ok], base[ok].to_numpy(), preds["tier2"][BASE_ALL][ok].to_numpy(), use.loc[ok, "y"].to_numpy())
    return res, paired, detail, use


def yearly_counts(df, days, strict):
    y, usable = make_labels(df, days, strict)
    d = df[usable].assign(y=y[usable])
    ev = df[df["outcome"].eq("failure") & (df["reason"].isin(fpn.STRICT) | (not strict))].groupby("key").first()
    return {"해마다 실패 행 수(월말 x 회사)": {int(k): int(v) for k, v in d.groupby("year")["y"].sum().items()},
            "해마다 행 수": {int(k): int(v) for k, v in d.groupby("year").size().items()},
            "실패 회사 수(폐지 연도별, 행이 있는 회사)": {int(k): int(v) for k, v in ev["delist"].dt.year.value_counts().sort_index().items()}}


PRICE_COLS = fpn.PRICE_FEATURES


def run_all(path=OUT):
    panel = load_panel()
    panel_all = panel
    main = panel[~panel["in_bankruptcy"]].reset_index(drop=True)
    tally, results, paired_all, detail_all = [], {}, {}, {}
    for ln, strict in LABELS.items():
        for hn, days in HORIZONS.items():
            for scheme in ("고정", "해마다 굴리기"):
                cell = f"{ln}|{hn}|{scheme}"
                res, paired, detail, use = run_cell(main, ln, strict, hn, days, scheme, tally=tally, want_detail=(ln.startswith("엄격") and hn == "12개월"))
                results[cell] = res
                if paired:
                    paired_all[f"{ln}|{hn}"] = paired
                if detail:
                    detail_all[f"{ln}|{hn}|{scheme}"] = detail
                print("완료", cell, flush=True)
    # 민감도 (엄격, 12개월, 고정)
    sens = {}
    for nm, df, kw in (("합병 직전 구간 행 제외(검열)", main, {"censor_merger": True}), ("이미 파산 신청한 행도 포함", panel_all, {}),
                       ("폐지 회사 행만(살아남은 종목 빼고: 자료 출처 차이로 생기는 착시 점검)", main[main["group"] == "D"].reset_index(drop=True), {})):
        res, _, _, _ = run_cell(df, "엄격(파산·상장요건 미달)", True, "12개월", 365, "고정", tally=tally, **kw)
        sens[nm] = res
    # 보정
    n_var = len(tally)
    keys, ps = [], []
    for g, d in paired_all.items():
        for k, v in d.items():
            keys.append(f"{g}|{k}")
            ps.append(v["p(B 가 더 좋다는 한쪽)"])
    n_cmp = len(ps)
    adj = holm(ps) if ps else []
    for (g, d) in paired_all.items():
        for k, v in d.items():
            i = keys.index(f"{g}|{k}")
            v["p 본페로니"] = min(1.0, ps[i] * n_cmp)
            v["p 홀름"] = adj[i]
    ev = pd.concat([main.loc[main.group == "D", ["key", "delist"]].drop_duplicates("key")])
    test_t = main.loc[(main["t"] >= SPLIT) & (main["t"] + pd.Timedelta(days=365) <= fpn.DATA_END), "t"]
    # 폐지 회사는 폐지 3년 전부터만 행이 있다 -> 그보다 먼 미래에 폐지될 회사는 그 시점 행이 없다(살아남은 종목 수 대비 누락 비율 어림)
    miss = [(ev["delist"] > t + pd.Timedelta(days=fpn.DELIST_WINDOW_DAYS)).sum() for t in sorted(test_t.unique())]
    n_alive = main[main.group == "S"].groupby("t").size().reindex(sorted(test_t.unique()))
    omitted = float(np.mean(np.array(miss) / n_alive.to_numpy()))
    omit_year = {}
    for yr in range(2019, 2026):
        tt = sorted(main.loc[main["t"].dt.year == yr, "t"].unique())
        omit_year[yr] = float(np.mean([(ev["delist"] > t + pd.Timedelta(days=fpn.DELIST_WINDOW_DAYS)).sum() / (main[(main.group == "S") & (main.t == t)].shape[0]) for t in tt]))
    counts = {f"{ln}|{hn}": yearly_counts(main, days, strict) for ln, strict in LABELS.items() for hn, days in HORIZONS.items()}
    out = {"설명": __doc__.split("\n")[0], "시험 분할": str(SPLIT.date()), "모델 변형 수(학습·시험한 것 전부)": n_var, "짝 비교 수(가격 위에 새 자료를 더한 효과)": n_cmp,
           "본페로니 기준 p": 0.05 / max(n_cmp, 1), "행·회사 수": {"전체 행": int(len(panel)), "예측 대상 행(이미 파산 신청한 행 제외)": int(len(main)),
                                                         "살아남은 종목 수": int(main[main.group == 'S']["key"].nunique()), "폐지 회사 수": int(main[main.group == 'D']["key"].nunique())},
           "해마다 건수": counts, "시험 구간 평균 누락 추정(폐지 3년보다 먼 회사 수 / 살아남은 종목 수)": omitted, "연도별 누락 추정": omit_year, "결과": results, "가격 위에 더한 효과(고정 분할)": paired_all, "모델 상세(엄격 12개월)": detail_all, "민감도(엄격 12개월 고정)": sens}
    Path(path).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return out


if __name__ == "__main__":
    run_all()
