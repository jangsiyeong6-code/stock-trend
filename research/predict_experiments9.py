"""예측력 9차 — 앱 공식의 '층(티어) 가중치'를 바꾸면 정확도가 오를까? (앱 화면·공식은 바꾸지 않는다: 연구 코드와 보고서만)

앱의 목표 = "비슷한 과거 사례 중 다음 h주(1주·4주)에 SPY 를 이긴 비율"(층 가중 평균).
네 층: 1 같은 종목 / 2 같은 업종·같은 규모 / 3 같은 업종·다른 규모 / 4 같은 규모·다른 업종(사례가 FALLBACK_BELOW 개 미만일 때만).
같은 사례 집합에서 층별 (사례 수, 이긴 수)만 세어 두면 어떤 가중치든 선형 조합으로 곧바로 계산된다.

규칙(1~8차와 같다):
  * 가중치·설정은 2022-01-01 전에 결과가 끝난 행(2018~2021 시작)에서만 고른다 (기준: Brier). 시험은 2022+ 시작 행.
  * 사례는 그 주 전에 h주 결과까지 끝난 것만 쓴다 (미래 누수 없음). 기준비율·수축 세기 k 도 학습 행만으로 정한다.
  * 비교 수를 세어 본페로니 보정(1~8차 926개 + 이번 시험 점수를 매긴 서로 다른 설정 수). p 는 h주 덩어리 군집 단측 t 검정.
  * 후견지명 최고(시험에서 고른 것)는 '천장'을 보이기 위한 참고이며, 선택이 아니다.

    python research/predict_experiments9.py   # 결과: research/results9.json
"""
import argparse
import itertools
import json
import pickle
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import equity_history as eh  # noqa: E402
import prediction_eval as pe  # noqa: E402
import predict_experiments3 as p3  # noqa: E402
import predict_experiments4 as p4  # noqa: E402
import predict_experiments5 as p5  # noqa: E402

SPLIT = pd.Timestamp("2022-01-01")
START = pd.Timestamp("2018-01-01")
HS = (1, 4)
PRIOR_COMPARISONS = 926
GRID = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
CURRENT = (3.0, 2.0, 1.0, 0.5)
FB_DEFAULT = 10
INF = 1e9
# 사례를 다시 찾아야 하는 설정 (한 번에 하나씩만 바꿈): (최소 움직임, 업종 동료 최대 수, 폴백 동료 수, 척도)
STRUCTS = {
    "기본(3%,동료40,폴백20)": (0.03, 40, 20, "raw"),
    "최소 움직임 2%": (0.02, 40, 20, "raw"),
    "최소 움직임 5%": (0.05, 40, 20, "raw"),
    "동료 최대 20": (0.03, 20, 20, "raw"),
    "동료 최대 80": (0.03, 80, 20, "raw"),
    "폴백 동료 40": (0.03, 40, 40, "raw"),
    "변동성 보정 매칭(PR#1 방식 매칭)": (0.75, 40, 20, "z"),
}
DEFAULT = "기본(3%,동료40,폴백20)"
NAMED = {
    "현재 앱 3/2/1/0.5": CURRENT,
    "같은 종목만": (1.0, 0.0, 0.0, 0.0),
    "업종만(2·3층 같은 비중)": (0.0, 1.0, 1.0, 0.0),
    "같은 업종·같은 규모만": (0.0, 1.0, 0.0, 0.0),
    "규모만(4층)": (0.0, 0.0, 0.0, 1.0),
    "모두 같은 비중": (1.0, 1.0, 1.0, 1.0),
}
FB_BELOWS = {"폴백 10 미만": FB_DEFAULT, "폴백 끔": 0, "폴백 30 미만": 30, "항상 4층 포함": INF}
MIN_COVER = 0.95                 # 학습 행의 95% 이상에서 앱 공식 숫자가 나오는 설정만 '가중치 조합'으로 인정 (미리 정함)
TALLY = []                       # 시험에서 점수를 매긴 서로 다른 설정 키

_G = {}


# ---------------------------------------------------------------- 사례 세기 (층별 사례 수·이긴 수)

def beat_matrix(h):
    """행 t = t+1..t+h 주 동안 종목이 SPY 를 이겼는가 (1/0, 끝나지 않았으면 NaN)."""
    p = pe.panel()
    spy = pd.read_csv(pe.SPY_WEEKLY, parse_dates=["session"])
    spy = spy.set_index(spy["session"].dt.to_period("W-SAT").dt.start_time)["close"].reindex(p["weeks"])
    sret = spy / spy.shift(1) - 1
    fs = np.log1p(p["ret"]).rolling(h, min_periods=h).sum().shift(-h)
    fm = np.log1p(sret).rolling(h, min_periods=h).sum().shift(-h)
    ex = np.expm1(fs).sub(np.expm1(fm), axis=0)
    return (ex > 0).astype(float).where(ex.notna())


def universe(ret):
    """(종목, 주) 행: 시작 2018+ 이고 |주간 변동| >= 3% (앱이 쓰는 상황)."""
    v = ret.to_numpy()
    wk, tk = np.nonzero(np.isfinite(v) & (np.abs(np.nan_to_num(v)) >= eh.MIN_MOVE) & (ret.index.to_numpy()[:, None] >= np.datetime64(START)))
    order = np.lexsort((wk, tk))
    return wk[order], tk[order]


def _init(h_list):
    p = pe.panel()
    _G["ret"] = p["ret"]
    _G["z"] = p["ret"] / pe.volatility(pe.VOL_WINDOW)
    _G["beats"] = {h: beat_matrix(h) for h in h_list}
    _G["hs"] = h_list
    _G["profiles"] = pe._profiles()


def members_of(symbol, peers_limit, fb_peers, cols):
    prof = _G["profiles"].get(symbol)
    mem = [(symbol, 1)]
    if prof is not None and prof.sector:
        picked = eh.pick_peers(prof, _G["profiles"], limit=peers_limit)
        for t in (2, 3, 4):
            lst = picked[t][:fb_peers] if t == 4 else picked[t]
            mem += [(s, t) for s in lst if s in cols and s != symbol]
    return [(s, t) for s, t in mem if s in cols]


def count_ticker(args):
    """한 종목의 모든 시험 행에 대해 층별 사례 수 N(4)·이긴 수 B(4) 를 h 마다 센다."""
    symbol, rows_w, struct = args
    minimum, peers_limit, fb_peers, scale = STRUCTS[struct]
    absolute = eh.SIZE_ABS if scale == "raw" else 0.25
    sc = _G["ret"] if scale == "raw" else _G["z"]
    mem = members_of(symbol, peers_limit, fb_peers, set(sc.columns))
    cur = sc[symbol].to_numpy()[rows_w]
    vals = np.column_stack([sc[s].to_numpy() for s, _ in mem])
    tiers = np.array([t for _, t in mem])
    out = {}
    for h in _G["hs"]:
        beats = np.column_stack([_G["beats"][h][s].to_numpy() for s, _ in mem])
        ok = np.isfinite(vals) & np.isfinite(beats) & (np.abs(np.nan_to_num(vals)) >= minimum)
        wk, mi = np.nonzero(ok)
        order = np.lexsort((wk, mi))
        wk, mi = wk[order], mi[order]
        v, y = vals[wk, mi], beats[wk, mi] > 0.5
        prev_same = np.zeros(len(wk), bool)
        prev_same[1:] = (mi[1:] == mi[:-1]) & (wk[1:] == wk[:-1] + 1)
        mag, cmag, cv = np.abs(v)[None, :], np.abs(cur)[:, None], cur[:, None]
        sim = (v[None, :] * cv > 0) & (((mag >= cmag * eh.SIZE_RATIO[0]) & (mag <= cmag * eh.SIZE_RATIO[1])) | (np.abs(v[None, :] - cv) <= absolute))
        sim &= wk[None, :] <= (rows_w[:, None] - h)               # 그 주 전에 h주 결과까지 끝난 사례만
        first = sim.copy()
        first[:, 1:] &= ~(sim[:, :-1] & prev_same[None, 1:])        # 연속 일치는 첫 주만
        first = first.astype(np.float32)
        oh = np.zeros((len(wk), 8), np.float32)
        ti = tiers[mi] - 1
        oh[np.arange(len(wk)), ti] = 1
        oh[np.arange(len(wk)), 4 + ti] = y
        out[h] = first @ oh
    return symbol, out


def build_counts(struct, wk, tk, symbols, pool):
    """모든 행에 대한 {h: (R x 8)} (앞 4열 = 층별 사례 수, 뒤 4열 = 이긴 수)."""
    jobs = []
    starts = np.searchsorted(tk, np.arange(len(symbols) + 1))
    for i, s in enumerate(symbols):
        if starts[i + 1] > starts[i]:
            jobs.append((s, wk[starts[i]:starts[i + 1]], struct))
    res = dict(pool.map(count_ticker, jobs, chunksize=8))
    return {h: np.vstack([res[s][h] for s, _, _ in jobs]) for h in HS}


# ---------------------------------------------------------------- 확률과 채점

def probability(C, w, fb_below=FB_DEFAULT):
    """층별 세기 C(R x 8)와 가중치 w(4)로 앱 공식. 4층은 1~3층 사례가 fb_below 미만인 행에서만. 반환 (p, 분모, 분모 제곱합)."""
    w = np.asarray(w, float)
    N, B = C[:, :4].astype(float).copy(), C[:, 4:].astype(float).copy()
    use4 = N[:, :3].sum(1) < fb_below
    N[:, 3] *= use4
    B[:, 3] *= use4
    den = N @ w
    den2 = N @ (w * w)
    with np.errstate(invalid="ignore", divide="ignore"):
        p = np.where(den > 0, (B @ w) / den, np.nan)
    return p, den, den2


def eb(p_raw, n_eff, prior, k):
    return (n_eff * p_raw + k * prior) / (n_eff + k)


def fit_k(p_raw, n_eff, prior, y):
    ok = np.isfinite(p_raw) & (n_eff > 0)
    return min(p5.K_GRID, key=lambda k: p5.logloss(eb(p_raw[ok], n_eff[ok], prior, k), y[ok]))


def finalize(p, base):
    return np.where(np.isfinite(p), p, base)


def score(p, y, weeks, h):
    """Brier, 적중률(p>0.5 면 '이긴다'), ECE, 출력 범위, 기준선 대비 군집 p 는 따로."""
    return {"건수": int(len(y)), "Brier": float(np.mean((p - y) ** 2)), "적중": float(np.mean((p > 0.5) == (y > 0.5))),
            "ECE": p5.ece(p, y), "범위": [float(np.quantile(p, 0.01)), float(np.quantile(p, 0.99))],
            "평균 예측": float(p.mean()), "실제": float(y.mean())}


def grid_brier(C, y, base, fb_below=FB_DEFAULT, W=None, chunk=64):
    """가중치 격자 W(m x 4) 각각의 (Brier, 적중률) — 사례가 없는 행은 기준비율."""
    N, B = C[:, :4].astype(np.float32), C[:, 4:].astype(np.float32)
    use4 = (N[:, :3].sum(1) < fb_below).astype(np.float32)
    N[:, 3] *= use4
    B[:, 3] *= use4
    out_b, out_h, out_c = [], [], []
    for i in range(0, len(W), chunk):
        w = W[i:i + chunk].astype(np.float32)
        den, num = N @ w.T, B @ w.T
        out_c.append((den > 0).mean(0))
        with np.errstate(invalid="ignore", divide="ignore"):
            p = np.where(den > 0, num / den, np.float32(base))
        out_b.append(((p - y[:, None]) ** 2).mean(0))
        out_h.append(((p > 0.5) == (y[:, None] > 0.5)).mean(0))
    return np.concatenate(out_b), np.concatenate(out_h), np.concatenate(out_c)


def weight_grid():
    ws = [w for w in itertools.product(GRID, repeat=4) if sum(w) > 0]
    return np.array(ws, float)


def norm_key(w, fb, struct, shrink):
    w = np.asarray(w, float)
    return (tuple(np.round(w / w.max(), 6)), fb, struct, shrink)


# ---------------------------------------------------------------- 한 목표(h)

def run_target(h, rows, counts, y_all, pool=None):
    """rows: DataFrame(ticker, week, move). counts[struct][h]: R x 8. 학습 = 결과가 2022 전에 끝난 행, 시험 = 2022+ 시작."""
    wkdate = rows["week"].to_numpy()
    y = y_all
    ok = np.isfinite(y)
    tr = ok & (wkdate + np.timedelta64(7 * h, "D") < np.datetime64(SPLIT))
    te = ok & (wkdate >= np.datetime64(SPLIT))
    base = float(y[tr].mean())
    clusters = p3.block_ids(rows["week"][te], h)
    ytr, yte = y[tr], y[te]
    cand = {}                                              # 설정 이름 -> dict(구조, w, fb, shrink, 학습 Brier, 시험 점수, p_test)

    def evaluate(name, struct, w, fb, shrink, new=False):
        C = counts[struct][h]
        if new:
            p = new_formula(C)
            p_tr, p_te = p[tr], p[te]
            k = None
        else:
            p, den, den2 = probability(C, w, fb)
            k = None
            if shrink:
                n_eff = np.where(den2 > 0, den ** 2 / np.where(den2 > 0, den2, 1), 0.0)
                k = fit_k(p[tr], n_eff[tr], base, ytr)
                p = np.where(np.isfinite(p), eb(p, n_eff, base, k), np.nan)
            p_tr, p_te = p[tr], p[te]
        miss_tr, miss_te = ~np.isfinite(p_tr), ~np.isfinite(p_te)
        p_tr, p_te = finalize(p_tr, base), finalize(p_te, base)
        cand[name] = {"구조": struct, "가중치": None if new else list(map(float, w)), "폴백": None if new else (None if fb is None else float(min(fb, 1e6))),
                      "수축": bool(shrink), "k": k, "학습": score(p_tr, ytr, None, h), "시험": score(p_te, yte, None, h),
                      "사례 없음 비율(학습)": float(miss_tr.mean()), "사례 없음 비율(시험)": float(miss_te.mean()), "_p": p_te, "_ptr": p_tr}
        TALLY.append(norm_key(w if not new else (1, 1, 1, 1), fb if not new else "new", struct, shrink) + (h, name))

    # 1. 기본 구조에서 가중치 전체 격자 (폴백 10 미만, 수축 없음)
    W = weight_grid()
    C0 = counts[DEFAULT][h]
    btr, htr, ctr = grid_brier(C0[tr], ytr, base, FB_DEFAULT, W)
    bte, hte, cte = grid_brier(C0[te], yte, base, FB_DEFAULT, W)
    use = ctr >= MIN_COVER                                  # 사례를 실제로 쓰는 가중치만 (4층만 켜면 거의 항상 기준비율이 된다)
    for w in W:
        TALLY.append(norm_key(w, FB_DEFAULT, DEFAULT, False) + (h, "grid"))
    order = np.argsort(np.where(use, btr, np.inf))
    top = [tuple(map(float, W[i])) for i in order[:3]]
    hind_grid = int(np.argmin(np.where(use, bte, np.inf)))
    grid_info = {"가중치 수": int(len(W)), "학습 최고 5": [{"w": list(map(float, W[i])), "학습 Brier": float(btr[i]), "시험 Brier": float(bte[i]),
                                                       "시험 적중": float(hte[i]), "학습 적용 비율": float(ctr[i])} for i in order[:5]],
                 "시험 최고(후견지명) 5": [{"w": list(map(float, W[i])), "학습 Brier": float(btr[i]), "시험 Brier": float(bte[i]), "시험 적중": float(hte[i])}
                                     for i in np.argsort(np.where(use, bte, np.inf))[:5]],
                 "사례를 쓰는 가중치 수": int(use.sum()), "기준비율만큼 못 쓰는 가중치 수": int((~use).sum()),
                 "전체 격자 중 학습 Brier 최저(제한 없음)": {"w": list(map(float, W[int(np.argmin(btr))])), "학습 Brier": float(btr.min()), "학습 적용 비율": float(ctr[int(np.argmin(btr))])}}
    # 2. 이름 붙인 가중치 x 구조 x 폴백 기준 x 수축 + 학습 상위 3 가중치도 같은 곳에 + 격자 최고/후견지명 최고
    wsets = dict(NAMED)
    for i, w in enumerate(top):
        wsets[f"학습 상위 {i + 1} {w}"] = w
    wsets[f"시험 최고(후견지명) {tuple(map(float, W[hind_grid]))}"] = tuple(map(float, W[hind_grid]))
    for wn, w in wsets.items():
        for sn in STRUCTS:
            if sn.startswith("변동성 보정") and False:
                continue
            for fn, fb in FB_BELOWS.items():
                if sn != DEFAULT and fn != "폴백 10 미만" and not (wn.startswith("현재") or wn.startswith("학습 상위 1")):
                    continue
                for shrink in (False, True):
                    if shrink and fn != "폴백 10 미만" and sn != DEFAULT:
                        continue
                    evaluate(f"{wn} | {sn} | {fn} | {'수축' if shrink else '수축 없음'}", sn, w, fb, shrink)
    # 3. PR #1 "새" 공식 (변동성 보정 매칭 + 같은 종목 비율을 동료 비율 쪽으로 수축, K=100)
    evaluate("PR#1 새 공식", "변동성 보정 매칭(PR#1 방식 매칭)", None, None, False, new=True)
    # 4. 기준비율
    pb_te = np.full(te.sum(), base)
    base_row = {"학습": None, "시험": score(pb_te, yte, None, h)}
    current_name = f"현재 앱 3/2/1/0.5 | {DEFAULT} | 폴백 10 미만 | 수축 없음"
    # 선택 (학습 Brier 최저; 시험 점수는 보지 않는다) / 후견지명 (시험 Brier 최저)
    elig = [n for n in cand if cand[n]["사례 없음 비율(학습)"] <= 1 - MIN_COVER]
    chosen_name = min(elig, key=lambda n: cand[n]["학습"]["Brier"])
    hind_name = min(elig, key=lambda n: cand[n]["시험"]["Brier"])
    free_name = min(cand, key=lambda n: cand[n]["학습"]["Brier"])
    plain = [n for n in elig if not cand[n]["수축"] and cand[n]["구조"] == DEFAULT and n.endswith("폴백 10 미만 | 수축 없음")]
    plain_name = min(plain, key=lambda n: cand[n]["학습"]["Brier"])   # 가중치만 바꾼 것(수축·구조 변경 없음)
    cur_p = cand[current_name]["_p"]

    def vs(name, ref_p):
        d = (cand[name]["_p"] - yte) ** 2 - (ref_p - yte) ** 2
        m, se, g, pv = p4.t_p_better(clusters, d)
        return {"Brier 차이": float(m), "p(개선)": float(pv)}

    summary = {}
    for lab, name in (("현재", current_name), ("학습(2022 전)으로 고른 최고", chosen_name), ("후견지명 최고(참고)", hind_name),
                      ("가중치만 바꾼 학습 최고(수축 없음)", plain_name),
                      ("제한 없이 학습 최저(사실상 기준비율)", free_name),
                      ("PR#1 새 공식", "PR#1 새 공식")):
        r = {k: v for k, v in cand[name].items() if not k.startswith("_")}
        r["이름"] = name
        r["현재 대비"] = vs(name, cur_p)
        d = (cand[name]["_p"] - yte) ** 2 - (pb_te - yte) ** 2
        m, se, g, pv = p4.t_p_better(clusters, d)
        r["기준비율 대비"] = {"Brier 차이": float(m), "p(개선)": float(pv)}
        by = {}
        yrs = pd.DatetimeIndex(rows["week"][te]).year
        for yr in sorted(set(yrs)):
            mk = yrs == yr
            by[str(int(yr))] = {"건수": int(mk.sum()), "Brier": float(np.mean((cand[name]["_p"][mk] - yte[mk]) ** 2)),
                                "적중": float(np.mean((cand[name]["_p"][mk] > 0.5) == (yte[mk] > 0.5))),
                                "기준비율 Brier": float(np.mean((base - yte[mk]) ** 2))}
        r["연도별"] = by
        summary[lab] = r
    summary["기준비율"] = {"이름": "기준비율", "기준값": base, **base_row}
    table = sorted(({"이름": n, "구조": c["구조"], "수축": c["수축"], "학습 Brier": c["학습"]["Brier"], "시험 Brier": c["시험"]["Brier"],
                     "시험 적중": c["시험"]["적중"], "시험 ECE": c["시험"]["ECE"]} for n, c in cand.items()), key=lambda r: r["학습 Brier"])
    return {"h": h, "학습 행": int(tr.sum()), "시험 행": int(te.sum()), "학습 기준비율": base, "요약": summary, "격자": grid_info,
            "설정 표(학습 Brier 순)": table, "설정 수": len(cand)}


def new_formula(C):
    """PR #1 '새' 공식: 같은 종목 비율을 동료 비율(2층 2, 3층 1)쪽으로 수축 (K=100), 시간 감쇠 없음."""
    N, B = C[:, :4].astype(float), C[:, 4:].astype(float)
    n_same, s_up = N[:, 0], B[:, 0]
    pw = eh.PEER_WEIGHTS
    p_all = pw[2] * N[:, 1] + pw[3] * N[:, 2]
    p_up = pw[2] * B[:, 1] + pw[3] * B[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        p_peer = np.where(p_all > 0, p_up / p_all, np.nan)
        shrunk = np.where(np.isfinite(p_peer), (s_up + eh.SHRINK_K * p_peer) / (n_same + eh.SHRINK_K), s_up / n_same)
        return np.where(n_same > 0, shrunk, p_peer)


def run_all(hs=HS, workers=12, refresh=False):
    TALLY.clear()
    p = pe.panel()
    ret = p["ret"]
    wk, tk = universe(ret)
    symbols = list(ret.columns)
    rows = pd.DataFrame({"ticker": np.array(symbols)[tk], "week": ret.index.to_numpy()[wk]})
    rows["move"] = ret.to_numpy()[wk, tk]
    rows["week"] = pd.DatetimeIndex(rows["week"])
    cache = HERE / "cache" / "counts9.pkl"                      # 사례 세기는 오래 걸려서 캐시 (git 무시 폴더)
    counts = {}
    if cache.exists() and not refresh:
        with open(cache, "rb") as fh:
            counts = pickle.load(fh)
    if not counts:
        with Pool(workers, initializer=_init, initargs=(list(hs),)) as pool:
            for s in STRUCTS:
                counts[s] = build_counts(s, wk, tk, symbols, pool)
                print("counted", s, flush=True)
        cache.parent.mkdir(exist_ok=True)
        with open(cache, "wb") as fh:
            pickle.dump(counts, fh)
    res = {"패널": {"행": int(len(rows)), "종목": len(symbols), "기간": [str(rows["week"].min().date()), str(rows["week"].max().date())]},
           "목표": {}}
    for h in hs:
        b = beat_matrix(h)
        y = b.to_numpy()[wk, tk]
        res["목표"][str(h)] = run_target(h, rows, counts, y)
        print("target", h, "configs", res["목표"][str(h)]["설정 수"], flush=True)
    distinct = {t[:4] for t in TALLY}
    res["비교 수(서로 다른 설정, h 별 따로)"] = len({t for t in TALLY})
    res["tally9"] = len({t for t in TALLY})
    res["tally_total"] = PRIOR_COMPARISONS + res["tally9"]
    res["bonferroni_p"] = 0.05 / res["tally_total"]
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results9.json"))
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = run_all(workers=a.workers)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("done; round-9 comparisons", out["tally9"], "total", out["tally_total"])
