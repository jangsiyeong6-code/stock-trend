"""새 자료 A 의 쓸모 시험 — 위키백과 조회수(종목 수준) + FRED 거시지표(시장 수준)가 '크게 떨어질 확률'을 더 정확하게 하나? (앱 화면·공식은 바꾸지 않는다)

기준 모델 = 앱의 2단계 모델 (research/predict_experiments7.py 의 two_part, drop_model.py 와 같은 정의):
  1단계: SPY 가 h주 안에 크게 빠질 확률 (VIX·신용 스프레드·SPY 추세·낙폭·13주 수익) -> 2단계: 종목 특성 6개 + 시장 확률과의 상호작용.
같은 분할: 결과가 2022-01-01 전에 끝난 행으로만 맞추고(고정), 2022+ 시작 행으로만 채점. 목표 h = 1·4·12·26주 (-5/-10/-20/-20%).
  (기존 연구에는 1년(52주) 목표가 없어 추가하지 않았다.)

거시(시장 수준): 1단계 입력에 FRED 지표를 더한 변형 8개. 1단계(시장 확률)와 2단계(종목 확률) 모두 채점.
위키(종목 수준): 2단계 입력에 조회수 특성을 더한 변형 8개. 위키 자료가 2015-07 부터라 학습을 2016~ 로 줄이고, 기준 모델도 '같은 행·같은 학습'으로 다시 맞춰 비교한다.
  보조 검증: 해마다 다시 맞추는 워크포워드(2019~2026).
채점: Brier, AUC, ECE(분위수 10구간), 최악 연도 ECE, 기준 대비 Brier 차이의 군집(h주 덩어리) 한쪽 t검정 p. 비교 하나하나를 전부 센다.
  본페로니 = 0.05 / (기존 3,770 + 이번 비교 수), 이번 묶음만의 본페로니·BH(FDR) 도 함께 적는다.

    python research/predict_wiki_macro.py [--out research/results_wiki_macro.json] [--skip-wiki]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import predict_experiments as px  # noqa: E402
import predict_experiments3 as p3  # noqa: E402
import predict_experiments5 as p5  # noqa: E402
import predict_experiments6 as p6  # noqa: E402
import predict_experiments7 as p7  # noqa: E402
from collect_wikipedia import scale_0_100  # noqa: E402

SPLIT = px.SPLIT
HS = p7.HS
PRIOR_COMPARISONS = 3770                              # 1~9차 합계 (docs/PREDICTION_RESEARCH.md)
TEST_YEARS = (2022, 2023, 2024, 2025, 2026)
WIKI_START = pd.Timestamp("2016-01-03")
MACRO_FILE = ROOT / "data" / "macro_weekly.csv"
WIKI_FILE = ROOT / "data" / "wikipedia_pageviews_weekly.csv.gz"
MAP_FILE = ROOT / "data" / "wikipedia_map.csv"
TALLY = []


# ---------------------------------------------------------------- 특성
def macro_features(mk_index):
    """주(일요일 시작) 인덱스에 맞춘 거시 특성 (모두 그 주 금요일까지 공개된 값)."""
    m = pd.read_csv(MACRO_FILE, index_col=0, parse_dates=True).reindex(mk_index)
    f = pd.DataFrame(index=mk_index)
    f["curve10_2"] = m["T10Y2Y"]
    f["curve10_3m"] = m["T10Y3M"]
    f["dgs10"] = m["DGS10"]
    f["dgs10_c13"] = m["DGS10"] - m["DGS10"].shift(13)
    f["icsa_l"] = np.log(m["ICSA"])
    f["icsa_surge"] = np.log(m["ICSA"].rolling(4).mean() / m["ICSA"].rolling(52, min_periods=40).min())
    f["unrate_c52"] = m["UNRATE"] - m["UNRATE"].shift(52)
    f["sahm"] = m["SAHMREALTIME"]
    f["nfci"] = m["NFCI"]
    f["nfci_c4"] = m["NFCI"] - m["NFCI"].shift(4)
    f["usd_c13"] = np.log(m["DTWEXBGS"] / m["DTWEXBGS"].shift(13))
    return f


MACRO_VARIANTS = {
    "곡선(10Y-2Y, 10Y-3M)": ["curve10_2", "curve10_3m"],
    "신규 실업수당(수준, 급증)": ["icsa_l", "icsa_surge"],
    "실업(1년 변화, Sahm)": ["unrate_c52", "sahm"],
    "금융여건 NFCI(수준, 4주 변화)": ["nfci", "nfci_c4"],
    "달러(13주 변화)": ["usd_c13"],
    "10년 금리(수준, 13주 변화)": ["dgs10", "dgs10_c13"],
    "곡선+NFCI+실업수당": ["curve10_2", "curve10_3m", "nfci", "nfci_c4", "icsa_l", "icsa_surge"],
    "전부": ["curve10_2", "curve10_3m", "dgs10", "dgs10_c13", "icsa_l", "icsa_surge", "unrate_c52", "sahm", "nfci", "nfci_c4", "usd_c13"],
}


def wiki_features(wide, ids):
    """조회수 주간표(주 x 종목) -> 종목-주 특성 (미래 정보 없음; 주 t 합계는 토요일 밤에 알 수 있다).
    lpv = log(1+조회수), rel8 = lpv - log(1+직전 8주 평균), lvl52 = lpv - 직전 52주 log(1+조회수) 평균,
    spike = 조회수 >= 직전 8주 평균의 2배 이고 그 평균이 직전 52주 최고의 5% 이상 (검색량 급증 규칙의 '시점 기준' 판; 눈금을 과거 최고로만 잡는다)."""
    w = wide.astype(float)
    lw = np.log1p(w)
    base8 = w.shift(1).rolling(8, min_periods=6).mean()
    mx52 = w.shift(1).rolling(52, min_periods=40).max()
    f = {"lpv": lw, "rel8": lw - np.log1p(base8), "lvl52": lw - lw.shift(1).rolling(52, min_periods=40).mean(),
         "spike": ((w >= 2 * base8) & (base8 >= 0.05 * mx52) & (base8 > 0)).astype(float).where(base8.notna() & mx52.notna())}
    for k in ("rel8", "lpv", "lvl52", "spike"):
        f[k + "_lag1"] = f[k].shift(1)
    long = {k: v.stack(future_stack=True) for k, v in f.items()}
    d = pd.DataFrame(long)
    d.index.names = ["week", "ticker"]
    return d.reset_index()


WIKI_VARIANTS = {
    "수준 lpv": ["lpv"],
    "급증 강도 rel8": ["rel8"],
    "급증 여부 spike": ["spike"],
    "52주 대비 lvl52": ["lvl52"],
    "rel8 + lvl52": ["rel8", "lvl52"],
    "네 개 전부": ["lpv", "rel8", "lvl52", "spike"],
    "엄격(1주 늦춤): rel8": ["rel8_lag1"],
    "엄격(1주 늦춤): 네 개 전부": ["lpv_lag1", "rel8_lag1", "lvl52_lag1", "spike_lag1"],
}


# ---------------------------------------------------------------- 채점
def metrics(p, y, weeks, h):
    yrs = pd.DatetimeIndex(weeks).year.to_numpy()
    per = {int(Y): float(p5.ece(p[yrs == Y], y[yrs == Y])) for Y in TEST_YEARS if (yrs == Y).sum() > 300}
    return {"건수": int(len(y)), "Brier": float(np.mean((p - y) ** 2)), "AUC": float(p6.auc(p, y)), "ECE": float(p5.ece(p, y)),
            "최악 연도 ECE": max(per.values()) if per else None, "연도별 ECE": per, "예측 평균": float(p.mean()), "실제": float(y.mean())}


def compare(p_new, p_base, y, weeks, h, tag):
    """같은 행에서 기준과 새 모델의 점수·차이·p(개선). tag 는 비교 한 건의 이름 (전부 센다)."""
    ok = np.isfinite(p_new) & np.isfinite(p_base) & np.isfinite(y)
    p_new, p_base, y, weeks = p_new[ok], p_base[ok], y[ok], np.asarray(weeks)[ok]
    base, new = metrics(p_base, y, weeks, h), metrics(p_new, y, weeks, h)
    m, se, g, pv = p6.t_vs(p3.block_ids(pd.DatetimeIndex(weeks), h), (p_new - y) ** 2 - (p_base - y) ** 2)
    TALLY.append(tag)
    return {"기준": base, "새": new, "Brier 차이(새-기준)": float(m), "SE": float(se), "p(개선)": float(pv), "군집": int(g),
            "AUC 차이": new["AUC"] - base["AUC"], "ECE 차이": new["ECE"] - base["ECE"],
            "최악 연도 ECE 차이": (new["최악 연도 ECE"] - base["최악 연도 ECE"]) if new["최악 연도 ECE"] is not None and base["최악 연도 ECE"] is not None else None}


# ---------------------------------------------------------------- 모델
def stock_X(A, lp, extra=None):
    X = np.column_stack([lp, A[p7.R5].to_numpy(float), A["beta"].to_numpy(float) * lp, A["ivol"].to_numpy(float) * lp])
    if extra is not None and len(extra):
        X = np.column_stack([X, extra])
    return X


def pmkt_for(mk, h, feats, cut, start_year=2005):
    return p7.pmkt_weekly(mk, h, feats, cut, "fixed", first_year=start_year)


def two_part_p(A, mk, h, feats, cut, extra_cols=None, start=p7.jan1(2005), pm=None):
    pm = pm if pm is not None else pmkt_for(mk, h, feats, cut)
    lp = p7.logit(A["week"].map(pm).to_numpy(float))
    extra = A[extra_cols].to_numpy(float) if extra_cols else None
    return p7.fit_pred_X(A, h, cut, stock_X(A, lp, extra), start=start)


def test_rows(A, h, cut=SPLIT, end=p7.jan1(2027)):
    return p7.period_rows(A, h, cut, end)


# ---------------------------------------------------------------- 거시 시험
def run_macro(A, mk, mf):
    out = {}
    mk2 = mk.join(mf)
    for h in HS:
        ycol = f"drop{h}"
        res = {"기준": None, "변형": {}}
        base_pm = pmkt_for(mk2, h, p7.MKT_FEATS, SPLIT)
        base_p = two_part_p(A, mk2, h, p7.MKT_FEATS, SPLIT, pm=base_pm)
        rows = test_rows(A, h) & np.isfinite(base_p)
        y = A[ycol].to_numpy(float)
        wk = mk2.index
        mrows = (wk >= SPLIT) & np.isfinite(mk2[f"m{h}"].to_numpy(float)) & np.isfinite(base_pm.to_numpy(float))
        ym = mk2[f"m{h}"].to_numpy(float)
        vbase_pm = pmkt_for(mk2, h, p7.MKT_FEATS, p7.VAL_CUT)
        vbase = two_part_p(A, mk2, h, p7.MKT_FEATS, p7.VAL_CUT, pm=vbase_pm)
        vrows = p7.period_rows(A, h, p7.VAL_CUT, SPLIT, SPLIT) & np.isfinite(vbase)       # 검증 구간(2018~2021, 결과도 2022 전에 끝난 행)
        for name, feats in MACRO_VARIANTS.items():
            F = p7.MKT_FEATS + feats
            pm = pmkt_for(mk2, h, F, SPLIT)
            p = two_part_p(A, mk2, h, F, SPLIT, pm=pm)
            r_stock = compare(p[rows], base_p[rows], y[rows], A.loc[rows, "week"], h, f"macro|stock|{h}|{name}")
            mr = mrows & np.isfinite(pm.to_numpy(float))
            r_mkt = compare(pm.to_numpy(float)[mr], base_pm.to_numpy(float)[mr], ym[mr], wk[mr], h, f"macro|market|{h}|{name}")
            vp = two_part_p(A, mk2, h, F, p7.VAL_CUT)                         # 같은 변형을 2018 전 자료로 맞춰 2018~2021 에서 채점 (재확인)
            r_val = compare(vp[vrows], vbase[vrows], y[vrows], A.loc[vrows, "week"], h, f"macro|val|{h}|{name}")
            res["변형"][name] = {"특성": feats, "종목 확률": r_stock, "시장 확률": r_mkt, "검증 구간(2018~2021) 종목 확률": r_val}
        res["시험 종목-주"], res["시험 시장 주"] = int(rows.sum()), int(mrows.sum())
        out[str(h)] = res
        print("macro h", h, "done", flush=True)
    return out


# ---------------------------------------------------------------- 위키 시험
def run_wiki(A, mk, wide, mapping):
    ok = set(mapping.loc[mapping["quality"] == "ok", "symbol"]) & set(wide.columns)
    wf = wiki_features(wide[sorted(ok)], ok)
    S = A[A["ticker"].isin(ok) & (A["week"] >= WIKI_START)].merge(wf, on=["week", "ticker"], how="left")
    need = sorted({c for v in WIKI_VARIANTS.values() for c in v})
    S = S.dropna(subset=need).reset_index(drop=True)                 # 모든 변형이 같은 행을 쓴다 (엄격 변형의 1주 지연까지 갖춘 행)
    info = {"종목 수": int(S["ticker"].nunique()), "행 수": int(len(S)), "첫 주": str(S["week"].min().date()), "끝 주": str(S["week"].max().date())}
    out = {"자료": info, "분할": {}, "워크포워드": {}}
    for h in HS:
        ycol = f"drop{h}"
        y = S[ycol].to_numpy(float)
        pm = pmkt_for(mk, h, p7.MKT_FEATS, SPLIT)
        full_p = two_part_p(A, mk, h, p7.MKT_FEATS, SPLIT, pm=pm)           # 참고: 앱과 같은 기준(2005~, 전 종목)
        fmap = A[["week", "ticker"]].assign(p=full_p).set_index(["week", "ticker"])["p"]
        ref_p = fmap.reindex(pd.MultiIndex.from_frame(S[["week", "ticker"]])).to_numpy()
        base_p = two_part_p(S, mk, h, p7.MKT_FEATS, SPLIT, start=WIKI_START, pm=pm)
        rows = test_rows(S, h) & np.isfinite(base_p)
        res = {"시험 행": int(rows.sum()), "참고(앱 기준, 2005~ 전체 학습) 대비": compare(base_p[rows], ref_p[rows], y[rows], S.loc[rows, "week"], h, f"wiki|ref|{h}"),
               "변형": {}}
        for name, cols in WIKI_VARIANTS.items():
            p = two_part_p(S, mk, h, p7.MKT_FEATS, SPLIT, extra_cols=cols, start=WIKI_START, pm=pm)
            res["변형"][name] = {"특성": cols, **compare(p[rows], base_p[rows], y[rows], S.loc[rows, "week"], h, f"wiki|split|{h}|{name}")}
        out["분할"][str(h)] = res
        # 워크포워드: 해마다 그 해 시작 전에 결과가 끝난 행으로 다시 맞추고 그 해를 채점
        wf_res = {}
        for name, cols in [("기준", [])] + list(WIKI_VARIANTS.items()):
            ps = np.full(len(S), np.nan)
            for Y in range(2019, 2027):
                cut = p7.jan1(Y)
                pmY = pmkt_for(mk, h, p7.MKT_FEATS, cut)
                pY = two_part_p(S, mk, h, p7.MKT_FEATS, cut, extra_cols=cols or None, start=WIKI_START, pm=pmY)
                sel = (S["week"].dt.year == Y).to_numpy()
                ps[sel] = pY[sel]
            wf_res[name] = ps
        rows_w = (S["week"] >= p7.jan1(2019)).to_numpy() & S[ycol].notna().to_numpy() & np.isfinite(wf_res["기준"])
        out["워크포워드"][str(h)] = {"행": int(rows_w.sum()), "변형": {
            n: {"특성": WIKI_VARIANTS[n], **compare(p[rows_w], wf_res["기준"][rows_w], y[rows_w], S.loc[rows_w, "week"], h, f"wiki|walk|{h}|{n}")}
            for n, p in wf_res.items() if n != "기준"}}
        print("wiki h", h, "done", flush=True)
    return out


def google_wide():
    """저장소의 모든 구글 트렌드 주간 표(v3~v6 + 종목별 data/<T>.csv 가 아닌 wide 파일)를 한 표로. 같은 종목이 여러 곳에 있으면 나중 차수를 쓴다."""
    parts = {}
    for f in sorted((ROOT / "data").glob("weekly_us_stock_search*.csv")):
        w = pd.read_csv(f, index_col=0, encoding="utf-8-sig")
        w.index = pd.to_datetime(w.index)
        for c in w.columns:
            parts[c] = w[c]
    return pd.DataFrame(parts)


def spike_overlap(wiki_wide, google, mapping, ks=(0, 1)):
    """같은 규칙(analysis.detect_spikes 기본값)으로 뽑은 위키 급증 주와 구글 트렌드 급증 주의 겹침.
    위키는 구글과 같은 주 범위로 잘라 같은 눈금(0~100)으로 맞춘 뒤 규칙을 적용한다. 우연 기대값 = 구글 급증 주마다 min(1, 그 종목 위키 급증 수 x (2k+1) / 주 수)."""
    import analysis
    ok = set(mapping.loc[mapping["quality"] == "ok", "symbol"]) & set(wiki_wide.columns) & set(google.columns)
    today = pd.Timestamp.today().normalize()
    rows = {k: {"구글 급증": 0, "겹침": 0, "우연 기대": 0.0} for k in ks}
    n_g = n_w = n_t = n_weeks = 0
    for t in sorted(ok):
        g = google[t].dropna()
        g = g[g.index + pd.Timedelta(days=6) < today]
        w = wiki_wide[t].reindex(g.index)
        if len(g) < 20 or w.isna().mean() > 0.2:
            continue
        w = w.astype(float).ffill().bfill()
        sg = set(analysis.detect_spikes(g.astype(float), **analysis.DEFAULT_SPIKE_SETTINGS).query("spike").index)
        sw = set(analysis.detect_spikes(pd.Series(scale_0_100(w)), **analysis.DEFAULT_SPIKE_SETTINGS).query("spike").index)
        n_t += 1
        n_g, n_w, n_weeks = n_g + len(sg), n_w + len(sw), n_weeks + len(g)
        for k in ks:
            for d in sg:
                hit = any((d + pd.Timedelta(weeks=j)) in sw for j in range(-k, k + 1))
                rows[k]["구글 급증"] += 1
                rows[k]["겹침"] += int(hit)
                rows[k]["우연 기대"] += min(1.0, len(sw) * (2 * k + 1) / len(g))
    out = {"비교한 종목": n_t, "구글 급증 주": n_g, "위키 급증 주": n_w, "비교한 종목-주": n_weeks}
    for k, r in rows.items():
        out[f"±{k}주"] = {**r, "겹침 비율": r["겹침"] / r["구글 급증"] if r["구글 급증"] else None,
                          "우연 기대 비율": r["우연 기대"] / r["구글 급증"] if r["구글 급증"] else None,
                          "배수(겹침/우연)": r["겹침"] / r["우연 기대"] if r["우연 기대"] else None}
    return out


def finish(res):
    """비교 수를 세고 본페로니·BH 기준 적용 후 '개선으로 인정' 목록을 만든다."""
    n_new = len(TALLY)
    total = PRIOR_COMPARISONS + n_new
    rows = []

    def walk(o, path):
        if isinstance(o, dict):
            if "p(개선)" in o and "Brier 차이(새-기준)" in o:
                rows.append((path, o))
            else:
                for k, v in o.items():
                    walk(v, path + [k])
    walk(res, [])
    ps = np.array([r[1]["p(개선)"] for r in rows])
    order = np.argsort(ps)
    m = len(ps)
    bh = np.zeros(m, bool)
    thr = 0.05 * (np.arange(1, m + 1) / m)
    passed = ps[order] <= thr
    if passed.any():
        bh[order[: np.max(np.nonzero(passed)[0]) + 1]] = True
    summary = {"이번 비교 수": n_new, "기존 비교 수(1~9차)": PRIOR_COMPARISONS, "합계": total,
               "본페로니 p 기준(합계)": 0.05 / total, "본페로니 p 기준(이번 묶음만)": 0.05 / n_new,
               "p(개선)<0.05 인 비교": int((ps < 0.05).sum()), "본페로니(합계) 통과": int((ps < 0.05 / total).sum()),
               "본페로니(이번 묶음) 통과": int((ps < 0.05 / n_new).sum()), "BH(FDR 5%) 통과": int(bh.sum()),
               "Brier 가 나빠진 비교": int(sum(r[1]["Brier 차이(새-기준)"] > 0 for r in rows))}
    best = sorted(rows, key=lambda r: r[1]["p(개선)"])[:12]
    summary["가장 나은 12개"] = [{"비교": " | ".join(p), "Brier 차이": o["Brier 차이(새-기준)"], "p(개선)": o["p(개선)"], "AUC 차이": o["AUC 차이"], "ECE 차이": o["ECE 차이"]} for p, o in best]
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=HERE / "results_wiki_macro.json")
    ap.add_argument("--skip-wiki", action="store_true")
    a = ap.parse_args(argv)
    A, mk, _ = p7.build_panel7()
    keep = set(pd.read_csv(ROOT / "data" / "ticker_profiles.csv", encoding="utf-8-sig")["symbol"])
    A = A[A["ticker"].isin(keep)].reset_index(drop=True)
    res = {"설명": __doc__.split("\n")[0], "분할": str(SPLIT.date()), "목표": {str(h): p7.DROP[h] for h in HS}}
    res["거시"] = run_macro(A, mk, macro_features(mk.index))
    if not a.skip_wiki:
        wide = pd.read_csv(WIKI_FILE, index_col=0, parse_dates=True)
        mapping = pd.read_csv(MAP_FILE, encoding="utf-8-sig")
        res["위키"] = run_wiki(A, mk, wide, mapping)
        res["위키-구글 급증 겹침"] = spike_overlap(wide, google_wide(), mapping)
    res["요약"] = finish(res)
    a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1, allow_nan=False, default=float), encoding="utf-8")
    print(json.dumps(res["요약"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
