"""앱에서 쓰는 '크게 떨어질 확률' 모델을 모든 끝난 결과로 다시 맞춰 data/drop_model.json 에 저장하고,
2022년 이후 바깥 표본 예측 기록(보정표)을 data/drop_scorecard.json 에 저장한다.  python build_drop_model.py

연구용 캐시(research/cache: daily_long.pkl, macro_daily.csv, panel7.pkl)가 있어야 한다 (research/data_sources.py 로 만듦, git 에는 없음).
"""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "research"))
import drop_model as dm  # noqa: E402
import predict_experiments5 as p5  # noqa: E402
import predict_experiments6 as p6  # noqa: E402
import predict_experiments7 as p7  # noqa: E402

JAN1_2005 = pd.Timestamp("2005-01-01")
FAR = pd.Timestamp("2030-01-01")          # 이 날짜 전에 결과가 끝난 모든 행 = 지금까지 끝난 전부
RANGE_HALF = {26: 0.07}                   # 6개월: 7차에서 해마다 어긋난 최대 폭(최악 연도 수준 오차 0.073) 정도를 구간 폭으로
SPLIT = pd.Timestamp("2022-01-01")


OLD_PANEL = ROOT / "research" / "cache" / "panel7_sp1500.pkl"     # 종목 범위를 넓히기 전(S&P 1500 안팎) 패널
KEEP_BRIER_TOL, KEEP_ECE_TOL = 0.00005, 0.003                   # 넓힌 학습을 쓰는 조건(미리 정함): 옛 종목 Brier 가 이만큼 넘게, 최악 연도 ECE 가 이만큼 넘게 나빠지면 안 됨


def old_ticker_set():
    import pickle
    with open(OLD_PANEL, "rb") as f:
        return set(pickle.load(f)[0]["ticker"].unique())


def fit_variant(A, mk, h, feats, rows=None):
    """한 변형(신용 스프레드 있음/없음)의 1·2단계 계수. 2단계 학습에 쓰는 시장 확률은 해마다 바깥 표본으로 만든 값(연구와 같다).
    rows: 2단계 학습에 쓸 행 마스크(None 이면 전부)."""
    wk = mk.index
    y = mk[f"m{h}"].to_numpy(float)
    X = mk[feats].to_numpy(float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y) & (wk + pd.Timedelta(days=7 * h) < FAR)
    part1 = dm.fit_logit(X[ok], y[ok], lam=10.0)
    pm = p7.pmkt_weekly(mk, h, feats, FAR, "roll")
    lp = p7.logit(A["week"].map(pm).to_numpy(float))
    S = dm.stock_matrix(lp, {c: A[c].to_numpy(float) for c in dm.STOCK_FEATURES})
    tm = p7.train_mask(A, h, FAR, JAN1_2005) & np.isfinite(S).all(axis=1)
    if rows is not None:
        tm &= rows
    part2 = dm.fit_logit(S[tm], A[f"drop{h}"].to_numpy(float)[tm], lam=1.0)
    return part1, part2, int(ok.sum()), int(tm.sum())


def oos_predictions(A, mk, h, rows_fit=None):
    """2022 전에 결과가 끝난 행(rows_fit 로 제한 가능)으로만 맞춘 2단계 모델의 모든 행 예측(시장 확률은 2022-01-01 에서 한 번 맞춘 값)."""
    pm = p7.pmkt_weekly(mk, h, dm.MARKET_FEATURES, SPLIT, "fixed")
    lp = p7.logit(A["week"].map(pm).to_numpy(float))
    X = dm.stock_matrix(lp, {c: A[c].to_numpy(float) for c in dm.STOCK_FEATURES})
    ok = np.isfinite(X).all(axis=1)
    tm = p7.train_mask(A, h, SPLIT, JAN1_2005) & ok
    if rows_fit is not None:
        tm &= rows_fit
    m = dm.fit_logit(X[tm], A[f"drop{h}"].to_numpy(float)[tm], lam=1.0)
    p = np.full(len(A), np.nan)
    p[ok] = dm.predict_logit(m, X[ok])
    return p


def metrics(p, y, years):
    """연도별 ECE(2022~2025), 최악 연도, 전체 ECE, Brier, AUC, 출력 범위."""
    per = {int(yr): float(p5.ece(p[years == yr], y[years == yr])) for yr in (2022, 2023, 2024, 2025) if (years == yr).sum() > 200}
    return {"건수": int(len(y)), "연도별 ECE": per, "최악 연도 ECE": max(per.values()), "ECE": float(p5.ece(p, y)),
            "Brier": float(np.mean((p - y) ** 2)), "AUC": float(p6.auc(p, y)), "예측 평균": float(p.mean()), "실제": float(y.mean()),
            "범위": [float(np.quantile(p, 0.01)), float(np.quantile(p, 0.99))]}


def compare_fits(A, mk, old):
    """(a) 옛 종목, (b) 새로 넣은 작은 종목, (c) 전체에서 옛 학습(옛 종목 행만)과 넓힌 학습(전체 행)의 2022+ 바깥 표본 성적과 쓸지 말지."""
    is_old = A["ticker"].isin(old).to_numpy()
    out = {}
    for h in dm.HORIZONS:
        y = A[f"drop{h}"].to_numpy(float)
        p_old = oos_predictions(A, mk, h, rows_fit=is_old)
        p_wide = oos_predictions(A, mk, h)
        te = (A["week"] >= SPLIT).to_numpy() & np.isfinite(y) & np.isfinite(p_old) & np.isfinite(p_wide)
        years = A["week"].dt.year.to_numpy()
        res = {"옛 학습": {}, "넓힌 학습": {}}
        for sub, mask in (("a 옛 종목", is_old), ("b 새 종목", ~is_old), ("c 전체", np.ones(len(A), bool))):
            sel = te & mask
            res["옛 학습"][sub] = metrics(p_old[sel], y[sel], years[sel])
            res["넓힌 학습"][sub] = metrics(p_wide[sel], y[sel], years[sel])
        a_old, a_new = res["옛 학습"]["a 옛 종목"], res["넓힌 학습"]["a 옛 종목"]
        keep = bool(a_new["Brier"] <= a_old["Brier"] + KEEP_BRIER_TOL and a_new["최악 연도 ECE"] <= a_old["최악 연도 ECE"] + KEEP_ECE_TOL)
        res["넓힌 학습을 쓴다"] = keep
        res["_p"] = (p_old, p_wide)
        out[h] = res
    return out


def build_model(A, mk, decision, old):
    horizons = {}
    for h in dm.HORIZONS:
        keep = decision[h]["넓힌 학습을 쓴다"]
        full1, full2, n1, n2 = fit_variant(A, mk, h, dm.MARKET_FEATURES)
        nc1, nc2, _, _ = fit_variant(A, mk, h, dm.MARKET_FEATURES_NO_CREDIT)
        d = A[A[f"drop{h}"].notna() & (A["week"] >= JAN1_2005)][f"drop{h}"]
        spec = {"drop": p7.DROP[h], "mkt_cut": p7.MKT_CUT[h], "base_rate": float(d.mean()),
                "range_half": RANGE_HALF.get(h, 0.0), "n_market_weeks": n1, "n_stock_rows": n2,
                "part1": {"full": full1, "no_credit": nc1}, "part2": {"full": full2, "no_credit": nc2}}
        if not keep:                                           # 옛 종목에는 옛 계수를, 새 종목에는 넓힌 계수를 쓴다
            is_old = A["ticker"].isin(old).to_numpy()
            spec["part2_old"] = {"full": fit_variant(A, mk, h, dm.MARKET_FEATURES, is_old)[1],
                                 "no_credit": fit_variant(A, mk, h, dm.MARKET_FEATURES_NO_CREDIT, is_old)[1]}
        horizons[str(h)] = spec
    model = {"built": str(date.today()), "data_end": str(A["week"].max().date()),
             "universe": "미국 상장 보통주 중 시가총액 3억 달러 이상·가격 5달러 이상·하루 평균 거래대금 100만 달러 이상(현재 기준, 생존 편향 있음), "
                         "한 주에 3% 넘게 움직인 종목-주, 2005~ 학습",
             "market_features": dm.MARKET_FEATURES, "stock_features": dm.STOCK_FEATURES, "horizons": horizons}
    if any(not decision[h]["넓힌 학습을 쓴다"] for h in dm.HORIZONS):
        model["old_set"] = sorted(old)
    return model


def build_scorecard(A, mk, decision, old):
    """2022 전에 결과가 끝난 행으로만 맞춘 2단계 모델(고정)이 2022+ 에 낸 확률과 실제 결과 (앱이 실제로 쓰는 계수 구성 기준)."""
    is_old = A["ticker"].isin(old).to_numpy()
    out = {"start": str(SPLIT.date()), "targets": {}, "check": {}}
    for h in dm.HORIZONS:
        p_old, p_wide = decision[h]["_p"]
        p = p_wide if decision[h]["넓힌 학습을 쓴다"] else np.where(is_old, p_old, p_wide)
        y = A[f"drop{h}"].to_numpy(float)
        te = (A["week"] >= SPLIT).to_numpy() & np.isfinite(p) & np.isfinite(y)
        pt, yt = p[te], y[te]
        years = A.loc[te, "week"].dt.year.to_numpy()
        rows = p5.reliability(pt, yt, n_bins=8)
        by_year = [{"연도": int(yr), "건수": int((years == yr).sum()), "예측 평균": float(pt[years == yr].mean()),
                    "실제 비율": float(yt[years == yr].mean())} for yr in sorted(set(years))]
        out["targets"][str(h)] = {"건수": int(te.sum()), "예측 평균": float(pt.mean()), "실제 비율": float(yt.mean()),
                                  "Brier": float(np.mean((pt - yt) ** 2)), "ECE": float(p5.ece(pt, yt)),
                                  "구간": [{"건수": int(r["건수"]), "예측 평균": float(r["예측 평균"]), "실제 비율": float(r["실제 비율"])} for r in rows],
                                  "연도별": by_year, "종목 수": int(A.loc[te, "ticker"].nunique()), "끝": str(A.loc[te, "week"].max().date())}
        out["check"][str(h)] = {k: v for k, v in decision[h].items() if k != "_p"}
    return out


if __name__ == "__main__":
    A, mk, _ = p7.build_panel7()
    keep = set(pd.read_csv(ROOT / "data" / "ticker_profiles.csv", encoding="utf-8-sig")["symbol"])      # 조사 종목(펀드·ADR 등을 뺀 목록)만
    A = A[A["ticker"].isin(keep)].reset_index(drop=True)
    old = old_ticker_set() & keep
    decision = compare_fits(A, mk, old)
    for h, r in decision.items():
        for sub in ("a 옛 종목", "b 새 종목", "c 전체"):
            o, n = r["옛 학습"][sub], r["넓힌 학습"][sub]
            print(h, sub, "old worst %.4f brier %.5f auc %.3f | wide worst %.4f brier %.5f auc %.3f" % (
                o["최악 연도 ECE"], o["Brier"], o["AUC"], n["최악 연도 ECE"], n["Brier"], n["AUC"]), flush=True)
        print(h, "넓힌 학습을 쓴다:", r["넓힌 학습을 쓴다"], flush=True)
    model = build_model(A, mk, decision, old)
    (ROOT / "data" / "drop_model.json").write_text(json.dumps(model, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    card = build_scorecard(A, mk, decision, old)
    (ROOT / "data" / "drop_scorecard.json").write_text(json.dumps(card, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print("saved; data end", model["data_end"], "tickers", A["ticker"].nunique(), "old", len(old))
