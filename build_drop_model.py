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
import predict_experiments7 as p7  # noqa: E402

JAN1_2005 = pd.Timestamp("2005-01-01")
FAR = pd.Timestamp("2030-01-01")          # 이 날짜 전에 결과가 끝난 모든 행 = 지금까지 끝난 전부
RANGE_HALF = {26: 0.07}                   # 6개월: 7차에서 해마다 어긋난 최대 폭(최악 연도 수준 오차 0.073) 정도를 구간 폭으로
SPLIT = pd.Timestamp("2022-01-01")


def fit_variant(A, mk, h, feats):
    """한 변형(신용 스프레드 있음/없음)의 1·2단계 계수. 2단계 학습에 쓰는 시장 확률은 해마다 바깥 표본으로 만든 값(연구와 같다)."""
    wk = mk.index
    y = mk[f"m{h}"].to_numpy(float)
    X = mk[feats].to_numpy(float)
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y) & (wk + pd.Timedelta(days=7 * h) < FAR)
    part1 = dm.fit_logit(X[ok], y[ok], lam=10.0)
    pm = p7.pmkt_weekly(mk, h, feats, FAR, "roll")
    lp = p7.logit(A["week"].map(pm).to_numpy(float))
    S = dm.stock_matrix(lp, {c: A[c].to_numpy(float) for c in dm.STOCK_FEATURES})
    tm = p7.train_mask(A, h, FAR, JAN1_2005) & np.isfinite(S).all(axis=1)
    part2 = dm.fit_logit(S[tm], A[f"drop{h}"].to_numpy(float)[tm], lam=1.0)
    return part1, part2, int(ok.sum()), int(tm.sum())


def build_model(A, mk):
    horizons = {}
    for h in dm.HORIZONS:
        full1, full2, n1, n2 = fit_variant(A, mk, h, dm.MARKET_FEATURES)
        nc1, nc2, _, _ = fit_variant(A, mk, h, dm.MARKET_FEATURES_NO_CREDIT)
        d = A[A[f"drop{h}"].notna() & (A["week"] >= JAN1_2005)][f"drop{h}"]
        horizons[str(h)] = {"drop": p7.DROP[h], "mkt_cut": p7.MKT_CUT[h], "base_rate": float(d.mean()),
                            "range_half": RANGE_HALF.get(h, 0.0), "n_market_weeks": n1, "n_stock_rows": n2,
                            "part1": {"full": full1, "no_credit": nc1}, "part2": {"full": full2, "no_credit": nc2}}
    return {"built": str(date.today()), "data_end": str(A["week"].max().date()),
            "universe": "현재 S&P 1500 종목 중 한 주에 3% 넘게 움직인 종목-주, 2005~ 학습 (생존 편향 있음)",
            "market_features": dm.MARKET_FEATURES, "stock_features": dm.STOCK_FEATURES, "horizons": horizons}


def build_scorecard(A, mk):
    """2022 전에 결과가 끝난 행으로만 맞춘 2단계 모델(고정)이 2022+ 에 낸 확률과 실제 결과."""
    out = {"start": str(SPLIT.date()), "targets": {}}
    for h in dm.HORIZONS:
        p = p7.two_part(A, mk, h, SPLIT, "fixed")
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
    return out


if __name__ == "__main__":
    A, mk, _ = p7.build_panel7()
    model = build_model(A, mk)
    (ROOT / "data" / "drop_model.json").write_text(json.dumps(model, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    card = build_scorecard(A, mk)
    (ROOT / "data" / "drop_scorecard.json").write_text(json.dumps(card, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    for h, t in card["targets"].items():
        print(h, t["건수"], round(t["예측 평균"], 3), round(t["실제 비율"], 3), "ECE", round(t["ECE"], 4))
    print("saved; data end", model["data_end"])
