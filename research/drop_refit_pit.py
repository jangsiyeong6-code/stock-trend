"""앱의 큰 하락 모델을 '그때 종목 목록'(point-in-time)으로 통째로 다시 맞추기 — 사전 등록 방식 (규칙 기반 로지스틱, AI 호출 없음).

    python research/drop_refit_pit.py select     # 2022 전 결과만으로 시간순 교차검증 -> research/drop_refit_lock.json (이 파일을 커밋한 뒤에만 evaluate 를 돌린다)
    python research/drop_refit_pit.py evaluate   # lock 의 선택으로 2022+ 홀드아웃 시험, 지금 앱 모델(PR #31)과 비교 -> research/results_drop_refit.json

후보 (목표마다 같은 후보를 시험, 선택도 목표마다):
  SHIPREF 지금 앱 모델(PR #31). 참고선(교차검증에서는 미래를 본 값이라 선택 대상이 아님), 홀드아웃에서 비교 대상
  F0  옛 방식 재현(미래를 안 봄): 오늘 목록 행(2005~)으로 2단계를 그 시점까지 끝난 행만으로 맞춤 + 그때 목록 절편
  F1  오늘 목록 + 그때 목록(낙오 종목) 행 전부로 다시 맞춤 (같은 특성: 시장 확률 logit, 종목 특성 6, 베타·고유변동성 x logit)
  F2  F1 + 시장 국면 특성을 2단계에 직접 넣음(SPY 40주선 대비, 52주 낙폭, 13주 수익, VIX 로그)
  F3  F0 + 시장 국면 특성
  F4  F0 확률의 logit + 국면 2개(40주선 대비, 52주 낙폭)를 그때 목록 행으로 맞춤 (겹쳐 쌓기)
모든 후보는 끝에 '그때 종목 목록 + 가격 없는 폐지 종목 규칙값' 행으로 절편을 한 번 더 맞춘다 (PR #31 과 같은 방식).
선택 기준(미리 정함): 시간순 교차검증(검증 해 2020, 2021; 각 해는 그 해 시작 전에 결과가 끝난 행으로만 학습) 두 해의 평균 로그손실이 가장 낮은 후보.
홀드아웃(2022-01-01 이후)은 select 단계에서 읽지 않는다: 2022 전에 결과가 끝난 행만 쓴다.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import delisted_measure as dmz  # noqa: E402
import drop_model as dm  # noqa: E402
import pit_measure as pm  # noqa: E402
import predict_experiments6 as p6  # noqa: E402
import predict_experiments7 as p7  # noqa: E402

CACHE = HERE / "cache" / "pit"
LOCK = HERE / "drop_refit_lock.json"
RESULT = HERE / "results_drop_refit.json"
SPLIT = pd.Timestamp("2022-01-01")
CV_YEARS = (2020, 2021)
HS = dm.HORIZONS
REGIME = ["spy_tr", "spy_dd", "spy13", "vix_l"]
CANDIDATES = {
    "SHIPREF": {"kind": "ship"},                                   # 지금 앱 모델(PR #31). 오늘 목록·2005~2026 전부로 맞춘 계수라 교차검증에서는 '미래를 본' 참고선이다 (선택 대상 아님)
    "F0": {"kind": "refit", "rows": "A", "lam": 1.0, "regime": []},        # 옛 방식(오늘 목록 행)으로 그때까지 끝난 행만 써서 다시 맞춤 + 그때 목록으로 절편: 미래를 안 본 '지금 앱 모델' 대응
    "F1": {"kind": "refit", "rows": "union", "lam": 1.0, "regime": []},    # 오늘 목록 + 그때 목록(낙오 종목) 행 전부로 다시 맞춤
    "F2": {"kind": "refit", "rows": "union", "lam": 1.0, "regime": REGIME},  # F1 + 시장 국면 특성을 2단계에 직접
    "F3": {"kind": "refit", "rows": "A", "lam": 1.0, "regime": REGIME},      # F0 + 시장 국면 특성
    "F4": {"kind": "stack0", "lam": 1.0, "regime": ["spy_tr", "spy_dd"]},    # F0 확률의 logit + 국면 2개를 그때 목록 행으로 맞춤
}
SELECTABLE = [k for k in CANDIDATES if k != "SHIPREF"]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def market_frame():
    rd = lambda f, c: pd.read_csv(CACHE / f, index_col=0, parse_dates=True)[c]          # noqa: E731
    spy, vix, cr = rd("spy_long.csv", "spy"), rd("vix_long.csv", "vix"), rd("credit_long.csv", "credit")
    mk = dm.market_features(spy, vix, cr)
    sw = dm.weekly_close(spy)
    for h, c in p7.MKT_CUT.items():
        mk[f"m{h}"] = p6.tail_flag(sw.to_frame("SPY"), h, c)["SPY"]
    return mk


def old_era_frames(W):
    """오늘 목록 종목의 2004–2017 주간 종가(야후, research/drop_refit_hist.py)를 앱 가격 표(2016-12~)에 이어 붙인 표와 그 특성. 이어 붙일 때 겹치는 주의 비율로 크기를 맞춘다."""
    hist = pd.read_pickle(CACHE / "s_hist_close.pkl")
    repo = W.close[[c for c in W.close.columns if W.kind[c] == "S"]]
    weeks = pd.date_range(hist.index.min(), W.weeks[-1], freq="7D")
    ext = repo.reindex(weeks).copy()
    first = repo.index[0]
    for c in repo.columns:
        if c not in hist.columns:
            continue
        h_ = hist[c].reindex(weeks)
        ov = (repo[c].reindex(weeks) / h_).where((weeks >= first) & (weeks < first + pd.Timedelta(weeks=8))).dropna()
        if ov.empty:
            continue
        r = float(ov.median())
        pre = h_.where(weeks < first) * r
        ext[c] = ext[c].where(weeks >= first, pre)
    spy = pd.read_csv(CACHE / "spy_long.csv", index_col=0, parse_dates=True)["spy"]
    spyw = dm.weekly_close(spy).reindex(weeks)
    sf = dmz.stock_feature_frames(ext, spyw)
    mkf = market_frame().reindex(weeks)
    return {"ext": ext, "sf": sf, "mk": mkf, "weeks": weeks, "spy": spyw}


def old_era_rows(h, hist):
    """2017-12 이전(오늘 목록 종목, 한 주 3% 이상 움직인 종목-주) 행. 옛 방식(오늘 목록으로 맞출 때)과 같은 종류의 학습 자료. 세계 표시는 inA 만 True."""
    ext, sf, mkf, weeks = hist["ext"], hist["sf"], hist["mk"], hist["weeks"]
    pmk = p7.pmkt_weekly(market_frame(), h, dm.MARKET_FEATURES, pd.Timestamp("2030-01-01"), "roll").reindex(weeks)
    lp = dm.logit(pmk.to_numpy())
    c = ext
    fwd = c.shift(-h) / c - 1
    fmin = c.iloc[::-1].rolling(h, min_periods=1).min().iloc[::-1].shift(-1) / c - 1
    drop = (fmin <= -dmz.DROP_CUT[h]).astype(float).where(fwd.notna())
    ok = np.ones(c.shape, bool)
    for k in dm.STOCK_FEATURES:
        ok &= np.isfinite(sf[k].to_numpy())
    ok &= (sf["move"].abs() >= 0.03).to_numpy() & drop.notna().to_numpy()
    ok &= np.isfinite(lp)[:, None] & np.isfinite(mkf[REGIME].to_numpy()).all(axis=1)[:, None]
    ok &= ((weeks >= pd.Timestamp("2005-01-01")) & (weeks < dmz.EVAL_START))[:, None]
    r, cc = np.where(ok)
    df = pd.DataFrame({"week": weeks[r], "ticker": c.columns[cc], "y": drop.to_numpy()[r, cc], "p_prod": np.nan, "lp": lp[r],
                       "inA": True, "inB": False, "inC": False})
    for k in dm.STOCK_FEATURES:
        df[k] = sf[k].to_numpy()[r, cc]
    for k in REGIME:
        df[k] = mkf[k].to_numpy()[r]
    return df


def build_panel(refresh=False):
    """목표별 행 표 (주, 종목, 결과, 특성, 앱 모델 확률, 세계 표시)와 가격 없는 폐지 종목의 주별 가중치. research/cache/pit/refit_*.pkl 에 저장."""
    f = CACHE / "refit_panel.pkl"
    if f.exists() and not refresh:
        return pd.read_pickle(f)
    W = pm.build_world_pit()
    model = dm.load_model()
    P, _ = dmz.model_predictions(W, model)
    sf = dmz.stock_feature_frames(W.close, W.spy)
    mk = market_frame().reindex(W.weeks)
    masks = dmz.world_masks(W)
    last = W.weeks[-1]
    hist = old_era_frames(W)
    out = {}
    for h in HS:
        pmk = p7.pmkt_weekly(market_frame(), h, dm.MARKET_FEATURES, pd.Timestamp("2030-01-01"), "roll").reindex(W.weeks)
        lp = pd.Series(dm.logit(pmk.to_numpy()), index=W.weeks)
        _, _, drop = dmz.outcomes(W, h, dmz.DROP_CUT[h])
        wk_ok = (W.weeks >= dmz.EVAL_START) & (W.weeks <= last - pd.Timedelta(weeks=h))
        ok = np.ones(W.close.shape, bool)
        for k in dm.STOCK_FEATURES:
            ok &= np.isfinite(sf[k].to_numpy())
        ok &= (sf["move"].abs() >= 0.03).to_numpy()
        ok &= np.isfinite(lp.to_numpy())[:, None] & np.isfinite(mk[REGIME].to_numpy()).all(axis=1)[:, None]
        ok &= wk_ok[:, None] & drop.notna().to_numpy() & P[h].notna().to_numpy()
        inA, inB, inC = (masks[k].to_numpy() for k in ("A", "B", "C"))
        sel = ok & (inA | inC)
        r, c = np.where(sel)
        df = pd.DataFrame({"week": W.weeks[r], "ticker": W.close.columns[c], "y": drop.to_numpy()[r, c], "p_prod": P[h].to_numpy()[r, c],
                           "lp": lp.to_numpy()[r], "inA": inA[r, c], "inB": inB[r, c], "inC": inC[r, c]})
        for k in dm.STOCK_FEATURES:
            df[k] = sf[k].to_numpy()[r, c]
        for k in REGIME:
            df[k] = mk[k].to_numpy()[r]
        # 가격 없는 폐지 실패 종목 (PR #31 과 같다): 그 주 B 의 3% 이상 움직인 비율 x 폐지가 h주 안인 개수
        sfw = dmz.synth_weight(W, h, dmz.FAIL)
        nB = pd.Series(inB.sum(axis=1), index=W.weeks).replace(0, np.nan)
        nBrow = pd.Series(np.where(ok & inB, 1, 0).sum(axis=1), index=W.weeks)
        wsyn = (sfw * (nBrow / nB).fillna(0)).where(wk_ok, 0.0)
        old = old_era_rows(h, hist)
        df = pd.concat([old, df], ignore_index=True)
        out[h] = (df, wsyn)
        print("panel", h, len(df), "old-era rows", len(old), flush=True)
    pd.to_pickle(out, f)
    return out


# ---------------------------------------------------------------- 후보 적합과 예측

def design(df, spec):
    f = {c: df[c].to_numpy(float) for c in dm.STOCK_FEATURES}
    reg = [df[c].to_numpy(float) for c in spec.get("regime", [])]
    X = dm.stock_matrix(df["lp"].to_numpy(float), f)
    return np.column_stack([X, *reg]) if reg else X


def fit_candidate(df_train, spec, wsyn_train):
    """df_train: 학습에 쓸 행(결과가 학습 시점 전에 끝난 모든 행, 세계 표시 포함). 반환 (predict(df) 함수, 계수)."""
    model = model0 = None
    if spec["kind"] == "ship":
        base = lambda d: d["p_prod"].to_numpy(float)                                         # noqa: E731
    elif spec["kind"] == "refit":
        t = df_train if spec["rows"] == "union" else df_train[df_train["inA"]]
        model = dm.fit_logit(design(t, spec), t["y"].to_numpy(float), lam=spec["lam"])
        base = lambda d: dm.predict_logit(model, design(d, spec))                            # noqa: E731
    else:                                                                                    # stack0
        t0 = df_train[df_train["inA"]]
        model0 = dm.fit_logit(design(t0, {}), t0["y"].to_numpy(float), lam=1.0)
        f0 = lambda d: dm.logit(dm.predict_logit(model0, design(d, {})))                     # noqa: E731
        tc = df_train[df_train["inC"]]
        Z = lambda d: np.column_stack([f0(d), *[d[c].to_numpy(float) for c in spec["regime"]]])   # noqa: E731
        model = dm.fit_logit(Z(tc), tc["y"].to_numpy(float), lam=spec["lam"])
        base = lambda d: dm.predict_logit(model, Z(d))                                       # noqa: E731
    a = fit_intercept(df_train, wsyn_train, base)
    return (lambda d: sigmoid(a + dm.logit(base(d)))), {"a": a, "model": model, "model0": model0}


def pit_eval_arrays(df, p, wsyn, weeks_mask):
    """그때 목록 세계(inC 행 + 폐지 규칙값). weeks_mask: 평가할 행 불리언."""
    m = df["inC"].to_numpy() & weeks_mask
    y, pp, w = df["y"].to_numpy(float)[m], p[m], np.ones(m.sum())
    d = df[m & df["inB"].to_numpy()]
    pb = pd.Series(p[m & df["inB"].to_numpy()], index=d["week"].to_numpy()).groupby(level=0).mean()
    wk = df["week"].to_numpy()[weeks_mask]
    ws = wsyn.reindex(pb.index).fillna(0.0)
    in_range = pb.index.isin(pd.DatetimeIndex(np.unique(wk)))
    keep = (ws.to_numpy() > 0) & in_range
    ys, ps, wsx = np.ones(keep.sum()), pb.to_numpy()[keep], ws.to_numpy()[keep]
    return np.concatenate([y, ys]), np.concatenate([pp, ps]), np.concatenate([w, wsx]), np.concatenate([df["week"].to_numpy()[m], pb.index[keep].to_numpy()])


def fit_intercept(df_train, wsyn_train, base):
    import build_drop_recalibration as bdr
    p = base(df_train)
    y, pp, w, _ = pit_eval_arrays(df_train, p, wsyn_train, np.ones(len(df_train), bool))
    a, _ = bdr.fit_recal(pp, y, w, free_slope=False)
    return a


def metrics(y, p, w, weeks):
    import build_drop_recalibration as bdr
    rows, ece = bdr.deciles(p, y, w)
    ll = float(-(w * (y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1)))).sum() / w.sum())
    yrs = pd.DatetimeIndex(weeks).year
    per, years = {}, {}
    for yr in sorted(set(yrs)):
        s = yrs == yr
        if w[s].sum() > 200:
            per[int(yr)] = float(bdr.deciles(p[s], y[s], w[s])[1])
            years[int(yr)] = {"n": float(w[s].sum()), "pred": float((w[s] * p[s]).sum() / w[s].sum()), "actual": float((w[s] * y[s]).sum() / w[s].sum())}
    return {"years": years, "n": float(w.sum()), "pred": float((w * p).sum() / w.sum()), "actual": float((w * y).sum() / w.sum()), "logloss": ll, "brier": dmz.brier(y, p, w),
            "auc": dmz.auc(y, p, w), "ece": ece, "year_ece": per, "worst_year_ece": max(per.values()) if per else float("nan"), "deciles": rows}


# ---------------------------------------------------------------- 단계

def finished_before(df, h, cut):
    return (df["week"] + pd.Timedelta(weeks=h) < cut).to_numpy()


def select():
    panel = build_panel()
    lock = {"rule": "교차검증 해 2020·2021 의 평균 로그손실이 가장 낮은 후보 (목표마다, SHIPREF 제외)", "cv_years": list(CV_YEARS), "candidates": CANDIDATES, "split": str(SPLIT.date()), "horizons": {}}
    for h in HS:
        df, wsyn = panel[h]
        df = df[df["week"] + pd.Timedelta(weeks=h) < SPLIT].reset_index(drop=True)            # 홀드아웃 결과는 여기서 버린다
        res = {}
        for name, spec in CANDIDATES.items():
            folds = {}
            for Y in CV_YEARS:
                cut = pd.Timestamp(Y, 1, 1)
                tr = df[finished_before(df, h, cut)]
                te_mask = (df["week"].dt.year == Y).to_numpy()
                predict, info = fit_candidate(tr, spec, wsyn)
                y, p, w, wk = pit_eval_arrays(df, predict(df), wsyn, te_mask)
                m = metrics(y, p, w, wk)
                folds[Y] = {k: m[k] for k in ("n", "pred", "actual", "logloss", "brier", "auc", "ece")}
            res[name] = {"folds": folds, "mean_logloss": float(np.mean([f["logloss"] for f in folds.values()])), "mean_ece": float(np.mean([f["ece"] for f in folds.values()])),
                         "mean_brier": float(np.mean([f["brier"] for f in folds.values()]))}
            print(h, name, round(res[name]["mean_logloss"], 5), round(res[name]["mean_brier"], 5), round(res[name]["mean_ece"], 4), flush=True)
        best = min(SELECTABLE, key=lambda k: res[k]["mean_logloss"])
        lock["horizons"][str(h)] = {"chosen": best, "cv": res}
    LOCK.write_text(json.dumps(lock, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print({h: v["chosen"] for h, v in lock["horizons"].items()})


SHIP_HORIZONS = (12, 26)            # 홀드아웃에서 보정 오차(ECE)·최악 연도 ECE 가 둘 다 좋아진 목표 (docs/DROP_RECALIBRATION.md 의 2차 절)


def ship():
    """채택한 목표(12주·6개월)를 지금까지 끝난 모든 행으로 다시 맞춰 data/drop_model.json 에 넣고, 예측 성적(scorecard)의 해당 목표를 홀드아웃 기록으로 바꾼다."""
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    res = json.loads(RESULT.read_text(encoding="utf-8"))
    panel = build_panel()
    model = dm.load_model()
    card = dm.load_scorecard()
    for h in SHIP_HORIZONS:
        df, wsyn = panel[h]
        name = lock["horizons"][str(h)]["chosen"]
        spec = CANDIDATES[name]
        predict, info = fit_candidate(df, spec, wsyn)
        sp = model["horizons"][str(h)]
        sp.setdefault("part2_before_refit", sp["part2"])
        sp.setdefault("recalibration_before_refit", sp["recalibration"])
        sp["part2"] = {"full": info["model"], "no_credit": info["model"]}
        sp["regime_features"] = list(spec["regime"])
        sp["recalibration"] = {"a": info["a"], "b": 1.0, "fit_rows": int(len(df)), "fit": f"그때 종목 목록 재학습({name}) 후 절편만, 지금까지 끝난 모든 행"}
        sp["n_stock_rows"] = int(len(df))
        ho = res["horizons"][str(h)][name]["그때 목록"]
        old = card["targets"][str(h)]
        rows = [{"건수": int(round(x["건수"])), "예측 평균": x["예측 평균"], "실제 비율": x["실제 비율"]} for x in ho["deciles"]]
        card["targets"][str(h)] = {"건수": int(sum(x["건수"] for x in rows)), "예측 평균": ho["pred"], "실제 비율": ho["actual"], "Brier": ho["brier"], "ECE": ho["ece"], "구간": rows,
                                   "연도별": [{"연도": int(y), "건수": int(round(v["n"])), "예측 평균": v["pred"], "실제 비율": v["actual"]} for y, v in ho["years"].items()],
                                   "종목 수": res["horizons"][str(h)][name]["tickers"], "끝": old["끝"]}
        card["check"][str(h)]["재학습"] = {"채택": name, "이전 모델(PR #31)": {k: res["horizons"][str(h)]["SHIPREF"]["그때 목록"][k] for k in ("n", "pred", "actual", "brier", "auc", "ece", "worst_year_ece")},
                                            "새 모델": {k: ho[k] for k in ("n", "pred", "actual", "brier", "auc", "ece", "worst_year_ece")}}
        sp["base_rate"] = round(ho["pred"], 3)
        if h in dm.RANGE_ONLY:
            sp["range_half"] = round(math.ceil(max(0.04, ho["worst_year_ece"]) * 100) / 100, 2)
    dm.MODEL_PATH.write_text(json.dumps(model, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    dm.SCORECARD_PATH.write_text(json.dumps(card, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print("shipped", SHIP_HORIZONS)


def evaluate():
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    panel = build_panel()
    out = {"lock_chosen": {h: v["chosen"] for h, v in lock["horizons"].items()}, "horizons": {}}
    for h in HS:
        df, wsyn = panel[h]
        chosen = lock["horizons"][str(h)]["chosen"]
        tr = df[finished_before(df, h, SPLIT)]
        te = (df["week"] >= SPLIT).to_numpy()
        res = {"chosen": chosen}
        for name in ("SHIPREF", chosen):
            predict, info = fit_candidate(tr, CANDIDATES[name], wsyn)
            p = predict(df)
            y, pp, w, wk = pit_eval_arrays(df, p, wsyn, te)
            res[name] = {"그때 목록": metrics(y, pp, w, wk)}
            res[name]["tickers"] = int(df.loc[te & df["inC"].to_numpy(), "ticker"].nunique())
            mA = te & df["inA"].to_numpy()
            yA, pA = df["y"].to_numpy(float)[mA], p[mA]
            res[name]["오늘 목록"] = metrics(yA, pA, np.ones(len(yA)), df["week"].to_numpy()[mA])
        out["horizons"][str(h)] = res
        a, b = res["SHIPREF"]["그때 목록"], res[chosen]["그때 목록"]
        print(h, chosen, "ECE %.4f -> %.4f  worst %.4f -> %.4f  Brier %.4f -> %.4f  AUC %.3f -> %.3f" % (a["ece"], b["ece"], a["worst_year_ece"], b["worst_year_ece"], a["brier"], b["brier"], a["auc"], b["auc"]), flush=True)
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    {"select": select, "evaluate": evaluate, "ship": ship, "panel": lambda: build_panel(True)}[sys.argv[1]]()
