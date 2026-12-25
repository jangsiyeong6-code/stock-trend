"""앱의 '크게 떨어질 확률'을 '그때 종목 목록'(point-in-time) 기준으로 다시 보정해 data/drop_model.json 과 data/drop_scorecard.json 을 갱신한다.
규칙 기반(로지스틱 보정, AI 호출 없음).   python build_drop_recalibration.py

배경: 앱 모델은 오늘 목록(생존 종목)으로 맞췄기 때문에 그때 목록에서는 큰 하락을 실제보다 낮게 말한다 (docs/POINT_IN_TIME.md).
방법: 기존 특성·계수(1·2단계)는 그대로 두고, 2단계가 낸 확률 p 에 목표별 보정  p' = sigmoid(a + b * logit(p))  를 한 번 더 건다.
  - 보정 계수는 '그때 종목 목록' 세계(오늘 목록 + 그때 3억 이상이던 살아 있는 낙오 종목 + 가격 없는 폐지 종목의 규칙값)에서 맞춘다.
  - 검증: 결과가 2022-01-01 전에 끝난 행으로만 맞추고 2022 이후(홀드아웃)에서 보정 전후를 비교한다. 앱에 넣는 계수는 지금까지 끝난 모든 행으로 다시 맞춘 것.
먼저 research/pit_fetch.py all, research/pit_universe.py listing/prices/recover/build 로 research/cache/pit 를 만들어 둬야 한다.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import delisted_measure as dmz  # noqa: E402
import drop_model as dm  # noqa: E402
import pit_measure as pm  # noqa: E402

SPLIT = pd.Timestamp("2022-01-01")
DECILES = 10
OUT_JSON = ROOT / "research" / "results_drop_recal.json"


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_recal(p, y, w, free_slope=True, iters=100):
    """가중 로지스틱: y ~ sigmoid(a + b*logit(p)). free_slope=False 면 기울기 1 고정(절편만). 반환 (a, b)."""
    z = dm.logit(np.clip(p, 1e-6, 1 - 1e-6))
    X = np.column_stack([np.ones_like(z), z]) if free_slope else np.ones((len(z), 1))
    off = 0.0 if free_slope else z
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ beta + off
        mu = sigmoid(eta)
        g = X.T @ (w * (y - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return (float(beta[0]), float(beta[1])) if free_slope else (float(beta[0]), 1.0)


def apply_recal(p, a, b):
    return sigmoid(a + b * dm.logit(np.clip(p, 1e-6, 1 - 1e-6)))


def collect_rows(W, P, h, world):
    """한 목표의 (주, 종목, 예측, 결과, 가중치) 표. world: 'A'(오늘 목록) 또는 'PIT'(그때 목록: C 세계 + 가격 없는 실패 폐지 종목의 규칙값)."""
    cut = dmz.DROP_CUT[h]
    _, _, drop = dmz.outcomes(W, h, cut)
    masks = dmz.world_masks(W)
    last = W.weeks[-1]
    wk_ok = (W.weeks >= dmz.EVAL_START) & (W.weeks <= last - pd.Timedelta(weeks=h))
    ph, dh = P[h].loc[wk_ok], drop.loc[wk_ok]
    m = (masks["A" if world == "A" else "C"].loc[wk_ok] & ph.notna() & dh.notna())
    r, c = np.where(m.to_numpy())
    df = pd.DataFrame({"week": ph.index[r], "ticker": ph.columns[c], "p": ph.to_numpy()[r, c], "y": dh.to_numpy()[r, c], "w": 1.0})
    if world == "PIT":
        sf = dmz.synth_weight(W, h, dmz.FAIL).loc[wk_ok]
        mB = masks["B"].loc[wk_ok]
        pbar = ph.where(mB).mean(axis=1)
        frac3 = (ph.where(mB).notna().sum(axis=1) / mB.sum(axis=1).replace(0, np.nan)).fillna(0)
        wsyn = (sf * frac3)
        keep = (wsyn > 0) & np.isfinite(pbar)
        syn = pd.DataFrame({"week": wsyn.index[keep], "ticker": "(폐지·가격 없음)", "p": pbar[keep].to_numpy(), "y": 1.0, "w": wsyn[keep].to_numpy()})
        df = pd.concat([df, syn], ignore_index=True)
    return df


def deciles(p, y, w, k=DECILES):
    order = np.argsort(p, kind="mergesort")
    p, y, w = p[order], y[order], w[order]
    cum = np.cumsum(w) / w.sum()
    b = np.minimum((cum * k - 1e-12).astype(int), k - 1)
    rows = []
    for i in range(k):
        s = b == i
        if s.any():
            ww = w[s]
            rows.append({"건수": float(ww.sum()), "예측 평균": float((ww * p[s]).sum() / ww.sum()), "실제 비율": float((ww * y[s]).sum() / ww.sum())})
    ece = sum(r["건수"] * abs(r["예측 평균"] - r["실제 비율"]) for r in rows) / w.sum()
    return rows, float(ece)


def evaluate(df, p):
    y, w = df["y"].to_numpy(), df["w"].to_numpy()
    rows, ece = deciles(p, y, w)
    years = {}
    for yr in sorted(df["week"].dt.year.unique()):
        s = (df["week"].dt.year == yr).to_numpy()
        if w[s].sum() > 200:
            years[int(yr)] = {"건수": float(w[s].sum()), "예측 평균": float((w[s] * p[s]).sum() / w[s].sum()), "실제 비율": float((w[s] * y[s]).sum() / w[s].sum()),
                              "ECE": deciles(p[s], y[s], w[s])[1]}
    return {"건수": float(w.sum()), "예측 평균": float((w * p).sum() / w.sum()), "실제 비율": float((w * y).sum() / w.sum()),
            "Brier": dmz.brier(y, p, w), "AUC": dmz.auc(y, p, w), "ECE": ece, "최악 연도 ECE": max(v["ECE"] for v in years.values()),
            "연도별": years, "구간": rows}


def run(model, W, P):
    res = {"horizons": {}}
    for h in dm.HORIZONS:
        pit = collect_rows(W, P, h, "PIT")
        old = collect_rows(W, P, h, "A")
        fin = lambda d: d[d["week"] + pd.Timedelta(weeks=h) < SPLIT]       # noqa: E731   결과가 2022 전에 끝난 행
        te = lambda d: d[d["week"] >= SPLIT]                                # noqa: E731
        tr = fin(pit)
        a_free, b_free = fit_recal(tr["p"].to_numpy(), tr["y"].to_numpy(), tr["w"].to_numpy(), True)
        a_int, _ = fit_recal(tr["p"].to_numpy(), tr["y"].to_numpy(), tr["w"].to_numpy(), False)
        ho_pit, ho_old = te(pit), te(old)
        out = {"학습(2022 전 결과)": {"건수": float(tr["w"].sum()), "a": a_free, "b": b_free, "절편만 a": a_int}}
        for lab, (a, b) in (("보정 전", (0.0, 1.0)), ("절편만(앱에 쓰는 방식)", (a_int, 1.0)), ("기울기도 맞춤(채택 안 함)", (a_free, b_free))):
            out[f"홀드아웃 그때 목록 · {lab}"] = evaluate(ho_pit, apply_recal(ho_pit["p"].to_numpy(), a, b))
            out[f"홀드아웃 오늘 목록 · {lab}"] = evaluate(ho_old, apply_recal(ho_old["p"].to_numpy(), a, b))
        # 앱에 넣는 계수: 지금까지 끝난 모든 행으로 다시 맞춘다
        a_all, b_all = fit_recal(pit["p"].to_numpy(), pit["y"].to_numpy(), pit["w"].to_numpy(), False)
        out["최종(전부로 다시 맞춤)"] = {"a": a_all, "b": b_all, "건수": float(pit["w"].sum()), "그때 목록 기준 비율": float((pit["w"] * pit["y"]).sum() / pit["w"].sum())}
        out["_rows"] = {"holdout_pit": ho_pit, "holdout_old": ho_old, "tr_pit": tr, "all_pit": pit}
        res["horizons"][h] = out
    return res


def update_model(model, res):
    for h in dm.HORIZONS:
        spec = model["horizons"][str(h)]
        fin = res["horizons"][h]["최종(전부로 다시 맞춤)"]
        ho = res["horizons"][h]["홀드아웃 그때 목록 · 절편만(앱에 쓰는 방식)"]
        spec["recalibration"] = {"a": fin["a"], "b": fin["b"], "fit_rows": fin["건수"], "fit": "그때 종목 목록, 지금까지 끝난 모든 행, 절편만(기울기 1)"}
        spec.setdefault("base_rate_before_recalibration", spec["base_rate"])
        spec["base_rate"] = fin["그때 목록 기준 비율"]
        if h in dm.RANGE_ONLY:
            spec["range_half"] = round(max(0.04, ho["최악 연도 ECE"]), 2)
    model["universe"] = ("미국 상장 보통주, 그 주에 시가총액 3억 달러 이상(그때 시점 기준: 오늘은 3억 밑이 된 살아 있는 종목과 가격 없는 폐지 종목의 규칙값 포함), "
                         "한 주에 3% 넘게 움직인 종목-주. 1·2단계 계수는 2005~ 오늘 목록으로 맞추고, 목표마다 2017-12~ 그때 종목 목록으로 절편만 한 번 더 보정 (docs/DROP_RECALIBRATION.md)")
    model["recalibrated"] = True
    return model


def update_scorecard(res, data_end):
    card = {"start": "2022-01-01", "targets": {}, "check": {}}
    for h in dm.HORIZONS:
        r = res["horizons"][h]
        ev = r["홀드아웃 그때 목록 · 절편만(앱에 쓰는 방식)"]
        rows = [{"건수": int(round(x["건수"])), "예측 평균": x["예측 평균"], "실제 비율": x["실제 비율"]} for x in ev["구간"]]
        card["targets"][str(h)] = {"건수": int(sum(x["건수"] for x in rows)), "예측 평균": ev["예측 평균"], "실제 비율": ev["실제 비율"], "Brier": ev["Brier"], "ECE": ev["ECE"],
                                   "구간": rows,
                                   "연도별": [{"연도": y, "건수": int(round(v["건수"])), "예측 평균": v["예측 평균"], "실제 비율": v["실제 비율"]} for y, v in ev["연도별"].items()],
                                   "종목 수": int(r["_rows"]["holdout_pit"]["ticker"].nunique()), "끝": data_end}
        short = lambda e: {k: e[k] for k in ("건수", "예측 평균", "실제 비율", "Brier", "AUC", "ECE", "최악 연도 ECE")}      # noqa: E731
        card["check"][str(h)] = {"그때 목록": {"보정 전": short(r["홀드아웃 그때 목록 · 보정 전"]), "보정 후": short(ev)},
                                 "오늘 목록": {"보정 전": short(r["홀드아웃 오늘 목록 · 보정 전"]), "보정 후": short(r["홀드아웃 오늘 목록 · 절편만(앱에 쓰는 방식)"])},
                                 "계수(2022 전 결과로 맞춤, 절편만)": {"a": r["학습(2022 전 결과)"]["절편만 a"]}, "기울기도 맞춘 경우 계수(채택 안 함)": {"a": r["학습(2022 전 결과)"]["a"], "b": r["학습(2022 전 결과)"]["b"]}}
    return card


def main():
    model = dm.load_model()
    W = pm.build_world_pit()
    P, _ = dmz.model_predictions(W, model)
    res = run(model, W, P)
    data_end = str(W.weeks[-1].date())
    model = update_model(model, res)
    card = update_scorecard(res, data_end)
    clean = {str(h): {k: v for k, v in r.items() if k != "_rows"} for h, r in res["horizons"].items()}
    OUT_JSON.write_text(json.dumps(clean, ensure_ascii=False, indent=1, default=float, allow_nan=False), encoding="utf-8")
    dm.MODEL_PATH.write_text(json.dumps(model, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    dm.SCORECARD_PATH.write_text(json.dumps(card, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    for h in dm.HORIZONS:
        r = res["horizons"][h]
        for lab in ("보정 전", "절편만(앱에 쓰는 방식)", "기울기도 맞춤(채택 안 함)"):
            for w in ("그때", "오늘"):
                e = r[f"홀드아웃 {w} 목록 · {lab}"]
                print(h, w, lab, "pred %.3f act %.3f brier %.4f auc %.3f ece %.4f worst %.4f" % (e["예측 평균"], e["실제 비율"], e["Brier"], e["AUC"], e["ECE"], e["최악 연도 ECE"]))
        print(h, "a,b", r["최종(전부로 다시 맞춤)"]["a"], r["최종(전부로 다시 맞춤)"]["b"])


if __name__ == "__main__":
    main()
