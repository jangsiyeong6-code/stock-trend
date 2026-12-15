"""예측력 개선 실험 (연구용 — 앱의 공식은 바꾸지 않는다).

prediction_eval.py 와 같은 표본(한 주에 |변동| >= 3% 인 종목-주)에서, 그 주 끝에 이미 알 수 있는 신호만으로
'다음 h주 동안 SPY보다 더 올랐나'를 맞추는 방법을 비교한다.

  - 2022-01-01 이전 데이터로만 맞추고(결과가 2022 전에 끝난 주만 학습), 2022 이후로만 채점한다.
  - 모델은 로지스틱 회귀(표준화 + 약한 L2, 규제 1.0 고정, 튜닝 없음). 특성은 모델당 1~6개.
  - 기준선 = 학습 구간의 '위로 간 비율'을 항상 말하는 예측. 적중률과 Brier 로 비교한다.

    python research/predict_experiments.py [--old-cache p_old.pkl] [--out results.json]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import equity_history as eh  # noqa: E402

DATA = ROOT / "data"
SPLIT = pd.Timestamp("2022-01-01")
TRAIN_START = pd.Timestamp("2018-01-01")
HORIZONS = (1, 4, 12)
MIN_MOVE = eh.MIN_MOVE
LAMBDA = 1.0
NEWS_SPLIT = pd.Timestamp("2024-01-01")
BANDS = ("소형", "중형", "대형")

# 모델 = 특성 묶음 (전부 합쳐 7개 모델 x 3개 기간. '시도한 것'의 총 수는 문서에 적는다)
MODELS = {
    "시장 국면": ["mkt_up", "spy13"],
    "모멘텀(12-1개월)": ["mom"],
    "단기 반전(그 주 변동)": ["move"],
    "52주 고점 거리": ["high52"],
    "급증 주 특성": ["move", "volratio"],
    "변동성·크기 구간": ["lvol", "small", "large"],
    "종합(6개)": ["mkt_up", "mom", "move", "high52", "volratio", "lvol"],
}


# ---------------------------------------------------------------- 데이터

def load_weekly_frames():
    """주(일요일 시작) x 종목 종가·거래량, SPY 종가. 빠진 주는 NaN."""
    frame = pd.read_csv(eh.WEEKLY, dtype={"symbol": str}, parse_dates=["session"])
    frame["week"] = frame["session"].dt.to_period("W-SAT").dt.start_time
    close = frame.pivot_table(index="week", columns="symbol", values="close", aggfunc="last")
    vol = frame.pivot_table(index="week", columns="symbol", values="volume", aggfunc="last")
    spy = pd.read_csv(DATA / "spy_weekly.csv", parse_dates=["session"])
    spy = spy.set_index(spy["session"].dt.to_period("W-SAT").dt.start_time)["close"]
    weeks = pd.date_range(close.index.min(), close.index.max(), freq="7D")
    return close.reindex(weeks), vol.reindex(weeks), spy.reindex(weeks)


def make_features(close, volume, spy):
    """그 주 끝(t)까지의 정보만 쓴 특성 (주 x 종목). 미래를 보는 항목 없음."""
    ret = close / close.shift(1) - 1
    spy_ma = spy.rolling(40, min_periods=40).mean()
    out = {
        "move": ret,
        "mom": close.shift(4) / close.shift(52) - 1,                       # 12-1개월: 최근 4주 제외
        "high52": close / close.rolling(52, min_periods=40).max() - 1,
        "volratio": np.log(volume / volume.shift(1).rolling(10, min_periods=6).mean()).replace([np.inf, -np.inf], np.nan),
        "lvol": np.log(ret.rolling(26, min_periods=20).std().clip(lower=1e-4)),
        "mkt_up": pd.DataFrame(np.repeat(((spy > spy_ma).astype(float).where(spy_ma.notna())).to_numpy()[:, None],
                                         close.shape[1], axis=1), index=close.index, columns=close.columns),
        "spy13": pd.DataFrame(np.repeat((spy / spy.shift(13) - 1).to_numpy()[:, None],
                                        close.shape[1], axis=1), index=close.index, columns=close.columns),
    }
    return out, ret


def forward_excess(close, spy, h):
    """t -> t+h 의 종목 수익률 - SPY 수익률."""
    return (close.shift(-h) / close - 1).sub(spy.shift(-h) / spy - 1, axis=0)


def build_panel(close, volume, spy, profiles=None):
    """|그 주 변동| >= 3% 인 종목-주 한 줄씩. 특성 + h주 뒤 초과수익(ex1, ex4, ex12)."""
    feats, ret = make_features(close, volume, spy)
    cols = {k: v.stack(future_stack=True) for k, v in feats.items()}
    for h in HORIZONS:
        cols[f"ex{h}"] = forward_excess(close, spy, h).stack(future_stack=True)
    df = pd.DataFrame(cols)
    df.index.names = ["week", "ticker"]
    df = df.reset_index()
    df = df[(df["move"].abs() >= MIN_MOVE) & (df["week"] >= TRAIN_START)]
    df = df.dropna(subset=["move", "mom", "high52", "volratio", "lvol", "mkt_up", "spy13"]).reset_index(drop=True)
    profiles = eh.load_profiles() if profiles is None else profiles
    band = {s: p.size for s, p in profiles.items()}
    df["band"] = df["ticker"].map(band)
    df["small"] = (df["band"] == "소형").astype(float)
    df["large"] = (df["band"] == "대형").astype(float)
    return df


# ---------------------------------------------------------------- 모델

def fit_logit(X, y, lam=LAMBDA, iters=50):
    """표준화 + L2 로지스틱 (IRLS). 훈련 구간의 1%~99% 로 특성을 잘라 극단값 영향을 줄인다."""
    lo, hi = np.percentile(X, [1, 99], axis=0)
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
        step = np.linalg.solve(Z.T @ (Z * s[:, None]) + pen, Z.T @ (y - p) - pen @ w)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return {"lo": lo, "hi": hi, "mu": mu, "sd": sd, "w": w}


def predict_logit(m, X):
    Z = np.column_stack([np.ones(len(X)), (np.clip(X, m["lo"], m["hi"]) - m["mu"]) / m["sd"]])
    return 1 / (1 + np.exp(-Z @ m["w"]))


def fit_ridge(X, y, lam=LAMBDA):
    mu, sd = X.mean(0), np.where(X.std(0) > 0, X.std(0), 1.0)
    Z = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    pen = np.eye(Z.shape[1]) * lam
    pen[0, 0] = 0
    return {"mu": mu, "sd": sd, "w": np.linalg.solve(Z.T @ Z + pen, Z.T @ y)}


def predict_ridge(m, X):
    return np.column_stack([np.ones(len(X)), (X - m["mu"]) / m["sd"]]) @ m["w"]


# ---------------------------------------------------------------- 채점

def score(p, beat, base_pick=None):
    """적중률(p>0.5 면 '이긴다'), Brier. base_pick 이 주어지면 그 값(True/False)을 항상 고른 것으로 계산."""
    pick = (p > 0.5) if base_pick is None else np.full(len(beat), base_pick)
    return {"hit": float(np.mean(pick == (beat > 0.5))), "brier": float(np.mean((p - beat) ** 2)), "n": int(len(beat))}


def calibration(p, beat, edges=(0, 0.45, 0.48, 0.5, 0.52, 0.55, 1.0001)):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        rows.append({"구간": f"{lo:.0%}-{min(hi, 1):.0%}", "건수": int(m.sum()),
                     "예측 평균": float(p[m].mean()) if m.any() else None,
                     "실제 비율": float(beat[m].mean()) if m.any() else None})
    return rows


def week_bootstrap(weeks, p, base_p, beat, n_boot=1000, seed=0):
    """주 단위로 다시 뽑아(같은 주의 종목들은 함께 움직이므로) Brier 차이(모델-기준선)와 적중 차이의 95% 구간."""
    codes, _ = pd.factorize(weeks)
    k = codes.max() + 1
    agg = pd.DataFrame({"c": codes, "n": 1.0, "bm": (p - beat) ** 2, "bb": (base_p - beat) ** 2,
                        "hm": ((p > 0.5) == (beat > 0.5)).astype(float),
                        "hb": ((base_p > 0.5) == (beat > 0.5)).astype(float)}).groupby("c").sum().to_numpy()
    rng = np.random.default_rng(seed)
    s = agg[rng.integers(0, k, size=(n_boot, k))].sum(1)
    brier = (s[:, 1] - s[:, 2]) / s[:, 0]
    hit = (s[:, 3] - s[:, 4]) / s[:, 0]
    return [tuple(map(float, np.percentile(x, [2.5, 97.5]))) for x in (brier, hit)]


def split_xy(df, feats, h, split=SPLIT):
    """학습: 결과(t+h)가 split 이전에 끝난 주. 시험: split 이후 주 중 결과가 있는 것."""
    d = df.dropna(subset=[f"ex{h}"])
    end = d["week"] + pd.to_timedelta(7 * h, unit="D")
    return d[end < split], d[d["week"] >= split]


def run_direction(df, h, old=None):
    train, test = split_xy(df, None, h)
    ytr, yte = (train[f"ex{h}"] > 0).to_numpy(float), (test[f"ex{h}"] > 0).to_numpy(float)
    base = float(ytr.mean())
    pb = np.full(len(yte), base)
    rows = {"기준선(비율)": {**score(pb, yte, base_pick=base > 0.5), "p": pb}}
    for name, feats in MODELS.items():
        m = fit_logit(train[feats].to_numpy(float), ytr)
        p = predict_logit(m, test[feats].to_numpy(float))
        rows[name] = {**score(p, yte), "p": p}
    if old is not None and h == 1:
        o = test.merge(old, on=["ticker", "week"], how="left")["p_old"].to_numpy()
        ok = np.isfinite(o)
        if ok.sum() > 100:
            rows["현재 앱 공식"] = {**score(o[ok], yte[ok]), "p": o, "mask": ok}
    out = []
    wk = test["week"].to_numpy()
    for name, r in rows.items():
        ok = r.get("mask", np.ones(len(yte), bool))
        ci = week_bootstrap(wk[ok], r["p"][ok], pb[ok], yte[ok]) if name != "기준선(비율)" else (None, None)
        s = score(r["p"][ok], yte[ok]) if name != "기준선(비율)" else {k: r[k] for k in ("hit", "brier", "n")}
        if name == "기준선(비율)":
            pass
        out.append({"모델": name, **s, "brier_vs_base": None if ci[0] is None else s["brier"] - score(pb[ok], yte[ok], base > 0.5)["brier"],
                    "brier_ci": ci[0], "hit_ci": ci[1]})
    return {"h": h, "train_n": int(len(train)), "test_n": int(len(test)), "train_base": base,
            "test_base": float(yte.mean()), "rows": out, "_rows": rows, "_test": test, "_y": yte}


def by_band(res, name):
    r, test, y = res["_rows"][name], res["_test"], res["_y"]
    out = []
    for band in BANDS:
        m = (test["band"] == band).to_numpy() & r.get("mask", np.ones(len(y), bool))
        if m.sum() < 50:
            continue
        pb = np.full(m.sum(), res["train_base"])
        s, b = score(r["p"][m], y[m]), score(pb, y[m], res["train_base"] > 0.5)
        out.append({"구간": band, "건수": int(m.sum()), "모델 적중": s["hit"], "기준선 적중": b["hit"],
                    "모델 Brier": s["brier"], "기준선 Brier": b["brier"]})
    return out


def run_volatility(df, h):
    """방향 대신 '움직임의 크기'. y = |h주 뒤 초과수익| 이 학습 중앙값보다 큰가. 같은 채점(Brier)과 R²(로그 크기)."""
    train, test = split_xy(df, None, h)
    atr, ate = train[f"ex{h}"].abs().to_numpy(), test[f"ex{h}"].abs().to_numpy()
    med = float(np.median(atr))
    ytr, yte = (atr > med).astype(float), (ate > med).astype(float)
    base = float(ytr.mean())
    sets = {"기준선(비율)": None, "과거 변동성만": ["lvol"], "변동성+그 주 크기+거래량": ["lvol", "move_abs", "volratio"],
            "위 + 소형/대형": ["lvol", "move_abs", "volratio", "small", "large"]}
    train, test = train.assign(move_abs=train["move"].abs()), test.assign(move_abs=test["move"].abs())
    ltr, lte = np.log(atr + 1e-4), np.log(ate + 1e-4)
    rows = []
    for name, feats in sets.items():
        if feats is None:
            p, r2 = np.full(len(yte), base), 0.0
        else:
            p = predict_logit(fit_logit(train[feats].to_numpy(float), ytr), test[feats].to_numpy(float))
            pred = predict_ridge(fit_ridge(train[feats].to_numpy(float), ltr), test[feats].to_numpy(float))
            r2 = float(1 - np.sum((lte - pred) ** 2) / np.sum((lte - ltr.mean()) ** 2))
        s = score(p, yte, base_pick=base > 0.5) if feats is None else score(p, yte)
        rows.append({"모델": name, **s, "R2_로그크기": r2})
    return {"h": h, "중앙값": med, "train_base": base, "test_base": float(yte.mean()), "rows": rows}


def run_news(df, groups):
    """검색 급증 주(뉴스 분류가 있는 주)만: 뉴스 성격이 다음 주 결과를 가르는가.
    뉴스 분류는 전부 2022-01 이후라 2022 기준 분할이 불가능 -> 이 표본만 2024-01-01 에서 나눈다(앞 2년 학습, 뒤 시험)."""
    d = df.merge(groups, on=["ticker", "week"], how="inner")
    d = d[d["grp"].isin(["긍정", "부정", "중립", "뉴스 없음"])]
    train, test = split_xy(d, None, 1, NEWS_SPLIT)
    ytr, yte = (train["ex1"] > 0).to_numpy(float), (test["ex1"] > 0).to_numpy(float)
    if len(train) < 100 or len(test) < 100:
        return None
    dum = lambda x: np.column_stack([(x["grp"] == g).astype(float) for g in ("긍정", "부정", "중립")])
    base = float(ytr.mean())
    pb = np.full(len(yte), base)
    p = predict_logit(fit_logit(dum(train), ytr), dum(test))
    rows = [{"그룹": g, "학습 건수": int((train["grp"] == g).sum()), "시험 건수": int((test["grp"] == g).sum()),
             "시험 이긴 비율": float(yte[(test["grp"] == g).to_numpy()].mean()) if (test["grp"] == g).any() else None}
            for g in ("긍정", "부정", "중립", "뉴스 없음")]
    return {"rows": rows, "base": score(pb, yte, base > 0.5), "model": score(p, yte), "train_base": base}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old-cache", help="prediction_eval.predictions() 결과 pickle (없으면 계산해서 저장; 몇 분 걸림)")
    ap.add_argument("--out", default=str(ROOT / "research" / "results.json"))
    a = ap.parse_args()
    close, volume, spy = load_weekly_frames()
    df = build_panel(close, volume, spy)
    old = None
    try:
        if a.old_cache and Path(a.old_cache).exists():
            old = pd.read_pickle(a.old_cache)
        else:
            import prediction_eval as pe
            old = pe.predictions(None)
            if a.old_cache:
                old.to_pickle(a.old_cache)
        old = old[["ticker", "week", "p_old"]]
    except Exception as exc:  # 기준 공식 비교는 덤
        print("old formula skipped:", exc)
    result = {"universe": int(len(df)), "directions": [], "volatility": [], "bands": {}, "calib": {}}
    for h in HORIZONS:
        r = run_direction(df, h, old)
        result["bands"][str(h)] = {n: by_band(r, n) for n in ("종합(6개)", "현재 앱 공식") if n in r["_rows"]}
        result["calib"][str(h)] = {n: calibration(r["_rows"][n]["p"][r["_rows"][n].get("mask", slice(None))],
                                                  r["_y"][r["_rows"][n].get("mask", slice(None))])
                                   for n in ("종합(6개)", "현재 앱 공식") if n in r["_rows"]}
        result["directions"].append({k: v for k, v in r.items() if not k.startswith("_")})
        result["volatility"].append(run_volatility(df, h))
    try:
        import news_sentiment_effect as nse
        result["news"] = run_news(df, nse.load_groups(None))
    except Exception as exc:
        print("news skipped:", exc)
    Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=1, default=float))


if __name__ == "__main__":
    main()
