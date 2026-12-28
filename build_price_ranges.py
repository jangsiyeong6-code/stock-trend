"""종목별 '앞으로 1개월·6개월·1년 가격 범위'(50%·80% 범위)를 만들어 data/price_ranges.csv 로 저장한다. 규칙 기반, AI/LLM 없음.
근거: docs/PRICE_RANGES.md (research/price_ranges.py). 주간 업데이트가 가격 갱신 뒤에 부른다.

    python build_price_ranges.py            # data/weekly_prices.csv.gz -> data/price_ranges.csv

방법 (연구에서 구간마다 '정직' 기준 K1-K5 를 모두 통과한 것 중 가장 좋은 것):
  1개월·6개월 = M4 (최근 13주·52주 변동성을 반반 섞고, 과거에 결과가 끝난 모든 종목-주에서 '실제로는 그 변동성의 몇 배 움직였나'의 분위수로 폭을 보정)
  1년         = M2 (같은 변동성 섞기에 정규분포 분위수, 보정 없음. 1년은 M4 가 K1·K2 를 0.3%p 차이로 못 넘었고 M2 만 모두 통과)
보정은 이미 결과가 끝난 행만 쓴다(시작 주 + h주 <= 마지막 주): 미래 정보 없음.
범위는 가격 비율(미래/지금)로 저장하고, 화면이 기준 가격을 곱해 가격으로 보여 준다. 변동성 계산에 필요한 가격 기록이 모자라면 '자료 부족'.
"""
import json
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRICES = ROOT / "data" / "weekly_prices.csv.gz"
OUT = ROOT / "data" / "price_ranges.csv"
CALIBRATION = ROOT / "data" / "price_ranges_calibration.json"   # 표에 없는 종목을 화면에서 같은 방식으로 바로 계산할 때 쓰는 보정값
HORIZONS = {"1m": 4, "6m": 26, "1y": 52}                 # 주
METHOD = {"1m": "M4", "6m": "M4", "1y": "M2"}
LEVELS = {50: (0.25, 0.75), 80: (0.10, 0.90)}
SIGMA_FLOOR = 0.005
W_RECENT, W_LONG, MIN_LONG = 13, 52, 40
MIN_CAL_ROWS = 20000
COLUMNS = ["symbol", "as_of", "base_price", "status"] + [f"{h}_{lv}_{e}" for h in HORIZONS for lv in LEVELS for e in ("lo", "hi")]


def sigma_blend(close):
    """주간 변동성: 분산 = 0.5 x (최근 13주)^2 + 0.5 x (52주)^2. 52주 값이 없으면(40주 미만) NaN."""
    r = np.log(close / close.shift(1))
    s52 = r.rolling(W_LONG, min_periods=MIN_LONG).std().clip(lower=SIGMA_FLOOR)
    s13 = r.rolling(W_RECENT, min_periods=10).std().clip(lower=SIGMA_FLOOR)
    return np.sqrt(0.5 * s13.fillna(s52) ** 2 + 0.5 * s52 ** 2)


def calibration_quantiles(close, blend, h):
    """결과가 끝난 모든 종목-주에서 z = log(미래/지금) / (변동성 x 루트h) 의 분위수 {확률: 값}. 행이 모자라면 None(정규분포 대체)."""
    ratio = close.shift(-h) / close
    z = (np.log(ratio) / (blend * np.sqrt(h))).to_numpy().ravel()
    z = z[np.isfinite(z)]
    if len(z) < MIN_CAL_ROWS:
        return None
    probs = sorted({p for ps in LEVELS.values() for p in ps})
    return dict(zip(probs, np.quantile(z, probs)))


def range_ratios(sigma, h, quant=None):
    """변동성 -> {50: (lo, hi), 80: (lo, hi)} 가격 비율. quant 가 있으면 보정(M4), 없으면 정규분포(M2)."""
    out = {}
    for lv, (lp, hp) in LEVELS.items():
        if quant is not None:
            zl, zh = quant[lp], quant[hp]
        else:
            zh = NormalDist().inv_cdf(hp)
            zl = -zh
        out[lv] = (float(np.exp(zl * sigma * np.sqrt(h))), float(np.exp(zh * sigma * np.sqrt(h))))
    return out


def build(prices):
    """prices: symbol, session, close 열의 주간 가격 표 -> 종목마다 한 줄인 DataFrame (COLUMNS)."""
    d = prices[["symbol", "session", "close"]].copy()
    d["session"] = pd.to_datetime(d["session"])
    d = d[d["close"] > 0]
    close = d.pivot_table(index="session", columns="symbol", values="close", aggfunc="last").sort_index()
    as_of = close.index.max()
    blend = sigma_blend(close)
    quants = {k: (calibration_quantiles(close, blend, h) if METHOD[k] == "M4" else None) for k, h in HORIZONS.items()}
    build.last_quants = quants
    rows = []
    last = close.iloc[-1]
    sig = blend.iloc[-1]
    for sym in close.columns:
        px, s = last[sym], sig[sym]
        if not (np.isfinite(px) and np.isfinite(s)):
            if np.isfinite(px):                                   # 지금 거래되는데 변동성을 못 만드는 종목: 자료 부족으로 표시
                rows.append({"symbol": sym, "as_of": as_of.date().isoformat(), "base_price": round(float(px), 4), "status": "자료 부족"})
            continue                                              # 마지막 주에 가격이 없는 종목(거래 중단 등)은 목록에 안 넣는다
        rec = {"symbol": sym, "as_of": as_of.date().isoformat(), "base_price": round(float(px), 4), "status": "ok"}
        for k, h in HORIZONS.items():
            for lv, (lo, hi) in range_ratios(float(s), h, quants[k]).items():
                rec[f"{k}_{lv}_lo"], rec[f"{k}_{lv}_hi"] = round(lo, 4), round(hi, 4)
        rows.append(rec)
    return pd.DataFrame(rows, columns=COLUMNS).sort_values("symbol").reset_index(drop=True)


def main():
    out = build(pd.read_csv(PRICES, usecols=["symbol", "session", "close"]))
    out.to_csv(OUT, index=False)
    CALIBRATION.write_text(json.dumps({k: ({str(p): float(v) for p, v in q.items()} if q else None) for k, q in build.last_quants.items()}),
                           encoding="utf-8")
    n_ok = int((out["status"] == "ok").sum())
    print(f"{OUT.name}: {len(out)}종목 (범위 {n_ok}, 자료 부족 {len(out) - n_ok}), 기준일 {out['as_of'].iloc[0] if len(out) else '-'}")
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())
