"""Past-prediction scorecard: how often the app's up/down probability pointed the right way (rule-based, no AI).

"Right" = the probability said above 50% and the stock beat SPY the next week, or said below 50% and it did not.
Base-rate guess = always pick the outcome that was more common market-wide in the weeks before the window.
Stored all-ticker result: data/prediction_scorecard.json (rebuild with build_prediction_scorecard.py).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import prediction_eval as pe

STORED = Path(__file__).parent / "data" / "prediction_scorecard.json"
WINDOW_YEARS = 2
MIN_CASES = 10
RECENT_ROWS = 20
PROB_COL = "p_old"          # the formula the app shows


def base_pick_up():
    """True if 'beat SPY next week' was the more common outcome market-wide before the 2022 split."""
    exc = pe.panel()["excess_next"]
    before = exc[exc.index < pd.Timestamp(pe.SPLIT)].to_numpy()
    before = before[np.isfinite(before)]
    return bool((before > 0).mean() > 0.5)


def _window(preds, start=None, years=WINDOW_YEARS):
    if preds is None or preds.empty:
        return pd.DataFrame(columns=["week", PROB_COL, "next_excess"])
    d = preds.dropna(subset=[PROB_COL, "next_excess"])
    if d.empty:
        return d
    if start is None:
        start = d["week"].max() - pd.DateOffset(years=years)
    d = d[d["week"] > pd.Timestamp(start)]
    return d[d[PROB_COL] != 0.5]


def _hits(d, pick_up_base):
    beat = (d["next_excess"] > 0).to_numpy()
    formula = int(((d[PROB_COL].to_numpy() > 0.5) == beat).sum())
    base = int((beat == pick_up_base).sum())
    return formula, base


def ticker_scorecard(preds, start=None, years=WINDOW_YEARS, pick_up_base=None):
    """Numbers for one ticker over the last `years` years. n = weeks with a probability and a known result."""
    pick_up_base = base_pick_up() if pick_up_base is None else pick_up_base
    d = _window(preds, start, years)
    n = len(d)
    out = {"n": n, "enough": n >= MIN_CASES, "base_pick": "상승" if pick_up_base else "하락"}
    if n:
        f, b = _hits(d, pick_up_base)
        out.update(formula_hits=f, base_hits=b, formula_rate=f / n, base_rate=b / n)
    return out


def too_few_text(n):
    return f"최근 2년 동안 확률이 나온 주가 {n}주뿐이라 적중률을 말하기엔 너무 적습니다."


def summary_text(sc):
    """One honest sentence comparing the formula with the base-rate guess."""
    f, b = sc["formula_rate"], sc["base_rate"]
    gap = abs(f - b) * 100
    if gap < 2:
        verdict = "사실상 차이가 없습니다"
    elif f > b:
        verdict = "공식이 조금 더 맞혔습니다"
    else:
        verdict = "단순 기준이 더 잘 맞혔습니다"
    return (f"공식은 {sc['n']}주 중 {sc['formula_hits']}주({f * 100:.0f}%), "
            f"항상 '{sc['base_pick']}'이라고 찍은 기준은 {sc['base_hits']}주({b * 100:.0f}%) 맞혔습니다. {verdict}."
            + (" 주 수가 적어 우연일 수 있습니다." if sc["n"] < 100 else ""))


def recent_table(preds, rows=RECENT_ROWS, start=None, years=WINDOW_YEARS):
    d = _window(preds, start, years).sort_values("week", ascending=False).head(rows)
    right = (d[PROB_COL] > 0.5) == (d["next_excess"] > 0)
    return pd.DataFrame({
        "주": d["week"].dt.strftime("%Y-%m-%d").to_numpy(),
        "예측 상승 확률(%)": (d[PROB_COL] * 100).round(0).astype(int).to_numpy(),
        "다음 주 SPY 대비(%)": (d["next_excess"] * 100).round(2).to_numpy(),
        "결과": np.where(right, "맞음", "틀림"),
    })


def overall_scorecard(preds, start=pe.SPLIT):
    """All-ticker numbers from 2022 on: hit rate, base-rate guess, calibration table."""
    d = preds.dropna(subset=[PROB_COL, "next_excess"])
    d = d[(d["week"] >= pd.Timestamp(start)) & (d[PROB_COL] != 0.5)]
    pick = base_pick_up()
    f, b = _hits(d, pick)
    n = len(d)
    beat = (d["next_excess"] > 0).to_numpy().astype(float)
    cal = pe.calibration(d[PROB_COL].to_numpy(), beat)
    return {"start": str(pd.Timestamp(start).date()), "end": str(d["week"].max().date()), "n": n,
            "n_tickers": int(d["ticker"].nunique()), "formula_hits": f, "base_hits": b,
            "formula_rate": f / n, "base_rate": b / n, "base_pick": "상승" if pick else "하락",
            "beat_rate": float(beat.mean()), "calibration": cal.to_dict("records")}


def load_stored(path=STORED):
    return json.loads(Path(path).read_text(encoding="utf-8"))
