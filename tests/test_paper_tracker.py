"""종이 거래 기록기(research/paper_tracker.py) 시험 — 합성 가격만 쓴다 (네트워크 불필요)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import paper_tracker as pt  # noqa: E402
import strategy_lab as sl  # noqa: E402
import backtest_famous as bf  # noqa: E402


def prices(n=1200, end="2026-12-15", seed=2):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=end, periods=n)
    close = pd.DataFrame({a: 100 * np.cumprod(1 + rng.normal(0.0004, 0.01, n)) for a in pt.ASSETS}, index=idx)
    fx = pd.Series(1300.0, index=idx)
    return close, fx


def test_weights_sum_to_one_and_match_lab_rule():
    close, _ = prices()
    w, d = pt.target_weights(close)
    assert sum(w.values()) == pytest.approx(1.0)
    # 연구실 규칙(R6b)과 같은 판단: 같은 날 같은 비중
    R = close.pct_change().rename(columns={"BTC-USD": "BTC"})
    px = (1 + R.fillna(0)).cumprod()
    D = bf.Data(px=px, R=R, cash=pd.Series(0.0, index=R.index), ohlc=pd.DataFrame({"Close": px["SPY"]}), vix=pd.Series(20.0, index=R.index))
    spec = {"base": {"SPY": .4, "TLT": .2, "GLD": .2, "IEF": .2}, "crypto": {"w": 0.05, "months": 10, "asset": "BTC"}}
    W = sl.build_W(D, spec, start=str(R.index[300].date()))
    row = W.loc[d].dropna()
    for a, v in w.items():
        assert row[a.replace("-USD", "")] == pytest.approx(v)


def test_decision_ignores_incomplete_month():
    close, _ = prices(end="2026-12-15")
    _, d = pt.target_weights(close)
    assert d == pd.Timestamp("2026-11-30")
    _, d2 = pt.target_weights(close)
    assert d2.month == 11


def test_first_step_buys_target_with_cost_then_holds():
    close, fx = prices()
    w, d = pt.target_weights(close)
    p = {a: float(close[a].iloc[-1]) for a in pt.ASSETS}
    r1 = pt.step(None, p, 1300.0, w, d, close.index[-1], "2026-12-16")
    assert r1["value_krw"] == pytest.approx(pt.START_KRW * (1 - pt.COST))
    assert r1["weight_SPY"] == pytest.approx(w["SPY"], abs=1e-9)
    r2 = pt.step(r1, p, 1300.0, w, d, close.index[-1], "2026-12-23")      # 같은 판단일이면 거래 없음
    assert r2["cost_krw"] == 0.0 and r2["value_krw"] == pytest.approx(r1["value_krw"])


def test_run_appends_once_per_price_date(tmp_path):
    close, fx = prices()
    csv = tmp_path / "p.csv"
    loader = lambda: (close, fx)
    assert pt.run(csv, loader=loader, today="2026-12-16") is not None
    assert pt.run(csv, loader=loader, today="2026-12-16") is None
    df = pd.read_csv(csv)
    assert len(df) == 1 and df["value_krw"].iloc[0] > 0
    close2 = close.iloc[:-5].copy()
    pt.run(csv, loader=lambda: (close2, fx.iloc[:-5]), today="x") 
    assert len(pd.read_csv(csv)) == 2
