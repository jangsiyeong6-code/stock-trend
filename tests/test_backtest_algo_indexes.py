"""지수 확장 과거 시험(research/backtest_algo_indexes.py) 단위 시험 — 합성 자료만 쓴다 (네트워크·캐시 불필요)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import backtest_algo as ba  # noqa: E402
import backtest_algo_indexes as bi  # noqa: E402
import drop_model as dm  # noqa: E402


def weekly(n=300, seed=0, vol=0.01, start="2000-01-02"):
    idx = pd.date_range(start, periods=n, freq="7D")
    rng = np.random.default_rng(seed)
    return pd.Series(100 * np.cumprod(1 + rng.normal(0.001, vol, n)), index=idx)


def test_strategy_list_is_fixed():
    assert bi.STRATEGIES == ["A", "B50_s1", "B0_s1", "B50_s2", "B0_s2"]
    assert set(bi.BROAD) == {"QQQ", "DIA", "IWM", "MDY"}
    assert set(bi.SECTORS) == {"XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLB", "XLU"}
    assert bi.VOL_INDEX == {"QQQ": "^VXN"}


def test_vol_ratio_uses_only_pre_test_years():
    spy = weekly(seed=1)
    idx = spy * 1.0
    base = bi.vol_ratio(idx, spy)
    assert base == pytest.approx(1.0)
    wild = idx.copy()
    wild[wild.index >= "2005-01-01"] *= np.random.default_rng(5).uniform(0.5, 2, (wild.index >= "2005-01-01").sum())
    assert bi.vol_ratio(wild, spy) == pytest.approx(base)                       # 2005 이후를 바꿔도 k 는 같다
    twice = (idx / idx.shift(1) - 1).fillna(0) * 2
    lev = (1 + twice).cumprod()
    assert bi.vol_ratio(lev, spy) == pytest.approx(2.0, rel=0.05)


def test_own_target_scales_with_k():
    c = pd.Series([100, 100, 90, 100, 100, 100, 100.0], index=pd.date_range("2020-01-05", periods=7, freq="7D"))
    assert bi.own_target(c, 1.0)[0] == 1.0                                      # -10% 가 -6% 보다 깊다
    assert bi.own_target(c, 2.0)[0] == 0.0                                      # 목표 -12% 에는 못 미침
    assert np.isnan(bi.own_target(c, 1.0)[-1])


def test_common_start_waits_for_both_signals_and_first_test():
    idx = pd.date_range("2003-01-05", periods=400, freq="7D")
    p1 = pd.Series(np.nan, index=idx)
    p2 = pd.Series(np.nan, index=idx)
    p1.iloc[10:] = 0.1
    p2.iloc[300:] = 0.1
    assert bi.common_start(p1, p2) == idx[300]
    p2.iloc[:] = 0.1
    assert bi.common_start(p1, p2) == pd.Timestamp("2005-01-01")


def test_switch_weights_rules():
    valid = pd.date_range("2010-01-03", periods=3, freq="7D")
    pm = pd.Series([0.3, 0.1, np.nan], index=valid)
    thr = {2010: 0.2}
    assert bi.switch_weights("A", valid, pm, thr)["IDX"].tolist() == [1, 1, 1]
    b50 = bi.switch_weights("B50", valid, pm, thr)
    assert b50["CASH"].tolist() == [0.5, 0.0, 0.0]
    assert bi.switch_weights("B0", valid, pm, thr)["IDX"].tolist() == [0.0, 1.0, 1.0]
    assert (b50.sum(axis=1) == 1).all()


def test_run_one_cash_switch_and_costs():
    idx = pd.date_range("2006-01-01", periods=10, freq="7D")
    R = pd.Series([0.01] * 10, index=idx)
    cash = pd.Series([0.001] * 10, index=idx)
    pm = pd.Series([0.0] * 5 + [1.0] * 5, index=idx)
    sig = {"s1": (pm, {2006: 0.5}), "s2": (pm * 0, {2006: 0.5})}
    sims, valid, cash_v = bi.run_one("X", R, cash, sig, pd.Timestamp("2006-01-01"))
    assert len(valid) == 10
    assert sims["B0_s1"]["cash"].tolist() == [0] * 5 + [1] * 5
    assert sims["B0_s2"]["cash"].sum() == 0                                      # 신호 2 는 한 번도 안 높음 → A 와 같다
    assert sims["B0_s2"]["net"].tolist() == pytest.approx(sims["A"]["net"].tolist())
    assert sims["B0_s1"]["turnover"].iloc[5] == pytest.approx(1.0)               # 5번째 주에 전량 현금화
    assert sims["A"]["gross"].iloc[0] == pytest.approx(0.01)
    assert sims["A"]["net"].iloc[0] == pytest.approx((1 - ba.COST) * 1.01 - 1)   # 처음 매수 비용 0.15%


def test_run_one_skips_weeks_before_start_or_without_prices():
    idx = pd.date_range("2006-01-01", periods=6, freq="7D")
    R = pd.Series([0.01, 0.01, np.nan, 0.01, 0.01, 0.01], index=idx)
    cash = pd.Series(0.0, index=idx)
    pm = pd.Series(0.0, index=idx)
    sims, valid, _ = bi.run_one("X", R, cash, {"s1": (pm, {}), "s2": (pm, {})}, idx[1])
    assert idx[0] not in valid and idx[2] not in valid and len(valid) == 4


def test_signal_two_features_use_only_past_data():
    n = 700
    d_idx = pd.bdate_range("2001-01-01", periods=n)
    rng = np.random.default_rng(3)
    px = pd.Series(100 * np.cumprod(1 + rng.normal(0.0004, 0.012, n)), index=d_idx)
    vix = pd.Series(20 + rng.normal(0, 2, n), index=d_idx)
    cr = pd.Series(2.0, index=d_idx)
    full = bi.own_features(px, vix, cr)
    cut = bi.own_features(px.iloc[:500], vix.iloc[:500], cr.iloc[:500])
    t = cut.index[-3]
    assert list(full.columns) == bi.OWN_FEATURES
    assert np.allclose(full.loc[t].to_numpy(), cut.loc[t].to_numpy(), equal_nan=True)


def test_walk_forward_with_own_target_ignores_later_outcomes():
    n = 600
    idx = pd.date_range("2002-01-06", periods=n, freq="7D")
    rng = np.random.default_rng(1)
    mk = pd.DataFrame({c: rng.normal(size=n) for c in bi.OWN_FEATURES}, index=idx)
    y = (rng.random(n) < 0.1).astype(float)
    pm1, thr1 = ba.walk_forward_market(mk, y, feats=bi.OWN_FEATURES, first_year=2008, last_year=2010)
    y2 = y.copy()
    y2[idx >= "2009-06-01"] = 1 - y2[idx >= "2009-06-01"]
    pm2, thr2 = ba.walk_forward_market(mk, y2, feats=bi.OWN_FEATURES, first_year=2008, last_year=2010)
    assert thr1[2008] == thr2[2008]
    assert np.allclose(pm1[idx.year == 2008], pm2[idx.year == 2008])


def test_early_hold_returns():
    idx = pd.bdate_range("1999-01-01", "2003-01-31")
    s = pd.Series(np.linspace(100, 50, len(idx)), index=idx)
    h = bi.early_hold(s)
    assert set(h) == {"2000", "2001", "2002"} and all(v < 0 for v in h.values())
    assert bi.early_hold(s.loc["2001-06-01":]) .keys() == {"2002"}               # 이전 해 자료가 없으면 건너뜀


def test_switch_effect_and_clean():
    base = {"연수익률(비용 후)": 0.10, "최대낙폭": -0.5, "샤프": 0.5}
    res = {"A": base}
    for n in bi.STRATEGIES[1:]:
        res[n] = {"연수익률(비용 후)": 0.09, "최대낙폭": -0.4, "샤프": 0.55}
    e = bi.switch_effect(res)
    assert e["B50_s1"]["연수익 변화(%p, 비용 후)"] == pytest.approx(-1.0)
    assert e["B50_s1"]["최대낙폭 개선(%p)"] == pytest.approx(10.0)
    assert bi.clean({"a": [float("nan"), 1.0, np.float64("inf")]}) == {"a": [None, 1.0, None]}
