"""알고리즘 과거 시험(research/backtest_algo.py) 단위 시험 — 합성 자료만 쓴다 (네트워크·캐시 불필요)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import backtest_algo as ba  # noqa: E402
import drop_model as dm  # noqa: E402


def make_daily(n=700, seed=0, tickers=("AAA", "BBB", "CCC")):
    idx = pd.bdate_range("2019-01-01", periods=n)
    rng = np.random.default_rng(seed)
    cols = {t: 50 * np.cumprod(1 + rng.normal(0.0004, 0.015, n)) for t in tickers}
    cols["SPY"] = 300 * np.cumprod(1 + rng.normal(0.0004, 0.01, n))
    return pd.DataFrame(cols, index=idx)


def test_trade_price_is_next_trading_day_after_signal():
    d = make_daily(60)
    wk, ex, last_day, exec_day = ba.week_tables(d)
    for w in wk.index[:-1]:
        if pd.isna(exec_day[w]):
            continue
        assert exec_day[w] > last_day[w]                                   # 판단일 이후에 거래
        assert exec_day[w] == d.index[d.index.get_loc(last_day[w]) + 1]    # 바로 다음 거래일
        assert ex.loc[w, "AAA"] == d.loc[exec_day[w], "AAA"]
    assert pd.isna(exec_day.iloc[-1]) or exec_day.iloc[-1] > last_day.iloc[-1]


def test_features_use_no_future_data():
    """뒤 자료를 잘라내도 그 시점 특성이 같다 (미래 자료를 쓰지 않는다)."""
    d = make_daily(700)
    spy_full = ba.week_tables(d)[0]
    cut = d.iloc[:500]
    spy_cut = ba.week_tables(cut)[0]
    f_full = ba.stock_feature_matrices(spy_full[["AAA", "BBB", "CCC"]], spy_full["SPY"])
    f_cut = ba.stock_feature_matrices(spy_cut[["AAA", "BBB", "CCC"]], spy_cut["SPY"])
    t = spy_cut.index[-3]                                                  # 마지막 주는 일부 거래일만 있을 수 있다
    for k in f_cut:
        assert np.allclose(f_full[k].loc[t].to_numpy(), f_cut[k].loc[t].to_numpy(), equal_nan=True)


def test_matrix_features_match_app_definition():
    d = make_daily(700)
    wk = ba.week_tables(d)[0]
    f = ba.stock_feature_matrices(wk[["AAA", "BBB", "CCC"]], wk["SPY"])
    ref = dm.stock_features(d["BBB"], d["SPY"])
    for k in ["move", *dm.STOCK_FEATURES]:
        a, b = f[k]["BBB"].reindex(ref.index), ref[k]
        ok = a.notna() & b.notna()
        assert ok.sum() > 60
        assert np.allclose(a[ok], b[ok], atol=1e-9)


def test_tail_flag_marks_drop_within_horizon():
    c = pd.DataFrame({"X": [100, 100, 85, 100, 100, 100, 100.0]}, index=pd.date_range("2020-01-05", periods=7, freq="7D"))
    f = ba.tail_flag(c, 4, -0.10)["X"]
    assert f.iloc[0] == 1.0 and f.iloc[2] == 0.0 and np.isnan(f.iloc[-1])


def test_top_decile_and_weights():
    p = np.arange(1, 21) / 100.0                                           # 20개 종목, 상위 10% = 2개
    elig = np.ones(20, bool)
    assert ba.top_decile_mask(p).sum() == 2 and ba.top_decile_mask(p)[-2:].all()
    c0 = ba.stock_weights("C0", p, elig)
    c1 = ba.stock_weights("C1", p, elig)
    c2 = ba.stock_weights("C2", p, elig)
    d = ba.stock_weights("D", p, elig)
    for w in (c0, c1, c2, d):
        assert w.sum() == pytest.approx(1.0)
    assert np.allclose(c0, 0.05)
    assert (c1[-2:] == 0).all() and c1[:18].min() > 0
    assert c2[-1] == pytest.approx(c2[0] / 2)
    assert d[0] > d[-1] and d[0] / d[-1] == pytest.approx(p[-1] / p[0])


def test_weights_ignore_missing_and_ineligible():
    p = np.array([0.1, np.nan, 0.3, 0.2])
    elig = np.array([True, True, False, True])
    w = ba.stock_weights("C0", p, elig)
    assert w[1] == 0 and w[2] == 0 and w[0] == pytest.approx(0.5)
    assert ba.stock_weights("C0", np.full(3, np.nan), np.ones(3, bool)).sum() == 0


def test_market_weights():
    assert ba.market_weights("B50", 0.3, 0.2) == (0.5, 0.5)
    assert ba.market_weights("B0", 0.3, 0.2) == (0.0, 1.0)
    assert ba.market_weights("B0", 0.1, 0.2) == (1.0, 0.0)
    assert ba.market_weights("B0", np.nan, 0.2) == (1.0, 0.0)
    assert ba.market_weights("B0", 0.9, None) == (1.0, 0.0)


def test_simulate_costs_turnover_and_drift():
    idx = pd.date_range("2020-01-05", periods=3, freq="7D")
    W = pd.DataFrame({"S": [1.0, 0.0, 0.0], "CASH": [0.0, 1.0, 1.0]}, index=idx)
    R = pd.DataFrame({"S": [0.10, 0.0, 0.0], "CASH": [0.0, 0.0, 0.0]}, index=idx)
    s = ba.simulate(W, R, pd.Series(0.0, index=idx), cost=0.01, cash_col="CASH")
    assert s["turnover"].tolist() == pytest.approx([1.0, 1.0, 0.0])      # 처음 매수 1, 다음 주 전량 매도 1, 이후 없음
    assert s["gross"].iloc[0] == pytest.approx(0.10)
    assert s["net"].iloc[0] == pytest.approx(0.99 * 1.10 - 1)
    assert s["net"].iloc[1] == pytest.approx(-0.01)
    assert s["net"].iloc[2] == pytest.approx(0.0)


def test_simulate_no_trade_when_weights_drift_back_to_target():
    idx = pd.date_range("2020-01-05", periods=2, freq="7D")
    W = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5], "CASH": [0.0, 0.0]}, index=idx)
    R = pd.DataFrame({"A": [0.2, 0.0], "B": [0.0, 0.0], "CASH": [0.0, 0.0]}, index=idx)
    s = ba.simulate(W, R, pd.Series(0.0, index=idx), cost=0.01, cash_col="CASH")
    after_a = 0.5 * 1.2 / (0.5 * 1.2 + 0.5)                                  # 흘러간 비중 0.545…
    assert s["turnover"].iloc[1] == pytest.approx(2 * (after_a - 0.5))


def test_metrics_and_yearly():
    idx = pd.date_range("2020-01-05", periods=104, freq="7D")
    r = pd.Series(0.001, index=idx)
    assert ba.cagr(r) == pytest.approx(1.001 ** 52 - 1)
    assert ba.max_drawdown(pd.Series([0.1, -0.5, 0.2])) == pytest.approx(-0.5)
    yr = ba.yearly_returns(pd.Series([0.1, 0.1], index=pd.to_datetime(["2020-03-01", "2021-03-01"])))
    assert yr.to_dict() == pytest.approx({2020: 0.1, 2021: 0.1})


def test_tax_approximation():
    # 1억 원, 10% 수익 = 1천만 원 → (1천만 − 250만) × 22% = 165만 원 → 세후 8.35%
    after, final = ba.tax_after(pd.Series({2020: 0.10}))
    assert after[2020] == pytest.approx(0.0835)
    assert final == pytest.approx(100_000_000 + 10_000_000 - 1_650_000)
    after, _ = ba.tax_after(pd.Series({2020: 0.02, 2021: -0.30}))           # 공제 이하·손실에는 세금 없음
    assert after[2020] == pytest.approx(0.02) and after[2021] == pytest.approx(-0.30)
    assert ba.tax_deferred(0.0, 1.0) == pytest.approx(0.0)
    assert ba.tax_deferred(1.0, 1.0) < 1.0


def test_walk_forward_market_uses_only_past_data():
    """어느 해의 확률·기준값은 그 해 시작 전에 끝난 결과만으로 맞춘다 → 그 해 이후 결과를 바꿔도 값이 같다."""
    n = 600
    idx = pd.date_range("2002-01-06", periods=n, freq="7D")
    rng = np.random.default_rng(1)
    mk = pd.DataFrame({c: rng.normal(size=n) for c in dm.MARKET_FEATURES}, index=idx)
    y = (rng.random(n) < 0.1).astype(float)
    pm1, thr1 = ba.walk_forward_market(mk, y, first_year=2008, last_year=2012)
    y2 = y.copy()
    y2[idx >= pd.Timestamp("2010-01-01")] = 1 - y2[idx >= pd.Timestamp("2010-01-01")]
    pm2, thr2 = ba.walk_forward_market(mk, y2, first_year=2008, last_year=2012)
    same = idx < pd.Timestamp("2010-01-01") - pd.Timedelta(days=7 * ba.H)
    sel = same & (idx.year >= 2008)
    assert np.allclose(pm1[sel], pm2[sel])
    assert thr1[2008] == thr2[2008] and thr1[2009] == thr2[2009]
    assert thr1[2011] != thr2[2011]


def test_rank_check_separates_top_decile():
    rng = np.random.default_rng(0)
    p = rng.random((30, 50))
    drop = (rng.random((30, 50)) < p).astype(float)
    r = ba.rank_check(p, drop, np.zeros((30, 50)))
    assert r["확률 상위 10% 의 실제 하락 비율"] > r["나머지의 실제 하락 비율"]


def test_excess_stats():
    idx = pd.date_range("2020-01-05", periods=100, freq="7D")
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(0, 0.01, 100), index=idx)
    s = ba.excess_stats(base + 0.001, base)
    assert s["연 초과수익"] == pytest.approx(0.052)
    assert s["t"] > 10
