"""유명 알고리즘 과거 시험(research/backtest_famous.py) 단위 시험 — 합성 자료만 쓴다 (네트워크·캐시 불필요)."""
import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import backtest_famous as bf  # noqa: E402
import famous_data as fd  # noqa: E402


def make_data(n=1500, seed=0, n_stocks=120):
    """합성 자료: 모든 자산이 무작위 걸음, 종목 120개."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2012-01-02", periods=n)
    R = pd.DataFrame({a: rng.normal(0.0003, 0.01, n) for a in fd.ASSETS}, index=idx)
    px = (1 + R).cumprod()
    cash = pd.Series(0.00008, index=idx)
    c = px["SPY"]
    ohlc = pd.DataFrame({"Open": c, "High": c * 1.004, "Low": c * 0.996, "Close": c})
    vix = pd.Series(18 + 8 * np.sin(np.arange(n) / 40) + rng.normal(0, 2, n), index=idx)
    names = [f"S{i:03d}" for i in range(n_stocks)]
    spR = pd.DataFrame(rng.normal(0.0004, 0.02, (n, n_stocks)), index=idx, columns=names)
    sp = 50 * (1 + spR).cumprod()
    D = bf.Data(px=px, R=R, cash=cash, ohlc=ohlc, vix=vix, sp=sp, spR=spR, old=names,
                mcap=pd.Series(np.arange(n_stocks, 0, -1) * 1e9, index=names))
    return D


@pytest.fixture(scope="module")
def D():
    return make_data()


# ---------------------------------------------------------------- 엔진

def test_trade_happens_next_close_and_earns_from_day_after():
    idx = pd.bdate_range("2020-01-01", periods=8)
    R = pd.DataFrame({"A": [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]}, index=idx)
    W = pd.DataFrame(np.nan, index=idx, columns=["A"])
    W.iloc[2] = 1.0                                    # 3번째 날 종가에 판단
    sim = bf.simulate(W, R, pd.Series(0.0, index=idx))
    assert sim["gross"].iloc[:4].abs().sum() == 0      # 판단일(i=2)과 거래일(i=3)에는 수익 없음 (현금 0%)
    assert sim["gross"].iloc[4] == pytest.approx(0.04)  # i=4 의 수익부터 얻는다
    assert sim["turnover"].iloc[3] == pytest.approx(1.0)  # 거래는 i=3 종가


def test_cost_is_015_percent_per_side():
    idx = pd.bdate_range("2020-01-01", periods=6)
    R = pd.DataFrame({"A": 0.0}, index=idx)
    W = pd.DataFrame(np.nan, index=idx, columns=["A"])
    W.iloc[0], W.iloc[2] = 1.0, 0.0                    # 산다 -> 판다
    sim = bf.simulate(W, R, pd.Series(0.0, index=idx))
    assert sim["net"].iloc[1] == pytest.approx(-0.0015)
    assert sim["net"].iloc[3] == pytest.approx(-0.0015)
    assert sim["turnover"].sum() == pytest.approx(2.0)


def test_nan_rows_mean_hold_and_weights_drift():
    idx = pd.bdate_range("2020-01-01", periods=6)
    R = pd.DataFrame({"A": [0, 0, 0.5, 0, 0, 0.0], "B": 0.0}, index=idx)
    W = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    W.iloc[0] = [0.5, 0.5]
    sim = bf.simulate(W, R, pd.Series(0.0, index=idx))
    assert sim["turnover"].sum() == pytest.approx(1.0)  # 다시 맞추지 않으므로 처음 한 번만
    assert sim["gross"].iloc[2] == pytest.approx(0.25)


def test_cash_leg_costs_nothing_and_cash_earns_rate():
    idx = pd.bdate_range("2020-01-01", periods=5)
    R = pd.DataFrame({"A": 0.0}, index=idx)
    W = pd.DataFrame(np.nan, index=idx, columns=["A"])
    W.iloc[0] = 0.0                                    # 처음부터 전부 현금
    sim = bf.simulate(W, R, pd.Series(0.001, index=idx))
    assert sim["turnover"].sum() == 0
    assert sim["net"].to_numpy() == pytest.approx(0.001)


def test_short_leg_is_charged_and_pays_when_asset_falls():
    idx = pd.bdate_range("2020-01-01", periods=5)
    R = pd.DataFrame({"A": [0, 0, -0.1, 0, 0], "B": 0.0}, index=idx)
    W = pd.DataFrame(np.nan, index=idx, columns=["A", "B"])
    W.iloc[0] = [-0.5, 0.5]
    sim = bf.simulate(W, R, pd.Series(0.0, index=idx))
    assert sim["turnover"].iloc[1] == pytest.approx(1.0)
    assert sim["gross"].iloc[2] == pytest.approx(0.05)


# ---------------------------------------------------------------- 미래 자료를 쓰지 않는가

def _truncate(D, cut):
    T = copy.copy(D)
    ix = D.idx[D.idx <= cut]
    T.px, T.R, T.cash, T.ohlc, T.vix = D.px.loc[ix], D.R.loc[ix], D.cash.loc[ix], D.ohlc.loc[ix], D.vix.loc[ix]
    T.sp, T.spR = D.sp.loc[ix], D.spR.loc[ix]
    return T


@pytest.mark.parametrize("key", [s.key for s in bf.STRATS if s.key not in ("pead", "magic", "piotroski", "dogs")])
def test_targets_never_use_future_prices(D, key):
    """자료를 중간에서 잘라 다시 계산해도 그 이전 판단일의 목표 비중이 똑같다 (= 미래를 안 본다)."""
    s = bf.BY_KEY[key]
    cut = D.idx[900]
    W_full, W_cut = s.fn(D), s.fn(_truncate(D, cut))
    safe = cut - pd.Timedelta(days=6)
    cols = sorted(set(W_full.columns) | set(W_cut.columns))
    a = W_full.reindex(columns=cols).loc[:safe].fillna(-9).to_numpy(float)
    b = W_cut.reindex(columns=cols).loc[:safe].fillna(-9).to_numpy(float)
    assert np.allclose(a, b)


def test_every_strategy_runs_on_synthetic_data(D):
    for s in bf.STRATS:
        if s.key in ("pead", "magic", "piotroski", "dogs"):
            continue
        W = s.fn(D)
        assert (W.shape[0] == len(D.idx))
        assert np.nanmax(np.abs(W.to_numpy(float))) <= 1.0 + 1e-9
        assert np.nansum(W.clip(lower=0).to_numpy(float), axis=1).max() <= 1.0 + 1e-6 or s.key == "pairs"


# ---------------------------------------------------------------- 개별 규칙

def test_sma200_matches_manual_rule(D):
    c = D.px["SPY"]
    manual = (c > c.rolling(200).mean()).astype(float).where(c.rolling(200).mean().notna())
    W = bf.sma200_daily(D)["SPY"]
    assert W.dropna().equals(manual.dropna())


def test_golden_cross_and_macd_are_binary(D):
    for fn in (bf.golden_cross, bf.macd_cross, bf.connors_rsi2, bf.bollinger_reversion, bf.donchian_20_10, bf.vix_spike_buy):
        v = fn(D)["SPY"].dropna().unique()
        assert set(v) <= {0.0, 1.0}


def test_donchian_enters_on_breakout_and_exits_on_breakdown():
    idx = pd.bdate_range("2020-01-01", periods=60)
    close = np.r_[np.full(30, 100.0), np.linspace(100, 130, 15), np.linspace(130, 90, 15)]
    D = bf.Data(px=pd.DataFrame({"SPY": close}, index=idx), R=pd.DataFrame(index=idx), cash=pd.Series(0, index=idx),
                ohlc=pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close}, index=idx), vix=pd.Series(20, index=idx))
    sig = bf.donchian_20_10(D)["SPY"]
    assert sig.iloc[25] == 0.0 or np.isnan(sig.iloc[25])
    assert sig.iloc[35] == 1.0                      # 돌파 뒤 보유
    assert sig.iloc[-1] == 0.0                      # 10일 최저가 아래로 내려가 청산


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 40, dtype=float))
    down = pd.Series(np.arange(40, 1, -1, dtype=float))
    assert bf.rsi(up).iloc[-1] > 95
    assert bf.rsi(down).iloc[-1] < 5


def test_state_machine_hysteresis():
    out = bf.state_machine(np.array([0, 1, 0, 0, 0, 0], bool), np.array([0, 0, 0, 1, 0, 0], bool))
    assert list(out) == [0, 1, 1, 0, 0, 0]


def test_sell_in_may_holds_nov_to_apr_and_is_decided_two_days_ahead(D):
    W = bf.sell_in_may(D)["SPY"]
    hold = pd.Series(np.isin(D.idx.month, [11, 12, 1, 2, 3, 4]).astype(float), index=D.idx)
    ok = W.dropna()
    assert (ok.to_numpy() == hold.shift(-2).dropna().to_numpy()).all()


def test_turn_of_month_has_four_days_a_month(D):
    W = bf.turn_of_month(D)["SPY"].dropna()
    full_months = W.groupby([W.index.year, W.index.month]).sum()
    assert full_months.iloc[3:-3].between(4, 4).all()


def test_pre_holiday_flags_thanksgiving_eve_not_ordinary_friday():
    from pandas.tseries.holiday import USFederalHolidayCalendar
    from pandas.tseries.offsets import CustomBusinessDay
    idx = pd.date_range("2020-10-01", "2020-12-31", freq=CustomBusinessDay(calendar=USFederalHolidayCalendar()))
    D = bf.Data(px=pd.DataFrame({"SPY": 1.0}, index=idx), R=pd.DataFrame(index=idx), cash=pd.Series(0, index=idx),
                ohlc=pd.DataFrame(index=idx), vix=pd.Series(20, index=idx))
    W = bf.pre_holiday(D)["SPY"]
    held_days = list(idx[W.shift(2).fillna(0) == 1])                 # 수익을 얻는 날
    assert pd.Timestamp("2020-11-10") in held_days                    # 11일(재향군인의 날) 전날
    assert pd.Timestamp("2020-11-25") in held_days                    # 추수감사절(26일) 전날
    assert pd.Timestamp("2020-10-09") in held_days                    # 이 합성 달력은 12일이 휴일이라 그 앞 금요일도 해당
    assert pd.Timestamp("2020-10-16") not in held_days                # 평범한 금요일 (다음 거래일이 월요일)
    assert pd.Timestamp("2020-10-15") not in held_days


def test_fixed_allocations_sum_to_one_and_rebalance_yearly(D):
    for fn in (bf.sixty_forty, bf.permanent_portfolio, bf.all_weather, bf.golden_butterfly):
        W = fn(D).dropna(how="all")
        assert W.sum(axis=1).max() <= 1.0 + 1e-9
        assert W.index[1:].is_monotonic_increasing and (W.index[1:].year.value_counts() == 1).all()


def test_keller_rules_hold_at_most_one_asset_when_defensive(D):
    W = bf.keller_vaa(D).dropna(how="all")
    assert ((W > 0).sum(axis=1) == 1).all()
    assert np.allclose(W.sum(axis=1), 1.0)


def test_paa_bond_fraction_between_zero_and_one(D):
    W = bf.keller_paa(D).dropna(how="all")
    assert (W.sum(axis=1) <= 1.0 + 1e-9).all() and (W >= 0).all().all()


def test_stock_selection_picks_top_decile_and_is_equal_weight(D):
    W = bf.stock_mom_12_1(D).dropna(how="all")
    n = (W > 0).sum(axis=1)
    assert (n == 12).all()                                              # 120 종목의 10%
    assert np.allclose(W.sum(axis=1), 1.0)


def test_top_frac_needs_enough_names():
    assert bf.top_frac(pd.Series(np.arange(30.0)), 0.1) == []
    assert len(bf.top_frac(pd.Series(np.arange(100.0)), 0.1)) == 10


def test_piotroski_perfect_and_worst():
    good = pd.Series(dict(ni=10, assets=100, ni_p=5, assets_p=100, cfo=15, ltd=10, ltd_p=20, ca=50, cl=20, ca_p=40, cl_p=20,
                          shares=100, shares_p=100, gp=40, rev=100, gp_p=30, rev_p=95))
    assert bf.piotroski_f(good) == 9
    bad = good.copy()
    bad["ni"], bad["cfo"] = -5, -1
    assert bf.piotroski_f(bad) == 6                                       # 수익성 3개가 깨짐
    missing = good.copy()
    missing["gp_p"] = np.nan
    assert bf.piotroski_f(missing) == 8                                   # 자료 없는 항목은 통과 못함으로 센다


def test_adf_separates_stationary_from_random_walk():
    rng = np.random.default_rng(1)
    rw = np.cumsum(rng.normal(size=500))
    ar = np.zeros(500)
    for t in range(1, 500):
        ar[t] = 0.5 * ar[t - 1] + rng.normal()
    assert bf._adf_t(ar) < -3.37
    assert bf._adf_t(rw) > -3.0


def test_pairs_exposure_is_market_neutral_ish(D):
    W = bf.pairs_cointegration(D, universe_n=60).dropna(how="all")
    if len(W):
        assert W.abs().sum(axis=1).max() <= 1.0 + 1e-9
        assert abs(W.sum(axis=1)).max() < 1.0


def test_splice_uses_proxy_only_before_main_starts():
    idx = pd.bdate_range("2020-01-01", periods=6)
    close = pd.DataFrame({"ETF": [np.nan, np.nan, 10, 11, 12, 13.2], "FUND": [5, 5.5, 6, 6.6, 7, 7.7]}, index=idx)
    r = bf.splice_returns(close, "ETF", ["FUND"])
    assert r.iloc[1] == pytest.approx(0.1)                 # ETF 가 없던 때는 펀드
    assert r.iloc[3] == pytest.approx(0.1)                 # ETF 가 생긴 뒤는 ETF (10 -> 11)
    assert r.iloc[4] == pytest.approx(12 / 11 - 1)


def test_cash_returns_accrue_over_calendar_days():
    idx = pd.to_datetime(["2020-01-03", "2020-01-06"])      # 금 -> 월 (3일)
    c = bf.cash_returns(pd.Series([3.65, 3.65], index=idx), idx)
    assert c.iloc[1] == pytest.approx(0.0365 * 3 / 365)


# ---------------------------------------------------------------- 지표·통계

def test_metrics_after_tax_is_lower_and_turnover_counts_one_way():
    idx = pd.bdate_range("2015-01-01", periods=1000)
    net = pd.Series(0.0005, index=idx)
    turn = pd.Series(0.0, index=idx)
    turn.iloc[::100] = 1.0
    m = bf.metrics(net, net, turn, pd.Series(0.0001, index=idx))
    assert m["연수익률(세금 후)"] < m["연수익률(비용 후)"]
    assert m["연 회전율"] == pytest.approx(turn.sum() / 2 / m["연수(년)"], rel=1e-3)
    assert m["최대낙폭"] == pytest.approx(0.0)


def test_metrics_key_years_and_crisis_window():
    idx = pd.bdate_range("1999-06-01", "2023-12-29")
    net = pd.Series(0.0002, index=idx)
    m = bf.metrics(net, net, net * 0, pd.Series(0.0, index=idx))
    assert set(m["특정 해"]) == {"2008", "2020", "2022"}
    assert m["2000~2002 누적"] > 0
    late = bf.metrics(net.loc["2005":], net.loc["2005":], net.loc["2005":] * 0, pd.Series(0.0, index=idx))
    assert late["2000~2002 누적"] is None


def test_deflated_sharpe_shrinks_with_more_trials_and_noise_is_not_significant():
    rng = np.random.default_rng(3)
    good = rng.normal(0.01, 0.03, 300)
    noise = rng.normal(0.0, 0.03, 300)
    var = 0.01
    assert bf.deflated_sharpe(good, 5, var) > bf.deflated_sharpe(good, 200, var)
    assert bf.deflated_sharpe(good, 30, var) > 0.9
    assert bf.deflated_sharpe(noise, 30, var) < 0.5


def test_stationary_bootstrap_indices_in_range_and_blocky():
    idx = bf.stationary_bootstrap_idx(500, 50, 20, np.random.default_rng(0))
    assert idx.shape == (50, 500) and idx.min() >= 0 and idx.max() < 500
    steps = (np.diff(idx, axis=1) % 500 == 1).mean()
    assert 0.9 < steps < 0.99                                           # 평균 블록 20 이면 연속일 확률 약 95%


def test_bootstrap_flags_real_edge_but_not_noise():
    rng = np.random.default_rng(4)
    T = 1500
    bench = rng.normal(0.0003, 0.01, T)
    edge = rng.normal(0.0012, 0.01, T)
    noise = [rng.normal(0.0003, 0.01, T) for _ in range(6)]
    M = pd.DataFrame(np.column_stack([edge] + noise), columns=["edge"] + [f"n{i}" for i in range(6)])
    out = bf.bootstrap_vs_benchmark(M, bench, B=300)
    p = out["초과수익"]["p"]
    assert p[0] < 0.05 and p[1:].min() > 0.01
    assert out["초과수익"]["holm"][0] >= p[0]
    assert 0 <= out["샤프차이"]["reality_check_p"] <= 1


def test_clean_turns_nan_into_none():
    c = bf.clean({"a": float("nan"), "b": np.float64(1.5), "c": [np.int64(2), float("inf")]})
    assert c == {"a": None, "b": 1.5, "c": [2, None]}
    json.dumps(c, allow_nan=False)


def test_strategy_table_is_complete_and_sources_are_listed():
    keys = [s.key for s in bf.STRATS]
    assert len(keys) == len(set(keys))
    for s in bf.STRATS:
        assert s.source and s.pub_year and s.name and (s.fn.__doc__ or "").strip()
    assert len(bf.TRIALS) == len([s for s in bf.STRATS if not s.benchmark]) >= 30
    assert all(not s.benchmark for s in bf.TRIALS)


def test_relative_to_returns_difference():
    idx = pd.bdate_range("2015-01-01", periods=600)
    a, b = pd.Series(0.0006, index=idx), pd.Series(0.0004, index=idx)
    rel = bf.relative_to(a, b, pd.Series(0.0, index=idx), "2015-01-01")
    assert rel["연수익률 차이"] > 0


RESULTS = ROOT / "research" / "results_famous.json"


@pytest.mark.skipif(not RESULTS.exists(), reason="결과 파일 없음")
def test_results_file_has_required_fields():
    r = json.loads(RESULTS.read_text(encoding="utf-8"))
    need = {"연수익률(비용 전)", "연수익률(비용 후)", "연수익률(세금 후)", "최대낙폭", "변동성", "샤프", "최악의 해", "특정 해", "연 회전율"}
    for k, v in r["전략"].items():
        assert need <= set(v["전체"]), k
        assert "발표 후" in v and "기준선(같은 구간)" in v
        assert v["출처"]
    assert r["가정"]["비용(한쪽)"] == 0.0015
    assert {"spy_bh", "sixty_forty"} <= set(r["전략"])
    assert set(r["순위"]) == {"긴 공통 구간", "짧은 공통 구간"}
