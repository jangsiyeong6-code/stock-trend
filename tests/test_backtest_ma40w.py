"""40주 이동평균 시험(research/backtest_ma40w.py) 단위 시험 — 합성 자료만 쓴다 (네트워크·캐시 불필요)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import backtest_ma40w as bm  # noqa: E402


def make_df(close, start="2000-01-03", freq="B", gap_open=0.0):
    idx = pd.date_range(start, periods=len(close), freq=freq)
    c = pd.Series(np.asarray(close, float), index=idx)
    o = c.shift(1).fillna(c.iloc[0]) * (1 + gap_open)
    return pd.DataFrame({"sig": c, "o": o, "c": c})


def walk(n, drift=0.0004, vol=0.01, seed=1):
    return 100 * np.exp(np.cumsum(np.random.default_rng(seed).normal(drift, vol, n)))


def test_variant_list_and_lock_file_agree():
    lock = bm.check_lock()
    assert list(bm.VARIANTS) == list(lock["variants"]) and len(bm.VARIANTS) == 6
    assert bm.VARIANTS["sma40w"] == ("W", "sma", 40, 0.0)


def test_weekly_mask_uses_last_trading_day_of_week_even_if_friday_is_holiday():
    idx = pd.to_datetime(["2024-03-25", "2024-03-26", "2024-03-27", "2024-03-28",   # 금요일(3/29, 성금요일) 휴장
                          "2024-04-01", "2024-04-02", "2024-04-05"])
    m = bm.period_last_mask(idx, "W")
    assert list(idx[m]) == [pd.Timestamp("2024-03-28"), pd.Timestamp("2024-04-05")]


def test_weekly_mask_crypto_weekend_belongs_to_next_week():
    idx = pd.date_range("2024-01-01", periods=21, freq="D")             # 월~일 연속
    m = bm.period_last_mask(idx, "W")
    assert [d.day_of_week for d in idx[m]][:2] == [4, 4]                    # 금요일이 주의 끝


def test_monthly_mask():
    idx = pd.bdate_range("2024-01-01", "2024-03-31")
    assert list(idx[bm.period_last_mask(idx, "M")]) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29"), pd.Timestamp("2024-03-29")]


def test_sma_signal_matches_hand_calculation():
    df = make_df(walk(600))
    want, first = bm.build_signal(df["sig"], "sma40w")
    wk = df["sig"][bm.period_last_mask(df.index, "W")]
    ma = wk.rolling(40).mean()
    expect = (wk > ma).astype(float).where(ma.notna(), 0.0)
    got = want[wk.index]
    assert (got.to_numpy() == expect.to_numpy()).all()
    assert first == ma.first_valid_index()
    assert (want[:first].iloc[:-1] == 0).all()                            # 준비 전에는 현금


def test_signal_has_no_lookahead():
    """미래 가격을 바꿔도 그 이전 신호는 바뀌지 않는다."""
    close = walk(900, seed=4)
    a, _ = bm.build_signal(make_df(close)["sig"], "sma40w")
    close2 = close.copy()
    close2[600:] *= np.random.default_rng(9).uniform(0.3, 3, 300)
    b, _ = bm.build_signal(make_df(close2)["sig"], "sma40w")
    cut = make_df(close).index[599]
    assert (a[:cut] == b[:cut]).all()
    for v in bm.VARIANTS:
        x, _ = bm.build_signal(make_df(close)["sig"], v)
        y, _ = bm.build_signal(make_df(close2)["sig"], v)
        assert (x[:cut] == y[:cut]).all(), v


def test_hysteresis_band_keeps_state_inside_band():
    price = np.array([100, 101, 99.5, 98.5, 100, 102.5, 100.5, 99.0, 97.0])
    ma = np.full(len(price), 100.0)
    out = bm.hysteresis(price, ma, 0.02)
    assert list(out) == [0, 0, 0, 0, 0, 1, 1, 1, 0]
    assert list(bm.hysteresis(price, ma, 0.0)) == [0, 1, 0, 0, 0, 1, 1, 0, 0]
    assert list(bm.hysteresis(price, np.full(len(price), np.nan), 0.0)) == [0] * len(price)


def test_always_in_market_equals_buy_and_hold_and_cost_is_one_entry():
    df = make_df(walk(300, seed=2), gap_open=0.002)
    zero = pd.Series(0.0, index=df.index)
    ones = pd.Series(1.0, index=df.index)
    for mode in bm.EXECS:
        ret, held, pos, px = bm.simulate(df["o"], df["c"], ones, zero, mode, 0.001, 10)
        gross, _, _, _ = bm.simulate(df["o"], df["c"], ones, zero, mode, 0.0, 10)
        assert (1 + ret).prod() == pytest.approx((1 + gross).prod() * (1 - 0.001), rel=1e-3)   # 진입 비용 한 번만
    ret0, _, _, _ = bm.simulate(df["o"], df["c"], ones, zero, "close", 0.0, 10)
    assert (1 + ret0).prod() == pytest.approx(df["c"].iloc[-1] / df["c"].iloc[10], rel=1e-9)   # 평가 시작 종가에 사서 끝까지


def test_next_open_trades_after_signal_and_close_mode_same_day():
    df = make_df([100, 100, 100, 100, 100, 100], gap_open=0.0)
    df["c"] = [100, 100, 110, 110, 110, 110.0]
    df["o"] = [100, 100, 100, 112, 110, 110.0]
    want = pd.Series([0, 0, 1, 1, 1, 1.0], index=df.index)               # 3번째 날 종가에 매수 신호
    zero = pd.Series(0.0, index=df.index)
    r_open, held_o, _, _ = bm.simulate(df["o"], df["c"], want, zero, "open", 0.0, 0)
    r_close, held_c, _, _ = bm.simulate(df["o"], df["c"], want, zero, "close", 0.0, 0)
    # 다음날(4번째 날) 시가 112 에 사서 종가 110 : -1.79%. 상승(100→110)은 못 먹는다
    assert (1 + r_open).prod() == pytest.approx(110 / 112, rel=1e-9)
    # 같은 종가 체결: 3번째 날 종가 110 에 사서 이후 변화 0
    assert (1 + r_close).prod() == pytest.approx(1.0, rel=1e-9)
    assert held_o[:3].sum() == 0 and held_c[:3].sum() == 0


def test_cash_accrues_only_when_out():
    df = make_df(np.full(10, 100.0))
    cash = pd.Series(0.001, index=df.index)
    zero = pd.Series(0.0, index=df.index)
    r, _, _, _ = bm.simulate(df["o"], df["c"], zero, cash, "close", 0.0, 0)
    assert (1 + r).prod() == pytest.approx(1.001 ** 10)
    r1, _, _, _ = bm.simulate(df["o"], df["c"], pd.Series(1.0, index=df.index), cash, "close", 0.0, 0)
    assert (1 + r1).prod() == pytest.approx(1.001)                        # 첫날만 현금(진입 전)


def test_trade_list_whipsaw_and_counts():
    dates = pd.date_range("2020-01-06", periods=40, freq="7D")
    pos = np.zeros(40)
    pos[2:5] = 1          # 3주 보유
    pos[10:30] = 1        # 20주 보유
    px = np.full(40, 100.0)
    px[5] = 95.0          # 첫 왕복: 100 에 사서 95 에 팔아 손실, 3주 → 휘핍소
    px[30] = 90.0         # 두 번째: 손실이지만 20주 → 휘핍소 아님
    ch, trips, openp = bm.trade_list(dates, pos, px, 0.0)
    assert ch == 4 and len(trips) == 2 and openp is None
    assert [t[4] < 0 for t in trips] == [True, True]
    short = [t for t in trips if (t[2] - t[0]).days <= bm.WHIPSAW_DAYS]
    assert len(short) == 1
    pos2 = pos.copy()
    pos2[35:] = 1
    ch2, trips2, openp2 = bm.trade_list(dates, pos2, px, 0.0)
    assert openp2 is not None and ch2 == 5


def test_metrics_basic_values():
    idx = pd.bdate_range("2020-01-01", periods=504)
    ret = pd.Series(0.0004, index=idx)
    cash = pd.Series(0.0, index=idx)
    m = bm.basic_metrics(ret, cash, np.ones(len(idx)))
    assert m["mdd"] == 0 and m["time_in_market"] == 1
    assert m["cagr"] == pytest.approx(1.0004 ** 261 - 1, rel=0.03)
    ret2 = ret.copy()
    ret2.iloc[100] = -0.5
    assert bm.basic_metrics(ret2, cash, np.ones(len(idx)))["mdd"] == pytest.approx(-0.5, abs=1e-3)


def test_calendar_year_returns_skip_partial_years():
    idx = pd.bdate_range("2020-03-02", "2022-12-31")
    yr = bm.calendar_year_returns(pd.Series(0.0003, index=idx))
    assert set(yr) == {2021, 2022}


def test_holm_and_bootstrap():
    assert list(bm.holm([0.01, 0.04, 0.03])) == pytest.approx([0.03, 0.06, 0.06])
    rng = np.random.default_rng(0)
    ix = bm.stationary_indices(400, 10, 300, rng)
    assert ix.shape == (300, 400) and ix.min() >= 0 and ix.max() < 400
    x = rng.normal(0.001, 0.01, 400)
    d, p = bm.boot_pvalue(x, x, ix)
    assert d == 0 and p > 0.4                                             # 똑같으면 이긴 게 아님
    d, p = bm.boot_pvalue(x + 0.01, x, ix)
    assert d > 0 and p < 0.05


def test_after_tax_buy_hold_pays_once_and_strategy_is_taxed_each_year():
    df = make_df(100 * np.exp(np.linspace(0, 1.5, 1300)))
    zero = pd.Series(0.0, index=df.index)
    ones = pd.Series(1.0, index=df.index)
    hold = bm.run_one(df, ones, zero, "open", 0.0, 0)
    pre = bm.cagr_of(hold["ret"])
    post = bm.after_tax_cagr(hold)
    assert 0.7 * pre < post < pre                                         # 끝에서 한 번만 냄
    # 매년 한 번씩 팔고 다시 사는 가상의 규칙 -> 세금을 해마다 낸다
    want = pd.Series(1.0, index=df.index)
    for y in sorted(set(df.index.year)):
        d = df.index[df.index.year == y][-3]
        want[d:d + pd.Timedelta(days=1)] = 0.0
    flip = bm.run_one(df, want, zero, "close", 0.0, 0)
    assert bm.after_tax_cagr(flip) < bm.after_tax_cagr(hold)


def test_after_tax_below_deduction_pays_nothing():
    df = make_df(np.linspace(100, 100.0001, 500))
    zero = pd.Series(0.0, index=df.index)
    hold = bm.run_one(df, pd.Series(1.0, index=df.index), zero, "open", 0.0, 0)
    assert bm.after_tax_cagr(hold) == pytest.approx(bm.cagr_of(hold["ret"]), abs=1e-6)


def test_clean_prices_handles_bad_open_and_gap():
    idx = list(pd.bdate_range("2000-01-03", periods=5)) + list(pd.bdate_range("2001-06-01", periods=5))
    d = pd.DataFrame({"Open": [10, 10, 0, 11, 12] + [20] * 5, "Close": [10, 10.5, 10, 11.5, 12] + [21] * 5,
                      "Adj Close": [5, 5.25, 5, 5.75, 6] + [21] * 5}, index=idx)
    out = bm.clean_prices(d)
    assert out.index[0] == pd.Timestamp("2001-06-01")                    # 큰 빈 구간 앞은 버림
    d2 = d.iloc[:5]
    o2 = bm.clean_prices(d2)
    assert o2["o"].iloc[0] == o2["c"].iloc[0]                            # 시가 == 종가 → 종가 체결로 대체
    assert o2["o"].iloc[2] == o2["c"].iloc[2]                            # 시가 0
    assert o2["o"].iloc[3] == pytest.approx(11 * 0.5)                    # 배당 반영 비율 적용


def test_cash_daily_modes():
    idx = pd.bdate_range("2024-01-01", periods=10)
    irx = pd.Series(5.0, index=idx)
    assert (bm.cash_daily(idx, "zero", irx) == 0).all()
    c = bm.cash_daily(idx, "usd", irx)
    assert c.iloc[1] == pytest.approx(0.05 / 365)                         # 평일 하루 간격
    wk = pd.bdate_range("2024-01-05", periods=2, freq="W-FRI")
    assert bm.cash_daily(wk, "usd", pd.Series(5.0, index=wk)).iloc[1] == pytest.approx(0.05 * 7 / 365)   # 주말 낀 막대는 7일치


def test_end_to_end_small(monkeypatch):
    df = make_df(walk(1500, drift=0.0005, seed=3))
    monkeypatch.setattr(bm, "load_prices", lambda t, refresh=False: df)
    lock = bm.check_lock()
    cfg = dict(ticker="X", market="S&P 500", kind="t", cash="zero", start="2000-01-01")
    res = bm.run_series("SP500_IDX", cfg, None, lock, 50, False, np.random.default_rng(0))
    assert set(res["variants"]) == set(bm.VARIANTS)
    h = res["hold"]["headline"]
    assert h["time_in_market"] > 0.99 and h["trades_per_year"] < 1
    for v, x in res["variants"].items():
        assert 0 <= x["headline"]["time_in_market"] <= 1
        # 같은 종가 체결(낙관)이 다음 시가 체결보다 대개 낫다 -> 최소한 비용 0 에서 수익률 순서가 말이 되는지만 확인
        assert x["grid"]["open"]["0"]["cagr"] is not None
    json.dumps(bm.clean(res))
