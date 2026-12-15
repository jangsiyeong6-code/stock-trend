"""코인 과거 시험(research/backtest_crypto.py, crypto_signals.py, crypto_data.py) 단위 시험 — 합성 자료만 쓴다 (네트워크·캐시 불필요)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import backtest_crypto as bc  # noqa: E402
import crypto_data as cd  # noqa: E402
import crypto_signals as cs  # noqa: E402


def make_ohlcv(n=900, seed=0, start="2017-01-01", drift=0.0008, vol=0.04):
    idx = pd.date_range(start, periods=n, freq="D")
    rng = np.random.default_rng(seed)
    c = 100 * np.cumprod(1 + rng.normal(drift, vol, n))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, n)))
    v = rng.lognormal(10, 0.4, n)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v}, index=idx)


def one_asset(close, high=None, low=None):
    c = close.to_frame("A")
    return c, (c if high is None else high.to_frame("A")), (c if low is None else low.to_frame("A"))


def run(sig, close, perp=False, lev=1, funding=None, high=None, low=None, start=None, trig=None):
    c, h, l = one_asset(close, high, low)
    t = sig.to_frame("A")
    return bc.simulate(t, bc.change_trigger(t) if trig is None else trig, c, h, l, [perp], lev=lev,
                       funding=None if funding is None else funding.to_frame("A"), start=start)


# ---------------------------------------------------------------- 엔진

def test_buy_and_hold_matches_price_after_entry_cost():
    idx = pd.date_range("2020-01-01", periods=10)
    close = pd.Series(np.linspace(100, 120, 10), index=idx)
    s = run(pd.Series(1.0, index=idx), close, start=idx[1])
    r = s["ret"].dropna()
    assert r.iloc[0] == pytest.approx(-bc.SPOT_COST, rel=5e-3)                                # 첫 거래 비용 0.15%
    eq = (1 + r).cumprod().iloc[-1]
    assert eq == pytest.approx((1 - bc.SPOT_COST) * close.iloc[-1] / close.iloc[1], rel=1e-4)


def test_signal_trades_next_bar_close_not_same_bar():
    """t 일 종가에 낸 신호는 t+1 일 종가에 거래 -> t+1 일의 가격 변화는 못 먹고 t+2 일부터 먹는다."""
    idx = pd.date_range("2020-01-01", periods=8)
    close = pd.Series([100, 100, 100, 150, 150, 300, 300, 300.0], index=idx)       # 3일(+50%), 5일(+100%)
    sig = pd.Series([0, 0, 1, 1, 1, 1, 1, 1.0], index=idx)                         # 2일 종가에 매수 신호
    r = run(sig, close, start=idx[1])["ret"]
    assert r.loc[idx[3]] == pytest.approx(-bc.SPOT_COST, rel=5e-3)                           # 3일 종가에 사는 날: 3일 +50% 는 못 먹는다 (비용만)
    assert r.loc[idx[4]] == pytest.approx(0.0)
    assert r.loc[idx[5]] == pytest.approx(1.0, rel=1e-4)                                     # 5일의 +100% 는 먹는다


def test_no_trade_when_target_unchanged_and_cost_only_on_change():
    idx = pd.date_range("2020-01-01", periods=30)
    close = pd.Series(100.0, index=idx)
    sig = pd.Series(1.0, index=idx)
    s = run(sig, close, start=idx[1])
    assert s["cost"].sum() == pytest.approx(bc.SPOT_COST, rel=5e-3)
    assert s["turn"].sum() == pytest.approx(1.0, rel=5e-3)


def test_perp_cost_is_lower_than_spot_and_funding_sign():
    idx = pd.date_range("2020-01-01", periods=12)
    close = pd.Series(100.0, index=idx)
    f = pd.Series(0.001, index=idx)                                                # 하루 0.1%: 롱이 낸다
    long_ = run(pd.Series(1.0, index=idx), close, perp=True, funding=f, start=idx[1])["ret"].dropna()
    short = run(pd.Series(-1.0, index=idx), close, perp=True, funding=f, start=idx[1])["ret"].dropna()
    assert long_.iloc[0] == pytest.approx(-bc.PERP_COST, rel=5e-3)
    assert (long_.iloc[1:] < 0).all() and (short.iloc[1:] > 0).all()
    assert short.iloc[1] == pytest.approx(0.001, rel=1e-3)


def test_long_2x_liquidated_when_low_breaks_half_but_1x_survives():
    idx = pd.date_range("2020-01-01", periods=10)
    close = pd.Series(100.0, index=idx)
    low = close.copy()
    low.iloc[5] = 40.0                                                             # 그날 장중 -60%
    sig = pd.Series(1.0, index=idx)
    s2 = run(sig * 2, close, perp=True, lev=2, low=low, start=idx[1])
    assert s2["liq"].sum() == 1 and s2["ruined"]
    s1 = run(sig, close, perp=True, lev=1, low=low, start=idx[1])
    assert s1["liq"].sum() == 0 and not s1["ruined"]


def test_short_liquidated_by_high_not_low():
    idx = pd.date_range("2020-01-01", periods=10)
    close = pd.Series(100.0, index=idx)
    high = close.copy()
    high.iloc[5] = 160.0                                                           # 장중 +60%: 2배 숏은 청산 (한계 +49.5%)
    low = close.copy()
    low.iloc[5] = 10.0                                                             # 낮은 쪽은 숏에게 이익일 뿐
    s = run(pd.Series(-2.0, index=idx), close, perp=True, lev=2, high=high, low=low, start=idx[1])
    assert s["liq"].sum() == 1
    s1 = run(pd.Series(-1.0, index=idx), close, perp=True, lev=1, high=high, low=low, start=idx[1])
    assert s1["liq"].sum() == 0


def test_liquidation_threshold_just_inside_and_outside():
    idx = pd.date_range("2020-01-01", periods=6)
    close = pd.Series(100.0, index=idx)
    for low_px, expect in ((51.0, 0), (49.0, 1)):                                  # 한계 = 100 x (1 - 0.5 + 0.005) = 50.5 근처
        low = close.copy()
        low.iloc[3] = low_px
        s = run(pd.Series(2.0, index=idx), close, perp=True, lev=2, low=low, start=idx[1])
        assert s["liq"].sum() == expect


def test_carry_is_delta_neutral_and_earns_funding():
    idx = pd.date_range("2020-01-01", periods=40)
    rng = np.random.default_rng(1)
    px = pd.Series(100 * np.cumprod(1 + rng.normal(0, 0.02, 40)), index=idx)
    close = pd.DataFrame({"spot": px, "perp": px})
    t = pd.DataFrame({"spot": 0.5, "perp": -0.5}, index=idx)
    fund = pd.DataFrame({"spot": 0.0, "perp": 0.0003}, index=idx)
    trig = bc.change_trigger(t) | bc.month_end_flags(idx)
    s = bc.simulate(t, trig, close, close, close, [False, True], lev=1, funding=fund, start=idx[1])
    r = s["ret"].dropna().iloc[1:]
    assert r.mean() == pytest.approx(0.5 * 0.0003, abs=2e-4)                       # 가격 변동은 상쇄, 펀딩만 남는다
    assert r.std() < 0.01


def test_delisted_asset_is_closed_at_last_price():
    idx = pd.date_range("2020-01-01", periods=10)
    close = pd.DataFrame({"A": [100.0] * 5 + [np.nan] * 5, "B": 100.0}, index=idx)
    t = pd.DataFrame({"A": 0.5, "B": 0.5}, index=idx)
    s = bc.simulate(t, bc.change_trigger(t), close, close, close, [False, False], start=idx[1])
    assert np.isfinite(s["ret"].dropna()).all()
    assert s["expo"].iloc[-1] == pytest.approx(0.5, abs=0.01)                      # A 는 정리됨, B 만 남음


def test_ruin_stops_trading():
    idx = pd.date_range("2020-01-01", periods=10)
    close = pd.Series(100.0, index=idx)
    low = close.copy()
    low.iloc[4] = 1.0
    s = run(pd.Series(2.0, index=idx), close, perp=True, lev=2, low=low, start=idx[1])
    r = s["ret"].dropna()
    assert r.loc[idx[4]] == pytest.approx(-1.0, abs=1e-4) and (r.loc[idx[5]:] == 0).all()


# ---------------------------------------------------------------- 점 시점 종목 범위

def test_top_n_uses_only_data_up_to_date():
    idx = pd.date_range("2020-01-01", periods=200)
    qv = pd.DataFrame({"AAA": 100.0, "BBB": 50.0, "CCC": 10.0}, index=idx)
    qv.loc[idx[150]:, "CCC"] = 1e9                                                 # 150일 이후 CCC 거래대금 폭증
    close = pd.DataFrame(1.0, index=idx, columns=qv.columns)
    avg = bc.trailing_volume(qv)
    assert bc.top_n(avg, close, idx[149], 2) == ["AAA", "BBB"]                      # 폭증 전 날짜에는 CCC 가 없다
    assert bc.top_n(avg, close, idx[199], 1) == ["CCC"]


def test_top_n_requires_price_and_enough_history():
    idx = pd.date_range("2020-01-01", periods=120)
    qv = pd.DataFrame({"OLD": 10.0, "NEW": 1e6}, index=idx)
    qv.loc[idx[:100], "NEW"] = np.nan                                              # 100일 이후 상장
    close = pd.DataFrame({"OLD": 1.0, "NEW": np.where(np.arange(120) >= 100, 1.0, np.nan)}, index=idx)
    avg = bc.trailing_volume(qv)
    assert bc.top_n(avg, close, idx[110], 2) == ["OLD"]                            # 10일치뿐인 NEW 는 제외 (최소 60일)


def test_delisted_coin_stays_in_past_universe():
    idx = pd.date_range("2020-01-01", periods=300)
    qv = pd.DataFrame({"DEAD": 1000.0, "LIVE": 10.0}, index=idx)
    qv.loc[idx[200]:, "DEAD"] = np.nan
    close = pd.DataFrame({"DEAD": np.where(np.arange(300) < 200, 1.0, np.nan), "LIVE": 1.0}, index=idx)
    avg = bc.trailing_volume(qv)
    assert bc.top_n(avg, close, idx[150], 1) == ["DEAD"]                           # 그때는 상위, 나중에 사라졌어도 그 날짜 기준으로 포함


# ---------------------------------------------------------------- 신호: 미래 자료 없음

@pytest.mark.parametrize("name", sorted(cs.TA_SPECS))
def test_ta_signals_have_no_lookahead(name):
    df = make_ohlcv(700, seed=3)
    fn = cs.TA_SPECS[name][0]
    full = fn(df)
    for cut in (260, 400, 555):
        part = fn(df.iloc[:cut])
        assert part.iloc[-1] == full.iloc[cut - 1], f"{name} @ {cut}"
        assert (part.iloc[-60:].to_numpy() == full.iloc[cut - 60:cut].to_numpy()).all()


def test_core_signals_have_no_lookahead():
    df = make_ohlcv(600, seed=4)
    for fn in (lambda d: cs.sig_ma(d, 50), lambda d: cs.sig_tsmom(d, 90), lambda d: cs.sig_donchian(d, 55, short=True),
               cs.sig_short_breakdown, lambda d: bc.risk_switch_dd(d["close"]), lambda d: bc.risk_switch_vol(d["close"]),
               lambda d: bc.vol_target_weight(d["close"])):
        full = fn(df)
        assert fn(df.iloc[:450]).iloc[-1] == pytest.approx(full.iloc[449])


def test_signals_do_not_react_to_future_shock():
    df = make_ohlcv(500, seed=5)
    shocked = df.copy()
    shocked.iloc[400:, :4] *= 10                                                   # 400일 이후 가격만 바꾼다
    for name, (fn, _, _) in cs.TA_SPECS.items():
        a, b = fn(df), fn(shocked)
        assert (a.iloc[:399].to_numpy() == b.iloc[:399].to_numpy()).all(), name


def test_pivot_needs_k_days_of_confirmation():
    df = make_ohlcv(120, seed=6)
    ph, pl = cs.pivots(df, 5)
    assert all(p >= 5 and p <= len(df) - 6 for p in ph + pl)
    sig = cs.sig_support_resistance(df)
    assert len(sig) == len(df)


def test_machine_flips_and_exits():
    t, f = np.array([1, 0, 0, 0, 0, 0], bool), np.zeros(6, bool)
    pos = cs.machine(t, np.array([0, 0, 1, 0, 0, 0], bool), np.array([0, 0, 1, 0, 0, 0], bool), np.array([0, 0, 0, 0, 1, 0], bool))
    assert pos.tolist() == [1, 1, -1, -1, 0, 0]
    assert cs.machine(f, f, f, f).sum() == 0


def test_event_hold_expires_and_flips():
    pos = cs.event_hold([0, 1, 0, 0, 0, 0, -1, 0, 0, 0], 3)
    assert pos.tolist() == [0, 1, 1, 1, 0, 0, -1, -1, -1, 0]


def test_heikin_ashi_and_psar_basic():
    df = make_ohlcv(200, seed=7)
    ho, hc = cs.heikin_ashi(df)
    assert hc.iloc[5] == pytest.approx((df.iloc[5][["open", "high", "low", "close"]].sum()) / 4)
    assert set(cs.psar_trend(df).unique()) <= {-1.0, 1.0}


def test_candle_engulfing_detected():
    df = make_ohlcv(30, seed=8)
    df.iloc[20] = [105, 106, 99, 100, 10]                                          # 음봉
    df.iloc[21] = [99, 110, 98, 108, 10]                                           # 양봉이 음봉 몸통을 감쌈
    assert cs.candle_events(df, "engulf")[21] == 1


def test_rsi_bounds():
    r = cs.rsi(make_ohlcv(300, seed=9)["close"]).dropna()
    assert (r >= 0).all() and (r <= 100).all()


# ---------------------------------------------------------------- 큰 하락 모델

def test_drop_model_ignores_prices_after_the_test_year():
    df = make_ohlcv(1900, seed=10, start="2014-01-01", vol=0.05)
    c = df["close"]
    p1, thr1, _ = bc.drop_walk_forward(c, first_year=2018, last_year=2019)
    c2 = c.copy()
    c2[c2.index >= "2020-01-01"] *= 0.01                                           # 2020년 이후 가격을 망가뜨려도
    p2, thr2, _ = bc.drop_walk_forward(c2, first_year=2018, last_year=2019)
    both = p1.dropna().index.intersection(p2.dropna().index)
    assert len(both) > 300
    assert np.allclose(p1[both], p2[both])                                         # 2018~2019 확률은 그대로
    assert np.allclose(thr1[both], thr2[both])


def test_drop_labels_look_forward_only_for_labels_not_features():
    c = make_ohlcv(100, seed=11)["close"]
    y = bc.drop_labels(c, 28, -0.2)
    assert y.iloc[-28:].isna().all()
    f = bc.drop_features(c)
    c3 = c.copy()
    c3.iloc[60:] *= 3
    f3 = bc.drop_features(c3)
    assert np.allclose(f.iloc[:60].fillna(0).to_numpy(), f3.iloc[:60].fillna(0).to_numpy())


# ---------------------------------------------------------------- 지표·세금·보정

def test_splice_btc_perp_keeps_returns():
    idx = pd.date_range("2019-08-01", periods=60)
    btc = make_ohlcv(60, seed=12, start="2019-08-01")
    perp = btc.iloc[30:].copy()
    perp[["open", "high", "low", "close"]] *= 1.02                                 # 선물은 2% 비싸다 (수익률은 같다)
    c, h, l = bc.splice_btc_perp(btc, perp)
    assert c.pct_change().iloc[1:].to_numpy() == pytest.approx(btc["close"].pct_change().iloc[1:].to_numpy(), abs=1e-9)
    assert (h >= l).all()


def test_btc_funding_assumed_before_real_and_real_after():
    idx = pd.date_range("2019-08-01", "2019-10-30")
    real = pd.Series(0.0005, index=pd.date_range("2019-09-10", "2019-10-30"))
    f = bc.btc_funding(idx, real)
    assert f.loc["2019-08-15"] == bc.ASSUMED_FUNDING and f.loc["2019-10-01"] == 0.0005


def test_tax_after_matches_simple_rule():
    after, final = bc.tax_after(pd.Series({2020: 0.5, 2021: -0.2}))
    gain = 100_000_000 * 0.5
    tax = 0.22 * (gain - 2_500_000)
    assert after[2020] == pytest.approx((gain - tax) / 100_000_000)
    assert after[2021] == pytest.approx(-0.2)                                       # 손실이면 세금 없음
    assert final == pytest.approx((100_000_000 + gain - tax) * 0.8)
    assert bc.tax_deferred(1.0, 5) < 1.0


def test_tax_after_survives_total_loss():
    after, final = bc.tax_after(pd.Series({2020: -1.0, 2021: 0.5}))
    assert final == 0 and after[2021] == 0


def test_window_stats_basic():
    idx = pd.date_range("2020-01-01", periods=730)
    r = pd.Series(0.001, index=idx)
    sim = {"ret": r, "cost": r * 0, "turn": r * 0 + 0.01, "liq": r * 0, "opens": r * 0, "expo": r * 0 + 1}
    w = bc.window_stats(sim, bench=r)
    assert w["연수익_비용후"] == pytest.approx(1.001 ** 365 - 1)
    assert w["최대낙폭"] == 0 and w["연회전율"] == pytest.approx(0.01 * 365 / 2, rel=0.01)
    assert w["BTC대비_연수익차"] == pytest.approx(0)
    assert bc.window_stats(sim, pd.Timestamp("2022-01-01")) is None


def test_deflated_sharpe_drops_with_more_trials():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.002, 0.03, 1500))
    v = 0.0004
    a, b = bc.deflated_sharpe(r, 5, v), bc.deflated_sharpe(r, 500, v)
    assert 0 <= b < a <= 1


def test_multiple_comparison_noise_is_not_significant():
    rng = np.random.default_rng(1)
    T, K = 800, 30
    R = pd.DataFrame(rng.normal(0.0005, 0.03, (T, K)), columns=[f"s{i}" for i in range(K)])
    bench = pd.Series(rng.normal(0.0005, 0.03, T))
    out = bc.multiple_comparison(R, bench, n_boot=200)
    assert (out["p_보정"] >= out["p_단일"] - 1e-9).all()
    assert out["p_보정"].min() > 0.05                                               # 순수 잡음에서 최고를 골라도 보정 후 유의하지 않다


def test_multiple_comparison_detects_true_edge():
    rng = np.random.default_rng(2)
    T = 1500
    bench = pd.Series(rng.normal(0.0, 0.03, T))
    R = pd.DataFrame({"edge": bench + 0.004 + rng.normal(0, 0.003, T), "noise": rng.normal(0, 0.03, T)})
    out = bc.multiple_comparison(R, bench, n_boot=200)
    assert out.loc["edge", "p_보정"] < 0.05 and out.loc["edge", "p_보정"] < out.loc["noise", "p_보정"]


def test_stationary_bootstrap_indices_in_range():
    idx = bc.stationary_bootstrap_idx(100, 50)
    assert idx.shape == (50, 100) and idx.min() >= 0 and idx.max() < 100


# ---------------------------------------------------------------- 변형 목록·자료

def test_variant_list_is_fixed_and_complete():
    V = bc.variants()
    names = [v.name for v in V]
    assert len(names) == len(set(names)) and len(V) >= 100
    assert {v.lev for v in V} == {1, 2}
    for need in ("BH_BTC", "MA50", "MA100", "MA200", "TSMOM365", "DON55", "VOLTARGET", "EW10_M", "XSMOM90", "DROP_B0", "CARRY_BTC_1x", "XS90_LS_2x",
                 "TLS_MA200_1x", "SHORT_BREAK_1x", "RS_DD_LS_1x", "RSI_MR_L", "ICHIMOKU_LS_2x", "VOTE_LS_1x", "DOUBLE_TB_L", "HEAD_SHOULDERS_LS_1x"):
        assert need in names
    assert all(v.start >= bc.START_PERP_MULTI for v in V if v.mode in ("perp", "multi_perp", "carry"))
    assert all(v.long_start is not None for v in V if v.mode == "perp")
    assert all(v.mode in ("spot", "multi_spot") for v in V if v.name.endswith("_L") or v.name in ("BH_BTC", "MA50"))


def test_ta_spec_names_covered_in_variants():
    names = {v.name for v in bc.variants()}
    for n, (_, has_l, has_ls) in cs.TA_SPECS.items():
        assert (n + "_L" in names) == has_l
        assert (n + "_LS_1x" in names) == has_ls and (n + "_LS_2x" in names) == has_ls


def test_universe_and_symbol_filters():
    cd.list_symbols = lambda market: ["BTCUSDT", "ETHUSDT", "BTCUPUSDT", "ETHDOWNUSDT", "USDCUSDT", "JUPUSDT", "BTCBUSD", "PAXGUSDT", "BTCUSDT_230929", "WBTCUSDT", "DOGEUSDT"]
    got = cd.usdt_symbols("spot")
    assert got == ["BTCUSDT", "ETHUSDT", "JUPUSDT", "DOGEUSDT"]                     # 레버리지 토큰·스테이블·금·감싼 토큰·BUSD 마켓·분기물 제외, JUP 는 유지


def test_daily_funding_sums_three_settlements(tmp_path, monkeypatch):
    monkeypatch.setattr(cd, "CACHE", tmp_path)
    (tmp_path / "funding").mkdir()
    t0 = int(pd.Timestamp("2020-01-02").timestamp() * 1000)
    pd.DataFrame({"time": [t0 + 1, t0 + 8 * 3600_000 + 2, t0 + 16 * 3600_000 + 3], "rate": [0.0001, 0.0002, 0.0003]}).to_csv(tmp_path / "funding" / "X.csv", index=False)
    f = cd.daily_funding("X")
    assert f.loc["2020-01-02"] == pytest.approx(0.0006) and cd.daily_funding("none") is None


def test_results_file_if_present_is_consistent():
    p = ROOT / "research" / "results_crypto.json"
    if not p.exists():
        pytest.skip("결과 파일 없음")
    res = json.loads(p.read_text(encoding="utf-8"))
    assert res["메타"]["변형수"] == len(res["변형"]) == len(bc.variants())
    assert p.stat().st_size < 600_000                                               # 작은 결과 파일만 올린다
    bh = res["변형"]["BH_BTC"]["공통구간(2020~)"]
    assert bh["연수익_비용후"] > 0 and bh["최대낙폭"] < -0.5
    for v in res["변형"].values():
        assert "여러번시험보정" in v and v["공통구간(2020~)"]["일수"] > 2000
