import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import vol_targeting as vt  # noqa: E402


def weekly_ret(n=200, seed=0, vol=0.02):
    idx = pd.date_range("2010-01-08", periods=n, freq="7D")
    return pd.Series(np.random.default_rng(seed).normal(0.002, vol, n), index=idx)


def test_weight_caps_and_direction():
    sig = pd.Series([0.01, 0.02, 0.05, np.nan])
    w = vt.vt_weight(sig, 0.12, 1.0)
    assert w.iloc[0] == 1.0                                  # 변동성이 낮으면 상한(100%)까지
    assert w.iloc[1] > w.iloc[2]                             # 변동성이 크면 덜 든다
    assert np.isnan(w.iloc[3])
    w15 = vt.vt_weight(sig, 0.12, 1.5)
    assert w15.iloc[0] == 1.5 and abs(w15.iloc[1] - 0.12 / (0.02 * np.sqrt(52))) < 1e-12


def test_blend_matches_price_ranges_and_has_no_lookahead():
    r = weekly_ret(150)
    b = vt.blend_sigma(r)
    r2 = r.copy()
    r2.iloc[100:] = r2.iloc[100:] * 5.0                      # 100번째 이후를 바꿔도 앞쪽 값은 같아야 한다
    b2 = vt.blend_sigma(r2)
    assert np.allclose(b.iloc[:100].dropna(), b2.iloc[:100].dropna())
    assert b.iloc[:39].isna().all()                           # 최소 40주 필요
    assert b2.iloc[-1] > b.iloc[-1]


def test_exposure_is_applied_to_next_week_only():
    w = pd.Series([0.1, 0.5, 0.9, 0.3])
    e = vt.shift_exposure(w)
    assert np.isnan(e.iloc[0]) and list(e.iloc[1:]) == [0.1, 0.5, 0.9]
    assert list(vt.shift_exposure(w, 1).iloc[2:]) == [0.1, 0.5]


def test_simulate_buy_and_hold_and_cash_and_cost():
    ret = np.array([0.01, -0.02, 0.03])
    cash = np.array([0.001, 0.001, 0.001])
    net, turn = vt.simulate(ret, cash, np.ones(3), 10)
    assert np.allclose(net, ret) and turn.sum() == 0
    net0, _ = vt.simulate(ret, cash, np.zeros(3), 10)
    assert np.allclose(net0, cash)
    e = np.array([1.0, 0.0, 1.0])
    net, turn = vt.simulate(ret, cash, e, 10)                # 비중이 1 -> 0 -> 1: 두 번 거래, 한쪽 10bp
    assert np.allclose(turn, [0, 1, 1])
    assert np.allclose(net, np.array([0.01, 0.001, 0.03]) - np.array([0, 0.001, 0.001]))


def test_leverage_pays_borrow_spread():
    ret = np.array([0.02, 0.02])
    cash = np.array([0.001, 0.001])
    net, _ = vt.simulate(ret, cash, np.array([1.5, 1.5]), 0)
    expect = 0.001 + 1.5 * (0.02 - 0.001) - 0.5 * vt.BORROW_SPREAD / 52
    assert np.allclose(net, expect)


def test_basket_cost_scales_with_exposure():
    ret = np.zeros(2)
    cash = np.zeros(2)
    net, _ = vt.simulate(ret, cash, np.array([1.0, 0.5]), 0, basket_turn=np.array([0.1, 0.1]), basket_cost_bp=25)
    assert np.allclose(net, [-0.1 * 25 / 1e4, -0.5 * 0.1 * 25 / 1e4])


def test_drawdown_and_recovery():
    net = np.array([0.1, -0.5, 0.5, 0.5])                    # 1.1 -> 0.55 -> 0.825 -> 1.2375
    mdd, rec, longest, trough = vt.drawdown_stats(net)
    assert abs(mdd + 0.5) < 1e-12 and rec == 2 and trough == 2 and longest == 2
    assert abs(vt.max_drawdown(net) + 0.5) < 1e-12
    mdd2, rec2, _, _ = vt.drawdown_stats(np.array([0.1, -0.5, 0.1]))
    assert rec2 is None


def test_ma_weight_uses_only_past_and_current_close():
    r = weekly_ret(80, seed=3)
    w = vt.ma_weight(r)
    assert w.iloc[:39].isna().all() and set(w.dropna().unique()) <= {0.0, 1.0}
    r2 = r.copy()
    r2.iloc[60:] = -0.05
    assert np.allclose(w.iloc[:60].dropna(), vt.ma_weight(r2).iloc[:60].dropna())


def test_vol_target_lowers_exposure_after_a_volatility_spike():
    calm = np.full(100, 0.002)
    wild = np.tile([0.08, -0.07], 30)
    r = pd.Series(np.r_[calm + np.random.default_rng(1).normal(0, 0.004, 100), wild], index=pd.date_range("2010-01-08", periods=160, freq="7D"))
    w = vt.vt_weight(vt.blend_sigma(r), 0.12, 1.0)
    assert w.iloc[90] == 1.0 and w.iloc[-1] < 0.35


def test_friday_labels_and_weekly_compound():
    d = pd.DatetimeIndex(["2020-01-06", "2020-01-07", "2020-01-10", "2020-01-13"])
    assert list(vt.friday_label(d)) == [pd.Timestamp("2020-01-10")] * 3 + [pd.Timestamp("2020-01-17")]
    s = pd.Series([0.01, 0.01, 0.01, 0.02], index=d)
    wk = vt.weekly_compound(s)
    assert abs(wk.iloc[0] - (1.01 ** 3 - 1)) < 1e-12 and abs(wk.iloc[1] - 0.02) < 1e-12


def test_holm_and_boot_tests_detect_a_real_edge():
    rng = np.random.default_rng(0)
    n = 400
    cash = np.zeros(n)
    base = rng.normal(0.001, 0.02, n)
    better = base * 0.5                                       # 같은 방향, 위험 반
    idx = vt.stationary(n, 300, 1)
    t = vt.boot_tests(better, base, cash, idx)
    assert t["mdd_improvement"] > 0 and t["p_mdd"] < 0.2
    same = vt.boot_tests(base, base, cash, idx)
    assert same["p_sharpe"] > 0.3
    assert list(np.round(vt.holm_dict({"a": 0.01, "b": 0.04}), 6)) == [0.02, 0.04]


def test_placebo_keeps_distribution_and_destroys_timing():
    rng = np.random.default_rng(0)
    n = 300
    ret = rng.normal(0.002, 0.02, n)
    e = np.where(ret > 0, 1.0, 0.2)               # 반칙 비중: 같은 주의 수익을 미리 안다
    cash = np.zeros(n)
    real, _ = vt.simulate(ret, cash, e, 0)
    ps, _, _ = vt.placebo(ret, cash, e, 0, None, 0.0, draws=200, block=13, seed=2)
    assert vt.sharpe(real, cash) > np.quantile(ps, 0.95)


def test_basket_returns_equal_weight_and_membership_known_at_decision():
    weeks = pd.date_range("2020-01-05", periods=5, freq="7D")
    cff = pd.DataFrame({"a": [100, 110, 121, 121, 121.0], "b": [100, 90, 90, 90, 90.0], "c": [100, 100, 100, 100, 100.0]}, index=weeks)
    tm = pd.DataFrame(True, index=weeks, columns=cff.columns)
    el = pd.DataFrame(True, index=weeks, columns=cff.columns)
    C = {"cff": cff, "tmask": tm, "elig": el}
    df = vt.basket_returns(C, min_names=1)
    # 첫 행: 주0 비중 1/3씩, 주1 수익 = (0.10 - 0.10 + 0) / 3 = 0
    assert abs(df["ret"].iloc[0]) < 1e-12
    assert df.index[0] == weeks[1] + pd.Timedelta(days=5)
    assert abs(df["ret"].iloc[1] - (0.10 + 0.0 + 0.0) / 3) < 1e-12
    assert (df["bturn"] >= 0).all()
