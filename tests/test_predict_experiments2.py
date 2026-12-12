import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_experiments2 as p2  # noqa: E402


def frames(n=200, k=3, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2017-01-01", periods=n, freq="7D")
    close = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0.002, 0.03, (n, k)), axis=0), index=weeks, columns=list("ABC"))
    openp = close.shift(1) * 1.001
    vol = pd.DataFrame(rng.uniform(1e5, 2e5, (n, k)), index=weeks, columns=close.columns)
    spy = pd.Series(100 * np.cumprod(1 + rng.normal(0.002, 0.01, n)), index=weeks)
    sector = pd.Series({"A": "X", "B": "X", "C": "Y"})
    return close, openp, vol, spy, sector


def test_rsi_bounds_and_extremes():
    up = pd.DataFrame({"A": np.arange(1.0, 60)})
    assert p2.rsi(up).iloc[-1, 0] == 100
    down = pd.DataFrame({"A": np.arange(60.0, 1, -1)})
    assert p2.rsi(down).iloc[-1, 0] < 1


def test_features2_do_not_look_ahead():
    close, openp, vol, spy, sector = frames()
    f1, _ = p2.make_features2(close, openp, vol, spy, sector)
    c2, o2 = close.copy(), openp.copy()
    c2.iloc[150:] *= 3
    o2.iloc[150:] *= 3
    f2, _ = p2.make_features2(c2, o2, vol, spy, sector)
    for k in ("beta", "ivol", "max4", "gap", "low52", "ltr", "rsi", "ma_x", "boll", "smom", "mom_rel"):
        pd.testing.assert_frame_equal(f1[k].iloc[:150], f2[k].iloc[:150])


def test_sector_momentum_is_sector_mean():
    close, openp, vol, spy, sector = frames()
    f, _ = p2.make_features2(close, openp, vol, spy, sector)
    t = 120
    assert np.isclose(f["smom"].iloc[t]["A"], (f["mom"].iloc[t]["A"] + f["mom"].iloc[t]["B"]) / 2)
    assert np.isclose(f["smom"].iloc[t]["C"], f["mom"].iloc[t]["C"])


def test_forward_targets_and_tail():
    weeks = pd.date_range("2020-01-05", periods=8, freq="7D")
    close = pd.DataFrame({"A": [100, 100, 85, 100, 100, 100, 100, 100.0], "B": 100.0}, index=weeks)
    spy = pd.Series(100.0, index=weeks)
    t = p2.forward_targets(close, spy, pd.Series({"A": "X", "B": "X"}))
    assert t["tail4"]["A"].iloc[0] == 1 and t["tail4"]["B"].iloc[0] == 0
    assert np.isnan(t["tail4"]["A"].iloc[-1])                      # no full window yet
    assert np.isclose(t["sec1"]["A"].iloc[1], -0.075)              # -15% vs sector mean of (-15%, 0%)
    assert np.isclose(t["xs1"]["A"].iloc[1], -0.075)


def test_calendar_columns():
    cal = p2.calendar_columns(pd.DatetimeIndex(["2021-01-24", "2021-01-31", "2021-02-14", "2021-02-28"]))
    assert list(cal["tom"]) == [1.0, 0.0, 0.0, 0.0]                 # Fridays: Jan 29 yes, Feb 5 / Feb 19 / Mar 5 no
    assert cal.loc["2021-02-14", "m2"] == 1.0 and cal.loc["2021-02-14", "month"] == 2


def test_earnings_features_use_only_past_events():
    weeks = pd.to_datetime(["2021-01-03", "2021-01-10", "2021-01-17", "2021-01-24"])
    df = pd.DataFrame({"week": weeks, "ticker": "A"})
    ev = pd.DataFrame({"ticker": ["A"], "evweek": [pd.Timestamp("2021-01-17")], "surprise": [10.0], "react": [5.0]})
    f = p2.earnings_features(df, ev)
    assert list(f["earn_now"]) == [0, 0, 1, 0]
    assert list(f["earn_next"]) == [0, 1, 0, 0]
    assert list(f["last_surp"]) == [0, 0, 10.0, 10.0]               # nothing known before the event
    assert list(f["wks_since"]) == [14, 14, 0, 1]


def test_rank_ic_and_spread():
    weeks = np.repeat(pd.date_range("2022-01-02", periods=5, freq="7D"), 10)
    x = np.tile(np.arange(10.0), 5)
    d = pd.DataFrame({"week": weeks, "s": x, "y": x * 2.0, "z": -x})
    assert np.allclose(p2.weekly_rank_ic(d, "s", "y"), 1.0)
    assert np.allclose(p2.weekly_rank_ic(d, "s", "z"), -1.0)
    sp = p2.quintile_spread(d, "s", "y")
    assert np.allclose(sp, (8.5 * 2) - (0.5 * 2))                   # top 2 (8,9) vs bottom 2 (0,1)


def test_series_stats_uses_nonoverlapping_weeks():
    s = pd.Series(np.arange(40.0))
    st = p2.series_stats(s, 4)
    assert st["주 수"] == 10 and np.isclose(st["평균"], np.arange(0, 40, 4).mean())
    assert p2.series_stats(pd.Series([1.0, 2.0]), 1) is None


def test_auc_and_choose_coverage_and_ci():
    assert p2.auc(np.array([0.1, 0.2, 0.8, 0.9]), np.array([0.0, 0.0, 1.0, 1.0])) == 1.0
    rows = [{"커버리지(검증)": 0.5, "검증 적중": 0.52, "검증 기준선 적중": 0.51},
            {"커버리지(검증)": 0.1, "검증 적중": 0.56, "검증 기준선 적중": 0.50}]
    assert p2.choose_coverage(rows) == 0.1
    assert p2.choose_coverage([{"커버리지(검증)": 0.5, "검증 적중": 0.505, "검증 기준선 적중": 0.5}]) is None
    wk = np.repeat(np.arange(30), 4)
    lo, hi = p2.week_ci(wk, np.ones(120), np.zeros(120))
    assert lo == hi == 1.0


def test_compare_gbm_has_no_skill_on_noise_and_logit_on_signal():
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(3)
    n = 6000
    d = pd.DataFrame({"week": np.repeat(pd.date_range("2018-01-07", periods=60, freq="7D"), n // 60),
                      "f": rng.normal(size=n), "small": 0.0, "large": 0.0})
    d["yn"] = rng.normal(size=n)
    d["ys"] = d["f"] * 2 + rng.normal(size=n)
    tr, te = d.iloc[:3000], d.iloc[3000:]
    noise = p2.compare(tr, te, "yn", ["f"], "logit", 1, "noise")
    sig = p2.compare(tr, te, "ys", ["f"], "gbm", 1, "signal")
    assert noise["Brier 구간"][0] < 0.002 and noise["Brier 구간"][1] > -0.002
    assert sig["Brier 차이"] < -0.05 and sig["AUC"] > 0.8
