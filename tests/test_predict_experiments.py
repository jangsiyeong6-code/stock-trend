import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_experiments as px  # noqa: E402


def frames(n=80):
    weeks = pd.date_range("2017-01-01", periods=n, freq="7D")
    close = pd.DataFrame({"A": np.linspace(10, 20, n), "B": np.linspace(20, 10, n)}, index=weeks)
    vol = pd.DataFrame(1000.0, index=weeks, columns=["A", "B"])
    spy = pd.Series(np.linspace(100, 120, n), index=weeks)
    return close, vol, spy


def test_features_use_only_past_data():
    close, vol, spy = frames()
    f1, _ = px.make_features(close, vol, spy)
    close2 = close.copy()
    close2.iloc[70:] *= 5            # change the future only
    f2, _ = px.make_features(close2, vol, spy)
    for k in ("mom", "high52", "move", "lvol"):
        pd.testing.assert_series_equal(f1[k].iloc[:70]["A"], f2[k].iloc[:70]["A"])


def test_momentum_skips_last_four_weeks_and_high52():
    close, vol, spy = frames()
    f, _ = px.make_features(close, vol, spy)
    t = 60
    assert np.isclose(f["mom"].iloc[t]["A"], close["A"].iloc[t - 4] / close["A"].iloc[t - 52] - 1)
    assert f["high52"].iloc[t]["A"] == 0          # rising series sits at its high
    assert f["high52"].iloc[t]["B"] < 0


def test_forward_excess_is_vs_spy():
    close, vol, spy = frames()
    ex = px.forward_excess(close, spy, 4)
    t = 10
    want = (close["A"].iloc[t + 4] / close["A"].iloc[t] - 1) - (spy.iloc[t + 4] / spy.iloc[t] - 1)
    assert np.isclose(ex["A"].iloc[t], want)
    assert ex["A"].iloc[-1:].isna().all()


def test_logit_learns_signal_and_beats_base_rate():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(4000, 1))
    y = (rng.random(4000) < 1 / (1 + np.exp(-2 * X[:, 0]))).astype(float)
    m = px.fit_logit(X[:3000], y[:3000])
    p = px.predict_logit(m, X[3000:])
    base = np.full(1000, y[:3000].mean())
    assert px.score(p, y[3000:])["brier"] < px.score(base, y[3000:], base_pick=True)["brier"]


def test_logit_noise_stays_near_base_rate():
    rng = np.random.default_rng(1)
    X, y = rng.normal(size=(3000, 3)), (rng.random(3000) < 0.5).astype(float)
    p = px.predict_logit(px.fit_logit(X, y), X)
    assert np.abs(p - 0.5).max() < 0.1


def test_train_excludes_outcomes_ending_after_split():
    weeks = pd.to_datetime(["2021-11-28", "2021-12-26", "2022-01-02"])
    df = pd.DataFrame({"week": weeks, "ex4": [0.1, 0.1, 0.1], "ex1": 0.1})
    train, test = px.split_xy(df, None, 4)
    assert list(train["week"]) == [weeks[0]]     # 12-26 + 4 weeks ends in 2022
    assert list(test["week"]) == [weeks[2]]


def test_score_and_calibration():
    p, beat = np.array([0.6, 0.4, 0.7]), np.array([1.0, 1.0, 1.0])
    s = px.score(p, beat)
    assert np.isclose(s["hit"], 2 / 3) and np.isclose(s["brier"], np.mean((1 - p) ** 2))
    cal = px.calibration(np.array([0.46, 0.46, 0.6]), np.array([1.0, 0.0, 1.0]))
    assert sum(r["건수"] for r in cal) == 3


def test_week_bootstrap_zero_when_model_equals_base():
    weeks = np.repeat(pd.date_range("2022-01-02", periods=20, freq="7D"), 5)
    p = np.full(100, 0.52)
    beat = (np.arange(100) % 2).astype(float)
    brier, hit = px.week_bootstrap(weeks, p, p, beat, n_boot=50)
    assert brier == (0.0, 0.0) and hit == (0.0, 0.0)
