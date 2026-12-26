"""research/drop_plus_failure_risk.py 의 순수 함수 시험 (자료 창고 없이 돈다)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import drop_plus_failure_risk as d  # noqa: E402


def test_brier_and_logloss_perfect():
    y = np.array([0.0, 1.0, 1.0, 0.0])
    assert d.brier(y, y) == 0.0
    assert d.logloss(np.array([0.5] * 4), y) > 0.69


def test_tail_flag_marks_future_drop_and_unknown_end():
    s = pd.Series([100, 100, 70, 100, 100, 100.0], index=pd.date_range("2020-01-05", periods=6, freq="7D"))
    f = d.tail_flag(s, 2, -0.20)
    assert f.iloc[0] == 1.0          # 2주 안에 70 까지 떨어짐
    assert f.iloc[3] == 0.0
    assert np.isnan(f.iloc[-1])      # 결과가 아직 모름


def test_calibration_slope_recovers_identity():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.6, 40000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    a, b = d.calibration_slope(p, y)
    assert abs(a) < 0.1 and abs(b - 1) < 0.1


def test_calibration_slope_detects_overconfidence():
    rng = np.random.default_rng(1)
    true = rng.uniform(0.2, 0.4, 40000)
    y = (rng.uniform(size=true.size) < true).astype(float)
    wide = d.sigmoid(2.5 * d.logit(true) - 0.5)          # 일부러 극단적으로 만든 확률
    assert d.calibration_slope(wide, y)[1] < 0.6


def test_month_risk_rank_and_bands():
    t = np.array(["a"] * 6 + ["b"] * 2)
    score = np.array([6, 5, 4, 3, 2, 1, 9, 1.0])
    ok = np.array([True] * 5 + [False, True, True])
    r = d.month_risk_rank(t, score, ok)
    assert r[0] == 0.0 and r[4] > r[0] and np.isnan(r[5])
    assert r[6] == 0.0 and r[7] == 0.5
    band = d.band_of(np.nan_to_num(r, nan=2.0), ok, np.array([False] * 7 + [True]))
    assert band[0] == "상위 1%" and band[5] == "점수 없음" and band[7] == "이미 파산 신청"


def test_paired_week_test_detects_real_gain():
    rng = np.random.default_rng(2)
    week = np.repeat(np.arange(300), 20)
    a = rng.uniform(0.1, 0.3, week.size)
    t = d.paired_week_test(week, a, a - 0.01, block=4, B=500)
    assert t["개선"] > 0.009 and t["p"] < 0.01
    t0 = d.paired_week_test(week, a, a + rng.normal(0, 0.05, week.size), block=4, B=500)
    assert t0["p"] > 0.01


def test_shuffle_keeps_month_composition():
    F = pd.DataFrame({"t": pd.to_datetime(["2020-01-31"] * 4 + ["2020-02-29"] * 3), "fr": [1.0, 2, 3, 4, 5, 6, 7], "fr_na": 0.0, "fr_bk": 0.0,
                      "b1": 0.0, "b5": 0.0, "b10": 0.0})
    S = d.shuffle_fr(F, None, np.random.default_rng(0))
    assert sorted(S["fr"][:4]) == [1, 2, 3, 4] and sorted(S["fr"][4:]) == [5, 6, 7]


def test_halving_p_values_holm_monotone():
    ps = d.pm.holm([0.01, 0.04, 0.03])
    assert ps[0] <= ps[2] <= ps[1] + 1e-12 or ps[0] <= min(ps[1:])
