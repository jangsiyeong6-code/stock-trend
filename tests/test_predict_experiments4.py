import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_experiments4 as p4  # noqa: E402


def test_future_targets_horizons_and_drop_threshold():
    weeks = pd.date_range("2018-01-07", periods=70, freq="7D")
    close = pd.DataFrame({"A": 100.0, "B": 100.0}, index=weeks)
    close.iloc[10, 0] = 65.0                                    # A: 10주째 -35% 한 번 찍고 회복
    close.iloc[11:, 0] = 100.0
    spy = pd.Series(100.0, index=weeks)
    t = p4.future_targets(close, spy)
    assert t["tail26"]["A"].iloc[0] == 1 and t["tail52"]["A"].iloc[0] == 1 and t["tail4"]["A"].iloc[0] == 0
    assert t["tail26"]["B"].iloc[0] == 0
    assert np.isnan(t["tail52"]["A"].iloc[-1]) and np.isnan(t["fret26"]["A"].iloc[-1])
    assert np.isclose(t["ex4"]["A"].iloc[6], -0.35)


def test_t_test_uses_cluster_count():
    clusters = np.repeat(np.arange(4), 25)                    # 군집 4개 (52주 시험 같은 경우)
    v = np.repeat([-1.0, -1.1, -0.9, -1.0], 25)
    m, se, g, p = p4.t_p_better(clusters, v)
    assert g == 4 and m < 0 and p < 0.05
    clusters30 = np.repeat(np.arange(30), 4)
    v2 = np.tile([0.1, -0.1, 0.1, -0.1], 30)
    assert p4.t_p_better(clusters30, v2)[3] == 0.5 or abs(p4.t_p_better(clusters30, v2)[3] - 0.5) < 0.2
    assert p4.t_p_better(np.zeros(5), np.ones(5))[3] == 0.5      # 군집 1개면 검정 불가


def test_period_stats_non_overlapping():
    s = pd.Series(np.arange(104.0))
    st = p4.period_stats(s, 52)
    assert st["독립 기간"] == 2
    st = p4.period_stats(s, 26)
    assert st["독립 기간"] == 4 and np.isclose(st["평균"], np.mean([0, 26, 52, 78]))
    assert p4.period_stats(pd.Series([1.0]), 4) is None


def test_rank_average_direction_and_no_fit():
    weeks = np.repeat(pd.date_range("2022-01-02", periods=3, freq="7D"), 5)
    d = pd.DataFrame({"week": weeks, "a": np.tile(np.arange(5.0), 3), "b": np.tile(np.arange(5.0), 3)})
    s = p4.rank_average(d, ["a", "b"], [+1, -1])               # 서로 정반대 신호는 평균 0.5
    assert np.allclose(s, 0.5)
    s2 = p4.rank_average(d, ["a", "b"], [+1, +1])
    assert s2.iloc[4] > s2.iloc[0]


def test_formula_matching_respects_outcome_horizon():
    # 사례 s 의 결과(s+h)가 target t 까지 끝나야 한다: ev.w <= t - h
    ev = {"v": np.array([0.05, 0.05, 0.05]), "w": np.array([10, 20, 28]), "tier": np.array([1, 1, 1]),
          "prev_same": np.array([False, False, False])}
    assert p4._match(ev, np.array([0.05]), np.array([30]), 2)[0].tolist() == [True, True, True]
    assert p4._match(ev, np.array([0.05]), np.array([30]), 4)[0].tolist() == [True, True, False]
    first26 = p4._match(ev, np.array([0.05]), np.array([30]), 26)
    assert first26[0].tolist() == [False, False, False]
    first10 = p4._match(ev, np.array([0.05]), np.array([30]), 10)
    assert first10[0].tolist() == [True, True, False]
    # 같은 방향·비슷한 크기만, 3% 미만은 제외
    ev2 = {"v": np.array([-0.05, 0.02, 0.05]), "w": np.array([1, 2, 3]), "tier": np.array([1, 1, 1]),
           "prev_same": np.array([False, False, False])}
    assert p4._match(ev2, np.array([0.05]), np.array([40]), 4)[0].tolist() == [False, False, True]


def test_evaluate_detects_signal_and_counts_clusters():
    rng = np.random.default_rng(0)
    n = 4000
    clusters = np.repeat(np.arange(40), n // 40)
    x = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-2 * x))).astype(float)
    p = 1 / (1 + np.exp(-2 * x))
    r = p4.evaluate(y, p, float(y.mean()), clusters, "t", 4, "beat")
    assert r["독립 기간(군집)"] == 40 and r["Brier 차이"] < 0 and r["p(개선)"] < 0.001
    noise = p4.evaluate(y, np.full(n, y.mean()), float(y.mean()), clusters, "n", 4, "beat")
    assert abs(noise["Brier 차이"]) < 1e-12
