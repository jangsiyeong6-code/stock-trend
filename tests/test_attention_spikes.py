"""research/attention_spikes.py 의 순수 함수 시험 (자료 창고 없이 돈다)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import attention_spikes as a  # noqa: E402


def frame(vals):
    return pd.DataFrame({"X": vals}, index=pd.date_range("2022-01-02", periods=len(vals), freq="7D"))


def test_spike_uses_only_the_past():
    """뒤에 아주 큰 값이 나중에 생겨도 앞 주의 급증 판정은 바뀌지 않는다 (눈금 미래 정보가 없다)."""
    base = [10.0] * 12 + [30.0] + [10.0] * 5
    f1, r1, _, _ = a.pit_spikes(frame(base), 2.0)
    f2, r2, _, _ = a.pit_spikes(frame(base + [100000.0]), 2.0)
    assert f1["X"].iloc[:len(base)].fillna(-1).tolist() == f2["X"].iloc[:len(base)].fillna(-1).tolist()
    assert bool(f1["X"].iloc[12]) is True and r1["X"].iloc[12] == 3.0


def test_spike_is_scale_free():
    v = [10.0] * 12 + [30.0] + [10.0] * 5
    f1, _, _, _ = a.pit_spikes(frame(v), 2.0)
    f2, _, _, _ = a.pit_spikes(frame([x * 1000 for x in v]), 2.0)
    assert f1["X"].fillna(-1).tolist() == f2["X"].fillna(-1).tolist()


def test_only_first_week_of_run_counts_and_noise_is_excluded():
    f, _, _, ar = a.pit_spikes(frame([10.0] * 10 + [40.0, 45.0] + [10.0] * 3), 2.0)
    assert f["X"].iloc[10] == 1 and f["X"].iloc[11] == 0
    f, _, _, ar = a.pit_spikes(frame([1.0] * 10 + [5.0] + [1.0] * 3), 2.0)       # 평소 수준이 잡음(1 < 2)이면 급증이 아니다
    assert not f["X"].fillna(False).astype(bool).any() and not ar["X"].iloc[-1]


def test_first_eight_weeks_have_no_sample():
    f, r, _, ar = a.pit_spikes(frame([10.0] * 7 + [50.0] + [10.0] * 3), 2.0)
    assert f["X"].iloc[:8].isna().all() and r["X"].iloc[:8].isna().all()


def test_holm_matches_hand_computation():
    adj = a.holm([0.01, 0.04, 0.03, np.nan])
    assert np.allclose(adj[:3], [0.03, 0.06, 0.06]) and np.isnan(adj[3])


def test_cluster_mean_test_zero_and_shift():
    rng = np.random.default_rng(1)
    wk = np.repeat(np.arange(200), 5)
    x0 = rng.normal(0, 1, len(wk))
    assert a.cluster_mean_test(wk, x0, B=500)["p"] > 0.05
    t = a.cluster_mean_test(wk, x0 + 0.5, B=500)
    assert t["p"] < 0.01 and 0.4 < t["평균"] < 0.6 and t["주"] == 200


def test_cluster_test_refuses_too_few_weeks():
    r = a.cluster_mean_test(np.repeat(np.arange(8), 10), np.random.default_rng(0).normal(size=80))
    assert np.isnan(r["p"]) and r["주"] == 8


def test_excess_vs_controls_subtracts_cell_mean_and_needs_enough_controls():
    df = pd.DataFrame({"c": [0] * 8 + [1] * 2, "v": [1.0] * 5 + [3.0, 3.0, 3.0, 9.0, 9.0]})
    is_ev = np.array([False] * 5 + [True, False, False, True, True])
    out = a.excess_vs_controls(df, is_ev, ["c"], ["v"], min_ctrl=2)
    # 칸 0: 비교 7개 = 1,1,1,1,1,3,3 -> 평균 11/7 ; 사건 값 3 -> 초과 3 - 11/7. 칸 1: 비교 0개 -> NaN
    assert np.isclose(out["v"].iloc[0], 3 - 11 / 7) and out["v"].iloc[1:].isna().all()


def test_bucket_and_recent_any():
    assert a.bucket([-0.1, 0.0, 0.03, np.nan], a.MOVE_CUTS).tolist() == [0, 2, 3, -1]
    f = pd.DataFrame({"X": [0.0, 1.0, 0.0, 0.0, 0.0]})
    assert a.recent_any(f, 2)["X"].tolist() == [0.0, 1.0, 1.0, 0.0, 0.0]


def test_flag_logit_keeps_rare_flag():
    """1% 미만으로 드문 표시도 잘려 0 이 되지 않는다 (drop_model.fit_logit 은 1–99% 로 자른다)."""
    rng = np.random.default_rng(0)
    n = 30000
    x = rng.normal(size=(n, 1))
    flag = (rng.random(n) < 0.004).astype(float)
    p = 1 / (1 + np.exp(-(-1 + 0.3 * x[:, 0] + 3.0 * flag)))
    y = (rng.random(n) < p).astype(float)
    X = np.hstack([x, flag[:, None]])
    pred = a.fit_flag_logit(X, y, X, 1)
    assert pred[flag == 1].mean() > pred[flag == 0].mean() + 0.2


def test_reuse_symbols_excluded():
    assert "ACAT" in a.reuse_bad_symbols()
