import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_experiments9 as p9  # noqa: E402


def test_probability_is_tier_weighted_share_and_fallback_gate():
    # 층별 (사례 수 4개, 이긴 수 4개)
    C = np.array([[1, 4, 4, 5, 1, 2, 1, 5], [20, 0, 0, 5, 10, 0, 0, 5]], float)
    p, den, den2 = p9.probability(C, (3, 2, 1, 0.5), fb_below=10)
    assert np.isclose(p[0], (3 * 1 + 2 * 2 + 1 * 1 + 0.5 * 5) / (3 * 1 + 2 * 4 + 4 + 0.5 * 5))   # 1~3층 사례 10개 미만 -> 4층 포함
    assert np.isclose(p[1], 0.5) and np.isclose(den[1], 60)                                      # 20개 있으면 4층 제외
    p0, *_ = p9.probability(C, (3, 2, 1, 0.5), fb_below=0)
    assert np.isclose(p0[0], (3 + 4 + 1) / (3 + 8 + 4))                                          # 폴백 끔
    pz, dz, _ = p9.probability(C, (0, 0, 0, 1), fb_below=10)
    assert np.isnan(pz[1]) and dz[1] == 0


def test_weights_scale_invariant_and_grid():
    C = np.array([[3, 2, 5, 1, 2, 1, 2, 0]], float)
    a, *_ = p9.probability(C, (3, 2, 1, 0.5))
    b, *_ = p9.probability(C, (6, 4, 2, 1))
    assert np.isclose(a[0], b[0])
    assert len(p9.weight_grid()) == 6 ** 4 - 1
    assert p9.norm_key((6, 4, 2, 1), 10, "s", False) == p9.norm_key((3, 2, 1, 0.5), 10, "s", False)


def test_grid_brier_matches_probability():
    rng = np.random.default_rng(0)
    N = rng.integers(0, 8, (200, 4)).astype(float)
    C = np.column_stack([N, rng.binomial(N.astype(int), 0.5)])
    y = rng.integers(0, 2, 200).astype(float)
    W = np.array([[3, 2, 1, 0.5], [1, 0, 0, 0]], float)
    b, h, _c = p9.grid_brier(C, y, 0.5, 10, W)
    for i, w in enumerate(W):
        p, *_ = p9.probability(C, w, 10)
        p = np.where(np.isfinite(p), p, 0.5)
        assert np.isclose(b[i], np.mean((p - y) ** 2), atol=1e-5)
        assert np.isclose(h[i], np.mean((p > 0.5) == (y > 0.5)))


def test_new_formula_shrinks_same_ticker_towards_peers():
    C = np.array([[0, 10, 10, 0, 0, 5, 5, 0], [10, 10, 10, 0, 10, 5, 5, 0]], float)
    p = p9.new_formula(C)
    assert np.isclose(p[0], 0.5)                       # 같은 종목 사례 없음 -> 동료 비율
    assert 0.5 < p[1] < 1.0 and np.isclose(p[1], (10 + 100 * 0.5) / 110)


def test_eb_shrink_limits():
    assert p9.eb(0.8, 10.0, 0.5, 0.0) == 0.8
    assert abs(p9.eb(0.8, 10.0, 0.5, 1e9) - 0.5) < 1e-6


def test_count_ticker_uses_only_finished_past_cases():
    n = 60
    wk = pd.date_range("2018-01-07", periods=n, freq="7D")
    rng = np.random.default_rng(1)
    ret = pd.DataFrame({"A": rng.choice([0.05, -0.05, 0.01], n)}, index=wk)
    beats = pd.DataFrame({"A": rng.integers(0, 2, n).astype(float)}, index=wk)
    beats4 = beats.copy()
    p9.STRUCTS["_t"] = (0.03, 40, 20, "raw")
    p9._G.update({"ret": ret, "z": ret, "beats": {1: beats, 4: beats4}, "hs": [1, 4], "profiles": {}})
    rows = np.array([40, 50])
    _, out1 = p9.count_ticker(("A", rows, "_t"))
    b2 = beats.copy()
    b2.iloc[45:] = 1 - b2.iloc[45:]                         # 40번째 주 이후에 끝나는 결과를 뒤집어도
    p9._G["beats"] = {1: b2, 4: b2}
    _, out2 = p9.count_ticker(("A", rows[:1], "_t"))
    assert np.array_equal(out1[1][0], out2[1][0]) and np.array_equal(out1[4][0], out2[4][0])
    assert out1[4][:, :4].sum() <= out1[1][:, :4].sum()      # 4주 결과는 더 늦게 끝나므로 사례가 더 적거나 같다
    del p9.STRUCTS["_t"]
