import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import price_ranges as pr  # noqa: E402


def test_normal_z_and_range_symmetric():
    assert abs(pr.normal_z(0.5)) < 1e-12
    assert abs(pr.normal_z(0.9) - 1.2815515655) < 1e-6
    lo, hi = pr.normal_range(pd.Series([0.04]), 4, (0.1, 0.9))
    assert np.allclose(lo, -hi) and np.allclose(hi, 1.2815515655 * 0.04 * 2)


def test_inside_edges_inclusive():
    r = np.array([0.8, 0.9, 1.0, 1.2, 1.3])
    ins = pr.inside(r, np.log(0.9), np.log(1.2))
    assert list(ins) == [False, True, True, True, False]


def test_winkler_penalizes_misses():
    r = np.array([1.0, 0.5])
    lo, hi = np.log(0.9), np.log(1.1)
    w = pr.winkler(r, np.array([lo, lo]), np.array([hi, hi]), 0.2)
    assert abs(w[0] - (hi - lo)) < 1e-12
    assert w[1] > w[0] + 10 * (lo - np.log(0.5)) - 1e-9


def test_sigma_floor_and_blend_between_recent_and_long():
    idx = pd.date_range("2020-01-05", periods=80, freq="7D")
    rng = np.random.default_rng(0)
    calm = np.exp(np.cumsum(rng.normal(0, 0.01, 80)))
    close = pd.DataFrame({"a": calm, "flat": 5.0}, index=idx)
    s52, s13, blend = pr.sigma_mats(close)
    assert (s52["flat"].dropna() >= pr.SIGMA_FLOOR - 1e-12).all()
    last = blend["a"].iloc[-1]
    assert min(s13["a"].iloc[-1], s52["a"].iloc[-1]) - 1e-12 <= last <= max(s13["a"].iloc[-1], s52["a"].iloc[-1]) + 1e-12


def test_group_quantiles_fallback_and_apply():
    rng = np.random.default_rng(1)
    z = np.concatenate([rng.normal(0, 1, 3000), rng.normal(0, 3, 3000), rng.normal(0, 1, 10)])
    keys = np.array([0] * 3000 + [1] * 3000 + [2] * 10)
    qmap, allq = pr.group_quantiles(z, keys, [0.1, 0.9], min_group=1500)
    assert set(qmap) == {0, 1}                       # 행이 적은 칸 2 는 빠지고 전체 분위수로 대체
    out = pr.apply_group_quantiles(np.array([0, 1, 2]), qmap, allq)
    assert out[1, 1] > 2 * out[0, 1]                 # 변동이 큰 칸의 분위수가 더 넓다
    assert np.allclose(out[2], allq)


def test_boot_ratio_centered_and_p_small_for_biased():
    rng = np.random.default_rng(2)
    n = 200
    den = np.full(n, 100.0)
    num = rng.binomial(100, 0.8, n).astype(float)
    b = pr.boot_ratio(num, den, 0.8, block=8, B=500, seed=1)
    assert abs(b["cov"] - 0.8) < 0.02 and b["lo"] < b["cov"] < b["hi"] and b["p"] > 0.05
    num2 = rng.binomial(100, 0.9, n).astype(float)
    assert pr.boot_ratio(num2, den, 0.8, block=8, B=500, seed=1)["p"] < 0.01


def test_within_and_judge_basic():
    assert pr.within(0.52, 0.5, 0.03) and not pr.within(0.54, 0.5, 0.03)
    good_year = {"주 수": 30, "행 수": 9999, "적중률50": 0.5, "적중률80": 0.8}
    res = {"적중률50": 0.5, "적중률80": 0.8, "아래로 벗어남80": 0.1, "위로 벗어남80": 0.1, "Winkler80": 0.9,
           "해별": {2020: good_year, 2021: good_year, 2022: good_year},
           "크기별": {"a": good_year}, "변동성별": {"b": good_year}}
    j = pr.judge(res, 1.0)
    assert j["정직(K1–K5 모두)"] and j["보여줄 만함(정직 + K6)"]
    bad = dict(res, 해별={2020: dict(good_year, 적중률80=0.5), 2021: good_year, 2022: good_year})
    assert not pr.judge(bad, 1.0)["정직(K1–K5 모두)"]           # 급락 해에 80% 범위가 50% 만 맞음
    assert not pr.judge(res, 0.9)["K6 상수 범위보다 점수 5%+ 좋음"]


def test_calibrate_uses_only_finished_outcomes():
    """보정은 그 해 1월 1일 전에 결과가 끝난 행만 쓴다: 미래 해의 극단값이 앞 해 범위에 새어 들어가면 안 된다."""
    h = 4
    rows = []
    wk = pd.date_range("2018-01-07", "2021-12-26", freq="7D")
    rng = np.random.default_rng(3)
    for w in wk:
        for j in range(250):
            rows.append((w, j, w.year, rng.normal(0, 0.1) * (8 if w.year == 2021 else 1)))
    A = pd.DataFrame(rows, columns=["week", "col", "year", "logr"])
    A["wi"] = ((A["week"] - wk[0]).dt.days // 7).astype(int)
    A["blend"] = 0.05
    A["ratio"] = np.exp(A["logr"])
    A["size"], A["earn"], A["vg"], A["vix"] = 0, 0, 0, 1
    pr.calibrate(A, h, None, [2020, 2021])
    w20 = A[A["year"] == 2020]["M4_80_hi"].dropna().iloc[0]
    w21 = A[A["year"] == 2021]["M4_80_hi"].dropna().iloc[0]
    assert abs(w20 - 0.1 * 1.2816) < 0.01             # 2018–2019 의 변동성(0.1)만 반영
    assert abs(w21 - 0.1 * 1.2816) < 0.01             # 2021 의 큰 변동은 2021 범위에 반영되지 않는다(걸어가며)
    assert A.loc[A["year"] == 2019, "M4_80_hi"].isna().all()
