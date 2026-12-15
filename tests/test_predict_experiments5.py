import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_experiments5 as p5  # noqa: E402


def test_ece_zero_for_perfectly_calibrated_and_large_for_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.1, 0.9, 200000)
    y = (rng.random(len(p)) < p).astype(float)
    assert p5.ece(p, y) < 0.01
    assert p5.ece(np.clip(p * 1.5 - 0.2, 0.01, 0.99), y) > 0.05
    assert p5.ece(np.full(1000, 0.7), np.r_[np.ones(500), np.zeros(500)]) == 0.2 or abs(p5.ece(np.full(1000, 0.7), np.r_[np.ones(500), np.zeros(500)]) - 0.2) < 1e-9


def test_murphy_decomposition_adds_up_when_predictions_take_few_values():
    rng = np.random.default_rng(1)
    p = rng.choice([0.2, 0.4, 0.6, 0.8], 40000)
    y = (rng.random(len(p)) < p * 0.9 + 0.05).astype(float)
    d = p5.murphy(p, y, n_bins=10)
    assert abs(d["Brier"] - (d["신뢰도(작을수록 좋음)"] - d["해상도(클수록 좋음)"] + d["불확실성"])) < 1e-9
    assert d["해상도(클수록 좋음)"] > 0.03


def test_eb_shrink_limits_and_k_fit_prefers_shrinking_noisy_signal():
    p = np.array([0.9, 0.1])
    n = np.array([5.0, 5.0])
    assert np.allclose(p5.eb_shrink(p, n, 0.5, 0), p)
    assert np.allclose(p5.eb_shrink(p, n, 0.5, 1e9), 0.5, atol=1e-6)
    assert np.allclose(p5.eb_shrink(p, n, 0.5, 5), [0.7, 0.3])
    rng = np.random.default_rng(2)
    n = rng.integers(2, 30, 30000).astype(float)
    true = 0.5
    y = (rng.random(len(n)) < true).astype(float)
    raw = rng.binomial(n.astype(int), true) / n                    # 순전히 잡음인 사례 비율
    assert p5.fit_k(raw, n, 0.5, y) >= 100                         # 잡음이면 강하게 수축


def test_cell_means_shrink_small_cells_toward_overall():
    keys = np.array(["a"] * 1000 + ["b"] * 2)
    y = np.r_[np.zeros(1000), np.ones(2)]
    base, cells = p5.cell_means(keys, y, k=200)
    assert cells["a"] < base and 0.0 < cells["b"] < 0.1             # b 는 2건뿐이라 1.0 이 아니라 거의 전체 평균
    assert p5.lookup(cells, base, np.array(["a", "zzz"]))[1] == base


def make_df(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"p_raw": rng.uniform(0.2, 0.8, n), "n_eff": rng.uniform(2, 40, n), "lvol": rng.normal(-3, 0.3, n),
                      "mkt_up": rng.integers(0, 2, n).astype(float), "band": rng.choice(["소형", "중형", "대형"], n),
                      "sector": rng.choice(["X", "Y"], n), "roll": np.nan})
    d["y"] = (rng.random(n) < 0.42 + 0.0 * d["p_raw"]).astype(float)   # 사례 비율에 정보가 없고 실제는 42%
    return d


def test_methods_fix_miscalibrated_raw_share():
    d = make_df()
    tr, te = d.iloc[:4000], d.iloc[4000:]
    raw = p5.fit_method("원래 앱 공식", tr)(te)
    assert p5.ece(raw, te["y"].to_numpy()) > 0.05                    # 원래 값은 20~80%로 퍼져 있지만 실제는 42%
    for m in p5.CALIBRATED:
        p = p5.fit_method(m, tr)(te)
        assert len(p) == len(te) and np.isfinite(p).all()
        assert p.min() >= 0 and p.max() <= 1
    for m in ("수축(사례 수 기준, 전체 기준비율 쪽으로)", "Platt(로지스틱 보정)", "등위회귀(isotonic)", "조건부 기준비율: 크기 구간",
              "결합: 그룹 기준비율 + 수축한 유사사례 비율"):
        p = p5.fit_method(m, tr)(te)
        assert p5.ece(p, te["y"].to_numpy()) < 0.05, m
    iso = p5.fit_method("등위회귀(isotonic)", tr)
    grid = d.iloc[:200].assign(p_raw=np.linspace(0.2, 0.8, 200))
    assert (np.diff(iso(grid)) >= -1e-12).all()                      # 단조


def test_summarize_and_year_breakdown():
    rng = np.random.default_rng(3)
    n = 4000
    weeks = pd.Series(pd.date_range("2022-01-02", periods=200, freq="7D").repeat(20))
    y = (rng.random(n) < 0.4).astype(float)
    p = np.full(n, 0.4)
    s = p5.summarize("t", 1, p, y, 0.4, p5.p3.block_ids(weeks, 1), tally=False)
    assert abs(s["예측 평균"] - 0.4) < 1e-12 and s["ECE(분위수 10)"] < 0.03 and s["확률 범위"]["최소"] == 0.4
    te = pd.DataFrame({"week": weeks, "band": rng.choice(["소형", "중형", "대형"], n)})
    rows = p5.by_year(te, p, y, 0.4)
    assert {r["연도"] for r in rows} <= {2022, 2023, 2024, 2025}
    assert all(abs(r["예측 평균"] - 0.4) < 1e-12 for r in rows)
    assert len(p5.by_band(te, p, y, 0.4)) == 3


def test_formula_frame_weights_and_neff():
    # 같은 종목 사례(가중 3) 1개 + 동료(가중 1) 3개 -> 유효 사례 수 (3+3)^2/(9+3) = 3
    w = np.array([3.0, 1.0, 1.0, 1.0])
    assert np.isclose(w.sum() ** 2 / (w ** 2).sum(), 3.0)
    ev = {"v": np.array([0.05, 0.05]), "w": np.array([5, 9]), "tier": np.array([1, 2]), "prev_same": np.array([False, False]),
          "beat": np.array([True, False])}
    first = p5.p4._match(ev, np.array([0.05]), np.array([20]), 4).astype(np.float32)
    ww = np.array([0.0, 3.0, 2.0, 1.0])[ev["tier"]].astype(np.float32)
    num = first @ (ww * ev["beat"]).astype(np.float32)
    assert np.isclose((num / (first @ ww))[0], 3 / 5)               # (3*1 + 2*0) / (3+2)


def test_rolling_base_uses_only_finished_outcomes():
    weeks = pd.date_range("2018-01-07", periods=300, freq="7D")
    d = pd.DataFrame({"week": np.repeat(weeks, 50)})
    d["y"] = (d["week"] >= weeks[150]).astype(float)
    r = p5.rolling_base(d, 4, window=20, min_count=100)
    at = lambda w: r[np.where(d["week"] == weeks[w])[0][0]]
    assert np.isclose(at(160), 7 / 20)             # 결과가 끝난 주 137~156 중 150~156 만 1
    assert np.isclose(at(170), 17 / 20)
    assert np.isnan(r[: 50 * 5]).all()             # 표본이 모자라면 값 없음
    d2 = d.copy()
    d2.loc[d2["week"] > weeks[156], "y"] = 0.0     # 160주 시점에 아직 모르는 결과를 바꿔도 값은 같아야 한다
    r2 = p5.rolling_base(d2, 4, window=20, min_count=100)
    assert np.isclose(r2[np.where(d2["week"] == weeks[160])[0][0]], at(160))


def test_roll_methods_fall_back_and_shrink():
    d = make_df()
    d["roll"] = np.where(np.arange(len(d)) % 3 == 0, np.nan, 0.42)
    tr, te = d.iloc[:4000], d.iloc[4000:]
    for m in p5.ROLL_METHODS:
        p = p5.fit_method(m, tr)(te)
        assert np.isfinite(p).all() and 0.2 < p.min() and p.max() < 0.8
