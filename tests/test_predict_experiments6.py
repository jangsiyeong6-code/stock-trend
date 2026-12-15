import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_experiments6 as p6  # noqa: E402


def test_garch_filter_constant_when_returns_match_long_run_variance():
    T, N = 300, 3
    r = np.full((T, N), 0.01)
    lrv = np.full((T, N), 0.0001)
    s2 = p6.garch_filter(r, lrv, 0.05, 0.9)
    assert np.allclose(s2, 0.0001)                           # r^2 == lrv 이면 예측도 그대로


def test_garch_filter_reacts_to_shock_then_decays_and_uses_only_past():
    T = 200
    r = np.full((T, 1), 0.01)
    r[100, 0] = 0.10
    lrv = np.full((T, 1), 0.0001)
    s2 = p6.garch_filter(r, lrv, 0.1, 0.85)
    assert s2[100, 0] > 5 * s2[99, 0] > 0
    assert s2[150, 0] < s2[101, 0]
    assert np.allclose(s2[:100], s2[0])                      # 충격 전 값은 충격에 영향받지 않는다
    r2 = r.copy()
    r2[150:, 0] = 0.5
    assert np.allclose(p6.garch_filter(r2, lrv, 0.1, 0.85)[:150], s2[:150])


def test_avg_var_ahead_limits():
    assert p6.avg_var_ahead(4.0, 1.0, 0.95, 1) == 4.0
    assert abs(p6.avg_var_ahead(4.0, 1.0, 0.95, 100000) - 1.0) < 1e-3
    assert 1.0 < p6.avg_var_ahead(4.0, 1.0, 0.95, 20) < 4.0


def test_tail_flag_counts_intermediate_dip_and_masks_unfinished():
    idx = pd.date_range("2020-01-05", periods=6, freq="7D")
    close = pd.DataFrame({"A": [100, 95, 88, 102, 110, 120.0]}, index=idx)
    f = p6.tail_flag(close, 3, -0.10)
    assert f["A"].iloc[0] == 1.0                              # 88 -> -12% (중간에 한 번)
    assert f["A"].iloc[1] == 0.0                              # 95 -> 88 은 -7.4%
    assert np.isnan(f["A"].iloc[4:]).all()                    # 결과가 아직 안 끝난 행
    assert p6.tail_flag(close, 1, -0.05)["A"].iloc[0] == 1.0  # 1주 -5%


def test_train_test_has_no_lookahead():
    weeks = pd.date_range("2018-01-07", periods=300, freq="7D")
    A = pd.DataFrame({"week": weeks, "y": np.arange(300) % 2.0})
    tr, te = p6.train_test(A, 4, "y", p6.SPLIT, p6.SPLIT, p6.jan1(2027))
    assert (tr["week"] + pd.Timedelta(days=28) < p6.SPLIT).all()
    assert tr["week"].max() < te["week"].min()
    assert (te["week"] >= p6.SPLIT).all()


def test_rolling_windows_train_only_on_finished_outcomes():
    rng = np.random.default_rng(0)
    weeks = np.repeat(pd.date_range("2018-01-07", periods=420, freq="7D"), 20)
    A = pd.DataFrame({"week": weeks, "x": rng.normal(size=len(weeks))})
    A["y"] = (rng.random(len(A)) < 1 / (1 + np.exp(-A["x"]))).astype(float)
    te, p, base = p6.run_windows(A, 4, "y", "logit", ["x"], p6.ROLL_TEST())
    assert len(te) == len(p) == len(base)
    assert te["week"].is_monotonic_increasing
    assert te["week"].min() >= p6.SPLIT
    assert np.corrcoef(p, A.loc[te.index, "x"])[0, 1] > 0.9               # 신호가 진짜면 예측이 따라간다
    # 매년 다시 맞춤의 기준비율은 해마다 달라진다(2023 의 학습에는 2022 가 들어간다)
    by = pd.Series(base).groupby(te["week"].dt.year.to_numpy()).nunique()
    assert (by == 1).all()


def test_range_check_counts_year_cells():
    rng = np.random.default_rng(1)
    n = 40000
    te = pd.DataFrame({"week": pd.to_datetime(rng.choice(["2022-03-06", "2023-03-05"], n))})
    p = np.full(n, 0.25)
    y = (rng.random(n) < np.where(te["week"].dt.year == 2022, 0.25, 0.35)).astype(float)
    r = p6.range_check(te, p, y)
    assert r["표"][0]["구간"] == "20%~30%"
    assert abs(r["연도 칸 건수 가중 적중"] - 0.5) < 0.05     # 2022 는 구간 안, 2023 은 밖


def test_quantile_prob_matches_known_distribution():
    from scipy.stats import norm
    qs = p6.QUANTS
    mu = np.array([0.0, 1.0, -1.0, 5.0, -5.0])
    P = mu[:, None] + norm.ppf(qs)[None, :]
    p = p6.quantile_prob(P, qs)
    assert abs(p[0] - 0.5) < 0.01
    assert abs(p[1] - norm.cdf(1.0)) < 0.03 and abs(p[2] - norm.cdf(-1.0)) < 0.03
    assert abs(p[3] - 0.975) < 1e-9 and abs(p[4] - 0.025) < 1e-9                    # 양끝은 잘린다
    # 교차(비단조) 분위수도 정렬 후 같은 결과
    assert np.allclose(p6.quantile_prob(P[:, ::-1], qs), p)


def test_dir_frame_adds_sign_interactions():
    A = pd.DataFrame({"sgn": [1.0, -1.0], "pret": [0.2, 0.3], "frog_id": [-0.1, 0.1], "on1": [0.01, 0.02]})
    for c in p6.COMBO6 + sum(p6.B_SIGNALS.values(), []):
        if c not in A:
            A[c] = 0.5
    d = p6.dir_frame(A)
    assert d["on1_xs"].tolist() == [0.01, -0.02]
    assert d["pret_x_id"].tolist() == [0.2 * -0.1, 0.3 * 0.1]
    assert p6.dir_feats(["on1"]) == ["on1", "on1_xs", "sgn"]


def test_earnings_columns_use_only_known_dates():
    # 분기마다(91일) 실적, 2020-01-15 부터 3년
    D = pd.date_range("2020-01-15", periods=12, freq="91D").to_numpy("datetime64[D]")
    t_end = pd.Timestamp(D[8]) - pd.Timedelta(days=10)       # 9번째 실적 10일 전
    wk = t_end - pd.Timedelta(days=6)
    B = pd.DataFrame({"week": [wk], "ticker": ["X"]})
    out = p6.earnings_columns(B, hist={"X": D})
    assert abs(out["earn_days_next"].iloc[0] - 10) <= 2
    assert out["earn_in4"].iloc[0] == 1.0 and out["earn_in1"].iloc[0] == 0.0
    assert out["earn_days_since"].iloc[0] == (t_end - pd.Timestamp(D[7])).days
    # 이 시점 이후의 실적 날짜를 아무리 바꿔도 결과는 그대로 (미래를 보지 않는다)
    D2 = D.copy()
    D2[9:] += np.timedelta64(400, "D")
    D2[8] += np.timedelta64(30, "D")
    out2 = p6.earnings_columns(B, hist={"X": D2})
    assert out2.equals(out)
