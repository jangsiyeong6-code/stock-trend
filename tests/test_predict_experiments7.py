import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_experiments7 as p7  # noqa: E402


def make_A(n_weeks=520, per=40, seed=0):
    rng = np.random.default_rng(seed)
    weeks = np.repeat(pd.date_range("2005-01-02", periods=n_weeks, freq="7D"), per)
    A = pd.DataFrame({"week": weeks, "ticker": np.tile([f"T{i}" for i in range(per)], n_weeks)})
    for c in p7.R5:
        A[c] = rng.normal(size=len(A))
    A["lg_garch4"] = rng.normal(-3.7, 0.4, len(A))
    p = 1 / (1 + np.exp(-(-1.4 + 0.8 * A["lvol"])))
    A["drop4"] = (rng.random(len(A)) < p).astype(float)
    A.loc[A["week"] > A["week"].max() - pd.Timedelta(days=28), "drop4"] = np.nan   # 아직 안 끝난 행
    return A


def test_train_mask_only_finished_outcomes_before_cut():
    A = make_A()
    cut = pd.Timestamp("2012-01-01")
    m = p7.train_mask(A, 4, cut)
    assert (p7.end_date(A, 4)[m] < cut).all()
    assert A.loc[m, "week"].max() >= cut - pd.Timedelta(days=8 * 7)
    assert not m[A["drop4"].isna().to_numpy()].any()


def test_fit_pred_logit_ignores_outcomes_after_cut():
    A = make_A()
    cut = pd.Timestamp("2012-01-01")
    p1 = p7.fit_pred_logit(A, 4, cut, ["lvol", "ivol"])
    B = A.copy()
    late = (p7.end_date(B, 4) >= cut)
    B.loc[late, "drop4"] = 1.0 - B.loc[late, "drop4"].fillna(0)                   # cut 이후에 끝나는 결과를 뒤집어도
    p2 = p7.fit_pred_logit(B, 4, cut, ["lvol", "ivol"])
    assert np.allclose(p1, p2, equal_nan=True)                                      # 예측은 그대로


def test_online_recal_uses_only_outcomes_finished_before_each_month():
    A = make_A()
    cut, end = pd.Timestamp("2012-01-01"), pd.Timestamp("2013-01-01")
    base = p7.fit_pred_logit(A, 4, cut, ["lvol"])
    p1 = p7.online_recal(A, 4, base, cut, end, 12, "int", min_rows=500)
    B = A.copy()
    late = (p7.end_date(B, 4) >= pd.Timestamp("2012-07-01"))
    B.loc[late, "drop4"] = 1.0
    p2 = p7.online_recal(B, 4, base, cut, end, 12, "int", min_rows=500)
    jan_jun = ((A["week"] >= cut) & (A["week"] < pd.Timestamp("2012-06-01"))).to_numpy() & np.isfinite(base)
    assert np.allclose(p1[jan_jun], p2[jan_jun])                                    # 7월 이후 결과는 상반기 보정에 영향 없음
    assert not np.allclose(p1[(A["week"] >= pd.Timestamp("2012-10-01")).to_numpy()], p2[(A["week"] >= pd.Timestamp("2012-10-01")).to_numpy()])


def test_online_recal_moves_level_toward_recent_rate():
    A = make_A()
    A["drop4"] = A["drop4"].where(A["week"] < pd.Timestamp("2011-01-01"), np.where(np.random.default_rng(1).random(len(A)) < 0.5, 1.0, 0.0))
    A.loc[A["week"] > A["week"].max() - pd.Timedelta(days=28), "drop4"] = np.nan
    base = np.full(len(A), 0.2)                                                      # 일부러 낮게 틀린 확률
    out = p7.online_recal(A, 4, base, pd.Timestamp("2012-01-01"), pd.Timestamp("2013-01-01"), 12, "int", min_rows=500)
    m = ((A["week"] >= pd.Timestamp("2012-03-01")) & (A["week"] < pd.Timestamp("2012-12-01"))).to_numpy()
    assert 0.35 < out[m].mean() < 0.65


def test_fit_platt_recovers_shift_and_slope():
    rng = np.random.default_rng(0)
    l = rng.normal(-1, 1, 200000)
    y = (rng.random(len(l)) < p7.sigmoid(0.5 + 0.7 * l)).astype(float)
    a, b = p7.fit_platt(l, y, "platt", lam=1e-3)
    assert abs(a - 0.5) < 0.05 and abs(b - 0.7) < 0.05
    a0, b0 = p7.fit_platt(l, y, "int")
    assert b0 == 1.0 and abs(p7.sigmoid(l + a0).mean() - y.mean()) < 1e-3


def test_sim_min_matches_normal_first_passage_for_one_step():
    M = p7.sim_min(1, None)
    z = -1.0
    assert abs(np.searchsorted(M, z, side="right") / len(M) - norm.cdf(z)) < 0.01
    M4 = p7.sim_min(4, None)
    assert np.searchsorted(M4, z, side="right") / len(M4) > np.searchsorted(M, z, side="right") / len(M)   # 걸음이 많을수록 더 자주 닿는다
    Mt = p7.sim_min(4, 3)
    assert np.searchsorted(Mt, -9.0, side="right") > np.searchsorted(M4, -9.0, side="right")    # 먼 꼬리에서는 t 분포가 더 자주 닿는다


def test_dist_raw_increases_with_volatility_and_uses_no_future():
    A = make_A()
    A["lg_garch1"] = A["lg_garch4"]
    A["nret1"] = 0.0
    hi, lo = A.copy(), A.copy()
    hi["lg_garch4"], lo["lg_garch4"] = -3.0, -4.5
    assert p7.dist_raw(hi, 4, pd.Timestamp("2012-01-01"), 5).mean() > p7.dist_raw(lo, 4, pd.Timestamp("2012-01-01"), 5).mean()


def test_pmkt_weekly_no_lookahead_and_fixed_vs_roll():
    rng = np.random.default_rng(0)
    wk = pd.date_range("2000-07-02", periods=1300, freq="7D")
    mk = pd.DataFrame({c: rng.normal(size=len(wk)) for c in p7.MKT_FEATS}, index=wk)
    mk["m4"] = (rng.random(len(wk)) < p7.sigmoid(-2 + mk["vix_l"])).astype(float)
    cut = pd.Timestamp("2018-01-01")
    p1 = p7.pmkt_weekly(mk, 4, p7.MKT_FEATS, cut, "fixed")
    mk2 = mk.copy()
    mk2.loc[mk2.index + pd.Timedelta(days=28) >= cut, "m4"] = 1.0                     # cut 이후에 끝나는 시장 결과를 바꿔도
    p2 = p7.pmkt_weekly(mk2, 4, p7.MKT_FEATS, cut, "fixed")
    assert np.allclose(p1.dropna().to_numpy(), p2.dropna().to_numpy())
    r = p7.pmkt_weekly(mk2, 4, p7.MKT_FEATS, cut, "roll")
    late = p1.index >= pd.Timestamp("2019-01-01")
    assert not np.allclose(p1[late].dropna(), r[late].dropna())                         # 매년 방식은 그 뒤 결과를 반영한다
    assert np.allclose(p1[p1.index < cut].dropna(), r[r.index < cut].dropna())          # cut 전 해는 두 방식이 같다


def test_phase_score_reports_yearly_level_error_and_worst_year():
    A = make_A()
    A = A[A["week"] >= pd.Timestamp("2010-01-01")].reset_index(drop=True)
    p = np.full(len(A), float(A["drop4"].mean()))
    sc = p7.phase_score(A, 4, p, pd.Timestamp("2010-01-01"), pd.Timestamp("2014-01-01"), p, (2010, 2011, 2012, 2013))
    assert len(sc["연도별"]) == 4
    assert sc["최악 연도 ECE"] >= sc["연도별 ECE 평균"] >= 0
    assert abs(sc["기준선 대비"]) < 1e-12                                                  # 기준선과 같으면 차이 0


def test_two_part_runs_and_responds_to_market_signal():
    rng = np.random.default_rng(3)
    A = make_A(n_weeks=700)
    wk = pd.date_range(A["week"].min(), A["week"].max(), freq="7D")
    mk = pd.DataFrame({c: rng.normal(size=len(wk)) for c in p7.MKT_FEATS}, index=wk)
    mk["m4"] = (rng.random(len(wk)) < p7.sigmoid(-1.5 + 1.2 * mk["vix_l"])).astype(float)
    mkt_l = A["week"].map(mk["vix_l"])
    A["drop4"] = (rng.random(len(A)) < p7.sigmoid(-1.8 + 1.0 * mkt_l + 0.5 * A["lvol"])).astype(float)
    p = p7.two_part(A, mk, 4, pd.Timestamp("2014-01-01"), "fixed")
    ok = np.isfinite(p) & (A["week"] >= pd.Timestamp("2014-01-01")).to_numpy()
    assert ok.sum() > 1000 and np.corrcoef(p[ok], mkt_l[ok])[0, 1] > 0.3
