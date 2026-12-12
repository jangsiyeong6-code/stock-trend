import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_experiments7 as p7  # noqa: E402
import predict_experiments8 as p8  # noqa: E402


def make_ix(n=200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2010-01-03", periods=n, freq="7D")
    ix = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.02, n))), index=idx)
    mem = pd.DataFrame(rng.normal(0, 0.03, (n, 8)), index=idx)
    ab = pd.Series(rng.random(n), index=idx)
    return ix, mem, ab, pd.Series(rng.random(n), index=idx), pd.Series(0.0, index=idx)


def test_index_features_use_only_past():
    ix, mem, ab, lo, spy = make_ix()
    f1 = p8.index_features(ix, mem, ab, lo, spy)
    t = 150
    ix2 = ix.copy()
    ix2.iloc[t + 1:] *= 3.0                      # 미래 값을 바꿔도
    mem2 = mem.copy()
    mem2.iloc[t + 1:] = 0.5
    f2 = p8.index_features(ix2, mem2, ab, lo, spy)
    pd.testing.assert_series_equal(f1.iloc[t], f2.iloc[t], check_names=False)   # 그 주 값은 같다
    assert f1.iloc[100:].replace([np.inf, -np.inf], np.nan).notna().all().all()


def make_sec(seed=0, weeks=700):
    rng = np.random.default_rng(seed)
    wk = pd.date_range("2003-01-05", periods=weeks, freq="7D")
    rows = []
    for s in ("A", "B", "C"):
        d = pd.DataFrame({"week": wk, "sector": s})
        for c in p8.SEC_BASE:
            d[c] = rng.normal(size=weeks)
        d["s4"] = (rng.random(weeks) < 0.2).astype(float)
        rows.append(d)
    sec = pd.concat(rows, ignore_index=True)
    sec.loc[sec["week"] > wk[-1] - pd.Timedelta(days=28), "s4"] = np.nan
    mk_p = pd.Series(rng.uniform(0.05, 0.4, weeks), index=wk)
    return sec, mk_p


def test_psec_weekly_ignores_outcomes_after_cut():
    sec, mk_p = make_sec()
    cut = pd.Timestamp("2012-01-01")
    p1 = p8.psec_weekly(sec, mk_p, 4, p8.SEC_BASE, cut, "fixed")
    B = sec.copy()
    late = pd.DatetimeIndex(B["week"]) + pd.Timedelta(days=28) >= cut
    B.loc[late, "s4"] = 1.0 - B.loc[late, "s4"].fillna(0)                 # cut 이후 끝나는 결과를 뒤집어도
    p2 = p8.psec_weekly(B, mk_p, 4, p8.SEC_BASE, cut, "fixed")
    pd.testing.assert_series_equal(p1.dropna(), p2.dropna())
    assert ((p1.dropna() > 0) & (p1.dropna() < 1)).all()


def test_psec_roll_uses_only_prior_year_outcomes():
    sec, mk_p = make_sec(1)
    p1 = p8.psec_weekly(sec, mk_p, 4, p8.SEC_BASE, pd.Timestamp("2030-01-01"), "roll")
    B = sec.copy()
    B.loc[pd.DatetimeIndex(B["week"]).year >= 2012, "s4"] = 1.0           # 2012년 이후 결과를 바꿔도
    p2 = p8.psec_weekly(B, mk_p, 4, p8.SEC_BASE, pd.Timestamp("2030-01-01"), "roll")
    yr = pd.DatetimeIndex(p1.index.get_level_values(0)).year
    a, b = p1[yr <= 2011].dropna(), p2[yr <= 2011].dropna()
    pd.testing.assert_series_equal(a, b)


def test_constants_and_baseline_are_defined():
    assert p8.BASELINE in p8.VARIANTS
    assert set(p8.SECTOR_CUT) == {1, 4, 12, 26}
    assert all(v < 0 for v in p8.SECTOR_CUT.values())
    assert p8.PRIOR_COMPARISONS == 846
    assert set(p8.ORIGINS) == {2010, 2014, 2018} and max(p8.ORIGINS) + 4 <= 2022


def test_stock_X_quantile_thresholds_use_training_rows_only():
    from test_predict_experiments7 import make_A
    A = make_A(n_weeks=400, per=10)
    A["beta_sec"] = 1.0
    for c in ("s_tr40", "s_r13", "s_dd52"):
        A[c] = 0.1
    rng = np.random.default_rng(3)
    lp = rng.normal(size=len(A))
    ls = rng.normal(size=len(A))
    cut = pd.Timestamp("2012-01-01")
    X1 = p8.stock_X(A, 4, cut, lp, ls, inter=True, neutral=True)
    lp2 = lp.copy()
    late = (p7.end_date(A, 4) >= cut).to_numpy()
    lp2[late] += 100                                                         # 시험 구간 값이 극단이어도 기준은 같아야 한다
    X2 = p8.stock_X(A, 4, cut, lp2, ls, inter=True, neutral=True)
    assert np.array_equal(X1[~late][:, -6:], X2[~late][:, -6:])
    assert np.isfinite(X1[~late]).all()
