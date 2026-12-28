"""research/drop_recovery.py 의 순수 함수 시험 (자료 창고 없이 돈다)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT))
import drop_recovery as dr  # noqa: E402


def weekly(vals, start="2018-01-07", cols=("A",)):
    idx = pd.date_range(start, periods=len(vals), freq="7D")
    return pd.DataFrame({c: vals for c in cols}, index=idx)


def test_find_events_new_crossing_and_rearm():
    # 60주 100, 이후 40 으로 폭락(-60%), 다시 100 까지 회복 -> 다시 40 으로 폭락: 사건 2건
    v = [100.0] * 60 + [40.0] * 10 + [100.0] * 10 + [40.0] * 5
    c = weekly(v)
    e = pd.DataFrame(True, index=c.index, columns=c.columns)
    ev = dr.find_events(c, e, 0.5, start=pd.Timestamp("2018-01-01"))
    assert list(ev["i"]) == [60, 80]
    assert ev["hi"].iloc[0] == 100.0 and abs(ev["dd"].iloc[0] + 0.6) < 1e-9


def test_find_events_no_double_count_without_recovery():
    # 폭락 뒤 45 -> 40 -> 55 -> 40 (고점 회복 없음, 156주 안): 사건 1건
    v = [100.0] * 60 + [40.0, 45.0, 40.0, 55.0, 40.0] + [40.0] * 20
    c = weekly(v)
    e = pd.DataFrame(True, index=c.index, columns=c.columns)
    ev = dr.find_events(c, e, 0.5, start=pd.Timestamp("2018-01-01"))
    assert len(ev) == 1


def test_find_events_requires_eligible_and_fresh_crossing():
    v = [100.0] * 60 + [40.0] * 10
    c = weekly(v)
    e = pd.DataFrame(False, index=c.index, columns=c.columns)
    e.iloc[62:] = True                                        # 하락 3주 뒤에야 목록에 들어옴 -> 새로 넘은 주가 아니므로 사건 아님
    assert dr.find_events(c, e, 0.5, start=pd.Timestamp("2018-01-01")).empty


def test_event_outcomes_recovery_and_censoring():
    v = [100.0] * 60 + [40.0] + [50.0] * 10 + [100.0] * 10
    c = weekly(v)
    e = pd.DataFrame(True, index=c.index, columns=c.columns)
    ev = dr.find_events(c, e, 0.5, start=pd.Timestamp("2018-01-01"))
    ev.attrs["columns"] = list(c.columns)
    o = dr.event_outcomes(c.to_numpy(), ev, 20, len(c) - 1)
    assert o["rec_high"].iloc[0] == 1.0 and o["rec_half"].iloc[0] == 1.0
    assert abs(o["ret"].iloc[0] - (100 / 40 - 1)) < 1e-9
    o2 = dr.event_outcomes(c.to_numpy(), ev, 52, len(c) - 1)   # 52주 뒤는 자료 끝을 넘는다 -> 모른다
    assert np.isnan(o2["rec_high"].iloc[0])


def test_summarize_and_wilson():
    ev = pd.DataFrame({"col": ["A", "B", "C"], "ret_1y": [0.5, -0.5, np.nan], "rec_high_1y": [1.0, 0.0, np.nan], "rec_half_1y": [1.0, 0.0, np.nan],
                       "bad_1y": [0.0, 1.0, np.nan], "buyout_1y": [0.0, 0.0, np.nan], "min_ret_1y": [-0.1, -0.7, np.nan],
                       "ret_3y": np.nan, "rec_high_3y": np.nan, "rec_half_3y": np.nan, "bad_3y": np.nan, "buyout_3y": np.nan, "min_ret_3y": np.nan})
    s = dr.summarize(ev)
    assert s["1y"]["사건"] == 2 and s["1y"]["고점 회복"] == 0.5 and s["1y"]["나쁜 폐지"] == 0.5 and s["3y"]["사건"] == 0
    lo, hi = dr.wilson(5, 10)
    assert lo < 0.5 < hi


def test_sic_sector():
    assert dr.sic_sector("2834") == "헬스케어" and dr.sic_sector(1311) == "에너지" and dr.sic_sector("6021") == "금융"
    assert dr.sic_sector(None) == "기타·알 수 없음" and dr.sic_sector("4911") == "유틸리티" and dr.sic_sector(7372) == "기술"


def test_holm_and_metrics():
    h = dr.holm({"a": 0.01, "b": 0.04, "c": 0.5})
    assert abs(h["a"] - 0.03) < 1e-12 and abs(h["b"] - 0.08) < 1e-12 and h["c"] == 0.5
    y = np.array([0, 0, 1, 1, 1, 0])
    assert dr.auc(np.array([.1, .2, .8, .9, .7, .3]), y) == 1.0
    assert abs(dr.brier(np.array([0.5, 0.5]), np.array([0, 1])) - 0.25) < 1e-12


def test_logit_fit_recovers_signal_and_walk_forward_has_no_future():
    rng = np.random.default_rng(1)
    n = 3000
    x = rng.normal(size=n)
    y = (rng.random(n) < dr.sigmoid(1.5 * x - 0.5)).astype(float)
    w = dr.fit_logit(x[:, None], y, lam=0.1)
    assert 1.2 < w[1] < 1.8 and -0.8 < w[0] < -0.2
    wk = pd.date_range("2018-01-07", periods=n, freq="7D")[: n]
    wk = pd.Series(pd.to_datetime("2018-01-07") + pd.to_timedelta(rng.integers(0, 52 * 8 * 7, n), unit="D")).dt.to_period("W-SAT").dt.start_time
    ev = pd.DataFrame({"week": wk, "year": wk.dt.year, "month": wk.dt.to_period("M").astype(str), "thr": 0.5, "rec_half_1y": y, "rec_high_3y": y,
                       "vol": np.exp(x), "market_fall": 0.0, "mkt_dd": 0.0})
    r = dr.walk_forward(ev, "lowvol", "T2", 0.5)
    assert r is not None
    # 학습에는 시험 연도 1월 전에 결과가 끝난 사건만 쓴다 -> 첫 시험 연도의 학습 사건 수 <= 그 전에 일어난 사건 수
    first = r["year"].min()
    n_before = int((ev["week"] + pd.Timedelta(weeks=52) < pd.Timestamp(f"{first}-01-01")).sum())
    assert int(r[r["year"] == first]["n_train"].iloc[0]) == n_before
    assert (r["year"] > ev["year"].min()).all()


def test_cluster_boot_interval_contains_mean():
    x = np.r_[np.ones(50), np.zeros(50)]
    cl = np.r_[np.repeat(np.arange(10), 5), np.repeat(np.arange(10, 20), 5)]
    lo, hi = dr.cluster_boot_mean(x, cl, B=300)
    assert lo < 0.5 < hi


def test_bad_by_reason_splits_by_cause_and_ignores_unknown_outcomes():
    g = pd.DataFrame({"ret_1y": [0.1, -1.0, -0.3, np.nan], "bad_1y": [0.0, 1.0, 1.0, np.nan],
                      "ret_3y": [0.2, -1.0, -0.3, np.nan], "bad_3y": [0.0, 1.0, 1.0, np.nan],
                      "delist_reason": [None, "파산", "기타(사유 불명)", "파산"]})
    r = dr.bad_by_reason(g)
    assert r["1y"]["사건"] == 3 and abs(r["1y"]["파산"] - 1 / 3) < 1e-9 and abs(r["1y"]["기타(사유 불명)"] - 1 / 3) < 1e-9 and r["1y"]["상장 요건 미달·자진"] == 0


def test_final_rule_uses_document_value_over_rule():
    rule = {"파산": -0.7, "기타(사유 불명)": -0.3}
    assert dr.final_rule("파산", 1, rule, {1: -1.0}) == -1.0 and dr.final_rule("파산", 2, rule, {1: -1.0}) == -0.7
