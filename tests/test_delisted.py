import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import delisted_data as dd  # noqa: E402
import delisted_measure as dmeas  # noqa: E402


# ---------------------------------------------------------------- 자료 만들기

def test_parse_form_index_keeps_only_wanted_forms():
    text = ("Form Type   Company Name                                                   CIK         Date Filed  File Name\n"
            "25-NSE           ACME CORP                                                     12345       2020-03-02  edgar/data/12345/0001-20-000001.txt\n"
            "10-K             ACME CORP                                                     12345       2020-02-02  edgar/data/12345/0001-20-000002.txt\n")
    rows = dd.parse_form_index(text, {"25-NSE"})
    assert rows == [("25-NSE", "ACME CORP", "12345", "2020-03-02", "edgar/data/12345/0001-20-000001.txt")]


def _filings(rows):
    return pd.DataFrame(rows, columns=["accessionNumber", "filingDate", "form", "items", "primaryDocument"])


def test_classify_bankruptcy_beats_merger():
    f = _filings([("a", "2020-01-10", "8-K", "1.03,9.01", ""), ("b", "2020-03-01", "8-K", "2.01", "")])
    assert dd.classify(f, "2020-03-05")[0] == "파산"


def test_classify_merger_by_closing_item_or_form():
    f = _filings([("a", "2020-03-01", "8-K", "2.01,3.01", "")])
    assert dd.classify(f, "2020-03-05")[0] == "인수합병"
    g = _filings([("a", "2020-01-01", "DEFM14A", "", "")])
    assert dd.classify(g, "2020-03-05")[0] == "인수합병"


def test_classify_listing_standard_and_unknown():
    f = _filings([("a", "2020-02-20", "8-K", "3.01", "")])
    assert dd.classify(f, "2020-03-05")[0] == "상장 요건 미달·자진"
    g = _filings([("a", "2018-01-01", "8-K", "5.02", "")])
    assert dd.classify(g, "2020-03-05")[0] == "기타(사유 불명)"


def test_classify_ignores_old_bankruptcy_item():
    f = _filings([("a", "2018-01-10", "8-K", "1.03", "")])           # 폐지 2년 전 파산 (재상장 등) 은 이번 폐지의 사유가 아니다
    assert dd.classify(f, "2020-03-05")[0] != "파산"


def test_float_at_uses_latest_value_before_date_and_rejects_stale():
    flt = pd.DataFrame({"cik": [1, 1], "end": ["2018-06-30", "2019-06-30"], "float": [100.0, 400e6]})
    assert dd.float_at(flt, 1, "2019-12-01") == (400e6, "2019-06-30")
    assert dd.float_at(flt, 1, "2018-01-01") is None
    assert dd.float_at(flt, 1, "2023-01-01") is None


def test_validate_series_rejects_reused_ticker_and_gaps():
    d = "2020-06-01"
    idx = pd.date_range("2019-12-01", "2020-06-01", freq="7D")
    good = pd.Series(1.0, index=idx)
    assert dd.validate_series(good, d)[0]
    late = pd.Series(1.0, index=pd.date_range("2020-05-24", "2021-01-01", freq="7D"))      # 폐지 뒤에 시작 = 다른 회사가 코드를 씀
    assert not dd.validate_series(late, d)[0]
    gap = pd.concat([good[:5], good[-1:]])
    gap.index = list(good.index[:5]) + [pd.Timestamp("2020-06-01")]
    assert not dd.validate_series(gap, d)[0]
    assert not dd.validate_series(None, d)[0]


# ---------------------------------------------------------------- 재기

def test_with_terminal_appends_rule_return_only_when_cut_early():
    idx = pd.date_range("2020-01-05", periods=10, freq="7D")
    s = pd.Series(np.linspace(10, 5, 10), index=idx)
    out = dmeas.with_terminal(s, "2020-04-30", "파산")
    assert out.iloc[-1] == pytest.approx(5 * 0.30)
    near = dmeas.with_terminal(s, "2020-03-10", "파산")          # 자료가 폐지 3주 안까지 있으면 실제 값 그대로
    assert len(near) == 10


def test_forward_outcomes_rise_and_drop_cut():
    idx = pd.date_range("2020-01-05", periods=6, freq="7D")
    c = pd.DataFrame({"x": [100, 95, 80, 85, 90, 110.0], "y": [100, 101, 102, 103, 104, 105.0]}, index=idx)
    fwd, rise, drop = dmeas.forward_outcomes(c, 4, 0.10)
    assert rise["x"].iloc[0] == 0 and drop["x"].iloc[0] == 1          # 100 -> 90, 중간 80 (-20%)
    assert rise["y"].iloc[0] == 1 and drop["y"].iloc[0] == 0
    assert np.isnan(fwd["x"].iloc[-1])


def test_auc_brier_calibration():
    y = np.array([0, 0, 1, 1.0])
    assert dmeas.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert dmeas.auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == pytest.approx(0.5)
    assert dmeas.auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)
    assert dmeas.brier(y, np.array([0, 0, 1, 1.0])) == 0
    assert dmeas.brier(y, np.full(4, 0.5)) == pytest.approx(0.25)
    bins, ece = dmeas.calibration(y, np.array([0.1, 0.2, 0.8, 0.9]), bins=2)
    assert len(bins) == 2 and ece == pytest.approx((0.15 + 0.15) / 2)


def test_weighted_auc_matches_replication():
    y = np.array([0, 1, 0, 1.0])
    p = np.array([0.2, 0.3, 0.6, 0.9])
    w = np.array([1, 2, 1, 1.0])
    rep = dmeas.auc(np.array([0, 1, 1, 0, 1.0]), np.array([0.2, 0.3, 0.3, 0.6, 0.9]))
    assert dmeas.auc(y, p, w) == pytest.approx(rep)


def test_perf_stats_known_series():
    r = pd.Series([0.1, -0.1, 0.1, -0.1, 0.1, -0.1])
    s = dmeas.perf_stats(r, 13)
    assert s["mdd"] == pytest.approx(0.970299 / 1.1 - 1)
    assert s["n"] == 6
    assert np.isnan(dmeas.perf_stats([0.1], 13)["cagr"])


def test_eligible_matrix_is_point_in_time_with_lag():
    weeks = pd.date_range("2020-01-05", "2021-12-26", freq="7D")
    flt = pd.DataFrame({"cik": [7, 7], "end": ["2019-06-30", "2020-12-31"], "float": [500e6, 100e6]})
    flt["known"] = pd.to_datetime(flt["end"]) + pd.Timedelta(days=dmeas.FLOAT_LAG_DAYS)
    em = dmeas.eligible_matrix([7, 8], weeks, flt)
    assert em.loc["2020-01-05", 7]                       # 2019-06-30 + 100일 = 2019-10-08 부터 알려짐
    assert not em.loc["2021-06-20", 7]                   # 2020-12-31 값(1억)이 알려진 뒤에는 탈락
    assert not em[8].any()


def test_synth_weight_counts_only_windows_with_delisting_and_eligibility():
    weeks = pd.date_range("2020-01-05", periods=30, freq="7D")
    em = pd.DataFrame({1: True, 2: False}, index=weeks)
    synth = pd.DataFrame({"cik": [1, 2], "reason": ["파산", "파산"], "delist_week": [weeks[20], weeks[20]]})

    class W:  # noqa: D401
        pass
    W.weeks, W.em, W.synth = weeks, em, synth
    cnt = dmeas.synth_weight(W, 4, ("파산",))
    assert cnt.sum() == 4 and cnt.iloc[16:20].eq(1).all() and cnt.iloc[:16].eq(0).all()


# ---------------------------------------------------------------- 작은 세계로 확인

def _tiny_world():
    weeks = pd.date_range("2020-01-05", periods=60, freq="7D")
    surv = pd.Series(100 * 1.002 ** np.arange(60), index=weeks)
    dead = pd.Series(100 * 0.99 ** np.arange(60), index=weeks).iloc[:40]                 # 40주째에 끊김
    dead = dmeas.with_terminal(dead, str(weeks[44].date()), "파산")                       # 폐지는 44주째: 마지막 값에 -70% 를 곱해 44주째에 둔다
    close = pd.DataFrame({"S1": surv, "S2": surv * 1.1, "D1": dead.reindex(weeks)})
    kind = {"S1": "S", "S2": "S", "D1": "D"}
    elig = pd.DataFrame(True, index=weeks, columns=close.columns)
    W = dmeas.World(close, kind, {"S1": 1, "S2": 2, "D1": 3}, elig, pd.DataFrame(columns=["cik", "reason", "delist_week"]), surv)
    return dmeas.prepare(W), weeks


def test_prepare_keeps_delisted_start_points_only_before_last_observation():
    W, weeks = _tiny_world()
    assert W.tmask["D1"].iloc[43] and not W.tmask["D1"].iloc[44]
    fwd, rise, drop = dmeas.outcomes(W, 4, 0.10)
    assert rise["D1"].iloc[41] == 0 and drop["D1"].iloc[41] == 1          # 마지막 값 뒤는 평평, 폐지 주에 -70%: 폐지가 창에 들어오면 하락
    assert rise["S1"].iloc[0] == 1 and drop["S1"].iloc[0] == 0
    assert np.isnan(rise["D1"].iloc[50])


def test_world_masks_nest_and_base_rates_shift_toward_failure(monkeypatch):
    W, weeks = _tiny_world()
    masks = dmeas.world_masks(W)
    assert masks["A"].to_numpy().sum() < masks["C"].to_numpy().sum()
    W.elig.loc[:, "S2"] = False                                              # 그때는 3억 미만 -> B 에서 빠진다
    masks = dmeas.world_masks(W)
    assert masks["B"]["S2"].sum() == 0 and masks["A"]["S2"].sum() > 0
    monkeypatch.setattr(dmeas, "EVAL_START", weeks[0])
    monkeypatch.setattr(dmeas, "BASE_H", {4: 0.10})
    W.synth = pd.DataFrame({"cik": [], "reason": [], "delist_week": []})
    out = dmeas.base_rates(W)["h4_전체"]
    assert out["C"]["drop"] > out["B"]["drop"]                               # 폐지 종목(실제 가격 포함) 을 넣으면 하락 비율이 올라간다


def test_strategy_runs_on_enough_names_and_failure_adjustment_lowers_return(monkeypatch):
    weeks = pd.date_range("2019-01-06", periods=120, freq="7D")
    rng = np.random.default_rng(1)
    cols = {f"S{i}": 100 * np.cumprod(1 + rng.normal(0.003, 0.03, len(weeks))) for i in range(40)}
    close = pd.DataFrame(cols, index=weeks)
    kind = {c: "S" for c in close.columns}
    elig = pd.DataFrame(True, index=weeks, columns=close.columns)
    W = dmeas.prepare(dmeas.World(close, kind, {c: i for i, c in enumerate(close.columns)}, elig, pd.DataFrame(columns=["cik", "reason", "delist_week"]), close["S0"]))
    monkeypatch.setattr(dmeas, "EVAL_START", weeks[60])
    r0, nk, pk = dmeas.run_strategy(W, "전체 같은 비중", "B")
    assert len(r0) > 5 and all(v == 40 for v in nk.values())
    n = {t: 2.0 for t in r0.index}                                           # 매번 가격 없는 실패 2개가 폐지 직전
    r1, _, _ = dmeas.run_strategy(W, "전체 같은 비중", "B", adj={"q": {"전체 같은 비중": 1.0}, "n": n, "R": -0.7})
    assert (r1 < r0).all()
    assert (r1 - (r0 * (1 - 2 / 40) + -0.7 * 2 / 40)).abs().max() < 1e-12
