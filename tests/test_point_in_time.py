import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import pit_famous as pf  # noqa: E402
import pit_measure as pm  # noqa: E402
import pit_universe as pu  # noqa: E402

DATA = ROOT / "data"
WEEKS = pd.date_range("2018-01-07", periods=60, freq="7D")


# ---------------------------------------------------------------- 발행주식수 분할 보정

def test_adjust_shares_forward_split_is_converted_to_today_basis():
    o = pd.DataFrame({"end": pd.to_datetime(["2020-01-31", "2020-04-30", "2020-07-31", "2020-10-31"]), "val": [100, 101, 404, 406]})
    a = pu.adjust_shares(o)
    assert a.iloc[-1] == 406
    assert np.allclose(a.iloc[:2], [404, 404], rtol=0.01)          # 4:1 분할 앞의 값은 4배로


def test_adjust_shares_reverse_split_and_ordinary_growth():
    o = pd.DataFrame({"end": pd.to_datetime(["2020-01-31", "2020-04-30", "2020-07-31"]), "val": [1000, 1020, 102]})
    a = pu.adjust_shares(o)
    assert np.allclose(a, [100, 102, 102], rtol=0.01)
    g = pd.DataFrame({"end": pd.to_datetime(["2020-01-31", "2020-04-30", "2020-07-31"]), "val": [100, 130, 169]})   # 30% 증가는 분할이 아니다
    assert np.allclose(pu.adjust_shares(g), [100, 130, 169])


def test_adjust_shares_big_non_split_jump_is_kept():
    g = pd.DataFrame({"end": pd.to_datetime(["2020-01-31", "2020-04-30"]), "val": [100, 237]})                 # 2.37배는 흔한 분할 비율이 아니다
    assert np.allclose(pu.adjust_shares(g), [100, 237])


# ---------------------------------------------------------------- 미래 정보 금지

def test_known_asof_uses_only_values_known_before_the_week():
    t = pd.DataFrame({"end": pd.to_datetime(["2018-01-31"]), "val": [5.0]})
    s = pu.known_asof(WEEKS, t, "end", "val", lag_days=14, max_age=730)
    known_from = pd.Timestamp("2018-01-31") + pd.Timedelta(days=14)
    assert s[WEEKS < known_from].isna().all()                        # 공시 전에는 모른다
    assert (s[WEEKS >= known_from] == 5.0).all()


def test_known_asof_expires_stale_values():
    t = pd.DataFrame({"end": pd.to_datetime(["2018-01-01"]), "val": [5.0]})
    w = pd.date_range("2018-01-07", periods=140, freq="7D")
    s = pu.known_asof(w, t, "end", "val", lag_days=14, max_age=100)
    assert s.iloc[5] == 5.0 and np.isnan(s.iloc[-1])


def test_float_lag_is_100_days_like_the_delisted_research():
    assert pu.FLOAT_LAG_DAYS == 100 and pu.SHARES_LAG_DAYS == 14


# ---------------------------------------------------------------- 시가총액·점검

def test_mcap_series_sec_const_and_none():
    close = pd.Series(10.0, index=WEEKS)
    obs = pd.DataFrame({"end": pd.to_datetime(["2017-12-31"]), "val": [40e6]})
    m, how = pu.mcap_series(close, obs, None)
    assert how == "sec" and m.iloc[-1] == 400e6
    m2, how2 = pu.mcap_series(close, None, 50e6)
    assert how2 == "const" and m2.iloc[0] == 500e6
    m3, how3 = pu.mcap_series(close, None, None)
    assert how3 == "none" and m3.isna().all()


def test_mcap_series_rescales_to_shares_now():
    close = pd.Series(10.0, index=WEEKS)
    obs = pd.DataFrame({"end": pd.to_datetime(["2017-12-31"]), "val": [40e6]})
    m, _ = pu.mcap_series(close, obs, 80e6)                          # 복수 종류 주식 등: 지금 값에 맞춘다
    assert m.iloc[-1] == 800e6


def test_qc_mcap_drops_absurd_values():
    close = pd.Series(1.0, index=WEEKS)
    m = pd.Series(5e8, index=WEEKS)
    m.iloc[3] = 2e12
    fl = pd.DataFrame({"end": pd.to_datetime(["2017-06-30"]), "float": [1e7]})
    out = pu.qc_mcap(m, fl)
    assert out.isna().all()                                          # 1조 초과 + 유통 시총의 20배 초과
    out2 = pu.qc_mcap(m.iloc[:3], None)
    assert out2.notna().all()


def test_price_glitch_flags_only_inside_eligible_span():
    c = pd.DataFrame({"a": [10.0, 10.0, 0.4, 0.4, 0.4], "b": [1.0, 1.0, 1.0, 100.0, 100.0]}, index=WEEKS[:5])
    e = pd.DataFrame({"a": [True] * 5, "b": [True, True, True, False, False]}, index=WEEKS[:5])
    assert pu.price_glitch(c, e) == ["a"]                            # b 의 급등은 포함 구간 밖


def test_spans_merges_consecutive_weeks():
    f = pd.Series([False, True, True, False, True], index=WEEKS[:5])
    assert pu.spans(f) == [(WEEKS[1], WEEKS[2]), (WEEKS[4], WEEKS[4])]


def test_name_filters():
    assert pu.BAD_NAME.search("Goldman Sachs Physical Gold ET")
    assert pu.BAD_NAME.search("SPDR S&P 500 ETF Trust")
    assert not pu.BAD_NAME.search("Agilent Technologies Inc.")
    assert pu.FOREIGN_NAME.search("Akso Health Group ADS")
    assert not pu.FOREIGN_NAME.search("Acco Brands Corporation")
    assert pu.norm_name("The Foo Holdings, Inc. Common Stock") == "foo"


# ---------------------------------------------------------------- 통계

def test_holm_is_monotone_and_bounded():
    p = pm.holm([0.001, 0.04, 0.5, 0.02])
    assert np.all(p >= np.array([0.001, 0.04, 0.5, 0.02])) and np.all(p <= 1)
    assert p[0] == 0.004 and p[2] == 0.5


def test_block_bootstrap_detects_shift_and_not_noise():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 0.02, 200)
    t = pm.block_bootstrap_diff(a, a + 0.01, block=4, B=400)
    assert t["p"] < 0.05 and t["lo"] > 0
    n = pm.block_bootstrap_diff(a, a + rng.normal(0, 0.001, 200), block=4, B=400)
    assert n["p"] > 0.05


# ---------------------------------------------------------------- 마법공식·F 점수

def _fund_row(**kw):
    base = dict(ni_ttm=10, ni_ttm_p=5, assets=100, assets_p=100, cfo_ttm=20, ltd=10, ltd_p=20, ca=50, ca_p=40, cl=20, cl_p=20, opinc_ttm=15, opinc_ttm_p=10,
                rev_ttm=100, rev_ttm_p=90, dsh=10, dsh_p=10)
    base.update(kw)
    return pd.Series(base)


def test_piotroski_perfect_and_zero():
    assert pf.piotroski(_fund_row()) == 9
    bad = _fund_row(ni_ttm=-1, cfo_ttm=-1, ltd=30, ca=10, dsh=20, opinc_ttm=1, rev_ttm=80)
    assert pf.piotroski(bad) <= 2


def test_pick_magic_prefers_cheap_and_high_return():
    n = 120
    idx = [f"T{i}" for i in range(n)]
    f = pd.DataFrame({"opinc_ttm": 10.0, "ltd": 0.0, "cash": 0.0, "equity": 100.0}, index=idx)
    f.loc["T0", "opinc_ttm"] = 50.0
    mc = pd.Series(100.0, index=idx)
    mc["T1"] = 20.0
    pick = pf.pick_magic(f, mc)
    assert len(pick) == 30 and "T0" in pick[:3] and "T1" in pick[:5]


def test_quarterly_ttm_needs_four_consecutive_quarters():
    ends = pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31", "2021-03-31", "2021-12-31"])
    fq = pd.DataFrame({"ticker": "X", "end": ends, "avail": ends + pd.Timedelta(days=30), "rev": 1.0, "ni": 1.0, "cfo": 1.0, "opinc": 1.0,
                       "assets": 1.0, "ltd": 1.0, "ca": 1.0, "cl": 1.0, "dsh": 1.0})
    t = pf.quarterly_ttm(fq)
    assert t["rev_ttm"].iloc[3] == 4 and t["rev_ttm"].iloc[4] == 4
    assert np.isnan(t["rev_ttm"].iloc[5])                            # 분기 사이가 비면 합을 만들지 않는다


def test_dow_membership_is_30_each_year_and_tracks_changes():
    m = pf.dow_membership()
    assert all(len(v) == 30 for v in m.values())
    assert "GE" in m[2017] and "GE" not in m[2018] and "WBA" in m[2018] and "WBA" not in m[2024]
    assert "NVDA" in m[2024] and "INTC" not in m[2024] and "AMZN" in m[2024]


def test_hold_path_equal_weight_and_cost():
    w = pd.date_range("2020-01-05", periods=60, freq="7D")
    close = pd.DataFrame({"a": np.linspace(10, 20, 60), "b": 10.0}, index=w)
    r = pf.hold_path(close, w, w[0], ["a", "b"], set(), w[-1])
    assert len(r) == 52
    v = (1 + r).prod()
    gross = ((close["a"].iloc[52] / close["a"].iloc[0]) + 1) / 2
    assert abs(v - gross * (1 - 2 * pf.COST)) < 0.02
    assert (pf.hold_path(close, w, w[0], [], set(), w[-1]) == 0).all()      # 고른 것이 없으면 현금


# ---------------------------------------------------------------- 만든 자료 점검

def test_built_spans_and_coverage_files_exist_and_are_consistent():
    sp = pd.read_csv(DATA / "pit_universe_spans.csv.gz")
    assert set(sp["kind"]) == {"S", "X", "D"}
    assert (pd.to_datetime(sp["start_week"]) <= pd.to_datetime(sp["end_week"])).all()
    cov = pd.read_csv(DATA / "pit_coverage_by_year.csv")
    assert list(cov["year"]) == list(range(2018, 2027))
    assert (cov["pit_total"] > cov["S_in_today_universe"] * 0.9).all()
    assert (cov["share_without_price"].between(0, 0.5)).all()
    ex = pd.read_csv(DATA / "pit_extra_weekly.csv.gz")
    assert ex["close"].gt(0).all() and ex["symbol"].nunique() > 500


def test_recovered_events_have_valid_reasons():
    r = pd.read_csv(DATA / "pit_recovered_events.csv")
    assert set(r["reason"]) <= {"파산", "인수합병", "상장 요건 미달·자진", "기타(사유 불명)"}
    assert r["cik"].is_unique


def test_results_json_matches_known_today_universe_numbers():
    """A 세계는 앞선 연구(results_delisted.json)와 같은 숫자여야 한다 (같은 자료·같은 규칙)."""
    p = ROOT / "research" / "results_pit.json"
    old = json.loads((ROOT / "research" / "results_delisted.json").read_text(encoding="utf-8"))
    new = json.loads(p.read_text(encoding="utf-8"))
    for name in new["strategies"]:
        assert abs(new["strategies"][name]["A"]["cagr"] - old["strategies"][name]["A"]["cagr"]) < 1e-9
    for k in ("h4_전체", "h26_전체"):
        assert abs(new["drop_model"][k]["A"]["brier"] - old["drop_model"][k]["A"]["brier"]) < 1e-9
    assert new["variants_counted"]["total_cells"] > 100
    for r in new["tests_strategies"] + new["tests_base_rates"]:
        assert r["p_holm"] >= r["p"] - 1e-12


def test_doc_has_no_tilde():
    d = ROOT / "docs" / "POINT_IN_TIME.md"
    if d.exists():
        assert "~" not in d.read_text(encoding="utf-8")
