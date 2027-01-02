"""research/financial_signals.py 의 핵심 계산 시험 (자료 창고 없이 돈다)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import financial_signals as fs  # noqa: E402


def test_growth_needs_positive_base():
    g = fs.growth([110, 5, 10], [100, -5, 0])
    assert abs(g[0] - 0.10) < 1e-12 and np.isnan(g[1]) and np.isnan(g[2])


def test_prior_year_uses_only_versions_filed_by_event_date():
    """1년 전 같은 분기가 나중에 재작성돼도(더 늦은 공시일) 사건 날짜 기준으로는 옛 값을 쓴다 (선견 금지)."""
    rows = pd.DataFrame({
        "cik": [1, 1, 1, 1], "ptype": ["Q"] * 4,
        "period_end": pd.to_datetime(["2020-03-31", "2020-03-31", "2021-03-31", "2021-03-31"]),
        "filed": pd.to_datetime(["2020-05-01", "2021-08-01", "2021-05-01", "2021-05-01"]),
        "revenue": [100.0, 999.0, 120.0, 120.0]})
    rows = rows.iloc[:3]
    ev = pd.DataFrame({"eid": [0], "cik": [1], "ptype": ["Q"], "period_end": pd.to_datetime(["2021-03-31"]), "filed": pd.to_datetime(["2021-05-01"])})
    out = fs.prior_year_version(ev, rows, fields=["revenue"])
    assert out["revenue_py"].iloc[0] == 100.0                      # 2021-08 재작성값 999 는 아직 모른다


def test_prior_year_tolerates_52_week_shift_and_misses_gaps():
    rows = pd.DataFrame({"cik": [1, 1], "ptype": ["Q", "Q"], "period_end": pd.to_datetime(["2020-04-04", "2021-03-27"]),
                         "filed": pd.to_datetime(["2020-05-10", "2021-05-05"]), "revenue": [50.0, 60.0]})
    ev = pd.DataFrame({"eid": [0], "cik": [1], "ptype": ["Q"], "period_end": pd.to_datetime(["2021-03-27"]), "filed": pd.to_datetime(["2021-05-05"])})
    assert fs.prior_year_version(ev, rows, fields=["revenue"])["revenue_py"].iloc[0] == 50.0
    far = rows.assign(period_end=pd.to_datetime(["2019-01-01", "2021-03-27"]))
    assert fs.prior_year_version(ev, far, fields=["revenue"]).empty


def test_consecutive_streak_resets_on_drop_and_gap():
    pos = [True, True, False, True, True, True, True]
    gap = [False, True, True, True, True, False, True]
    s = fs.consecutive_streak(pos, gap, [1] * 7)
    assert s.tolist() == [1, 2, 0, 1, 2, 1, 2]
    two = fs.consecutive_streak([True, True], [True, True], [1, 2])      # 회사가 바뀌면 다시 센다
    assert two.tolist() == [1, 1]


def _row(**kw):
    base = dict(net_income=10.0, net_income_py=8.0, total_assets=100.0, total_assets_py=100.0, cfo=12.0, total_liabilities=40.0, total_liabilities_py=45.0,
                current_assets=50.0, current_liabilities=25.0, current_assets_py=40.0, current_liabilities_py=25.0, shares_diluted=10.0, shares_diluted_py=10.0,
                gross_profit=40.0, gross_profit_py=35.0, revenue=100.0, revenue_py=95.0)
    base.update(kw)
    return pd.DataFrame({k: [v] for k, v in base.items()})


def test_fscore_perfect_and_worst():
    assert abs(fs.fscore(_row())[0] - 9.0) < 1e-9
    worst = _row(net_income=-5.0, net_income_py=8.0, cfo=-9.0, total_liabilities=60.0, current_assets=30.0, shares_diluted=12.0, gross_profit=20.0, revenue=80.0)
    assert fs.fscore(worst)[0] == 0.0


def test_fscore_scales_over_available_items_and_needs_five():
    part = _row(total_liabilities_py=np.nan, current_assets_py=np.nan)
    assert len(fs.fscore(part)) == 1 and np.isfinite(fs.fscore(part)[0]) and 0 <= fs.fscore(part)[0] <= 9
    few = _row(cfo=np.nan, total_liabilities=np.nan, current_assets=np.nan, shares_diluted=np.nan, gross_profit=np.nan, total_assets_py=np.nan)
    assert np.isnan(fs.fscore(few)[0])


def test_forward_return_starts_next_trading_day_and_handles_terminal():
    dates = np.array([100, 101, 102, 103, 140, 141])
    px = np.array([10.0, 11.0, 12.0, 13.0, 20.0, 22.0])
    r, ent = fs.forward_return(dates, px, 100, 39, None)         # 공시 100 -> 진입은 101 (가격 11), 101+39=140 (가격 20)
    assert ent == 101 and abs(r - (20 / 11 - 1)) < 1e-12
    r2, _ = fs.forward_return(dates, px, 100, 400, None)         # 끝이 자료 끝 너머: 상장 종목이면 NaN
    assert np.isnan(r2)
    r3, _ = fs.forward_return(dates, px, 100, 400, 0.0)          # 폐지 + 파산: 마지막 가격 x 0 -> -100%
    assert r3 == -1.0
    r4, _ = fs.forward_return(dates, px, 100, 400, 1.0)          # 인수합병: 마지막 가격
    assert abs(r4 - (22 / 11 - 1)) < 1e-12
    assert np.isnan(fs.forward_return(dates, px, 200, 10, None)[0])     # 공시일 뒤 가격 없음


def test_assign_buckets_is_within_month_and_respects_min_cell():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"month": ["a"] * 100 + ["b"] * 100 + ["c"] * 10, "x": np.r_[rng.normal(0, 1, 100), rng.normal(50, 1, 100), rng.normal(0, 1, 10)]})
    b = fs.assign_buckets(df, "x", 5, ["month"], 30)
    assert set(b[:100]) == {0, 1, 2, 3, 4} and set(b[100:200]) == {0, 1, 2, 3, 4}       # 달이 달라 수준이 달라도 각자 5분위
    assert (b[:100] == 4).sum() == 20
    assert (b[200:] == -1).all()                                                       # 표본 10 < 30
    df.loc[0, "x"] = np.nan
    assert fs.assign_buckets(df, "x", 5, ["month"], 30)[0] == -1


def test_group_spearman_detects_monotone_relation():
    df = pd.DataFrame({"m": ["a"] * 50 + ["b"] * 50, "x": list(range(50)) * 2, "y": list(range(50)) + list(range(49, -1, -1))})
    ic = fs.group_spearman(df, ["m"], "x", "y")
    assert abs(ic["a"] - 1.0) < 1e-9 and abs(ic["b"] + 1.0) < 1e-9


def test_centered_rank_and_fama_macbeth_recover_slope():
    rng = np.random.default_rng(1)
    n = 200
    rows = []
    for m in range(12):
        s = rng.normal(size=n)
        c = rng.normal(size=n)
        y = 0.10 * pd.Series(s).rank().to_numpy() / n + 0.3 * c + rng.normal(0, 0.05, n)
        rows.append(pd.DataFrame({"month": m, "s": s, "c": c, "y": y}))
    d = pd.concat(rows, ignore_index=True)
    d["_s"] = fs.centered_rank(d, ["month"], "s")
    assert abs(d["_s"].min() + 0.5) < 1e-9 and abs(d["_s"].max() - 0.5) < 1e-9
    fm = fs.fama_macbeth(d, ["month"], "y", ["_s", "c"])
    assert abs(fm.loc["_s", "평균"] - 0.10) < 0.03 and fm.loc["_s", "t"] > 5
    assert abs(fm.loc["c", "평균"] - 0.30) < 0.03


def test_add_signals_directions_and_point_in_time_accruals():
    ev = pd.DataFrame({
        "cik": [1, 1], "ptype": ["Q", "Q"], "period_end": pd.to_datetime(["2021-03-31", "2021-06-30"]),
        "form": "10-Q", "taxonomy": "us-gaap", "currency": "USD",
        "revenue": [120.0, 150.0], "revenue_py": [100.0, 125.0], "operating_income": [12.0, 15.0], "operating_income_py": [10.0, 10.0],
        "net_income": [10.0, 5.0], "net_income_py": [8.0, 8.0], "total_assets": [200.0, 200.0], "total_assets_py": [200.0, 200.0],
        "cfo": [15.0, 5.0], "fcf": [5.0, -2.0], "fcf_py": [1.0, 1.0], "debt": [50.0, 70.0], "debt_py": [60.0, 60.0], "cash": [30.0, 20.0], "cash_py": [25.0, 25.0],
        "shares_diluted": [10.0, 10.5], "shares_diluted_py": [10.0, 10.0], "gross_profit": [50.0, 60.0], "gross_profit_py": [40.0, 50.0],
        "total_liabilities": [80.0, 90.0], "total_liabilities_py": [90.0, 90.0], "current_assets": [60.0, 60.0], "current_liabilities": [30.0, 30.0],
        "current_assets_py": [50.0, 50.0], "current_liabilities_py": [30.0, 30.0], "eps_diluted": [1.0, 0.5], "eps_diluted_py": [0.8, 0.8]})
    e = fs.add_signals(ev)
    a, b = e.iloc[0], e.iloc[1]
    assert abs(a["rev_yoy"] - 0.2) < 1e-12 and abs(b["rev_yoy"] - 0.2) < 1e-12 and abs(b["rev_accel"]) < 1e-12
    assert a["growth_streak"] == 1 and b["growth_streak"] == 2
    assert a["debt_chg"] > 0 and b["debt_chg"] < 0               # 빚이 줄면 +, 늘면 −
    assert a["share_chg"] == 0 and b["share_chg"] < 0            # 주식 수 희석은 −
    assert a["cfo_vs_ni"] > 0 and a["fcf_pos"] == 1.0 and b["fcf_pos"] == 0.0
    assert a["net_margin_chg"] > 0 > b["net_margin_chg"]
