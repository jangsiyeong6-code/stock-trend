from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import prediction_scorecard as ps

ROOT = Path(__file__).resolve().parents[1]


def frame(rows):
    return pd.DataFrame([{"ticker": "X", "week": pd.Timestamp("2025-01-05") + pd.Timedelta(weeks=i),
                          "p_old": p, "next_excess": e} for i, (p, e) in enumerate(rows)])


def test_hit_rate_and_base_rate():
    # 10 weeks: formula right on 7; the outcomes beat 4 times, so "always 하락" is right 6 times
    rows = [(0.6, 0.01)] * 4 + [(0.6, -0.01)] * 3 + [(0.4, -0.01)] * 3
    sc = ps.ticker_scorecard(frame(rows), pick_up_base=False)
    assert (sc["n"], sc["formula_hits"], sc["base_hits"]) == (10, 4 + 3, 6)
    assert sc["formula_rate"] == pytest.approx(0.7) and sc["base_rate"] == pytest.approx(0.6)
    assert sc["enough"]
    assert "7주(70%)" in ps.summary_text(sc) and "6주(60%)" in ps.summary_text(sc)


def test_even_probability_is_skipped_and_window_is_two_years():
    old = frame([(0.6, 0.01)]).assign(week=pd.Timestamp("2020-01-05"))
    rows = frame([(0.5, 0.01)] + [(0.6, 0.01)] * 12)
    sc = ps.ticker_scorecard(pd.concat([old, rows]), pick_up_base=True)
    assert sc["n"] == 12


def test_too_few_cases():
    sc = ps.ticker_scorecard(frame([(0.6, 0.01)] * 9), pick_up_base=False)
    assert sc["n"] == 9 and not sc["enough"]
    assert ps.too_few_text(9) == "최근 2년 동안 확률이 나온 주가 9주뿐이라 적중률을 말하기엔 너무 적습니다."
    assert ps.ticker_scorecard(frame([]), pick_up_base=False)["n"] == 0


def test_recent_table_newest_first_and_capped():
    t = ps.recent_table(frame([(0.6, 0.01)] * 30))
    assert len(t) == 20 and list(t["주"]) == sorted(t["주"], reverse=True)
    assert set(t["결과"]) == {"맞음"}


def test_stored_overall_matches_validation_doc():
    sc = ps.load_stored()
    assert sc["formula_rate"] == pytest.approx(0.5037, abs=1e-3)   # docs/WEIGHT_UPDATE.md: 50.37%
    assert sc["formula_rate"] < sc["base_rate"]
    assert [r["구간"] for r in sc["calibration"]] == ["0-40%", "40-50%", "50-60%", "60%+"]
    assert sum(r["건수"] for r in sc["calibration"]) == sc["n"]


def test_overall_page_loads():
    page = AppTest.from_file(str(next((ROOT / "pages").glob("9_*.py")))).run(timeout=30)
    assert not page.exception
    assert len(page.metric) == 2 and page.metric[0].value.endswith("%")
    assert len(page.dataframe) == 1
