"""research/bankrupt_prices.py 의 순수 함수 시험 (인터넷·자료 창고 없이 돈다)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(ROOT))
import bankrupt_prices as bp  # noqa: E402


def test_zero_past_tense_is_high_confidence_signal():
    kind, snip, _, past = bp.classify_text("On the Effective Date, all of the Company's equity interests were cancelled without consideration and have no value.")
    assert kind == "zero" and past and "cancelled" in snip


def test_zero_plan_future_tense_is_not_past():
    kind, _, _, past = bp.classify_text("Under the Plan, all existing common stock will be cancelled and holders will receive no distribution.")
    assert kind == "zero" and not past


def test_worthless_stock_deduction_notice_is_not_a_zero():
    t = "The order restricts transfers of common stock and declarations of worthlessness with respect to the common stock, and worthless stock deductions."
    assert bp.classify_text(t)[0] == "none"


def test_merger_cancellation_is_guarded():
    t = "Each share was cancelled and ceased to exist for no consideration; each share of merger sub was converted into the right to receive one share."
    assert bp.classify_text(t)[0] == "none"


def test_zero_with_warrants_to_holders_is_partial():
    t = "Holders of common stock will receive no distribution under the plan except that each holder that does not opt out will receive its pro rata share of the warrants."
    assert bp.classify_text(t)[0] == "partial"


def test_pick_final_latest_zero_wins_unless_later_partial():
    d = pd.Timestamp
    z1, p1, z2 = (d("2020-01-01"), "zero", True, "a", "u1"), (d("2020-06-01"), "partial", False, "b", "u2"), (d("2020-09-01"), "zero", True, "c", "u3")
    assert bp.pick_final([z1, p1])[1] == "partial"
    assert bp.pick_final([z1, p1, z2])[1] == "zero"
    assert bp.pick_final([(d("2020-01-01"), "none", False, "", "")]) is None


def test_confidence_levels():
    assert bp.confidence("zero", "2020-05-01", "2020-03-01", True) == "높음"
    assert bp.confidence("zero", "2020-05-01", "2020-03-01", False) == "보통"
    assert bp.confidence("zero", "2020-02-01", "2020-03-01", False) == "낮음"
    assert bp.confidence("partial", "2020-05-01", "2020-03-01", True) == "낮음"


def _daily(a, b):
    idx = pd.bdate_range(a, b)
    return pd.DataFrame({"date": idx, "close": 1.0})


def test_accept_series_rules():
    today = "2026-12-29"
    ok, _ = bp.accept_series(_daily("2019-01-01", "2024-08-30"), "2024-02-25", today)
    assert ok
    assert not bp.accept_series(_daily("2024-02-07", "2024-07-01"), "2024-02-07", today)[0]            # 폐지 뒤 자료만
    assert not bp.accept_series(_daily("2019-01-01", "2026-12-28"), "2024-02-25", today)[0]            # 지금도 거래(코드 재사용)
    assert not bp.accept_series(_daily("2019-01-01", "2023-01-01"), "2024-02-25", today)[0]            # 폐지 전에 끊김
    assert not bp.accept_series(_daily("2019-01-01", "2025-12-31"), "2024-02-25", today)[0]            # 폐지 400일 넘게 계속
    assert not bp.accept_series(None, "2024-02-25", today)[0]


def test_variants_adds_q_once():
    assert bp.variants("EBIX") == ["EBIX", "EBIXQ"]
    assert bp.variants("PARAA,PARA") == ["PARAA", "PARAAQ"]
    assert bp.variants(float("nan")) == []


def test_weekly_closes_uses_sunday_week_and_last_adj_close():
    d = pd.DataFrame({"cik": 1, "ticker": "X", "date": pd.to_datetime(["2024-01-08", "2024-01-12", "2024-01-15"]),
                      "adj_close": [1.0, 2.0, 3.0]})
    w = bp.weekly_closes(d)
    assert list(w["week"]) == ["2024-01-07", "2024-01-14"] and list(w["close"]) == [2.0, 3.0]


