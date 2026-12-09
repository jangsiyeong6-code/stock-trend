import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import equity_history
import signal_split as ss

WEEKS = pd.date_range("2024-01-07", periods=14, freq="7D")


def case(symbol, week, excess, tier=1):
    return {"tier": tier, "symbol": symbol, "week": pd.Timestamp(week), "next_excess": excess}


def series(values, start="2024-01-07"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="7D"), dtype=float)


class SpikeFlagsTest(unittest.TestCase):
    def test_spike_continued_and_no_baseline(self):
        s = series([10] * 8 + [30, 30, 10, 10])
        flags = ss.spike_flags(s, as_of="2026-01-01")
        self.assertEqual(ss.search_group(flags, s.index[8]), "급증")
        self.assertEqual(ss.search_group(flags, s.index[9]), "급증 이어짐")
        self.assertEqual(ss.search_group(flags, s.index[11]), "급증 아님")
        self.assertEqual(ss.search_group(flags, s.index[2]), "자료 없음")   # fewer than 8 prior weeks
        self.assertEqual(ss.search_group(flags, pd.Timestamp("2030-01-06")), "자료 없음")
        self.assertEqual(ss.search_group(None, s.index[8]), "자료 없음")

    def test_unfinished_week_is_no_data(self):
        s = series([10] * 8 + [30])
        flags = ss.spike_flags(s, as_of=s.index[-1] + pd.Timedelta(days=3))
        self.assertEqual(ss.search_group(flags, s.index[-1]), "자료 없음")


class SplitTest(unittest.TestCase):
    def setUp(self):
        self.trends = {"AAA": series([10] * 8 + [30, 10, 10, 10])}
        self.labels = {("AAA", pd.Timestamp(WEEKS[0] + pd.Timedelta(weeks=8))): "긍정"}
        spike_week = self.trends["AAA"].index[8]
        self.cases = [case("AAA", spike_week, 0.05), case("AAA", spike_week - pd.Timedelta(weeks=1), -0.02, 2),
                      case("ZZZ", spike_week, 0.01, 3)]

    def test_weighted_share_matches_main_math_and_counts_add_up(self):
        out = ss.split_cases(self.cases, self.trends, self.labels, as_of="2026-01-01")
        spike = out["search"]["급증"]
        self.assertEqual(spike["n"], 1)
        self.assertEqual(spike["up"], 1.0)
        self.assertEqual(out["search"]["자료 없음"]["n"], 2)   # no baseline week + ticker without data
        self.assertEqual(out["search"]["자료 없음"]["up"], 1.0 / (2.0 + 1.0))  # weights 2.0 (down) and 1.0 (up)
        for kind in ("search", "news"):
            self.assertEqual(sum(g["n"] for g in out[kind].values() if g), len(self.cases))

    def test_news_groups_and_empty_groups(self):
        out = ss.split_cases(self.cases, self.trends, self.labels, as_of="2026-01-01")
        self.assertEqual(out["news"]["긍정"]["n"], 1)
        self.assertEqual(out["news"]["분류 안 됨"]["n"], 2)
        self.assertIsNone(out["news"]["부정"])
        self.assertIsNone(out["search"]["급증 이어짐"])

    def test_low_confidence_flag(self):
        out = ss.split_cases(self.cases, self.trends, self.labels, as_of="2026-01-01")
        self.assertTrue(out["search"]["급증"]["low_confidence"])
        many = [case("AAA", self.trends["AAA"].index[8], 0.1)] * equity_history.LOW_CONFIDENCE_N
        big = ss.split_cases(many, self.trends, {}, as_of="2026-01-01")
        self.assertFalse(big["search"]["급증"]["low_confidence"])


class CurrentStateTest(unittest.TestCase):
    def test_covered_week(self):
        trends = {"AAA": series([10] * 8 + [30])}
        week = trends["AAA"].index[8]
        state = ss.current_state("AAA", week, trends, {("AAA", week): "부정"}, as_of="2026-01-01")
        self.assertEqual((state["search"], state["news"]), ("급증", "부정"))

    def test_missing_data_is_reported_not_guessed(self):
        trends = {"AAA": series([10] * 9)}
        later = trends["AAA"].index[-1] + pd.Timedelta(weeks=3)
        state = ss.current_state("AAA", later, trends, {}, as_of="2027-01-01")
        self.assertEqual((state["search"], state["news"]), ("자료 없음", "분류 안 됨"))
        self.assertEqual(ss.current_state("NOPE", later, trends, {}, as_of="2027-01-01")["has_trends"], False)

    def test_analyze_without_cases_or_with_error(self):
        self.assertIsNone(ss.analyze({"error": "x"}, trends={}, labels={}))
        self.assertIsNone(ss.analyze({"cases": [], "profile": None}, trends={}, labels={}))

    def test_analyze_ticker_without_any_data(self):
        history = {"cases": [case("QQQ", "2024-03-03", 0.1)], "current_week": pd.Timestamp("2024-03-10"),
                   "profile": equity_history.Profile("QQQ", "", "", None)}
        out = ss.analyze(history, trends={}, labels={})
        self.assertEqual(out["search"]["자료 없음"]["n"], 1)
        self.assertEqual(out["current"]["search"], "자료 없음")


class LoaderTest(unittest.TestCase):
    def test_new_files_flow_in_without_code_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            data, staging = Path(tmp) / "data", Path(tmp) / "stage"
            data.mkdir(), staging.mkdir()
            (data / "weekly_us_stock_search.csv").write_text("week,AAA\n2024-01-07,5\n2024-01-14,<1\n", encoding="utf-8")
            (data / "weekly_us_stock_search_v9.csv").write_text(",BBB\n2024-01-07,7.0\n", encoding="utf-8")
            (staging / "CCC.csv").write_text("week,CCC\n2024-01-07,9\n", encoding="utf-8")
            table = ss.load_trends_table(data, staging)
            self.assertEqual(set(table), {"AAA", "BBB", "CCC"})
            self.assertEqual(table["AAA"].iloc[1], 0)
            (data / "weekly_us_stock_search_v10.csv").write_text(",DDD\n2024-01-07,1\n", encoding="utf-8")
            self.assertIn("DDD", ss.load_trends_table(data, staging))

    def test_missing_files_give_empty_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(ss.load_trends_table(Path(tmp), Path(tmp) / "none"), {})
            self.assertEqual(ss.load_news_labels(Path(tmp) / "a.csv", Path(tmp) / "b.csv"), {})

    def test_news_labels_from_stored_files(self):
        labels = ss.load_news_labels()
        self.assertTrue(labels)
        self.assertLessEqual(set(labels.values()), {"긍정", "부정", "중립", "뉴스 없음"})


if __name__ == "__main__":
    unittest.main()
