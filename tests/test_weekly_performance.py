import unittest

import pandas as pd

from analysis import next_week_performance, summarize


class WeeklySummaryTests(unittest.TestCase):
    def test_counts_and_percentage_with_missing_comparisons(self):
        data = pd.DataFrame({
            "baseline": [10.0, 10.0, 10.0, 10.0, float("nan"), 10.0],
            "spike": [True, True, True, False, False, False],
            "spike_continued": [False, False, False, False, False, True],
            "excess": [0.04, 0.0, None, None, 0.02, 0.03],
            "beat_spy": pd.array([True, False, None, None, True, True], dtype="boolean"),
        })

        spike, ordinary = summarize(data).to_dict("records")
        self.assertEqual(spike["횟수"], 3)
        self.assertEqual(spike["비교 가능 건수"], 2)
        self.assertEqual(spike["SPY보다 더 오른 비율(%)"], 50.0)
        self.assertEqual(spike["평균 초과수익률(%)"], 2.0)
        self.assertEqual(ordinary["횟수"], 1)
        self.assertEqual(ordinary["비교 가능 건수"], 0)
        self.assertTrue(pd.isna(ordinary["SPY보다 더 오른 비율(%)"]))
        self.assertTrue(pd.isna(ordinary["평균 초과수익률(%)"]))


class WeeklyPerformanceTests(unittest.TestCase):
    def setUp(self):
        # AAPL spike recorded in data/new_spikes.csv. Good Friday was April 18.
        self.weeks = pd.DatetimeIndex(["2025-04-06"], name="week")
        self.prices = pd.concat(
            {"Close": pd.DataFrame(
                {"AAPL": [90.0, 100.0, 300.0, 105.0], "SPY": [160.0, 200.0, 230.0, 204.0]},
                index=pd.to_datetime(["2025-04-10", "2025-04-11", "2025-04-16", "2025-04-17"]),
            )},
            axis=1,
        )

    def result(self, as_of="2025-04-17T20:01Z"):
        return next_week_performance(
            self.weeks, self.prices, "AAPL", as_of=as_of,
        ).iloc[0]

    def test_good_friday_close_to_close(self):
        result = self.result()
        self.assertEqual(result.start_session, pd.Timestamp("2025-04-11"))
        self.assertEqual(result.end_session, pd.Timestamp("2025-04-17"))
        self.assertAlmostEqual(result.stock_ret, 0.05)
        self.assertAlmostEqual(result.spy_ret, 0.02)
        self.assertAlmostEqual(result.excess, 0.03)
        self.assertTrue(result.beat_spy)
        self.assertEqual(result.unavailable_reason, "")

    def test_missing_stock_or_spy_prices_do_not_shift_either_endpoint(self):
        self.prices.loc["2025-04-11", ("Close", "AAPL")] = float("nan")
        result = self.result()
        self.assertEqual(result.start_session, pd.Timestamp("2025-04-11"))
        self.assertTrue(pd.isna(result.stock_ret))
        self.assertAlmostEqual(result.spy_ret, 0.02)
        self.assertTrue(pd.isna(result.excess))
        self.assertEqual(result.unavailable_reason, "종목 종가 없음")
        self.assertTrue(pd.isna(result.beat_spy))

        self.prices.loc["2025-04-11", ("Close", "AAPL")] = 100.0
        self.prices = self.prices.drop(columns=[("Close", "SPY")])
        result = self.result()
        self.assertAlmostEqual(result.stock_ret, 0.05)
        self.assertTrue(pd.isna(result.spy_ret))
        self.assertEqual(result.unavailable_reason, "SPY 종가 없음")
        self.assertTrue(pd.isna(result.beat_spy))

    def test_missing_final_session_row_does_not_use_previous_day(self):
        self.prices = self.prices.drop(pd.Timestamp("2025-04-17"))
        result = self.result()
        self.assertEqual(result.end_session, pd.Timestamp("2025-04-17"))
        self.assertTrue(pd.isna(result.stock_ret))
        self.assertTrue(pd.isna(result.spy_ret))
        self.assertEqual(result.unavailable_reason, "종목·SPY 종가 없음")

    def test_unfinished_session_and_tie(self):
        result = self.result(as_of="2025-04-17T19:59Z")
        self.assertTrue(pd.isna(result.stock_ret))
        self.assertTrue(pd.isna(result.spy_ret))
        self.assertTrue(pd.isna(result.beat_spy))
        self.assertEqual(result.unavailable_reason, "다음 주가 아직 안 끝남")

        self.prices.loc["2025-04-17", ("Close", "AAPL")] = 102.0
        result = self.result()
        self.assertEqual(result.excess, 0)
        self.assertFalse(result.beat_spy)
