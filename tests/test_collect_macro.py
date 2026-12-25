import unittest

import pandas as pd

import collect_macro as cm


class WeeklyAlignTest(unittest.TestCase):
    def test_value_is_last_one_published_by_friday(self):
        weeks = pd.DatetimeIndex(["2024-01-07", "2024-01-14"])             # 일요일 시작; 금요일 = 01-12, 01-19
        s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-10", "2024-01-11", "2024-01-12"]))
        w = cm.to_weekly(s, 1, weeks)
        self.assertEqual(w.iloc[0], 2.0)                                    # 금요일(12일) 값은 토요일에 공개 -> 목요일(11일) 값
        self.assertEqual(w.iloc[1], 3.0)

    def test_icsa_week_ending_saturday_is_not_used_before_thursday_release(self):
        weeks = pd.DatetimeIndex(["2024-01-07", "2024-01-14", "2024-01-21"])
        s = pd.Series([200.0, 210.0, 250.0], index=pd.to_datetime(["2024-01-06", "2024-01-13", "2024-01-20"]))     # 토요일 끝나는 주
        w = cm.to_weekly(s, 5, weeks)
        # 1월 14일 주 금요일(19일): 13일 주 값은 목요일 18일 공개 -> 사용 가능(210). 20일 값(250)은 25일 공개 -> 아직 못 씀
        self.assertEqual(w.loc["2024-01-14"], 210.0)
        self.assertEqual(w.loc["2024-01-21"], 250.0)                        # 20일 값은 25일(목) 공개 -> 21일 주 금요일(26일)에는 사용 가능
        self.assertEqual(w.loc["2024-01-07"], 200.0)

    def test_monthly_series_waits_for_publication(self):
        weeks = pd.DatetimeIndex(["2024-01-28", "2024-03-10"])
        s = pd.Series([4.0, 4.1], index=pd.to_datetime(["2024-01-01", "2024-02-01"]))
        w = cm.to_weekly(s, 35, weeks)
        self.assertTrue(pd.isna(w.iloc[0]))                                 # 1월 값은 2월 5일(1일+35)에야 쓸 수 있다: 01-28 주 금요일(2월 2일)에는 아직 없음
        self.assertEqual(w.iloc[1], 4.1)

    def test_parse_csv_drops_missing_dots(self):
        s = cm.parse_csv("observation_date,DGS10\n2024-01-01,.\n2024-01-02,4.0\n", "DGS10")
        self.assertEqual(len(s), 1)
        self.assertEqual(s.iloc[0], 4.0)
        with self.assertRaises(ValueError):
            cm.parse_csv("a,b,c\n1,2,3\n", "X")


class BuildIsolationTest(unittest.TestCase):
    def test_one_failed_series_keeps_old_column_and_others_update(self):
        weeks = pd.date_range("2024-01-07", periods=3, freq="7D")
        old = pd.DataFrame({"DGS10": [1.0, 1.0, 1.0], "DGS2": [9.0, 9.0, 9.0]}, index=weeks)

        def fetch(sid):
            if sid == "DGS10":
                raise OSError("down")
            return pd.Series([5.0], index=pd.to_datetime(["2024-01-01"]))

        out, status = cm.build(fetch=fetch, existing=old, weeks=weeks, log=lambda *_: None)
        self.assertEqual(status["DGS10"]["status"], "failed")
        self.assertEqual(list(out["DGS10"]), [1.0, 1.0, 1.0])               # 이전 값 유지
        self.assertEqual(list(out["DGS2"]), [5.0, 5.0, 5.0])
        self.assertEqual(status["DGS2"]["status"], "ok")

    def test_series_lags_are_conservative(self):
        self.assertGreaterEqual(cm.SERIES["ICSA"], 5)
        self.assertGreaterEqual(cm.SERIES["UNRATE"], 30)
        self.assertGreaterEqual(cm.SERIES["DGS10"], 1)


if __name__ == "__main__":
    unittest.main()
