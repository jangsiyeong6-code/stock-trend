import unittest

import numpy as np
import pandas as pd

import news_sentiment_effect as nse


class LabelFileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sent = pd.read_csv(nse.SENT_FILE, encoding="utf-8-sig")
        cls.cls = pd.read_csv(nse.CLASS_FILE, encoding="utf-8-sig")

    def test_labels_cover_exactly_the_classified_weeks(self):
        known = self.cls[~self.cls["분류"].isin(["미확인", nse.NO_NEWS_CLASS])]
        a = set(zip(known["종목"], known[nse.WEEK_COL]))
        b = set(zip(self.sent["종목"], self.sent["주"]))
        self.assertEqual(a, b)
        self.assertFalse(self.sent.duplicated(["종목", "주"]).any())

    def test_values_are_valid_and_have_reason(self):
        self.assertTrue(set(self.sent["감성"]) <= {"긍정", "부정", "중립"})
        self.assertTrue(set(self.sent["확신도"]) <= {"높음", "중간", "낮음"})
        self.assertTrue(self.sent["근거 한 줄"].astype(str).str.len().gt(3).all())

    def test_load_groups_adds_unconfirmed_and_no_news_as_own_groups(self):
        g = nse.load_groups(versions=None)
        self.assertEqual(int((g["grp"] == "미확인").sum()), int((self.cls["분류"] == "미확인").sum()))
        self.assertEqual(int((g["grp"] == "뉴스 없음").sum()), int((self.cls["분류"] == nse.NO_NEWS_CLASS).sum()))
        self.assertFalse(g.duplicated(["ticker", "week"]).any())


def toy_panel():
    """같은 칸(상승, 3~5%, 실적 아님)에 평범한 주 20개와 긍정 4개·부정 4개 급증 주."""
    rows = []
    for i in range(20):
        rows.append(("A", f"2023-01-{i+1:02d}", False, "비급증", 0.04, 0.01 if i % 2 else -0.01))
    for i in range(4):
        rows.append(("B", f"2023-02-{i+1:02d}", True, "긍정", 0.04, 0.02))
    for i in range(4):
        rows.append(("C", f"2023-03-{i+1:02d}", True, "부정", 0.04, -0.02))
    d = pd.DataFrame(rows, columns=["ticker", "week", "spike", "grp", "move", "excess_1w"])
    d["week"] = pd.to_datetime(d["week"])
    d["direction"], d["size"], d["earn_week"] = "상승", "3~5%", "아니오"
    d["excess_4w"] = d["excess_1w"]
    return d


class MatchingTest(unittest.TestCase):
    def test_as_spike_keeps_only_control_and_group(self):
        s = nse.as_spike(toy_panel(), "긍정")
        self.assertEqual(set(s["grp"]), {"비급증", "긍정"})
        self.assertEqual(int(s["spike"].sum()), 4)

    def test_positive_beats_control_and_negative_loses(self):
        p = toy_panel()
        beat_p, ex_p, n, used = nse.matched_pair(nse.as_spike(p, "긍정"), "excess_1w")
        beat_n, ex_n, _, _ = nse.matched_pair(nse.as_spike(p, "부정"), "excess_1w")
        self.assertEqual((n, used), (4, 4))
        self.assertAlmostEqual(beat_p, 50.0)   # 대조 이긴 비율 50%, 긍정은 100%
        self.assertAlmostEqual(beat_n, -50.0)
        self.assertGreater(ex_p, 0)
        self.assertLess(ex_n, 0)

    def test_pair_diff_is_difference_of_effects(self):
        p = toy_panel()
        beat, ex = nse.pair_diff(p, "긍정", "부정", "excess_1w")
        self.assertAlmostEqual(beat, 100.0)
        self.assertAlmostEqual(ex, 4.0)

    def test_attach_groups_drops_unclassified_spikes(self):
        p = toy_panel()
        p["has"] = 1
        groups = pd.DataFrame({"ticker": ["B"], "week": [pd.Timestamp("2023-02-01")], "grp": ["긍정"], "중립유형": [""]})
        out = nse.attach_groups(p.drop(columns=["grp"]), groups)
        self.assertEqual(int((out["grp"] == "긍정").sum()), 1)
        self.assertEqual(int((out["grp"] == "비급증").sum()), 20)
        self.assertEqual(len(out), 21)  # 분류 없는 급증 7개는 빠진다


if __name__ == "__main__":
    unittest.main()
