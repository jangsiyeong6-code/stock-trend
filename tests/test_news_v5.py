import unittest

import pandas as pd

import news_v5 as nv
import select_news_v5 as sel


class SelectionTest(unittest.TestCase):
    def test_ranking_is_strength_then_ties_and_deterministic(self):
        r = sel.ranked()
        self.assertTrue(r["강도"].is_monotonic_decreasing)
        self.assertEqual(list(r["순위"]), list(range(1, len(r) + 1)))
        self.assertTrue(r.equals(sel.ranked()))

    def test_stored_targets_are_the_top_of_the_ranking(self):
        t = pd.read_csv(sel.OUT, encoding="utf-8-sig")
        top = sel.ranked().head(len(t))
        self.assertGreaterEqual(len(t), 1000)
        self.assertEqual(list(zip(t["종목"], t["급증한 주"])), list(zip(top["종목"], top["급증한 주"])))


class BuiltDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cls = pd.read_csv(nv.fnb.CLASS_FILE, encoding="utf-8-sig")
        cls.sent = pd.read_csv(nv.fnb.SENT_FILE, encoding="utf-8-sig")
        cls.t = pd.read_csv(nv.TARGETS, encoding="utf-8-sig")
        cls.v5 = cls.cls[cls.cls["차수"] == nv.VERSION]

    def test_every_researched_target_has_exactly_one_row_and_none_is_unconfirmed(self):
        done = {(r["종목"], r["주"]) for r in nv.read_jsonl(nv.EVIDENCE)}
        targets = set(zip(self.t["종목"], self.t["급증한 주"]))
        self.assertEqual(set(zip(self.v5["종목"], self.v5[nv.WEEK_COL])), done & targets)
        self.assertGreaterEqual(len(self.v5), 1000)
        self.assertFalse(self.v5.duplicated(["종목", nv.WEEK_COL]).any())
        self.assertFalse((self.v5["분류"] == "미확인").any())

    def test_no_news_rows_use_the_existing_values(self):
        nn = self.v5[self.v5["분류"] == nv.fnb.NO_NEWS]
        self.assertTrue((nn["검색상태"] == nv.fnb.NOT_FOUND).all())
        self.assertTrue((nn["확신도"] == "없음").all())

    def test_found_rows_have_a_matching_tone_label(self):
        found = self.v5[self.v5["분류"] != nv.fnb.NO_NEWS]
        keys = set(zip(found["종목"], found[nv.WEEK_COL]))
        sk = set(zip(self.sent["종목"], self.sent["주"])) & set(zip(self.v5["종목"], self.v5[nv.WEEK_COL]))
        self.assertEqual(keys, sk)
        self.assertTrue(found["링크"].notna().all())


class DecisionTest(unittest.TestCase):
    def test_earnings_week_is_cause_with_eps_tone(self):
        rec = {"종목": "ZZZ", "주": "2025-01-05", "창": ["2025-01-01", "2025-01-11"], "회사": "Zed Inc",
               "증거": [{"src": "실적 이력", "date": "2025-01-07", "timing": "장후", "eps_estimate": 1.0, "eps_actual": 1.2,
                       "surprise_pct": 20, "gap_pct": 3, "close_pct": 4, "reaction_date": "2025-01-08"}]}
        cause, rest = nv.decide(rec, {})
        self.assertEqual(cause["분류"], "실적·매출 전망")
        self.assertEqual(cause["감성"], "긍정")

    def test_no_evidence_is_no_cause(self):
        rec = {"종목": "ZZZ", "주": "2025-01-05", "창": ["2025-01-01", "2025-01-11"], "회사": "Zed Inc", "증거": []}
        self.assertIsNone(nv.decide(rec, {})[0])
        gn = {("ZZZ", "2025-01-05"): {"증거": [{"head": "Zed Inc wins major contract", "date": "2025-01-06", "url": "u", "domain": "x"}]}}
        self.assertIsNone(nv.decide(rec, gn)[0])        # 사람이 고르지 않은 헤드라인은 원인이 아니다


if __name__ == "__main__":
    unittest.main()
