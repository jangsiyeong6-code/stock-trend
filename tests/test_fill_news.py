import unittest

import numpy as np
import pandas as pd

import fill_missing_news as fmn
import fill_news_build as fnb


class EarningsLabelTest(unittest.TestCase):
    def test_clear_beat_and_miss(self):
        self.assertEqual(fnb.earnings_label(1.00, 1.16, 3.0)[0], "긍정")
        self.assertEqual(fnb.earnings_label(1.00, 0.80, -2.0)[0], "부정")

    def test_small_surprise_is_neutral(self):
        self.assertEqual(fnb.earnings_label(1.00, 1.03, 5.0)[0], "중립")      # 3% < 5%
        self.assertEqual(fnb.earnings_label(0.01, 0.025, 1.0)[0], "중립")     # 150%지만 $0.015 차이
        self.assertEqual(fnb.earnings_label(0.30, 0.31, 0.0)[0], "중립")      # $0.01 차이

    def test_reaction_veto_makes_it_mixed(self):
        lab, why = fnb.earnings_label(1.00, 1.20, -6.0)
        self.assertEqual(lab, "중립")
        self.assertIn("혼재", why)
        self.assertEqual(fnb.earnings_label(1.00, 1.20, -1.0)[0], "긍정")      # 작은 반대 반응은 무시

    def test_negative_estimate_and_missing_values(self):
        self.assertEqual(fnb.earnings_label(-0.50, -0.20, 1.0)[0], "긍정")     # 적자 축소
        self.assertEqual(fnb.earnings_label(np.nan, 1.0, 1.0)[0], "중립")

    def test_relabel_only_touches_unknown_direction_earnings(self):
        sent = pd.DataFrame({"종목": ["AAA", "BBB"], "주": ["2023-05-07", "2023-05-07"], "분류": ["실적·매출 전망"] * 2,
                             "감성": ["중립", "중립"], "중립유형": ["실적(방향 미상)", "기타 중립"], "근거 한 줄": ["x", "y"], "확신도": ["높음"] * 2})
        er = pd.DataFrame({"symbol": ["AAA", "BBB"], "report_date": ["2023-05-09"] * 2, "eps_estimate": [1.0, 1.0],
                           "eps_actual": [1.5, 1.5], "close_pct": [4.0, 4.0]})
        ch = fnb.relabel_earnings(sent, er)
        self.assertEqual(ch["긍정"], 1)
        self.assertEqual(sent.loc[0, "감성"], "긍정")
        self.assertTrue(pd.isna(sent.loc[0, "중립유형"]))
        self.assertEqual(sent.loc[1, "감성"], "중립")   # 다른 중립은 그대로


class HeadlineRulesTest(unittest.TestCase):
    def test_holdings_spam_is_not_news(self):
        self.assertIsNone(fnb.headline_cause("Lincoln Electric Holdings Shares Sold by ARK Investment Management LLC"))
        self.assertIsNone(fnb.headline_cause("Acme Corp to host webcast for second quarter results"))

    def test_categories_and_sentiment(self):
        cat, s = fnb.headline_cause("Acme upgraded to buy by Big Bank, raises price target")
        self.assertEqual((cat, s), ("실적·매출 전망", "긍정"))
        cat, s = fnb.headline_cause("Acme sued over data breach")
        self.assertEqual((cat, s), ("소송·규제·사고", "부정"))
        cat, s = fnb.headline_cause("Acme launches new fast charger")
        self.assertEqual(cat, "신제품·기술 발표")
        self.assertEqual(s, "중립")


class SecRulesTest(unittest.TestCase):
    def test_earnings_8k(self):
        c = fnb.sec_cause({"form": "8-K", "items": ["2.02", "9.01"], "head": "Acme Reports Third Quarter 2024 Results", "url": "x", "acc": "a", "doc": "d"})
        self.assertEqual(c["분류"], "실적·매출 전망")

    def test_offering_equity_vs_debt(self):
        eq = fnb.sec_cause({"form": "424B5", "items": [], "body": "Prospectus Supplement 10,000,000 shares of common stock", "url": "x", "acc": "a", "doc": "d"})
        self.assertEqual(eq["감성"], "부정")
        debt = fnb.sec_cause({"form": "424B5", "items": [], "body": "$500,000,000 4.5% Senior Notes due 2034", "url": "x", "acc": "a", "doc": "d"})
        self.assertIsNone(debt)      # 채권 공모는 원인으로 보지 않는다

    def test_credit_agreements_and_investor_decks_are_not_causes(self):
        loan = {"form": "8-K", "items": ["1.01", "2.03"], "head": "", "url": "https://www.sec.gov/Archives/edgar/data/1/x", "acc": "0-0-0", "doc": "d"}
        import fill_news_build as m
        orig = m.item_text
        try:
            m.item_text = lambda e, n=700: "Item 1.01 Entry into a Material Definitive Agreement. entered into a Term Loan Credit Agreement with PNC"
            self.assertIsNone(m.sec_cause(loan))
            m.item_text = lambda e, n=700: "Item 7.01 Regulation FD Disclosure. posted an investor presentation on its website"
            self.assertIsNone(m.sec_cause({**loan, "items": ["7.01", "9.01"]}))
            m.item_text = lambda e, n=700: ("Item 5.02 Departure. notified the Company that he will depart from his role as Senior Vice President of Operations")
            self.assertIsNone(m.sec_cause({**loan, "items": ["5.02"]}))
            m.item_text = lambda e, n=700: ("Item 5.02 Departure. the Board appointed Jane Doe as Chief Financial Officer of the Company")
            self.assertEqual(m.sec_cause({**loan, "items": ["5.02"]})["분류"], "기타")
        finally:
            m.item_text = orig

    def test_amendments_and_noise_are_not_causes(self):
        self.assertIsNone(fnb.sec_cause({"form": "SC 13D/A", "items": [], "body": "", "url": "x", "acc": "a", "doc": "d"}))


class ConfidenceTest(unittest.TestCase):
    def test_in_week_official_is_high(self):
        wk = pd.Timestamp("2024-05-19")
        self.assertEqual(fnb.confidence({"날짜": "2024-05-22", "출처": "SEC EDGAR 8-K"}, wk), "높음")
        self.assertEqual(fnb.confidence({"날짜": "2024-05-16", "출처": "SEC EDGAR 8-K"}, wk), "중간")
        self.assertEqual(fnb.confidence({"날짜": "2024-05-16", "출처": "Google News · x"}, wk), "낮음")


class NameTest(unittest.TestCase):
    def test_short_name(self):
        self.assertEqual(fmn.short_name("LINCOLN ELECTRIC HOLDINGS INC"), "Lincoln Electric")
        self.assertEqual(fmn.short_name("Amcor plc"), "Amcor")


class DataFileTest(unittest.TestCase):
    def test_classification_has_no_row_left_half_done(self):
        d = pd.read_csv(fmn.CLASS_FILE, encoding="utf-8-sig")
        nn = d[d["분류"] == fnb.NO_NEWS]
        self.assertTrue((nn["검색상태"] == fnb.NOT_FOUND).all())
        self.assertTrue(nn["링크"].isna().all())
        found = d[~d["분류"].isin(["미확인", fnb.NO_NEWS])]
        self.assertTrue(found["뉴스 성격/요약"].notna().all())
        self.assertTrue(set(d["확신도"]) <= {"높음", "중간", "낮음", "없음"})


if __name__ == "__main__":
    unittest.main()
