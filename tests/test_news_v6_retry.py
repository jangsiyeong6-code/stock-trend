import unittest
from unittest import mock

import news_v6 as n6

REC = {"종목": "ABCD", "주": "2024-06-23", "창": ["2024-06-19", "2024-06-29"], "회사": "Acme Widgets, Inc."}
RSS = """<rss><channel>
<item><title>Acme Widgets shares jump on deal - Wire</title><source>Wire</source><pubDate>Fri, 21 Jun 2024 10:00:00 GMT</pubDate><link>http://a</link></item>
<item><title>ABCD stock rallies - Wire</title><source>Wire</source><pubDate>Sat, 22 Jun 2024 10:00:00 GMT</pubDate><link>http://b</link></item>
<item><title>Acme Widgets too early - Wire</title><source>Wire</source><pubDate>Mon, 17 Jun 2024 10:00:00 GMT</pubDate><link>http://c</link></item>
<item><title>Unrelated company news - Wire</title><source>Wire</source><pubDate>Fri, 21 Jun 2024 10:00:00 GMT</pubDate><link>http://d</link></item>
</channel></rss>"""


class RetryTest(unittest.TestCase):
    def test_queries_widen_range_but_matches_stay_in_window(self):
        with mock.patch.object(n6.nv.fmn, "fetch", return_value=RSS):
            res = n6.retry_evidence(REC, "Acme Widgets")
        self.assertEqual([e["head"] for e in res], ["Acme Widgets shares jump on deal", "ABCD stock rallies"])
        self.assertTrue(all("2024-06-19" <= e["date"] <= "2024-06-29" for e in res))

    def test_failed_fetch_is_none(self):
        with mock.patch.object(n6.nv.fmn, "fetch", return_value=None):
            self.assertIsNone(n6.retry_evidence(REC, "Acme Widgets"))

    def test_query_range_is_wider_than_window(self):
        import pandas as pd
        qs = n6.retry_queries(REC, "Acme Widgets", pd.Timestamp("2024-06-19"), pd.Timestamp("2024-06-29"))
        self.assertIn("after%3A2024-06-16", qs[0][0])
        self.assertIn("before%3A2024-07-03", qs[0][0])


if __name__ == "__main__":
    unittest.main()


class ReclassifyTest(unittest.TestCase):
    def test_only_no_news_rows_with_new_headline_are_dropped(self):
        import tempfile
        from pathlib import Path

        import pandas as pd
        wk = n6.nv.WEEK_COL
        no = n6.nv.fnb.NO_NEWS
        cls = pd.DataFrame({"종목": ["A", "B", "C"], wk: ["2024-06-23"] * 3, "차수": ["v6"] * 3, "분류": [no, no, "기타"]})
        gn = {("A", "2024-06-23"): {"증거": [{"head": "Acme Widgets wins large contract", "date": "2024-06-21", "url": "u", "src": "x", "domain": "d"}]},
              ("B", "2024-06-23"): {"증거": []}, ("C", "2024-06-23"): {"증거": []}}
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "c.csv"
            cls.to_csv(f, index=False, encoding="utf-8-sig")
            with mock.patch.object(n6.nv.fnb, "CLASS_FILE", f), mock.patch.object(n6, "read_jsonl", lambda p: list(gn.values()) and [{"종목": k[0], "주": k[1], **v} for k, v in gn.items()]), \
                    mock.patch.object(n6, "retry_done_keys", lambda: set(gn)), \
                    mock.patch.object(n6, "headline_candidates", lambda k, g: [1] if k[0] == "A" else []):
                self.assertEqual(n6.reclassify_retried(), 1)
                left = pd.read_csv(f, encoding="utf-8-sig")
        self.assertEqual(list(left["종목"]), ["B", "C"])                  # 원인이 나온 A 의 '뉴스 없음' 행만 지워진다
