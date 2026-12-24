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
