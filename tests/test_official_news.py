from dataclasses import replace
from datetime import date, datetime, timezone
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import pandas as pd
from streamlit.testing.v1 import AppTest

import analysis
from official_news import (
    AMD_ARCHIVE, ISSUER_FEEDS, RESULTS, SEC_INDEX, SEC_SOURCE, SEC_SUBMISSIONS, SEC_TICKERS, Coverage,
    News, archive_lookup, dated_issuer_archive, deduplicate, filing_url, issuer_news, lookup, lookup_issuer,
    normalize_ticker,
)
from official_news_comparison import (
    SearchObservation, compare_cases, historical_cases, post_news_search,
)


CHECKED = datetime(2024, 7, 20, tzinfo=timezone.utc)
RSS = b"""<rss><channel>
<item><title>NVIDIA reports financial results</title><link>https://nvidianews.nvidia.com/news/results</link>
<pubDate>Thu, 27 Jun 2024 20:00:00 GMT</pubDate></item>
<item><title>NVIDIA reports financial results</title><link>https://nvidianews.nvidia.com/news/results?ref=x</link>
<pubDate>Thu, 27 Jun 2024 20:00:00 GMT</pubDate></item>
<item><title>Third-party article</title><link>https://example.com/news</link></item>
</channel></rss>"""


class OfficialSourcesTests(unittest.TestCase):
    def test_microsoft_press_release_survives_sec_failure_with_exact_publication(self):
        feed = "https://news.microsoft.com/source/tag/press-releases/feed/"
        release = "https://news.microsoft.com/source/2026/12/02/microsoft-announces-quarterly-dividend-30/"
        submissions = SEC_SUBMISSIONS.format(cik=789019)
        requests = []

        def request(url):
            requests.append(url)
            if url == submissions:
                raise HTTPError(url, 403, "Forbidden", None, None)
            self.assertEqual(url, feed)
            return f"""<rss><channel><item><title>Microsoft announces quarterly dividend</title>
            <link>{release}</link><pubDate>Wed, 02 Dec 2026 22:42:36 +0000</pubDate>
            </item></channel></rss>"""

        _, items, coverage = lookup("MSFT", request=request,
                                    clock=lambda: datetime(2026, 12, 8, tzinfo=timezone.utc))
        self.assertEqual(requests, [feed, submissions])
        item, = items
        self.assertEqual(item.url, release)
        self.assertEqual(item.evidence_url, feed)
        self.assertEqual(item.published.isoformat(), "2026-12-02T22:42:36+00:00")
        self.assertEqual(item.public_window, (item.published, item.published))
        self.assertEqual([source.status for source in coverage], ["확인", "실패"])
        self.assertEqual(coverage[1].detail, "HTTP 403")

    def test_independent_archive_retrieves_issuer_and_sec_public_evidence(self):
        day = date(2024, 7, 3)
        amd = f"{AMD_ARCHIVE}?year=2024&page=1"
        index = SEC_INDEX.format(year=2024, quarter=3, day=day)
        filing = filing_url(2488, "0000002488-24-000012")
        responses = {
            amd: f'''<article class="media"><div class="media-heading">
              <a href="{AMD_ARCHIVE}/detail/1/results">AMD reports financial results</a></div>
              <time datetime="2024-07-03T16:15:00">Jul 3, 2024 4:15 pm EDT</time></article>''',
            index: b"""CIK|Company Name|Form Type|Date Filed|Filename
--------------------------------------------------------------
2488|AMD|8-K|2024-07-03|edgar/data/2488/0000002488-24-000012.txt
99|Another issuer|10-K|2024-07-03|edgar/data/99/0000000099-24-000014.txt""",
            filing: '''<div>SEC Accession No. 0000002488-24-000012</div>
              <div class="infoHead">Accepted</div><div>2024-07-02 19:30:00</div>
              <div class="infoHead">Items</div><div>Item 2.02: Results of Operations</div>''',
        }
        _, rows, coverage = archive_lookup(
            "AMD", day, request=responses.__getitem__,
            index_request=lambda url: (responses[url], "Thu, 04 Jul 2024 02:05:00 GMT"),
            clock=lambda: CHECKED,
        )
        self.assertEqual([row.status for row in coverage], ["확인", "확인"])
        self.assertEqual(len(rows), 2)
        release, sec = rows
        self.assertEqual(release.published.isoformat(), "2024-07-03T20:15:00+00:00")
        self.assertEqual(sec.evidence_url, index)
        self.assertIsNone(sec.published)
        self.assertEqual(sec.public_index_date, day)
        self.assertEqual(sec.public_window[1].isoformat(), "2024-07-04T02:05:00+00:00")
        self.assertEqual(sec.accepted.isoformat(), "2024-07-02T23:30:00+00:00")
        self.assertEqual(sec.reason, RESULTS)
        submission = News(sec.title, SEC_SOURCE, filing, RESULTS, None, accepted=sec.accepted)
        self.assertEqual(deduplicate([submission, sec]), [sec])
        self.assertIsNone(replace(sec, public_by=None).public_window)

    def test_issuer_archive_keeps_date_precision_without_using_update_time(self):
        url = "https://www.apple.com/newsroom/archive/2024/?page=1"
        raw = b'''<a class="result__item" href="/newsroom/2024/07/results/"
          aria-label="July 3, 2024 - PRESS RELEASE - Apple reports third quarter results">Results</a>'''
        rows, skipped = dated_issuer_archive(raw, "AAPL", url, 2024, CHECKED)
        self.assertEqual(skipped, 0)
        self.assertEqual(rows[0].reason, RESULTS)
        self.assertIsNone(rows[0].published)
        self.assertEqual(rows[0].public_window, (pd.Timestamp("2024-07-02T10:00Z"),
                                                 pd.Timestamp("2024-07-04T12:00Z")))

    def test_issuer_dedup_and_independent_sec_failure(self):
        requests = []
        submissions = SEC_SUBMISSIONS.format(cik=1045810)

        def request(url):
            requests.append(url)
            if url == submissions:
                raise HTTPError(url, 403, "Forbidden", None, None)
            return RSS

        for _ in range(2):
            _, items, coverage = lookup(" nvda ", request=request, clock=lambda: CHECKED)
            self.assertEqual(len(items), 1)
            self.assertEqual(items[0].published.isoformat(), "2024-06-27T20:00:00+00:00")
            self.assertEqual(items[0].reason, RESULTS)
            self.assertEqual(coverage[0].status, "일부 확인")
            self.assertEqual(coverage[1].detail, "HTTP 403")
        self.assertEqual(requests, [ISSUER_FEEDS["NVDA"][1], submissions] * 2)

    def test_sec_identity_acceptance_and_scope(self):
        endpoint = SEC_SUBMISSIONS.format(cik=1045810)
        payload = {"cik": "1045810", "name": "NVIDIA CORP", "tickers": ["NVDA"], "filings": {"recent": {
            "form": ["8-K", "4"], "items": ["2.02,9.01", ""],
            "accessionNumber": ["0001045810-24-000001", "0001045810-24-000002"],
            "acceptanceDateTime": ["2024-07-15T20:00:00Z", "2024-07-16T20:00:00Z"],
        }}}
        responses = {ISSUER_FEEDS["NVDA"][1]: b"bad XML", endpoint: json.dumps(payload),
                     SEC_TICKERS: json.dumps({"0": {"ticker": "NVDA", "cik_str": 1045810}})}
        _, items, coverage = lookup("NVDA", request=responses.__getitem__, clock=lambda: CHECKED)
        self.assertEqual([row.status for row in coverage], ["실패", "확인"])
        self.assertEqual(len(items), 1)
        self.assertIsNone(items[0].published)
        self.assertEqual(items[0].accepted.isoformat(), "2024-07-15T20:00:00+00:00")
        self.assertEqual(items[0].reason, RESULTS)
        self.assertIn("/1045810/000104581024000001/", items[0].url)
        payload["tickers"] = ["AAPL"]
        responses[endpoint] = json.dumps(payload)
        self.assertEqual(lookup("NVDA", request=responses.__getitem__, clock=lambda: CHECKED)[2][1].status, "실패")

    def test_atom_update_and_naive_or_future_dates_are_not_publication(self):
        raw = b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry><title>Apple introduces a product</title>
        <link href="https://www.apple.com/newsroom/release/"/><updated>2024-07-15T20:00:00Z</updated>
        <published>2024-07-15</published></entry><entry><title>Future</title>
        <link href="https://www.apple.com/newsroom/future/"/><published>2030-07-15T20:00:00Z</published>
        </entry></feed>"""
        items, skipped = issuer_news(raw, *ISSUER_FEEDS["AAPL"], CHECKED)
        self.assertEqual(skipped, 0)
        self.assertTrue(all(row.published is None for row in items))
        self.assertIsNotNone(items[0].updated)

    def test_invalid_and_unsupported_ticker(self):
        with self.assertRaises(ValueError):
            normalize_ticker("../AAPL")
        _, news, coverage = lookup("XYZ", request=lambda url: b"{}", clock=lambda: CHECKED)
        self.assertEqual(news, [])
        self.assertEqual([row.status for row in coverage], ["미지원", "종목 미확인"])

    def test_tesla_submissions_failure_is_independent_of_unsupported_feed(self):
        def request(url):
            self.assertEqual(url, SEC_SUBMISSIONS.format(cik=1318605))
            raise HTTPError(url, 403, "Forbidden", None, None)

        _, news, coverage = lookup("TSLA", request=request, clock=lambda: CHECKED)
        self.assertEqual(news, [])
        self.assertEqual([row.status for row in coverage], ["미지원", "실패"])
        self.assertEqual(coverage[1].detail, "HTTP 403")


class HistoricalNewsTests(unittest.TestCase):
    def setUp(self):
        weeks = pd.date_range(end="2024-07-07", periods=10, freq="W-SUN")
        self.search = pd.Series([10] * 8 + [50, 11], index=weeks)
        self.current = News("current", "NVIDIA", "https://example.com/current", RESULTS, CHECKED)
        self.prior = News("prior", "NVIDIA", "https://example.com/prior", RESULTS,
                          datetime(2024, 7, 3, 20, tzinfo=timezone.utc))

    def test_excludes_unknown_delayed_and_after_period_evidence(self):
        for downloaded in [None, date(2024, 7, 15), date(2024, 7, 21)]:
            observations = [SearchObservation(self.search, "archive", downloaded)]
            self.assertFalse(historical_cases(observations, [self.prior], self.current, CHECKED))
        observations = [SearchObservation(self.search, "snapshot", date(2024, 7, 8), "capture record")]
        filings = News("filing", "SEC", "https://example.com/filing", RESULTS, None, accepted=self.prior.published)
        late = News("late", "NVIDIA", "https://example.com/late", RESULTS,
                    datetime(2024, 7, 8, 16, tzinfo=timezone.utc))
        self.assertFalse(historical_cases(observations, [filings, late], self.current, CHECKED))

    def test_strict_entry_next_week_and_complete_common_closes(self):
        observations = [SearchObservation(self.search, "snapshot", date(2024, 7, 8), "capture record")]
        cases = historical_cases(observations, [self.prior, self.prior], self.current, CHECKED)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].signal.tz_convert("UTC").isoformat(), "2024-07-09T04:00:00+00:00")
        columns = pd.MultiIndex.from_product([["Close"], ["NVDA", "SPY"]])
        prices = pd.DataFrame([[500, 100], [100, 100], [101, 100], [102, 100], [110, 101]],
                              index=pd.date_range("2024-07-08", periods=5), columns=columns)
        result = compare_cases(cases, prices, "NVDA", CHECKED)
        self.assertEqual(result[0][1:3], (pd.Timestamp("2024-07-09T20:00Z"), pd.Timestamp("2024-07-12T20:00Z")))
        self.assertTrue(result[0][3])
        self.assertFalse(compare_cases(cases, prices, "NVDA", pd.Timestamp("2024-07-12T19:59:59Z")))
        self.assertFalse(compare_cases(cases, prices.drop(pd.Timestamp("2024-07-10")), "NVDA", CHECKED))
        prices.loc["2024-07-12", ("Close", "SPY")] = 0
        self.assertFalse(compare_cases(cases, prices, "NVDA", CHECKED))

    def test_requires_contemporaneous_search_capture_and_matches_sec_public_day(self):
        sec = News("earnings 8-K", SEC_SOURCE, "https://www.sec.gov/filing", RESULTS, None,
                   accepted=datetime(2024, 6, 29, 20, tzinfo=timezone.utc),
                   evidence_url="https://www.sec.gov/index", public_index_date=date(2024, 7, 3),
                   public_by=datetime(2024, 7, 4, 2, 5, tzinfo=timezone.utc))
        recorded = SearchObservation(self.search, "snapshot", date(2024, 7, 8), "capture record")
        self.assertEqual(historical_cases([recorded], [sec], self.current, CHECKED)[0].publication_evidence,
                         sec.evidence_url)
        self.assertEqual(historical_cases([recorded], [self.prior], sec, CHECKED), [])
        late = SearchObservation(self.search, "snapshot", date(2024, 7, 8), "capture record",
                                 pd.Timestamp("2024-07-15T00:00Z"))
        unverified = SearchObservation(self.search, "snapshot", date(2024, 7, 8))
        self.assertEqual(historical_cases([late, unverified], [sec], self.current, CHECKED), [])
        self.assertEqual(historical_cases([recorded], [replace(sec, public_by=None)], self.current, CHECKED), [])

    def test_search_requires_full_post_publication_week_available_as_of(self):
        observation = SearchObservation(self.search, "snapshot", date(2024, 7, 15))
        self.assertIsNone(post_news_search([observation], self.prior.published, pd.Timestamp("2024-07-13T23:00Z")))
        self.assertIsNone(post_news_search([observation], self.prior.published, pd.Timestamp("2024-07-14T18:00Z")))
        self.assertIsNone(post_news_search([observation], None, CHECKED))
        self.assertEqual(post_news_search([observation], self.prior.published, CHECKED)[:2],
                         (pd.Timestamp("2024-07-07"), 11))


class OfficialNewsAppTests(unittest.TestCase):
    @patch("equity_search_view.lookup_filings", return_value=([], Coverage(SEC_SOURCE, None, "실패", "HTTP 403")))
    @patch("equity_market.lookup_issuer")
    @patch("equity_market.prices", return_value=(pd.Series(dtype=float), None))
    @patch("equity_market.publisher_news", return_value=([], Coverage("Yahoo Finance", None, "결과 없음", "")))
    @patch("analysis.load_prices")
    @patch("equity_search_view.find_listings")
    def test_main_click_fetches_each_time_and_reruns_do_not(self, directory, prices, news, recent_prices, fetch, sec):
        from equity_search import Listing, find_listings

        directory.side_effect = lambda value: ([Listing("NVDA", "NVIDIA", "Common Stock", "Nasdaq")]
                                               if value == "NVIDIA Corporation" else
                                               [Listing("TSLA", "Tesla", "Common Stock", "Nasdaq")]
                                               if value == "TSLA" else find_listings(value))
        fetch.side_effect = lambda ticker, **kwargs: lookup_issuer(
            ticker, request=lambda url: RSS, clock=lambda: datetime(2026, 12, 8, tzinfo=timezone.utc), **kwargs
        )
        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py", default_timeout=25).run()
        self.assertFalse(app.exception)
        fetch.assert_not_called()
        prices.assert_not_called()
        directory.assert_not_called()
        self.assertFalse(app.header)
        self.assertFalse(app.dataframe)
        app.button[0].click().run()
        fetch.assert_not_called()
        self.assertTrue(app.error)
        app.text_input[0].set_value("NVIDIA Corporation")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(fetch.call_args.args, ("NVDA",))
        self.assertTrue(any("이 종목의 과거 사례 데이터가 아직 없습니다" in message.value for message in app.info))
        self.assertTrue(any("뉴스 조회 완료 시각" in line.value for line in app.caption))
        self.assertTrue(any("최신 NVDA 검색 자료" in line.value for line in app.caption))
        app.run()
        self.assertEqual(fetch.call_count, 1)
        sec.assert_called_once_with("NVDA")
        app.text_input[0].set_value("TSLA")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(fetch.call_args.args, ("TSLA",))
        self.assertTrue(any("검색 반응 확인 불가" in message.value for message in app.info))
