from datetime import datetime, timezone
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from equity_market import completed_closes, parse_articles, unique_articles
from equity_search import Listing, ListingUnavailable, NASDAQ, OTHER, find_listings


NASDAQ_ROWS = b"""Symbol|Security Name|ETF|Test Issue|NextShares
GOOG|Alphabet Inc. - Class C Capital Stock|N|N|N
GOOGL|Alphabet Inc. - Class A Common Stock|N|N|N
EXET|Example Trust - Common Stock|Y|N|N
TEST|Example Test - Common Stock|N|Y|N
EXW|Example Stock - Warrants to purchase Common Stock|N|N|N
File Creation Time: 1208202610||||
"""
OTHER_ROWS = b"""ACT Symbol|Security Name|Exchange|ETF|Test Issue
BRK.B|Berkshire Hathaway Inc. New Common Stock|N|N|N
File Creation Time: 1208202610||||
"""
CHECKED = pd.Timestamp("2026-12-08T18:00Z")


class EquitySearchTests(TestCase):
    def test_verified_symbols_and_ambiguous_issuers(self):
        def request(url):
            return {NASDAQ: NASDAQ_ROWS, OTHER: OTHER_ROWS}[url]

        self.assertEqual([row.symbol for row in find_listings("Alphabet", request=request)], ["GOOG", "GOOGL"])
        self.assertEqual(find_listings("googl", request=request)[0].issuer, "Alphabet Inc.")
        self.assertEqual(find_listings("BRK-B", request=request)[0].yahoo_symbol, "BRK-B")
        for query in ("MISSING", "EXET", "TEST", "EXW"):
            self.assertEqual(find_listings(query, request=request), [])

    def test_partial_failure_and_known_alias(self):
        def request(url):
            return OTHER_ROWS if url == OTHER else b"truncated"

        with self.assertRaises(ListingUnavailable):
            find_listings("Alphabet", request=request)
        self.assertEqual(find_listings("BRK.B", request=request)[0].symbol, "BRK.B")
        listing, = find_listings("마이크로소프트", request=request)
        self.assertEqual(listing.symbol, "MSFT")
        self.assertFalse(listing.current_directory)

    def test_price_bar_uses_close_and_eastern_offset(self):
        # Thanksgiving Friday closes at 13:00 Eastern.
        index = pd.to_datetime(["2026-11-27T17:00Z", "2026-11-27T17:30Z",
                                "2026-11-27T17:30Z", "2026-11-27T18:00Z"])
        frame = pd.DataFrame({"Close": [float("inf"), 11, 12, 99]}, index=index)
        close = completed_closes(frame, pd.Timestamp("2026-11-27T18:01Z"))
        self.assertEqual(list(close), [12])
        self.assertEqual(close.index[0].isoformat(), "2026-11-27T13:00:00-05:00")
        self.assertTrue(completed_closes(frame, pd.Timestamp("2026-11-27T17:59Z")).empty)
        self.assertTrue(completed_closes(pd.DataFrame(), CHECKED).empty)
        with self.assertRaises(ValueError):
            completed_closes(frame.tz_localize(None), CHECKED)

    def test_news_relevance_and_deduplication_keep_original_metadata(self):
        listing = Listing("GOOG", "Alphabet Inc.", "Capital Stock", "Nasdaq")

        def item(title, url, *, tags=(), stamp="2026-12-08T17:30:00Z"):
            return {"content": {
                "title": title, "pubDate": stamp, "canonicalUrl": {"url": url},
                "provider": {"displayName": "Publisher"},
                "finance": {"stockTickers": [{"symbol": symbol} for symbol in tags]},
            }}

        rows = [
            item("Alphabet makes announcement", "https://example.org/one"),
            item("Alphabet makes announcement", "https://example.net/mirror", tags=("GOOG",)),
            item("Unrelated market story", "https://example.org/unrelated", tags=("GOOG",)),
            item("Another GOOG update", "https://example.org/two", tags=("GOOG",), stamp="2026-12-08"),
            {},
        ]
        articles, skipped = parse_articles(rows, listing, CHECKED)
        self.assertEqual(skipped, 1)
        first, second = unique_articles(articles, [])
        self.assertEqual(first.url, "https://example.org/one")
        self.assertEqual(first.source, "Publisher")
        self.assertEqual(first.published, datetime(2026, 12, 8, 17, 30, tzinfo=timezone.utc))
        self.assertIsNone(second.published)

    @patch("equity_search_view.find_listings", side_effect=ListingUnavailable("종목 목록 조회에 실패했습니다."))
    def test_outage_stays_distinct_in_ui(self, directory):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
        self.assertFalse(app.header)
        self.assertFalse(app.error)
        app.text_input[0].set_value("ORLY")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.header)
        self.assertEqual(app.error[0].value, "종목 목록 조회에 실패했습니다.")
