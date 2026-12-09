import csv

import analysis
from pathlib import Path
from unittest import TestCase

from equity_search import ListingUnavailable, NASDAQ, OTHER, find_listings
from korean_names import key, korean_listed_match, load_names, search_names

NASDAQ_ROWS = b"""Symbol|Security Name|ETF|Test Issue|NextShares
GOOG|Alphabet Inc. - Class C Capital Stock|N|N|N
GOOGL|Alphabet Inc. - Class A Common Stock|N|N|N
NVDA|NVIDIA Corporation - Common Stock|N|N|N
MSFT|Microsoft Corporation - Common Stock|N|N|N
META|Meta Platforms, Inc. - Class A Common Stock|N|N|N
File Creation Time: 1208202610||||
"""
OTHER_ROWS = b"""ACT Symbol|Security Name|Exchange|ETF|Test Issue
AAPL|Apple Inc. - Common Stock|N|N|N
File Creation Time: 1208202610||||
"""


def request(url):
    return {NASDAQ: NASDAQ_ROWS, OTHER: OTHER_ROWS}[url]


def symbols(query):
    return [item.symbol for item in search_names(query)]


class KoreanNameTests(TestCase):
    def test_exact_alias_and_variants(self):
        self.assertEqual(symbols("엔비디아"), ["NVDA"])
        self.assertEqual(symbols("마소"), ["MSFT"])
        self.assertEqual(symbols("페이스북"), ["META"])
        self.assertEqual(symbols("테슬라"), ["TSLA"])
        self.assertEqual(symbols("구글"), ["GOOGL", "GOOG"])
        self.assertEqual(symbols("알파벳"), ["GOOGL", "GOOG"])
        self.assertIn("SPY", symbols("스파이"))
        self.assertEqual(symbols("QQQ")[:1], ["QQQ"])

    def test_partial_ranked_prefix_before_contains(self):
        self.assertEqual(symbols("엔비"), ["NVDA"])
        self.assertEqual(symbols("마이크로")[0], "MSFT")
        self.assertIn("MSTR", symbols("마이크로"))
        self.assertEqual(symbols("팔란")[0], "PLTR")
        self.assertLessEqual(len(symbols("에스")), 10)

    def test_spaces_case_and_punctuation_ignored(self):
        self.assertEqual(symbols(" 엔 비 디 아 "), ["NVDA"])
        self.assertEqual(symbols("마이크로 소프트"), ["MSFT"])
        self.assertEqual(symbols("S&P 500 etf"), symbols("sp500etf"))
        self.assertEqual(key("A  b-C"), "abc")

    def test_unknown_and_single_character(self):
        self.assertEqual(symbols("없는회사이름"), [])
        self.assertEqual(symbols("   "), [])
        self.assertNotIn("NVDA", symbols("엔"))

    def test_table_covers_profiles_and_has_unique_symbols(self):
        # Every ticker in the profile universe (including the S&P 1500 additions) needs a Korean name.
        with open(Path("data/ticker_profiles.csv"), encoding="utf-8-sig") as handle:
            profile_symbols = {row["symbol"] for row in csv.DictReader(handle)}
        with open(Path("data/downloaded_tickers.csv"), encoding="utf-8-sig") as handle:
            profile_symbols |= {row["종목"] for row in csv.DictReader(handle)}
        profile_symbols |= set(analysis.TICKERS)
        names = {item.symbol for item in load_names()}
        self.assertEqual(profile_symbols - names, set())
        self.assertEqual(len(names), len(load_names()))
        for symbol in ("NVDA", "TSLA", "PLTR", "IONQ", "MSTR", "SPY", "QQQ", "GOOGL", "META"):
            self.assertIn(symbol, names)

    def test_find_listings_by_korean_name(self):
        self.assertEqual([l.symbol for l in find_listings("구글", request=request)], ["GOOGL", "GOOG"])
        self.assertEqual(find_listings("엔비", request=request)[0].issuer, "NVIDIA Corporation")
        self.assertEqual(find_listings("애플", request=request)[0].symbol, "AAPL")
        self.assertEqual(find_listings("메타", request=request)[0].symbol, "META")

    def test_etf_not_in_equity_directory(self):
        listing, = find_listings("스파이", request=request)
        self.assertEqual(listing.symbol, "SPY")
        self.assertTrue(listing.etf)

    def test_unknown_korean_name_message(self):
        with self.assertRaisesRegex(ValueError, "일치하는 종목이 없습니다"):
            find_listings("없는회사이름", request=request)

    def test_korean_listed_stock_message(self):
        self.assertEqual(korean_listed_match("삼성전자"), "삼성전자")
        self.assertEqual(korean_listed_match("삼성 전자"), "삼성전자")
        self.assertEqual(korean_listed_match("005930"), "삼성전자")
        self.assertIsNone(korean_listed_match("엔비디아"))
        for query in ("삼성전자", "카카오", "005930"):
            with self.assertRaisesRegex(ValueError, "미국 상장 주식만 지원"):
                find_listings(query, request=request)

    def test_directory_outage(self):
        def broken(url):
            return b"truncated"
        listing, = find_listings("엔비디아", request=broken)
        self.assertEqual(listing.symbol, "NVDA")
        self.assertFalse(listing.current_directory)
