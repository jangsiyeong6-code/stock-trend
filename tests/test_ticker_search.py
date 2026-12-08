import json
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError

from ticker_search import resolve_ticker


class TickerSearchTests(unittest.TestCase):
    def setUp(self):
        rows = [
            {"ticker": "AMZN", "title": "Amazon.com, Inc."},
            {"ticker": "GOOG", "title": "Alphabet Inc."},
            {"ticker": "GOOGL", "title": "Alphabet Inc."},
        ]
        self.request = Mock(return_value=json.dumps(dict(enumerate(rows))))

    def test_supported_issuers_work_without_directory(self):
        for entered, expected in (
            (" amd ", "AMD"), ("advanced   micro devices", "AMD"),
            ("에이엠디", "AMD"), ("Apple Inc.", "AAPL"), ("엔비디아", "NVDA"),
            ("테슬라", "TSLA"), ("Tesla", "TSLA"), ("tsla", "TSLA"),
        ):
            self.assertEqual(resolve_ticker(entered, request=self.request), expected)
        self.request.assert_not_called()

    def test_directory_accepts_only_exact_symbols_and_names(self):
        self.assertEqual(resolve_ticker(" amzn ", request=self.request), "AMZN")
        self.assertEqual(resolve_ticker("AMAZON.COM, inc.", request=self.request), "AMZN")
        with self.assertRaisesRegex(ValueError, "일치하는 종목이 없습니다"):
            resolve_ticker("Amazon", request=self.request)
        with self.assertRaisesRegex(ValueError, "GOOG, GOOGL"):
            resolve_ticker("Alphabet Inc.", request=self.request)
        self.assertEqual(resolve_ticker("googl", request=self.request), "GOOGL")

    def test_directory_failure_is_distinct_from_no_match(self):
        self.request.side_effect = OSError
        with self.assertRaisesRegex(ValueError, "SEC 종목 목록 조회에 실패"):
            resolve_ticker("AMZN", request=self.request)

    def test_microsoft_aliases_bypass_forbidden_directory(self):
        self.request.side_effect = HTTPError(None, 403, "Forbidden", None, None)
        for entered in ("마이크로소프트", " Microsoft ", " msft ", "microsoft   corporation"):
            with self.subTest(entered=entered):
                self.assertEqual(resolve_ticker(entered, request=self.request), "MSFT")
        self.request.assert_not_called()
        with self.assertRaisesRegex(ValueError, "SEC 종목 목록 조회에 실패"):
            resolve_ticker("Microsoft Cloud", request=self.request)
