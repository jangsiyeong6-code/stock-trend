import json
import unittest
from unittest.mock import Mock

from ticker_search import resolve_ticker


class TickerSearchTests(unittest.TestCase):
    def setUp(self):
        rows = [
            {"ticker": "TSLA", "title": "Tesla, Inc."},
            {"ticker": "GOOG", "title": "Alphabet Inc."},
            {"ticker": "GOOGL", "title": "Alphabet Inc."},
        ]
        self.request = Mock(return_value=json.dumps(dict(enumerate(rows))))

    def test_supported_issuers_work_without_directory(self):
        for entered, expected in (
            (" amd ", "AMD"), ("advanced   micro devices", "AMD"),
            ("Apple Inc.", "AAPL"), ("엔비디아", "NVDA"),
        ):
            self.assertEqual(resolve_ticker(entered, request=self.request), expected)
        self.request.assert_not_called()

    def test_directory_accepts_only_exact_symbols_and_names(self):
        self.assertEqual(resolve_ticker(" tsla ", request=self.request), "TSLA")
        self.assertEqual(resolve_ticker("TESLA, inc.", request=self.request), "TSLA")
        with self.assertRaisesRegex(ValueError, "일치하는 종목이 없습니다"):
            resolve_ticker("Tesla", request=self.request)
        with self.assertRaisesRegex(ValueError, "GOOG, GOOGL"):
            resolve_ticker("Alphabet Inc.", request=self.request)
        self.assertEqual(resolve_ticker("googl", request=self.request), "GOOGL")

    def test_directory_failure_is_distinct_from_no_match(self):
        self.request.side_effect = OSError
        with self.assertRaisesRegex(ValueError, "SEC 종목 목록 조회에 실패"):
            resolve_ticker("TSLA", request=self.request)
