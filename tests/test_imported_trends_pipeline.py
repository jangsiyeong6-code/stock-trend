"""End-to-end Streamlit test using synthetic inputs in a temporary folder only."""
import json
import os
from datetime import date, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

import analysis
from import_trends import import_export


class ImportedTrendsPipelineTests(unittest.TestCase):
    def test_imported_week_links_to_text_and_closed_session_returns(self):
        # TESTONLY is a fictional ticker. Every observation below is synthetic.
        ticker = "TESTONLY"
        start = date(2025, 2, 9)
        spike = date(2025, 4, 6)
        source = "https://trends.google.com/trends/explore?geo=US&q=TESTONLY%20stock"
        with TemporaryDirectory(prefix="stock-synthetic-test-") as directory:
            root = Path(directory)
            export = root / "SYNTHETIC-TEST-ONLY.csv"
            export.write_text(
                "Category: All categories\n\nWeek,TESTONLY stock: (United States)\n"
                + "".join(f"{start + timedelta(weeks=i)},{value}\n"
                          for i, value in enumerate([10] * 8 + [35, 12])),
                encoding="utf-8",
            )
            import_export(export, ticker, date(2025, 4, 20), source, root)
            (root / "news").mkdir()
            feed = {
                "ticker": ticker, "since": "2025-04-06", "through": "2025-04-20",
                "retrieved_at": "2025-04-20T12:00:00Z",
                "items": [
                    {"ticker": ticker, "published_on": "2025-04-08", "kind": "합성 테스트",
                     "title": "SYNTHETIC TEST ONLY: TESTONLY raises its outlook",
                     "url": "https://example.invalid/synthetic"},
                    {"ticker": "OTHERTEST", "published_on": "2025-04-08",
                     "title": "SYNTHETIC TEST ONLY: unrelated ticker",
                     "url": "https://example.invalid/unrelated"},
                    {"ticker": ticker, "published_on": "2025-04-14",
                     "title": "SYNTHETIC TEST ONLY: different week",
                     "url": "https://example.invalid/different-week"},
                ],
            }
            (root / "news" / f"{ticker}.json").write_text(json.dumps(feed), encoding="utf-8")
            prices = pd.concat({"Close": pd.DataFrame(
                {ticker: [100.0, 105.0], "SPY": [200.0, 204.0]},
                index=pd.to_datetime(["2025-04-11", "2025-04-17"]),
            )}, axis=1)
            dashboard = next((Path(__file__).resolve().parents[1] / "pages").glob("8_*.py"))
            with patch.dict(os.environ, {"STOCK_TREND_SNAPSHOT": str(root)}), \
                    patch.object(analysis, "load_prices", return_value=prices) as mock_prices:
                page = AppTest.from_file(str(dashboard)).run()
                page.date_input[0].set_value(date(2025, 4, 13)).run()
                self.assertFalse(page.exception or page.error)
                self.assertEqual(page.selectbox[1].value, ticker)
                self.assertEqual(page.selectbox[2].value, spike)
                self.assertIn("새 급증", page.metric[0].label)
                self.assertEqual(page.metric[0].value, "35")
                documents, history = [element.value for element in page.dataframe]
                self.assertEqual(documents["title"].tolist(), [feed["items"][0]["title"]])
                self.assertTrue(pd.isna(history.iloc[0]["초과수익률(%p)"]))
                self.assertEqual(history.iloc[0]["빈칸 사유"], "다음 주가 아직 안 끝남")
                self.assertEqual([metric.value for metric in page.metric[1:]], ["—", "—"])
                page.date_input[0].set_value(date(2025, 4, 20)).run()
                page.selectbox[2].set_value(spike).run()
                self.assertFalse(page.exception or page.error)
                _, history = [element.value for element in page.dataframe]
                self.assertEqual(history.iloc[0]["비교 시작일"], date(2025, 4, 11))
                self.assertEqual(history.iloc[0]["비교 종료일"], date(2025, 4, 17))
                self.assertAlmostEqual(history.iloc[0]["종목 수익률(%)"], 5.0)
                self.assertAlmostEqual(history.iloc[0]["SPY 수익률(%)"], 2.0)
                self.assertAlmostEqual(history.iloc[0]["초과수익률(%p)"], 3.0)
                self.assertEqual([metric.value for metric in page.metric[1:]], ["3.00%p", "100.00% (1/1)"])
                self.assertEqual(mock_prices.call_args.kwargs["tickers"], [ticker])
