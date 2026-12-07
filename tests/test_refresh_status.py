"""Checks the refresh commands and operator-facing error history."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import pandas as pd
from streamlit.testing.v1 import AppTest

import analysis
from refresh_status import recent_refreshes

REPO = Path(__file__).resolve().parents[1]
EXPORT = REPO / "data" / "AMD.csv"
AMD_SOURCE = "https://trends.google.com/trends/explore?geo=US&q=AMD%20stock"


class RefreshStatusTests(unittest.TestCase):
    def test_import_rejections_are_logged_visible_and_leave_original_intact(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = EXPORT.read_bytes()
            wrong = root / "wrong.csv"
            wrong.write_bytes(source.replace(b"AMD stock", b"AAPL stock"))
            gap = root / "gap.csv"
            gap.write_bytes(b"\n".join(line for line in source.splitlines() if not line.startswith(b"2021-11-28,")))
            duplicate = root / "duplicate.csv"
            duplicate.write_bytes(source + b"\n2021-11-21,14\n")

            def run(csv, url=AMD_SOURCE):
                return subprocess.run([
                    sys.executable, str(REPO / "import_trends.py"), str(csv),
                    "--ticker", "AMD", "--downloaded-on", "2026-12-07",
                    "--source", url, "--snapshot", str(root),
                ], capture_output=True, check=False)

            self.assertEqual(run(EXPORT).returncode, 0)
            for csv, detail, url in [
                (EXPORT, "이미 있습니다", AMD_SOURCE),
                (duplicate, "중복 주", AMD_SOURCE),
                (gap, "누락된 주", AMD_SOURCE),
                (wrong, "종목·검색어 불일치", AMD_SOURCE),
                (EXPORT, "출처·검색어 불일치", AMD_SOURCE.replace("AMD", "AAPL")),
                (root / "missing.csv", "missing.csv", AMD_SOURCE),
            ]:
                with self.subTest(detail=detail):
                    self.assertEqual(run(csv, url).returncode, 1)
                    latest = recent_refreshes(root)[0]
                    self.assertEqual(latest["status"], "실패")
                    self.assertIn(detail, latest["detail"])
            stored = root / "trends" / "AMD" / "original.csv"
            self.assertEqual(stored.read_bytes(), source)
            # A missing component must remain visible even after the import completed.
            stored.unlink()
            empty_prices = pd.DataFrame(columns=pd.MultiIndex.from_product([["Close"], ["AAPL", "SPY"]]), dtype=float)
            page_file = next((REPO / "pages").glob("8_*.py"))
            with patch.dict(os.environ, {"STOCK_TREND_SNAPSHOT": str(root)}), \
                    patch.object(analysis, "load_prices", return_value=empty_prices):
                page = AppTest.from_file(str(page_file)).run()
            self.assertFalse(page.exception or page.error, [item.value for item in page.error])
            warnings = [item.value for item in page.warning]
            self.assertTrue(any("최근 갱신 실패" in message and "missing.csv" in message for message in warnings))
            self.assertTrue(any("AMD" in message and "original.csv" in message for message in warnings))
            self.assertEqual(page.dataframe[0].value["상태"].value_counts().to_dict(), {"실패": 6, "완료": 1})

    def test_news_connection_failure_keeps_the_previous_snapshot(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            news = root / "news" / "AAPL.json"
            news.parent.mkdir()
            previous = {"ticker": "AAPL", "items": []}
            news.write_text(json.dumps(previous), encoding="utf-8")
            script = REPO / "refresh_news.py"
            with patch.object(sys, "argv", [str(script), "--ticker", "AAPL", "--since", "2024-01-01",
                     "--through", "2024-01-02", "--snapshot", str(root)]), patch(
                "urllib.request.urlopen", side_effect=HTTPError("https://www.justice.gov", 503, "Unavailable", {}, None)
            ), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as exit_state:
                    runpy.run_path(str(script), run_name="__main__")
            self.assertEqual(exit_state.exception.code, 1)
            self.assertEqual(json.loads(news.read_text(encoding="utf-8")), previous)
            latest = recent_refreshes(root)[0]
            self.assertEqual(latest["operation"], "미국 법무부")
            self.assertIn("503", latest["detail"])
