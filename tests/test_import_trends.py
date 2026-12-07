import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

from import_trends import import_export, parse_export


class TrendsImportTests(unittest.TestCase):
    archive = Path(__file__).resolve().parents[1] / "data" / "AMD.csv"
    observed = date(2026, 12, 7)
    source = "https://trends.google.com/trends/explore?geo=US&q=AMD%20stock"

    def test_preserves_real_archive_and_rejects_duplicate_ticker(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = import_export(self.archive, "AMD", self.observed, self.source, root)
            self.assertEqual((target / "original.csv").read_bytes(), self.archive.read_bytes())
            record = json.loads((target / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(record["source"], self.source)
            self.assertGreater(record["rows"], 250)
            with self.assertRaisesRegex(ValueError, "이미"):
                import_export(self.archive, "AMD", self.observed, self.source, root)

    def test_rejects_duplicate_and_invalid_week_data(self):
        raw = self.archive.read_bytes()
        with self.assertRaisesRegex(ValueError, "중복"):
            parse_export(raw + b"\n2021-11-21,14\n", "AMD", self.observed)
        with self.assertRaises(ValueError):
            parse_export(raw.replace(b"2021-11-21,14", b"2021-11-21,101"), "AMD", self.observed)
        with self.assertRaises(ValueError):
            parse_export(raw.replace(b"2021-11-21,14", b"2021-11-22,14"), "AMD", self.observed)
