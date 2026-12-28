import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from data_warehouse import config, repair  # noqa: E402


def frame(rows):
    return pd.DataFrame(rows, columns=["ticker", "date", "close", "adj_close"])


class RepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        import os
        self._old = os.environ.get(config.ENV_DIR)
        os.environ[config.ENV_DIR] = self.tmp.name
        self.dir = Path(self.tmp.name) / "us_prices_daily"
        self.dir.mkdir()

    def tearDown(self):
        import os
        if self._old is None:
            os.environ.pop(config.ENV_DIR, None)
        else:
            os.environ[config.ENV_DIR] = self._old
        self.tmp.cleanup()

    def test_dedupe_keeps_the_latest_file_value_and_leaves_clean_files_alone(self):
        frame([("A", "2026-12-01", 1.0, 1.0), ("A", "2026-12-02", 2.0, 2.0)]).to_parquet(self.dir / "b_00001.parquet")
        frame([("A", "2026-12-02", 2.5, 2.5), ("B", "2026-12-02", 3.0, 3.0)]).to_parquet(self.dir / "incr_20261203_00001.parquet")
        frame([("A", "2026-12-02", 2.6, 2.6)]).to_parquet(self.dir / "incr_20261210_00001.parquet")
        res = repair.dedupe_dataset("us_prices_daily")
        self.assertEqual(res["rows_dropped"], 2)
        allrows = pd.concat([pd.read_parquet(f) for f in self.dir.glob("*.parquet")])
        self.assertEqual(len(allrows), 3)
        self.assertEqual(allrows[(allrows.ticker == "A") & (allrows.date == "2026-12-02")]["close"].tolist(), [2.6])
        self.assertEqual(repair.dedupe_dataset("us_prices_daily")["rows_dropped"], 0)

    def test_sanitize_blanks_only_absurd_adj_close(self):
        frame([("A", "2026-12-01", 10.0, 9.9), ("A", "2026-12-02", 10.0, float("-inf")), ("A", "2026-12-03", 10.0, 1e17)]).to_parquet(self.dir / "b_00001.parquet")
        self.assertEqual(repair.sanitize_prices("us_prices_daily")["rows_fixed"], 2)
        out = pd.read_parquet(self.dir / "b_00001.parquet")
        self.assertEqual(out["adj_close"].notna().tolist(), [True, False, False])


if __name__ == "__main__":
    unittest.main()
