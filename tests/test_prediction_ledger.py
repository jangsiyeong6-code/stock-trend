import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import check_prediction_ledger as ck
import prediction_ledger as pl


def weekly(start, vals):
    idx = pd.date_range(start, periods=len(vals), freq="7D")
    return pd.Series(vals, index=idx, dtype=float)


class AppendOnlyTest(unittest.TestCase):
    def test_append_keeps_old_bytes_and_reads_back(self):
        with tempfile.TemporaryDirectory() as d:
            old = pl.LEDGER_DIR
            pl.LEDGER_DIR = Path(d)
            try:
                a = pd.DataFrame([{c: np.nan for c in pl.COLUMNS}]).assign(as_of="2026-12-18", symbol="AAA", price=10.0)
                b = a.assign(as_of="2026-12-25")
                path = pl.append_rows(a, pd.Timestamp("2026-12-18"))
                first = path.read_bytes()
                pl.append_rows(b, pd.Timestamp("2026-12-25"))
                self.assertEqual(path.read_bytes()[:len(first)], first)
                got = pl.read_ledger()
                self.assertEqual(list(got["as_of"]), ["2026-12-18", "2026-12-25"])
                self.assertEqual(gzip.open(path, "rt").read().count("as_of,symbol"), 1)
            finally:
                pl.LEDGER_DIR = old


class CheckerTest(unittest.TestCase):
    def ledger(self, **kw):
        row = {c: np.nan for c in pl.COLUMNS}
        row.update(as_of="2026-01-02", symbol="AAA", price=100.0, p12=0.3, p26=0.4, fr_band="낮음", pr_base=100.0,
                   pr_1m_50_lo=0.95, pr_1m_50_hi=1.05, pr_1m_80_lo=0.9, pr_1m_80_hi=1.1)
        row.update(kw)
        return pd.DataFrame([row])

    def test_waiting_only(self):
        w = ck.waiting_info(self.ledger(), pd.Timestamp("2026-01-09"))
        self.assertEqual(w["1m"]["ready"], 0)
        self.assertEqual(w["1m"]["first_results"], "2026-01-30")
        self.assertEqual(w["1y"]["first_results"], "2027-01-01")

    def test_drop_and_range_outcome(self):
        led = self.ledger()
        t0 = pd.Timestamp("2025-12-28")                       # as_of 2026-01-02 의 주 시작(일요일)
        close = pd.DataFrame({"AAA": weekly(t0 - pd.Timedelta(weeks=0), [100] + [100, 90, 75, 102] + [100] * 10)})
        res = ck.evaluate(led, close, pd.DataFrame(columns=["ticker", "delist_date", "reason"]), pd.Timestamp("2026-06-01"))
        self.assertEqual(len(res["1m"]), 1)
        d = ck.summarize_drop(res["12w"], "p12")
        self.assertEqual(d["n"], 1)
        self.assertEqual(d["actual"], 1.0)                    # 75 는 -25%
        r = ck.summarize_ranges(res["1m"], "1m")
        self.assertEqual(r["50"]["share"], 1.0)               # 4주 뒤 102 는 50% 범위(0.95-1.05) 안
        self.assertEqual(res["6m"], [])

    def test_delisted_bankruptcy_counts_as_drop_and_failure(self):
        led = self.ledger(fr_band="매우 높음")
        close = pd.DataFrame({"AAA": weekly("2025-12-28", [100, 100, 100])})
        ev = pd.DataFrame({"ticker": ["AAA"], "delist_date": [pd.Timestamp("2026-02-10")], "reason": ["파산"], "still_listed": [False]})
        res = ck.evaluate(led, close, ev, pd.Timestamp("2027-02-01"))
        self.assertEqual(ck.summarize_drop(res["12w"], "p12")["actual"], 1.0)
        self.assertEqual(ck.summarize_bands(res["1y"])["매우 높음"]["failed"], 1)

    def test_merger_is_not_failure_and_unknown_is_excluded(self):
        led = self.ledger()
        close = pd.DataFrame({"AAA": weekly("2025-12-28", [100, 100])})
        ev = pd.DataFrame({"ticker": ["AAA"], "delist_date": [pd.Timestamp("2026-02-10")], "reason": ["인수합병"], "still_listed": [False]})
        res = ck.evaluate(led, close, ev, pd.Timestamp("2027-02-01"))
        self.assertEqual(ck.summarize_bands(res["1y"])["낮음"]["failed"], 0)
        res2 = ck.evaluate(led, close, pd.DataFrame(columns=["ticker", "delist_date", "reason"]), pd.Timestamp("2026-06-01"))
        d = ck.summarize_drop(res2["12w"], "p12")
        self.assertEqual((d["n"], d["unknown"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
