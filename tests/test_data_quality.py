import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_quality as dq  # noqa: E402


def weekly(prices, volumes=None, symbol="AAA"):
    n = len(prices)
    return pd.DataFrame({"symbol": symbol, "session": pd.date_range("2020-01-03", periods=n, freq="7D").strftime("%Y-%m-%d"),
                         "open": prices, "close": prices, "volume": volumes if volumes is not None else [1_000_000] * n})


class BadTickTests(unittest.TestCase):
    def test_thin_one_week_spike_that_reverts_is_repaired_with_previous_close(self):
        w = weekly([10, 10.2, 0.5, 10.4, 10.5], [1e6, 1e6, 100, 1e6, 1e6])
        out, n = dq.clean_bad_ticks(w, volume="volume", open_col="open")
        self.assertEqual(n, 1)
        self.assertEqual(out["close"].tolist(), [10, 10.2, 10.2, 10.4, 10.5])
        self.assertEqual(len(out), len(w))                       # no row removed, no gap in weeks

    def test_real_spike_with_big_volume_is_kept(self):
        w = weekly([16, 16.2, 81, 15.9, 16], [1e7, 1e7, 2e9, 1e7, 1e7])
        self.assertEqual(dq.clean_bad_ticks(w, volume="volume")[1], 0)

    def test_permanent_level_change_is_not_a_bad_tick(self):
        w = weekly([10, 10, 3, 3, 3], [10, 10, 10, 10, 10])      # thin but it does not come back (e.g. real crash)
        self.assertEqual(dq.clean_bad_ticks(w, volume="volume")[1], 0)

    def test_two_times_flicker_is_left_alone(self):
        w = weekly([0.8, 0.4, 0.8, 0.4, 0.8], [10] * 5)
        self.assertEqual(dq.clean_bad_ticks(w, volume="volume")[1], 0)

    def test_without_volume_column_and_idempotent(self):
        d = pd.DataFrame({"cik": 1, "symbol": "X", "week": pd.date_range("2022-01-02", periods=5, freq="7D").strftime("%Y-%m-%d"), "close": [15.0, 15.2, 2.4, 16.3, 16.0]})
        out, n = dq.clean_bad_ticks(d, order="week")
        self.assertEqual(n, 1)
        self.assertEqual(out["close"].tolist()[2], 15.2)
        self.assertEqual(dq.clean_bad_ticks(out, order="week")[1], 0)

    def test_symbols_are_independent(self):
        w = pd.concat([weekly([10, 10, 10, 10, 10], symbol="A"), weekly([1, 1, 5, 1, 1], [10] * 5, symbol="B")], ignore_index=True)
        out, n = dq.clean_bad_ticks(w, volume="volume")
        self.assertEqual(n, 1)
        self.assertTrue((out[out.symbol == "A"]["close"] == 10).all())


class BuilderTests(unittest.TestCase):
    def test_weekly_price_builder_output_is_repaired_and_deduplicated(self):
        import build_weekly_prices as bw
        w = weekly([10, 10.2, 0.5, 10.4, 10.5], [1e6, 1e6, 100, 1e6, 1e6])
        out = bw.tidy_output(pd.concat([w, w.iloc[[0]]], ignore_index=True))
        self.assertEqual(len(out), 5)
        self.assertEqual(out["close"].tolist(), [10, 10.2, 10.2, 10.4, 10.5])

    def test_master_builder_keeps_no_delist_date_on_listed_rows(self):
        from data_warehouse.collectors import us_master
        listed = pd.DataFrame({"ticker": ["AAA"], "name": ["Aaa Inc"], "exchange": ["NYSE"], "is_etf": [False]})
        sec = pd.DataFrame({"ticker": ["AAA"], "cik": [1], "sec_exchange": ["NYSE"]})
        delisted = pd.DataFrame({"cik": [2], "ticker": ["AAA"], "name": ["Old Aaa"], "sic": ["1"], "sic_desc": ["x"], "delist_date": ["2019-01-01"], "delist_reason": ["인수합병"]})
        m = us_master.build_master(listed, sec, delisted)
        self.assertEqual(m.loc[m.ticker == "AAA", "status"].tolist(), ["listed"])
        self.assertTrue(m["delist_date"].isna().all())


class CleanTests(unittest.TestCase):
    def test_adj_close_absurd_values_are_blanked(self):
        df = pd.DataFrame({"close": [10.0, 10.0, 10.0, 10.0, 10.0], "adj_close": [9.5, -np.inf, 0.0, 1e17, 1e-6]})
        out, n = dq.clean_adj_close(df)
        self.assertEqual(n, 4)
        self.assertEqual(out["adj_close"].notna().tolist(), [True, False, False, False, False])

    def test_master_listed_rows_lose_delist_fields_only(self):
        m = pd.DataFrame({"ticker": ["A", "B"], "status": ["listed", "delisted"], "delist_date": ["2020-01-01", "2020-01-01"], "delist_reason": ["x", "y"]})
        out, n = dq.clean_master_delist(m)
        self.assertEqual(n, 1)
        self.assertTrue(pd.isna(out.loc[0, "delist_date"]))
        self.assertEqual(out.loc[1, "delist_date"], "2020-01-01")


class AuditTests(unittest.TestCase):
    def test_audit_counts_duplicates_gaps_and_nonpositive(self):
        w = weekly([10, 10, 10, 10, 10])
        w = pd.concat([w, w.iloc[[1]]], ignore_index=True)          # one duplicated week
        w = w.drop(index=3)                                          # one missing week
        w.loc[0, "close"] = 0
        r = dq.audit_weekly_prices(w)
        self.assertEqual(r["duplicate_weeks"], 1)
        self.assertEqual(r["nonpositive_close"], 1)
        self.assertEqual(r["missing_weeks"], 1)

    def test_unadjusted_split_detected_only_where_a_split_happened(self):
        w = weekly([100, 100, 50, 50, 50], symbol="S")
        splits = pd.DataFrame({"ticker": ["S"], "date": [pd.Timestamp("2020-01-15")], "splits": [2.0]})
        self.assertEqual(dq.unadjusted_splits(w, splits), 1)
        self.assertEqual(dq.unadjusted_splits(w, splits.assign(date=pd.Timestamp("2020-03-01"))), 0)

    def test_universe_audit_flags_small_caps_and_duplicates(self):
        u = pd.DataFrame({"symbol": ["A", "A", "B"], "market_cap": [5e8, 5e8, 1e8], "exchange": ["NYSE", "NYSE", "F"], "name": ["a", "a", "b Ordinary Shares"], "price": [10, 10, 4]})
        r = dq.audit_universe(u)
        self.assertEqual((r["below_300m"], r["duplicate_symbols"], r["unknown_exchange_code"], r["price_below_5"]), (1, 1, 1, 1))

    def test_compare_warns_only_when_above_baseline(self):
        rep = {"weekly_prices": {"bad_tick_rows": 3, "duplicate_weeks": 0}}
        self.assertEqual(len(dq.compare(rep, {"weekly_prices": {"bad_tick_rows": 3}})), 0)
        self.assertEqual(len(dq.compare(rep, {"weekly_prices": {"bad_tick_rows": 2}})), 1)
        self.assertEqual(len(dq.compare(rep, {})), 1)

    def test_report_files_are_written_and_audit_survives_missing_files(self):
        with tempfile.TemporaryDirectory() as d:
            data = Path(d)
            weekly([10, 10, 10, 10]).to_csv(data / "weekly_prices.csv.gz", index=False, compression="gzip")
            rep = dq.run_audit(data, None)
            self.assertEqual(list(rep), ["weekly_prices"])
            dq.write_report(rep, [], data, today="2026-01-01")
            self.assertEqual(json.loads((data / "data_quality_report.json").read_text(encoding="utf-8"))["date"], "2026-01-01")
            self.assertIn("weekly_prices", (data / "data_quality_report.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()


class ReuseTests(unittest.TestCase):
    def events(self):
        return pd.DataFrame({"cik": [1, 2, 3], "name": ["SUNTRUST BANKS INC", "Aaron's Inc", "Old Co"], "ticker": ["STI", "AAN", "OLD"],
                             "delist_date": ["2018-03-25", "2020-10-29", "2019-01-01"]})

    def current(self):
        return pd.DataFrame({"ticker": ["STI", "AAN"], "cik": [10, 20], "name": ["Solidion Technology, Inc.", "Aaron's Company, Inc."]})

    def test_different_company_gets_its_own_key_same_business_keeps_ticker(self):
        t = dq.build_reuse_table(self.events(), self.current())
        by = t.set_index("ticker")
        self.assertEqual(by.loc["STI", "verdict"], "different")
        self.assertEqual(by.loc["STI", "key"], "STI@1")
        self.assertEqual(by.loc["AAN", "verdict"], "same")
        self.assertEqual(by.loc["AAN", "key"], "AAN")
        self.assertNotIn("OLD", by.index)                       # a ticker nobody else used is untouched

    def test_apply_keys_is_idempotent_and_only_touches_that_company(self):
        t = dq.build_reuse_table(self.events(), self.current())
        df = pd.DataFrame({"cik": [1, 10, 2], "ticker": ["STI", "STI", "AAN"], "x": [1, 2, 3]})
        out, n = dq.apply_reuse_keys(df, "ticker", "cik", t)
        self.assertEqual((n, out["ticker"].tolist()), (1, ["STI@1", "STI", "AAN"]))
        self.assertEqual(dq.apply_reuse_keys(out, "ticker", "cik", t)[1], 0)

    def test_price_table_is_split_at_the_old_delisting(self):
        t = dq.build_reuse_table(self.events(), self.current())
        px = pd.DataFrame({"ticker": "STI", "date": ["2018-03-20", "2018-03-30", "2019-06-01", "2022-01-03"], "close": [1, 2, 3, 4]})
        out, n = dq.split_reused_prices(px, t)
        self.assertEqual(out["ticker"].tolist(), ["STI@1", "STI@1", "STI", "STI"])
        self.assertEqual(n, 2)


class DividendTests(unittest.TestCase):
    def test_history_is_rescaled_to_the_newer_basis(self):
        w = weekly([100, 100, 100], symbol="D")
        ref = pd.DataFrame({"symbol": "D", "session": w["session"], "ref_close": [95.0, 95.0, 100.0]})
        out, n, k = dq.rescale_to_reference(w, ref)
        self.assertEqual((n, k), (2, 1))
        self.assertEqual(out["close"].tolist(), [95.0, 95.0, 100.0])
        self.assertEqual(dq.rescale_to_reference(out, ref)[1], 0)

    def test_extend_overlap_factor_rescales_whole_symbol_and_ignores_noise(self):
        w = pd.concat([weekly([100, 100], symbol="A"), weekly([50, 50], symbol="B")], ignore_index=True)
        out, n = dq.rescale_for_overlap(w, {"A": 0.97, "B": 1.0002})
        self.assertEqual(n, 1)
        self.assertEqual(out[out.symbol == "A"]["close"].tolist(), [97.0, 97.0])
        self.assertEqual(out[out.symbol == "B"]["close"].tolist(), [50, 50])
        self.assertEqual(dq.rescale_for_overlap(w, {"A": 0.01})[1], 0)      # absurd factors are not applied
