import tempfile
from pathlib import Path
from unittest import TestCase

import numpy as np
import pandas as pd

import analysis
import build_weekly_prices as bwp
import equity_history as eh
import sp1500
from tests.test_equity_history import AS_OF, OWN, PEER, make_prices, weekly_series

PAGE = """<table id="constituents"><tr><th>Symbol</th><th>Security</th></tr>
<tr><td>AAA</td><td>Alpha Inc. [ 2 ]</td></tr><tr><td> BRK.B </td><td>Berk</td></tr><tr><td>TXCP[35]</td><td>Tex</td></tr></table>"""


class Response:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


class MembersTests(TestCase):
    def test_parse_constituents_cleans_symbols_and_names(self):
        rows = sp1500.parse_constituents(PAGE, "S&P 400")
        self.assertEqual([r["symbol"] for r in rows], ["AAA", "BRK.B", "TXCP"])
        self.assertEqual(rows[0]["name"], "Alpha Inc.")
        self.assertTrue(all(r["index"] == "S&P 400" for r in rows))

    def test_missing_table_raises(self):
        with self.assertRaises(ValueError):
            sp1500.parse_constituents("<html></html>", "S&P 500")

    def test_fetch_members_dedups_across_indexes(self):
        members = sp1500.fetch_members(get=lambda url, **kw: Response(PAGE))
        self.assertEqual(len(members), 3)            # same symbols on all 3 pages -> first index wins
        self.assertEqual(set(members["index"]), {"S&P 500"})

    def test_stored_members_cover_the_composite_1500(self):
        members = sp1500.load_members()
        counts = members["index"].value_counts()
        self.assertGreaterEqual(counts["S&P 500"], 500)
        self.assertGreaterEqual(counts["S&P 400"], 395)
        self.assertGreaterEqual(counts["S&P 600"], 590)
        self.assertTrue(members["symbol"].is_unique)


class ProfilesTests(TestCase):
    def test_profiles_carry_index_and_cover_members(self):
        profiles = eh.load_profiles()
        members = sp1500.load_members()
        failed = set(pd.read_csv(analysis.DATA_DIR / "ticker_profiles_failed.csv", encoding="utf-8-sig")["symbol"])
        missing = set(members["symbol"]) - set(profiles) - failed
        self.assertEqual(missing, set())
        self.assertEqual(profiles["GOOG"].index, "S&P 500")
        self.assertEqual(profiles["CRSR"].index, "S&P 600")

    def test_load_profiles_reads_index_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.csv"
            path.write_text("symbol,sector,industry,market_cap,as_of,index\nAAA,Tech,x,5e9,2026-12-09,S&P 400\n"
                            "BBB,Tech,x,,2026-12-09,\n", encoding="utf-8-sig")
            profiles = eh.load_profiles(path)
        self.assertEqual(profiles["AAA"].index, "S&P 400")
        self.assertEqual(profiles["BBB"].index, "")
        self.assertIsNone(profiles["BBB"].market_cap)


class WeeklyBarsTests(TestCase):
    def daily(self):
        days = pd.bdate_range("2026-11-02", "2026-12-04")
        close = pd.Series(np.arange(len(days), dtype=float) + 100, index=days)
        return pd.DataFrame({"Open": close - 1, "Close": close, "Volume": 1000.0}, index=days)

    def test_to_weekly_aggregates_and_drops_unfinished_week(self):
        weekly = bwp.to_weekly(self.daily(), "X", pd.Timestamp("2026-12-09"))
        first = weekly.iloc[0]
        self.assertEqual(first["session"], "2026-11-06")
        self.assertEqual((first["open"], first["close"], first["volume"]), (99.0, 104.0, 5000))
        self.assertEqual(weekly["session"].iloc[-1], "2026-12-04")
        self.assertEqual(len(weekly), 5)
        # week of 2026-11-29 is unfinished on Saturday 2026-12-05 -> dropped when "today" is that Saturday
        self.assertEqual(len(bwp.to_weekly(self.daily(), "X", pd.Timestamp("2026-12-05"))), 4)

    def test_to_weekly_empty(self):
        self.assertTrue(bwp.to_weekly(self.daily().iloc[0:0], "X", pd.Timestamp("2026-12-09")).empty)

    def test_stored_file_is_compact_and_complete(self):
        stored = eh.load_weekly()
        self.assertGreaterEqual(len(stored), 1400)
        self.assertLess(eh.WEEKLY.stat().st_size, 20e6)
        self.assertTrue(all(c in stored["GOOG"].columns for c in ("open", "close", "volume")))


class StoredPeersTests(TestCase):
    def test_peers_with_stored_weekly_bars_are_not_downloaded_and_match_daily_numbers(self):
        profiles = {"OWN": eh.Profile("OWN", "Tech", "x", 5e9), "PEER": eh.Profile("PEER", "Tech", "x", 4e9)}
        daily = make_prices({"OWN": weekly_series(OWN), "PEER": weekly_series(PEER)})
        calls = []

        def download(start, tickers, end):
            calls.append(list(tickers))
            return daily[[c for c in daily.columns if c[1] in {*tickers, analysis.MARKET}]]

        # weekly bars derived from the same daily path (one row per week, dated at its last session)
        rows = []
        for week, group in daily.groupby(daily.index.to_period("W-SAT").start_time):
            rows.append({"session": group.index[-1], "open": group[("Open", "PEER")].iloc[0],
                         "close": group[("Close", "PEER")].iloc[-1], "volume": group[("Volume", "PEER")].sum()})
        weekly = {"PEER": pd.DataFrame(rows).set_index("session")}
        with_store = eh.similar_history("OWN", AS_OF, profiles=profiles, download=download, weekly=weekly, earnings={})
        self.assertEqual(calls, [["OWN"]])                  # PEER came from the store
        calls.clear()
        live = eh.similar_history("OWN", AS_OF, profiles=profiles, download=download, weekly={}, earnings={})
        self.assertEqual(calls, [["OWN", "PEER"]])
        key = lambda r: [(c["symbol"], c["week"], round(c["next_excess"], 6)) for c in r["cases"]]
        self.assertEqual(key(with_store), key(live))
        self.assertEqual(with_store["probability"]["n"], live["probability"]["n"])

    def test_weekly_as_prices_respects_until(self):
        index = pd.to_datetime(["2022-03-04", "2022-03-11"])
        bars = {"P": pd.DataFrame({"open": [1.0, 2.0], "close": [1.5, 2.5], "volume": [10, 20]}, index=index)}
        frame = eh.weekly_as_prices(["P"], bars, pd.Timestamp("2022-03-07", tz="UTC"))
        self.assertEqual(list(frame.index), [pd.Timestamp("2022-03-04")])


class FinalSessionsTests(TestCase):
    def test_wide_cached_calendar_matches_a_calendar_built_for_the_range(self):
        import exchange_calendars as xcals
        for start, end in (("2022-03-06", "2022-03-20"), ("2016-12-04", "2026-12-12"), ("2023-01-01", "2024-01-19")):
            direct = xcals.get_calendar("XNYS", start=start, end=end).schedule.loc[start:end, "close"]
            direct = direct.groupby(direct.index.to_period("W-SAT").start_time).tail(1)
            pd.testing.assert_series_equal(analysis.final_sessions(pd.Timestamp(start), pd.Timestamp(end)), direct)

    def test_range_outside_the_wide_span_still_works(self):
        out = analysis.final_sessions(pd.Timestamp("2036-01-05"), pd.Timestamp("2036-01-20"))
        self.assertFalse(out.empty)
