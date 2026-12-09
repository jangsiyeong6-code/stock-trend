from unittest import TestCase

import numpy as np
import pandas as pd

import analysis
import earnings_results as er
import equity_history as eh
from equity_brief import earnings_text, situation_summary
from tests.test_equity_history import AS_OF, OWN, PEER, PROFILES, make_prices, weekly_series


def raw(rows):
    index = pd.DatetimeIndex([pd.Timestamp(r[0], tz="America/New_York") for r in rows], name="Earnings Date")
    return pd.DataFrame({"EPS Estimate": [r[1] for r in rows], "Reported EPS": [r[2] for r in rows],
                         "Surprise(%)": [r[3] for r in rows]}, index=index)


def daily_prices(symbol="X"):
    days = pd.bdate_range("2026-09-01", "2026-11-13")
    close = pd.Series(100.0, index=days)
    close["2026-10-29"] = 87.7          # -12.3% vs 100
    open_ = close.copy()
    open_["2026-10-29"] = 88.2
    volume = pd.Series(1_000_000.0, index=days)
    volume["2026-10-29"] = 4_000_000.0
    cols = pd.MultiIndex.from_product([["Open", "Close", "Volume"], [symbol]])
    frame = pd.DataFrame(index=days, columns=cols, dtype=float)
    frame[("Open", symbol)], frame[("Close", symbol)], frame[("Volume", symbol)] = open_, close, volume
    return frame


class ParseTests(TestCase):
    def test_timing_classification(self):
        t = lambda s: er.timing_of(pd.Timestamp(s))
        self.assertEqual(t("2026-10-28 16:00"), "장후")
        self.assertEqual(t("2026-10-28 06:30"), "장전")
        self.assertEqual(t("2026-10-28 12:00"), "장중")
        self.assertEqual(t("2026-10-28 00:00"), "미상")

    def test_parse_events_sorts_dedups_and_keeps_upcoming(self):
        events = er.parse_events(raw([("2027-02-03 16:00", 3.25, np.nan, np.nan),
                                      ("2026-10-28 16:00", 2.98, 2.67, -10.53),
                                      ("2026-10-28 16:00", 2.98, 2.67, -10.53)]), "GOOG")
        self.assertEqual(list(events["report_date"]), ["2026-10-28", "2027-02-03"])
        self.assertEqual(events.loc[0, "timing"], "장후")
        self.assertTrue(np.isnan(events.loc[1, "eps_actual"]))
        self.assertTrue(er.parse_events(None, "X").empty)


class ReactionTests(TestCase):
    def test_after_close_reaction_is_next_session(self):
        events = er.parse_events(raw([("2026-10-28 16:00", 2.98, 2.67, -10.53)]), "X")
        out = er.add_reactions(events, daily_prices(), "X")
        self.assertEqual(out.loc[0, "reaction_date"], "2026-10-29")
        self.assertAlmostEqual(out.loc[0, "close_pct"], -12.3)
        self.assertAlmostEqual(out.loc[0, "gap_pct"], -11.8)
        self.assertAlmostEqual(out.loc[0, "volume_ratio"], 4.0)

    def test_before_open_reaction_is_same_session(self):
        events = er.parse_events(raw([("2026-10-29 07:00", 1.0, 1.1, 10.0)]), "X")
        out = er.add_reactions(events, daily_prices(), "X")
        self.assertEqual(out.loc[0, "reaction_date"], "2026-10-29")

    def test_unreported_unknown_time_and_out_of_range_get_no_reaction(self):
        events = er.parse_events(raw([("2026-10-28 16:00", 2.98, np.nan, np.nan),
                                      ("2026-10-27 00:00", 1.0, 1.0, 0.0),
                                      ("2026-08-01 16:00", 1.0, 1.0, 0.0)]), "X")
        out = er.add_reactions(events, daily_prices(), "X")
        self.assertTrue(out["close_pct"].isna().all())

    def test_missing_symbol_in_prices_is_left_blank(self):
        events = er.parse_events(raw([("2026-10-28 16:00", 2.98, 2.67, -10.53)]), "X")
        self.assertTrue(er.add_reactions(events, daily_prices("Y"), "X")["close_pct"].isna().all())


class TagTests(TestCase):
    EVENT = {"report_date": "2026-10-28", "timing": "장후", "eps_estimate": 2.98, "eps_actual": 2.67,
             "surprise_pct": -10.53, "reaction_date": "2026-10-29", "gap_pct": -11.8, "close_pct": -12.29,
             "volume_ratio": 5.6}

    def test_label(self):
        self.assertEqual(eh.earnings_label(self.EVENT), "예상 대비 -10.5%, 다음 거래일 -12.3%")
        self.assertEqual(eh.earnings_label({**self.EVENT, "timing": "장전"}), "예상 대비 -10.5%, 발표 당일 -12.3%")
        self.assertEqual(eh.earnings_label(None), "")

    def test_week_events_use_report_week_and_skip_unreported(self):
        frame = pd.DataFrame([self.EVENT, {**self.EVENT, "report_date": "2027-02-03", "eps_actual": np.nan}])
        self.assertEqual(list(eh.week_events(frame)), [pd.Timestamp("2026-10-25")])

    def test_earnings_summary_latest_and_next(self):
        frame = pd.DataFrame([self.EVENT, {**self.EVENT, "report_date": "2027-02-03", "eps_actual": np.nan}])
        out = eh.earnings_summary(frame, pd.Timestamp("2026-12-09", tz="UTC"))
        self.assertEqual(out["latest"]["report_date"], "2026-10-28")
        self.assertEqual(out["next"], "2027-02-03")
        self.assertEqual(eh.earnings_summary(None, AS_OF), {"latest": None, "next": None})

    def test_summary_text(self):
        text = earnings_text({"latest": self.EVENT, "next": "2027-02-03"})
        for part in ("2026-10-28", "장 마감 후", "EPS 2.67(예상 2.98, -10.5%)", "-12.3%", "2027-02-03"):
            self.assertIn(part, text)
        self.assertEqual(earnings_text({"latest": None, "next": "2027-02-03"}).count("2027-02-03"), 1)


class HistoryIntegrationTests(TestCase):
    def history(self, earnings):
        paths = {"OWN": weekly_series(OWN), "PEER": weekly_series(PEER), "OTHER": weekly_series({}),
                 "FAR": weekly_series({})}
        prices = make_prices(paths)
        return eh.similar_history("OWN", AS_OF, profiles=PROFILES, earnings=earnings,
                                  download=lambda start, tickers, end: prices[
                                      [c for c in prices.columns if c[1] in {*tickers, analysis.MARKET}]])

    def test_cases_tagged_and_earnings_subset_probability(self):
        def events(*dates):
            return pd.DataFrame([{"report_date": d, "timing": "장후", "eps_estimate": 1.0, "eps_actual": 1.1,
                                  "surprise_pct": 10.0, "close_pct": 3.0} for d in dates])
        # 2022-03-06 week and the current week (2023-12-03) have a report; next scheduled one is in the future
        stored = {"OWN": pd.concat([events("2022-03-09", "2023-12-05"),
                                    pd.DataFrame([{"report_date": "2024-02-01", "timing": "장후", "eps_actual": np.nan}])],
                                   ignore_index=True)}
        result = self.history(stored)
        tagged = {c["week"] for c in result["cases"] if c["earnings"]}
        self.assertEqual(tagged, {pd.Timestamp("2022-03-06")})
        self.assertEqual(result["probability_earnings"]["n"], 1)
        self.assertEqual(result["earnings"]["next"], "2024-02-01")
        self.assertEqual(result["earnings"]["current_week_event"]["report_date"], "2023-12-05")
        self.assertEqual(result["earnings"]["latest"]["report_date"], "2023-12-05")

    def test_no_earnings_data_means_no_tags_and_no_subset(self):
        result = self.history({})
        self.assertTrue(all(c["earnings"] is None for c in result["cases"]))
        self.assertIsNone(result["probability_earnings"])

    def test_live_fetch_failure_falls_back_to_stored(self):
        def boom(symbol):
            raise RuntimeError("rate limited")
        paths = {"OWN": weekly_series(OWN), "PEER": weekly_series(PEER), "OTHER": weekly_series({}), "FAR": weekly_series({})}
        prices = make_prices(paths)
        result = eh.similar_history("OWN", AS_OF, profiles=PROFILES, earnings={}, fetch_earnings=boom,
                                    download=lambda start, tickers, end: prices)
        self.assertIsNone(result["earnings"]["latest"])


class StoredDataTests(TestCase):
    def test_stored_file_columns_and_goog_example(self):
        data = er.load()
        self.assertEqual(list(data.columns), er.COLUMNS)
        row = data[(data["symbol"] == "GOOG") & (data["report_date"] == "2026-10-28")].iloc[0]
        self.assertEqual((row["timing"], row["eps_estimate"], row["eps_actual"]), ("장후", 2.98, 2.67))
        self.assertAlmostEqual(row["close_pct"], -12.3, places=1)
        self.assertEqual(row["reaction_date"], "2026-10-29")
