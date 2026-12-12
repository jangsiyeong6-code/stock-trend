from unittest import TestCase

import exchange_calendars as xcals
import numpy as np
import pandas as pd

import analysis
import equity_history as eh
from equity_brief import BriefItem, situation_summary

AS_OF = pd.Timestamp("2023-12-09 22:00", tz="UTC")   # Saturday after the week of 2023-12-03


def sessions():
    calendar = xcals.get_calendar("XNYS", start="2022-01-03", end="2024-01-19")
    return calendar.sessions


def weekly_series(returns):
    """Daily close path whose only moves happen on each week's last session: week start -> weekly return."""
    days = sessions()
    starts = pd.Series(days.to_period("W-SAT").start_time, index=days)
    last_day = starts.groupby(starts).tail(1)
    steps = pd.Series(0.0, index=days)
    for week, value in returns.items():
        steps[last_day.index[last_day == pd.Timestamp(week)]] = value
    return 100 * (1 + steps).cumprod()


def make_prices(paths):
    days = sessions()
    columns = pd.MultiIndex.from_product([["Open", "Close", "Volume"], [*paths, analysis.MARKET]])
    frame = pd.DataFrame(index=days, columns=columns, dtype=float)
    for name, close in {**paths, analysis.MARKET: pd.Series(100.0, index=days)}.items():
        frame[("Close", name)] = close
        frame[("Open", name)] = close
        frame[("Volume", name)] = 1_000_000.0
    return frame


# weeks start on Sunday
SURGE = pd.Timestamp("2022-03-06")
AFTER = pd.Timestamp("2022-03-13")
OWN = {SURGE: 0.10, AFTER: 0.05, pd.Timestamp("2022-09-04"): 0.09, pd.Timestamp("2022-09-11"): -0.04,
       pd.Timestamp("2023-06-04"): 0.11, pd.Timestamp("2023-06-11"): 0.02,
       pd.Timestamp("2023-12-03"): 0.10}      # last completed week = current situation
PEER = {pd.Timestamp("2022-05-01"): 0.10, pd.Timestamp("2022-05-08"): -0.06}


def profile(symbol, sector, cap):
    return eh.Profile(symbol, sector, "x", cap)


PROFILES = {"OWN": profile("OWN", "Tech", 5e9), "PEER": profile("PEER", "Tech", 4e9),
            "OTHER": profile("OTHER", "Tech", 50e9), "FAR": profile("FAR", "Energy", 5e9)}


class ClassificationTests(TestCase):
    def test_size_thresholds(self):
        self.assertEqual(eh.classify_size(1.99e9), "소형")
        self.assertEqual(eh.classify_size(2e9), "중형")
        self.assertEqual(eh.classify_size(9.99e9), "중형")
        self.assertEqual(eh.classify_size(10e9), "대형")
        self.assertIsNone(eh.classify_size(None))
        self.assertIsNone(eh.classify_size(float("nan")))

    def test_peers_same_sector_and_size_first(self):
        peers = eh.pick_peers(PROFILES["OWN"], PROFILES)
        self.assertEqual(peers[2], ["PEER"])
        self.assertEqual(peers[3], ["OTHER"])
        self.assertEqual(peers[4], ["FAR"])


class MatchingTests(TestCase):
    def test_similarity_requires_same_direction_and_size(self):
        self.assertTrue(eh.is_similar(0.09, 0.10))
        self.assertFalse(eh.is_similar(-0.10, 0.10))
        self.assertFalse(eh.is_similar(0.30, 0.10))
        self.assertFalse(eh.is_similar(0.02, 0.025))    # below minimum move
        self.assertFalse(eh.is_similar(float("nan"), 0.10))

    def test_consecutive_matches_count_once_and_current_week_excluded(self):
        moves = pd.DataFrame({"ret": [0.10, 0.10, 0.0, 0.10]},
                             index=pd.date_range("2022-01-02", periods=4, freq="7D"))
        self.assertEqual(eh.case_weeks(moves, 0.10), [moves.index[0], moves.index[3]])
        self.assertEqual(eh.case_weeks(moves, 0.10, exclude_from=moves.index[3]), [moves.index[0]])


class ProbabilityTests(TestCase):
    def case(self, tier, excess):
        return {"tier": tier, "next_excess": excess}

    def test_weighted_share_and_sample_size(self):
        result = eh.probability([self.case(1, 0.01), self.case(2, -0.01), self.case(3, -0.01)])
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["n_same"], 1)
        self.assertAlmostEqual(result["up"], 3 / 6)
        self.assertAlmostEqual(result["up"] + result["down"], 1)
        self.assertTrue(result["low_confidence"])

    def test_many_cases_not_low_confidence_and_empty_is_none(self):
        self.assertFalse(eh.probability([self.case(2, 0.01)] * eh.LOW_CONFIDENCE_N)["low_confidence"])
        self.assertIsNone(eh.probability([]))


class SimilarHistoryTests(TestCase):
    def run_history(self, own=OWN, peer=PEER):
        paths = {"OWN": weekly_series(own), "PEER": weekly_series(peer), "OTHER": weekly_series({}),
                 "FAR": weekly_series({})}
        prices = make_prices(paths)
        return eh.similar_history("OWN", AS_OF, download=lambda start, tickers, end: prices[
            [c for c in prices.columns if c[1] in {*tickers, analysis.MARKET}]], profiles=PROFILES)

    def test_same_ticker_cases_first_and_next_week_vs_spy(self):
        result = self.run_history()
        self.assertEqual(result["current_week"], pd.Timestamp("2023-12-03"))
        tiers = [c["tier"] for c in result["cases"]]
        self.assertEqual(tiers, sorted(tiers))
        self.assertEqual(tiers[0], 1)
        self.assertIn(2, tiers)
        own = [c for c in result["cases"] if c["tier"] == 1]
        self.assertEqual([c["week"] for c in own], [pd.Timestamp("2023-06-04"), pd.Timestamp("2022-09-04"), SURGE])
        by_week = {c["week"]: c for c in own}
        self.assertAlmostEqual(by_week[SURGE]["next_excess"], 0.05, places=6)     # SPY flat
        self.assertAlmostEqual(by_week[pd.Timestamp("2022-09-04")]["next_excess"], -0.04, places=6)
        self.assertEqual(result["probability"]["n"], 4)
        self.assertEqual(result["probability"]["n_same"], 3)

    def test_current_week_is_never_its_own_case_and_no_lookahead(self):
        base = self.run_history()
        self.assertNotIn(pd.Timestamp("2023-12-03"), [c["week"] for c in base["cases"] if c["tier"] == 1])
        # a case whose next week is not finished at as_of is dropped
        late = dict(OWN)
        late[pd.Timestamp("2023-12-10")] = 0.10
        result = eh.similar_history("OWN", pd.Timestamp("2023-12-12", tz="UTC"), profiles=PROFILES, download=lambda start, tickers, end:
                                    make_prices({"OWN": weekly_series(late), "PEER": weekly_series(PEER),
                                                 "OTHER": weekly_series({}), "FAR": weekly_series({})}))
        self.assertEqual(result["current_week"], pd.Timestamp("2023-12-03"))
        self.assertNotIn(pd.Timestamp("2023-12-10"), [c["week"] for c in result["cases"]])

    def test_future_prices_do_not_change_earlier_case_selection(self):
        changed = dict(OWN)
        changed[pd.Timestamp("2023-12-17")] = -0.50     # after as_of; the fake download ignores `end` and returns it
        weeks = lambda r: [(c["tier"], c["symbol"], c["week"]) for c in r["cases"]]
        base = self.run_history()
        paths = {"OWN": weekly_series(changed), "PEER": weekly_series(PEER), "OTHER": weekly_series({}), "FAR": weekly_series({})}
        result = eh.similar_history("OWN", AS_OF, profiles=PROFILES,
                                    download=lambda start, tickers, end: make_prices(paths))
        self.assertEqual(sorted(weeks(result)), sorted(weeks(base)))


class SummaryTests(TestCase):
    def test_summary_has_price_volume_news_and_watch_sections(self):
        index = pd.date_range("2026-11-02", periods=25, freq="B")
        close = pd.Series(np.linspace(100, 120, 25), index=index)
        bars = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close,
                             "Volume": [1e6] * 24 + [3e6]})
        news = [BriefItem("회사 발표", "A 측이 B 인수를 발표했습니다.", "A", "https://a.test", "2026-12-07")]
        history = {"profile": eh.Profile("X", "Tech", "Software", 5e9), "current_week": pd.Timestamp("2026-11-29"),
                   "current_move": 0.05, "spy_move": 0.01, "peer_move": 0.02,
                   "probability": {"n": 12, "up": 0.6, "down": 0.4, "n_same": 3, "low_confidence": True}}
        sections = dict(situation_summary(bars, news, [], history))
        self.assertEqual(list(sections), ["가격 흐름", "거래량", "뉴스", "업종·시장", "다음에 볼 점"])
        self.assertIn("3.0배", sections["거래량"])
        self.assertIn("중형주", sections["업종·시장"])
        self.assertIn("A 측이 B 인수", sections["뉴스"])
        self.assertNotIn("60%", sections["다음에 볼 점"])      # 예전 상승 확률은 더 이상 요약에 넣지 않는다
        self.assertNotIn("상승", sections["다음에 볼 점"])
