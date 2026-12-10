from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import TestCase

import numpy as np
import pandas as pd

import analysis
import equity_history as eh
import news_explain as ne
from test_equity_history import AS_OF, OWN, PEER, PROFILES, SURGE, make_prices, weekly_series

NOW = datetime(2026, 12, 10, 15, tzinfo=timezone.utc)      # Thursday


def earnings(report_date, est, act, close_pct=None, surprise=None):
    return {"latest": {"report_date": report_date, "eps_estimate": est, "eps_actual": act, "close_pct": close_pct,
                       "surprise_pct": surprise}, "next": None}


def item(title, days_ago=1, source="Wire", url="https://example.org/a"):
    return SimpleNamespace(title=title, source=source, url=url, published=pd.Timestamp(NOW) - pd.Timedelta(days=days_ago))


def filing(codes, days_ago=1, form="8-K"):
    return SimpleNamespace(title=f"NVIDIA CORP · {form} · {codes}", source="SEC EDGAR", url="https://sec.test/x",
                           accepted=pd.Timestamp(NOW) - pd.Timedelta(days=days_ago), published=None)


class HeadlineRuleTests(TestCase):
    def test_categories_and_tone(self):
        self.assertEqual(ne.classify_headline("Acme raises guidance after record revenue"), ("실적·매출 전망", "긍정"))
        self.assertEqual(ne.classify_headline("Acme faces lawsuit over data breach"), ("소송·규제·사고", "부정"))
        self.assertEqual(ne.classify_headline("Acme unveils new chip"), ("신제품·기술 발표", None))
        self.assertEqual(ne.classify_headline("Acme to acquire Beta")[0], "계약·투자 확대")

    def test_junk_and_unmatched_headlines_are_not_news(self):
        self.assertIsNone(ne.classify_headline("Acme shares sold by Big Fund LLC"))     # holdings notice
        self.assertIsNone(ne.classify_headline("Acme garden party photos"))              # no category rule matches

    def test_headline_events_only_last_week_one_per_category(self):
        events = ne.headline_events([item("Acme upgrade by analyst", 1), item("Acme earnings preview", 2),
                                     item("Acme sued by rival", 3), item("Acme launches thing", 9),
                                     SimpleNamespace(title="Acme recall", source="W", url="u", published=None)], NOW)
        self.assertEqual([e.category for e in events], ["실적·매출 전망", "소송·규제·사고"])

    def test_nothing_matches_gives_no_events(self):
        self.assertEqual(ne.current_events({}, [item("Acme garden party")], [], [], NOW), [])


class EarningsEventTests(TestCase):
    def tone(self, *args, **kwargs):
        return ne.earnings_event(earnings("2026-12-09", *args, **kwargs), NOW.date())

    def test_beat_miss_small_and_mixed_use_the_stored_tone_rule(self):
        beat = self.tone(1.00, 1.10, 3.0, 10.0)
        self.assertEqual((beat.tone, beat.label), ("긍정", "실적 상회"))
        self.assertIn("예상 상회 (+10.0%)", beat.text)
        miss = self.tone(1.00, 0.80, -4.0, -20.0)
        self.assertEqual((miss.tone, miss.label), ("부정", "실적 하회"))
        small = self.tone(1.00, 1.02, 0.0, 2.0)
        self.assertEqual(small.tone, "중립")
        self.assertIn("예상과 비슷", small.text)
        mixed = self.tone(1.00, 1.10, -6.0, 10.0)      # beat but the stock fell 6%
        self.assertEqual(mixed.tone, "중립")
        self.assertIn("호재·악재가 섞임", mixed.text)

    def test_missing_eps_has_no_tone(self):
        event = self.tone(np.nan, 1.0)
        self.assertIsNone(event.tone)
        self.assertIn("값 없음", event.text)

    def test_only_this_week_or_last(self):
        self.assertIsNotNone(ne.earnings_event(earnings("2026-11-30", 1, 1.2), NOW.date()))      # last week's Monday
        self.assertIsNone(ne.earnings_event(earnings("2026-11-25", 1, 1.2), NOW.date()))
        self.assertIsNone(ne.earnings_event({"latest": None, "next": "2026-12-20"}, NOW.date()))
        self.assertIsNone(ne.earnings_event(None, NOW.date()))


class FilingEventTests(TestCase):
    def test_item_types_in_plain_korean(self):
        names = {c: ne.filing_events([filing(c)], NOW)[0].name for c in ("5.02,9.01", "1.01", "3.02", "2.02")}
        self.assertEqual(names, {"5.02,9.01": "경영진·이사 변경", "1.01": "중요 계약 체결(인수합병 등)",
                                 "3.02": "비등록 주식 발행(증자)", "2.02": "실적 발표·가이던스"})

    def test_routine_old_and_non_8k_filings_are_skipped(self):
        self.assertEqual(ne.filing_events([filing("9.01"), filing("7.01,9.01"), filing("5.02", days_ago=10),
                                           filing("", form="10-Q")], NOW), [])

    def test_most_important_item_wins_and_earnings_filing_is_not_repeated(self):
        self.assertEqual(ne.filing_events([filing("5.02,2.02")], NOW)[0].name, "실적 발표·가이던스")
        history = {"earnings": earnings("2026-12-09", 1.0, 1.3, 2.0, 30.0)}
        events = ne.current_events(history, [], [], [filing("2.02"), filing("5.02")], NOW)
        self.assertEqual([e.kind for e in events], ["실적", "공시"])
        self.assertEqual(events[1].name, "경영진·이사 변경")


def labeled_rows(rows):
    return pd.DataFrame(rows, columns=["symbol", "week", "category", "tone", "summary", "why"]).assign(
        week=lambda f: pd.to_datetime(f["week"]))


class MatchingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        paths = {"OWN": weekly_series(OWN), "PEER": weekly_series(PEER), "OTHER": weekly_series({}), "FAR": weekly_series({})}
        prices = make_prices(paths)
        cls.history = eh.similar_history("OWN", AS_OF, profiles=PROFILES, download=lambda s, tickers, end: prices)
        cls.labeled = labeled_rows([
            ("OWN", "2022-03-06", "실적·매출 전망", "긍정", "분기 실적이 예상을 상회", ""),
            ("OWN", "2022-09-04", "실적·매출 전망", "긍정", "분기 실적 EPS 상회", ""),
            ("OWN", "2023-06-04", "실적·매출 전망", "부정", "분기 실적 하회", ""),
            ("OWN", "2023-12-03", "실적·매출 전망", "긍정", "이번 주 자신의 급증", ""),     # current week: excluded
            ("PEER", "2022-05-01", "실적·매출 전망", "긍정", "분기 실적 호조", ""),
            ("FAR", "2022-05-01", "실적·매출 전망", "긍정", "다른 업종", ""),
            ("OWN", "2023-06-11", "기타", "중립", "배당 발표", ""),
        ])

    def match(self, event, labeled=None):
        return ne.match_past(event, "OWN", self.history, self.labeled if labeled is None else labeled, PROFILES, {}, AS_OF)

    def test_same_ticker_first_same_tone_and_outcomes_match_the_probability(self):
        event = ne.Event("실적", ne.EARNINGS_CATEGORY, "긍정", "x")
        rows = self.match(event)
        self.assertEqual(list(zip(rows["tier"], rows["symbol"])), [(1, "OWN"), (1, "OWN"), (2, "PEER")])
        self.assertEqual(list(rows["week"][:2]), [pd.Timestamp("2022-09-04"), SURGE])
        by_week = {(c["symbol"], c["week"]): c for c in self.history["cases"]}
        for r in rows.itertuples():
            case = by_week.get((r.symbol, r.week))
            if case:       # same definition as the probability's cases
                self.assertAlmostEqual(r.next_excess, case["next_excess"], places=6)
                self.assertAlmostEqual(r.move, case["move"], places=6)
        self.assertAlmostEqual(rows.set_index("week").loc[SURGE, "next_excess"], 0.05, places=6)

    def test_unknown_tone_matches_any_tone_and_other_category_is_excluded(self):
        rows = self.match(ne.Event("보도", ne.EARNINGS_CATEGORY, None, "x"))
        self.assertEqual(sorted(rows["tone"]), ["긍정", "긍정", "긍정", "부정"])
        other = self.match(ne.Event("공시", "기타", "중립", "x"))
        self.assertEqual(list(other["summary"]), ["배당 발표"])

    def test_topic_narrows_a_broad_category(self):
        broad = ne.Event("공시", "기타", "중립", "x", name="경영진·이사 변경", topic=ne.TOPICS["5.02"])
        self.assertTrue(self.match(broad).empty)

    def test_no_labels_or_event_gives_nothing(self):
        self.assertTrue(ne.match_past(None, "OWN", self.history, self.labeled, PROFILES, {}, AS_OF).empty)
        self.assertTrue(self.match(ne.Event("실적", ne.EARNINGS_CATEGORY, "긍정", "x"), labeled_rows([])).empty)

    def test_week_whose_next_week_is_unfinished_is_dropped(self):
        late = labeled_rows([("OWN", "2023-12-03", "기타", "중립", "x", ""), ("OWN", "2023-06-11", "기타", "중립", "y", "")])
        history = {**self.history, "current_week": pd.Timestamp("2024-01-07")}
        rows = ne.match_past(ne.Event("공시", "기타", "중립", "x"), "OWN", history, late, PROFILES, {}, AS_OF)
        self.assertEqual(list(rows["summary"]), ["y"])      # 2023-12-03 -> next week ends after AS_OF


class ExplainTextTests(TestCase):
    @classmethod
    def setUpClass(cls):
        MatchingTests.setUpClass()
        cls.history = MatchingTests.history
        cls.labeled = MatchingTests.labeled

    def run_explain(self, events_source=(), history=None, labeled=None, **kw):
        return ne.explain("OWN", history or self.history, [], list(events_source), [], pd.Timestamp(AS_OF),
                          labeled=self.labeled if labeled is None else labeled, profiles=PROFILES, weekly={}, **kw)

    def earnings_history(self, act):
        return {**self.history, "earnings": earnings("2023-12-06", 1.0, act, 5.0)}

    def test_full_three_part_text_for_a_beat(self):
        ex = self.run_explain(history=self.earnings_history(1.2))
        self.assertIn("예상 상회", ex.news_lines[0])
        self.assertTrue(ex.past_lines[0].startswith("같은 종목 실적 상회 2번 중 1번 다음 주 SPY(시장)보다 약함"))
        self.assertIn("표본 적음", ex.past_lines[0])
        self.assertLessEqual(len(ex.examples), 3)
        self.assertIn("그 다음 주에는", ex.relation[1])
        self.assertIn("예측하는 것은 아닙니다", ex.relation[-1])
        self.assertTrue(ex.small)
        self.assertIn("표본이 적습니다(참고용)", ex.relation[-1])

    def test_no_news_says_so_and_does_not_compare_types(self):
        ex = self.run_explain()
        self.assertEqual(ex.news_lines, [ne.NO_NEWS_TEXT])
        self.assertIn("찾지 않았습니다", ex.past_lines[0])
        self.assertIn("뉴스 종류별 과거 비교는 하지 않았", ex.relation[0])

    def test_event_without_past_cases(self):
        ex = self.run_explain(history=self.earnings_history(1.2), labeled=labeled_rows([]))
        self.assertIn("확인되는 것이 없습니다", ex.past_lines[0])
        self.assertEqual(ex.examples, [])
        self.assertIn("비교할 같은 종류의 과거 사례가 없어", ex.relation[0])

    def test_etf_or_history_error_gives_no_block(self):
        for history in ({"error": "x"}, {**self.history, "etf": True}, None):
            self.assertIsNone(ne.explain("OWN", history, [], [], [], NOW))

    def test_similar_move_cases_with_a_classified_cause_are_listed(self):
        ex = self.run_explain()
        self.assertTrue(ex.cause_lines)
        self.assertIn("그 주", ex.cause_lines[0])
        self.assertIn("원인이 분류된 것", ex.notes[0])

    def test_relation_wording_for_direction_size_and_majority(self):
        rows = pd.DataFrame({"move": [0.10, 0.11, 0.09, 0.12, 0.10, -0.10], "next_excess": [-0.02] * 4 + [0.01, 0.03]})
        event = ne.Event("실적", ne.EARNINGS_CATEGORY, "긍정", "x")
        lines = ne.relation_lines(event, 0.10, rows, "같은 종목")
        self.assertIn("6건", lines[0])
        self.assertIn("5건은 그 주 주가가 지금처럼 상승했고", lines[0])
        self.assertIn("6건은 변동 폭이 이번", lines[0])
        self.assertIn("6건 중 4건이 SPY보다 약했고", lines[1])
        self.assertIn("약한 경우가 더 많았습니다", lines[1])
        self.assertNotIn("표본이 적습니다", lines[-1])
        opposite = ne.relation_lines(event, 0.10, rows.iloc[[5]], "같은 종목")
        self.assertIn("0건은 그 주 주가가 지금처럼 상승했고", opposite[0])
        self.assertIn("표본이 적습니다", opposite[-1])


class GoogleFallbackTests(TestCase):
    RSS = """<rss><channel>
      <item><title>Acme Corp wins big contract - Wire</title><link>https://news.google.com/rss/articles/a</link>
            <pubDate>Wed, 09 Dec 2026 12:00:00 GMT</pubDate></item>
      <item><title>Unrelated garden news - Wire</title><link>https://news.google.com/rss/articles/b</link>
            <pubDate>Wed, 09 Dec 2026 12:00:00 GMT</pubDate></item></channel></rss>"""

    def test_one_request_and_only_headlines_naming_the_company(self):
        calls = []
        rows = ne.google_headlines("Acme Corp", "ACME", NOW, lambda url: calls.append(url) or self.RSS.encode())
        self.assertEqual(len(calls), 1)
        self.assertIn("news.google.com/rss/search", calls[0])
        self.assertEqual([r.title for r in rows], ["Acme Corp wins big contract - Wire"])
        self.assertEqual(ne.headline_events(rows, NOW)[0].category, "계약·투자 확대")

    def test_failure_is_empty(self):
        def boom(url):
            raise OSError("down")
        self.assertEqual(ne.google_headlines("Acme Corp", "ACME", NOW, boom), [])


class MentionFilterTests(TestCase):
    def test_non_issuer_headlines_must_name_the_company(self):
        keep = ne.mentions("NVIDIA Corporation", "NVDA")
        rows = [item("Strong Broadcom earnings lift chips"), item("Nvidia raises outlook after record revenue")]
        events = ne.current_events({}, [], rows, [], NOW, keep=keep)
        self.assertEqual([e.category for e in events], ["실적·매출 전망"])
        self.assertIn("Nvidia raises outlook", events[0].text)
        # the issuer's own feed is exempt
        own = ne.current_events({}, [item("Introducing new platform launch")], [], [], NOW, keep=keep)
        self.assertEqual(own[0].category, "신제품·기술 발표")
