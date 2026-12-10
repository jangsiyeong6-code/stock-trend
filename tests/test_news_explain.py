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
        self.assertIn("실적 발표: 예상보다 좋음, EPS 예상 대비 +10.0%", beat.text)
        miss = self.tone(1.00, 0.80, -4.0, -20.0)
        self.assertEqual((miss.tone, miss.label), ("부정", "실적 하회"))
        small = self.tone(1.00, 1.02, 0.0, 2.0)
        self.assertEqual(small.tone, "중립")
        self.assertIn("예상과 비슷함", small.text)
        mixed = self.tone(1.00, 1.10, -6.0, 10.0)      # beat but the stock fell 6%
        self.assertEqual(mixed.tone, "중립")
        self.assertIn("주가는 반대로 움직여 평가가 엇갈림", mixed.text)

    def test_missing_eps_has_no_tone(self):
        event = self.tone(np.nan, 1.0)
        self.assertIsNone(event.tone)
        self.assertIn("값을 찾지 못함", event.text)

    def test_only_this_week_or_last(self):
        self.assertIsNotNone(ne.earnings_event(earnings("2026-11-30", 1, 1.2), NOW.date()))      # last week's Monday
        self.assertIsNone(ne.earnings_event(earnings("2026-11-25", 1, 1.2), NOW.date()))
        self.assertIsNone(ne.earnings_event({"latest": None, "next": "2026-12-20"}, NOW.date()))
        self.assertIsNone(ne.earnings_event(None, NOW.date()))


class FilingEventTests(TestCase):
    def test_item_types_in_plain_korean(self):
        names = {c: ne.filing_events([filing(c)], NOW)[0].name for c in ("5.02,9.01", "1.01", "3.02", "2.02")}
        self.assertEqual(names, {"5.02,9.01": "경영진·이사 변경", "1.01": "중요 계약 체결(인수합병 등)",
                                 "3.02": "주식 추가 발행(증자)", "2.02": "실적 발표·가이던스"})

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
        self.assertIn("예상보다 좋음", ex.news_lines[0])
        self.assertTrue(ex.past_lines[0].startswith("이 종목에서 '실적 상회' 같은 일이 있던 주 2번 중 1번은 다음 주에 시장(SPY)보다 약했습니다."))
        self.assertIn("사례가 적어 참고만 하세요", ex.past_lines[0])
        self.assertLessEqual(len(ex.table), 5)
        self.assertEqual(list(ex.table[0]), ne.TABLE_COLUMNS)
        self.assertEqual(ex.table[0]["종목"], "OWN")                       # same ticker first
        self.assertIn("이 종목과 같은 업종의 비슷한 과거 3번 중 2번은 다음 주에 시장보다 약했습니다.", ex.relation[0])
        self.assertIn("다만 사례가 3번뿐이라 우연일 수 있으니 참고만 하세요", ex.relation[0])
        self.assertNotIn("SPY", ex.relation[0])                          # SPY is spelled out once, in the line above
        self.assertTrue(ex.small)

    def test_no_news_says_so_and_does_not_compare_types(self):
        ex = self.run_explain()
        self.assertEqual(ex.news_lines, [ne.NO_NEWS_TEXT])
        self.assertIn("찾지 않았습니다", ex.past_lines[0])
        self.assertIn("뉴스 종류별 과거 비교는 하지 않았", ex.relation[0])

    def test_event_without_past_cases(self):
        ex = self.run_explain(history=self.earnings_history(1.2), labeled=labeled_rows([]))
        self.assertIn("확인되는 것이 없습니다", ex.past_lines[0])
        self.assertEqual(ex.table, [])
        self.assertIn("저장돼 있지 않아 과거와 견주지 못했습니다", ex.relation[0])

    def test_etf_or_history_error_gives_no_block(self):
        for history in ({"error": "x"}, {**self.history, "etf": True}, None):
            self.assertIsNone(ne.explain("OWN", history, [], [], [], NOW))

    def test_similar_move_cases_with_a_classified_cause_are_listed(self):
        ex = self.run_explain()
        self.assertTrue(ex.cause_table)
        self.assertIn("그 주 움직임", ex.cause_table[0])
        self.assertIn("원인이 분류된 것", ex.notes[0])

    def test_relation_wording_leans_and_sample_caution(self):
        down = pd.DataFrame({"next_excess": [-0.02] * 5 + [0.01]})
        lines = ne.relation_lines(down, "이 종목", None)
        self.assertEqual(len(lines), 1)
        self.assertIn("6번 중 5번은 다음 주에 시장보다 약했습니다", lines[0])
        self.assertIn("시장보다 약한 쪽(내림)으로 기울었습니다", lines[0])
        self.assertNotIn("참고만 하세요", lines[0])                       # 6 cases is enough
        up = pd.DataFrame({"next_excess": [0.02, 0.03, 0.01, 0.05, 0.02, -0.01]})
        self.assertIn("시장보다 강한 쪽(오름)", ne.relation_lines(up, "이 종목", None)[0])
        mixed = pd.DataFrame({"next_excess": [0.02, -0.03, 0.01, -0.05, 0.02, -0.01]})
        self.assertIn("오름과 내림이 비슷하게 섞였습니다", ne.relation_lines(mixed, "이 종목", None)[0])
        small = ne.relation_lines(down.iloc[:2], "이 종목", None)[0]
        self.assertIn("다만 사례가 2번뿐이라 우연일 수 있으니 참고만 하세요", small)

    def test_agrees_or_disagrees_with_the_main_probability(self):
        down = pd.DataFrame({"next_excess": [-0.02] * 6})
        up = pd.DataFrame({"next_excess": [0.02] * 6})
        mixed = pd.DataFrame({"next_excess": [0.02, -0.02] * 3})
        up_odds, down_odds = {"up": 0.6, "down": 0.4}, {"up": 0.35, "down": 0.65}
        self.assertIn("위의 확률이 가리키는 쪽(상승)과 같습니다", ne.relation_lines(up, "이 종목", up_odds)[1])
        self.assertIn("위의 확률이 가리키는 쪽(하락)과 같습니다", ne.relation_lines(down, "이 종목", down_odds)[1])
        self.assertIn("위의 확률은 상승 쪽인데 과거 사례는 반대 방향이라 서로 엇갈립니다", ne.relation_lines(down, "이 종목", up_odds)[1])
        self.assertIn("뒷받침하지도 반박하지도 않습니다", ne.relation_lines(mixed, "이 종목", up_odds)[1])
        self.assertIn("거의 반반", ne.relation_lines(up, "이 종목", {"up": 0.51, "down": 0.49})[1])
        self.assertEqual(len(ne.relation_lines(up, "이 종목", None)), 1)      # no probability -> no agreement sentence

    def test_search_spike_and_upcoming_earnings_sentences(self):
        rows = pd.DataFrame({"next_excess": [-0.02] * 6})
        today = pd.Timestamp("2026-12-10")
        spike = {"current": {"search": "급증"}}
        lines = ne.relation_lines(rows, "이 종목", None, spike, {"next": "2026-12-18"}, today)
        self.assertIn("이번 주에는 검색량도 평소보다 크게 늘었습니다.", lines)
        self.assertIn("8일 뒤(12-18) 실적 발표가 예정돼 있어", lines[-1])
        self.assertIn("지난주부터 이어지고", ne.context_lines({"current": {"search": "급증 이어짐"}}, None, today)[0])
        self.assertEqual(ne.context_lines({"current": {"search": "급증 아님"}}, {"next": "2026-12-30"}, today), [])   # > 2 weeks
        self.assertEqual(ne.context_lines({"current": {"search": "자료 없음"}}, {"next": "2026-12-01"}, today), [])   # already past
        self.assertIn("오늘", ne.context_lines(None, {"next": "2026-12-10"}, today)[0])

    def test_missing_data_cases(self):
        empty = pd.DataFrame({"next_excess": []})
        lines = ne.relation_lines(empty, "", {"up": 0.6, "down": 0.4}, {"current": {"search": "급증"}}, None, pd.Timestamp("2026-12-10"))
        self.assertIn("과거와 견주지 못했습니다", lines[0])
        self.assertEqual(len(lines), 2)                                    # no agreement sentence without cases
        self.assertEqual(ne.context_lines(None, None, None), [])
        self.assertEqual(ne.context_lines({}, {"next": "garbage"}, pd.Timestamp("2026-12-10")), [])

    def test_explain_passes_signals_and_odds_into_the_text(self):
        ex = self.run_explain(history=self.earnings_history(1.2), signals={"current": {"search": "급증"}})
        self.assertTrue(any("검색량" in line for line in ex.relation))
        self.assertTrue(any("위의" in line for line in ex.relation))

    def test_stored_case_text_is_korean_and_short(self):
        self.assertEqual(ne.korean_text("경영진 인사 8-K(Item 5.02): On June 1, 2026, DeEtte Gray notified the board"), "경영진 인사 공시")
        self.assertEqual(ne.korean_text("Acme raises guidance for the year", "실적·매출 전망"), "회사가 실적 전망을 높임")
        self.assertEqual(ne.korean_text("Garden party photos", "기타"), "기타 관련 보도")
        self.assertEqual(ne.korean_text("인수·합병·분사 관련 공시(1.01,7.01,9.01)"), "인수·합병·분사 관련 공시")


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
        self.assertEqual(events[0].text, "12-09 회사가 실적 전망을 높임")
        self.assertIn("Nvidia raises outlook", events[0].title)
        # the issuer's own feed is exempt
        own = ne.current_events({}, [item("Introducing new platform launch")], [], [], NOW, keep=keep)
        self.assertEqual(own[0].category, "신제품·기술 발표")


class KoreanSummaryTests(TestCase):
    def describe(self, title):
        return ne.describe_headline(title)

    def test_new_categories_with_direction(self):
        cases = {
            "Morgan Stanley raises Apple price target to $373": ("실적·매출 전망", "긍정", "애널리스트 목표가 상향"),
            "Analyst cuts Acme price target to $40": ("실적·매출 전망", "부정", "애널리스트 목표가 하향"),
            "Acme upgraded to Buy at Big Bank": ("실적·매출 전망", "긍정", "애널리스트 투자의견 상향"),
            "Acme downgraded by Big Bank": ("실적·매출 전망", "부정", "애널리스트 투자의견 하향"),
            "Acme raises full-year outlook": ("실적·매출 전망", "긍정", "회사가 실적 전망을 높임"),
            "Acme cuts guidance on weak demand": ("실적·매출 전망", "부정", "회사가 실적 전망을 낮춤"),
            "Acme beats estimates as EPS up 12%": ("실적·매출 전망", "긍정", "실적 발표: 예상보다 좋음, EPS +12%"),
            "Acme misses Wall Street estimates, EPS down 8%": ("실적·매출 전망", "부정", "실적 발표: 예상보다 나쁨, EPS -8%"),
            "Acme announces $5 billion share buyback": ("기타", "긍정", "자사주 매입 발표"),
            "Acme raises quarterly dividend": ("기타", "긍정", "배당 인상 소식"),
            "Acme prices public offering of common stock": ("기타", "부정", "주식·채권 추가 발행 소식(기존 주주 지분이 줄 수 있음)"),
            "Acme announces layoffs of 1,000 workers": ("기타", "부정", "구조조정·감원 소식"),
            "Acme CEO steps down after 10 years": ("기타", None, "경영진 변경 소식"),
            "Acme to acquire Beta Corp for $2 billion": ("계약·투자 확대", None, "인수합병 관련 뉴스"),
            "Acme signs partnership with Beta": ("계약·투자 확대", None, "제휴·계약 관련 뉴스"),
            "Acme unveils new chip": ("신제품·기술 발표", None, "신제품·신기술 발표"),
            "FDA approves Acme's cancer drug": ("신제품·기술 발표", "긍정", "FDA 승인 소식"),
            "FDA issues complete response letter for Acme drug": ("신제품·기술 발표", "부정", "FDA 승인 보류·거절 소식"),
            "Acme phase 3 trial results due": ("신제품·기술 발표", None, "임상시험·FDA 관련 뉴스"),
            "Acme hit with class action lawsuit": ("소송·규제·사고", "부정", "소송·재판 관련 뉴스"),
            "Acme faces antitrust investigation": ("소송·규제·사고", "부정", "규제·조사 관련 뉴스"),
        }
        for title, (category, tone, summary) in cases.items():
            self.assertEqual(self.describe(title), (category, tone, summary, self.describe(title)[3]), title)

    def test_eps_note_forms(self):
        self.assertEqual(ne.eps_note("Acme EPS of $2.10 beats"), ", EPS 2.1달러")
        self.assertEqual(ne.eps_note("Acme earnings beat"), "")

    def test_noise_headlines_are_not_news(self):
        for title in ("Acme stock trades lower as sellers maintain control", "Why Acme stock is up today",
                      "Acme price prediction for 2027", "3 stocks to buy now, including Acme"):
            self.assertIsNone(self.describe(title), title)

    def test_english_headline_shows_korean_summary_with_original_kept_for_the_expander(self):
        events = ne.headline_events([item("Morgan Stanley raises Acme price target to $373", 1, "Wire", "https://x/y")], NOW)
        self.assertEqual(events[0].text, "12-09 애널리스트 목표가 상향")
        self.assertEqual((events[0].title, events[0].source, events[0].url),
                         ("Morgan Stanley raises Acme price target to $373", "Wire", "https://x/y"))

    def test_korean_headline_is_shown_as_is(self):
        self.assertEqual(ne.headline_summary("엔비디아, 신제품 발표", "신제품·신기술 발표"), "엔비디아, 신제품 발표")
        self.assertEqual(ne.headline_summary("Nvidia unveils chip", "신제품·신기술 발표"), "신제품·신기술 발표")


class CompanyRelevanceTests(TestCase):
    def test_company_name_short_name_alias_and_ticker(self):
        keep = ne.mentions("Palantir Technologies Inc.", "PLTR")
        self.assertTrue(keep("Palantir wins Army contract"))
        self.assertTrue(keep("PLTR jumps on new deal"))
        self.assertTrue(ne.mentions("Alphabet Inc.", "GOOGL")("Google unveils new model"))
        self.assertTrue(ne.mentions("Meta Platforms, Inc.", "META")("Facebook parent plans layoffs"))
        self.assertFalse(keep("Broadcom wins Army contract"))

    def test_generic_first_word_and_short_tickers_do_not_match_loosely(self):
        self.assertFalse(ne.mentions("American Airlines Group Inc.", "AAL")("American Express raises dividend"))
        self.assertFalse(ne.mentions("Ford Motor Company", "F")("F is for fire drill"))
        self.assertFalse(ne.mentions("ServiceNow, Inc.", "NOW")("Right now investors wait"))       # ticker is case-sensitive

    def test_market_wide_headlines_are_dropped_even_when_the_company_is_named(self):
        keep = ne.mentions("NVIDIA Corporation", "NVDA")
        self.assertFalse(keep("Dow Jones Futures Fall After Nvidia 10-Q Filing, Strong Broadcom Earnings"))
        self.assertFalse(keep("Stock market today: Nvidia and Apple lead Wall Street rally"))
        self.assertTrue(keep("Nvidia raises outlook after record revenue"))

    def test_company_specific_headline_is_preferred_over_a_passing_mention(self):
        keep = ne.mentions("NVIDIA Corporation", "NVDA")
        passing = item("Chip stocks climb as investors weigh Nvidia and AMD supply deals", 1)       # newer, Nvidia not leading
        lead = item("Nvidia unveils new data center platform for customers", 3)
        events = ne.current_events({}, [], [passing, lead], [], NOW, keep=keep)
        self.assertEqual(events[0].category, "신제품·기술 발표")
        self.assertIn("Nvidia unveils", events[0].title)

    def test_issuer_feed_is_exempt_from_the_name_check(self):
        events = ne.current_events({}, [item("Introducing new platform launch")], [], [], NOW, keep=ne.mentions("Acme Corp", "ACME"))
        self.assertEqual(events[0].category, "신제품·기술 발표")
