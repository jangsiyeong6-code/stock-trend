from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from equity_brief import search_briefs, situation_brief
from equity_market import Article, completed_daily_bars, parse_articles, unique_articles
from equity_search import Listing, ListingUnavailable, NASDAQ, OTHER, find_listings, google_links
from official_news import Coverage, News


NASDAQ_ROWS = b"""Symbol|Security Name|ETF|Test Issue|NextShares
GOOG|Alphabet Inc. - Class C Capital Stock|N|N|N
GOOGL|Alphabet Inc. - Class A Common Stock|N|N|N
EXET|Example Trust - Common Stock|Y|N|N
QQQ|Invesco QQQ Trust, Series 1|Y|N|N
TQQQ|ProShares UltraPro QQQ|Y|N|N
NXS|Example NextShares Fund|Y|N|Y
TSTE|Example Test ETF|Y|Y|N
QQQX|Example Qqq Income ETF|Y|N|N
QQQC|Qqq Holdings Corp - Common Stock|N|N|N
TEST|Example Test - Common Stock|N|Y|N
EXW|Example Stock - Warrants to purchase Common Stock|N|N|N
File Creation Time: 1208202610||||
"""
OTHER_ROWS = b"""ACT Symbol|Security Name|Exchange|ETF|Test Issue
BRK.B|Berkshire Hathaway Inc. New Common Stock|N|N|N
SPY|SPDR S&P 500 ETF Trust|P|Y|N
XLK|Technology Select Sector SPDR Fund|P|Y|N
File Creation Time: 1208202610||||
"""
CHECKED = pd.Timestamp("2026-12-08T18:00Z")


class EquitySearchTests(TestCase):
    def test_verified_symbols_and_ambiguous_issuers(self):
        def request(url):
            return {NASDAQ: NASDAQ_ROWS, OTHER: OTHER_ROWS}[url]

        self.assertEqual([row.symbol for row in find_listings("Alphabet", request=request)], ["GOOG", "GOOGL"])
        self.assertEqual(find_listings("googl", request=request)[0].issuer, "Alphabet Inc.")
        self.assertEqual(find_listings("BRK-B", request=request)[0].yahoo_symbol, "BRK-B")
        for query in ("MISSING", "TEST", "EXW", "NXS", "TSTE"):
            self.assertEqual(find_listings(query, request=request), [])

    def test_etfs_are_found_and_ranked_after_stocks(self):
        def request(url):
            return {NASDAQ: NASDAQ_ROWS, OTHER: OTHER_ROWS}[url]

        for ticker in ("SPY", "QQQ", "XLK", "TQQQ"):
            listing, = find_listings(ticker.lower(), request=request)
            self.assertTrue(listing.etf)
            self.assertEqual(listing.symbol, ticker)
        self.assertEqual(find_listings("SPDR S&P 500 ETF Trust", request=request)[0].symbol, "SPY")
        self.assertEqual(find_listings("sector spdr", request=request)[0].symbol, "XLK")
        mixed = find_listings("qqq", request=request)  # exact ticker wins outright
        self.assertEqual([row.symbol for row in mixed], ["QQQ"])
        mixed = find_listings("Qqq", request=lambda url: {NASDAQ: NASDAQ_ROWS.replace(b"QQQ|Invesco", b"QQQZ|Invesco"),
                                                          OTHER: OTHER_ROWS}[url])
        self.assertEqual([row.etf for row in mixed], [False, True, True, True])
        self.assertEqual(mixed[0].symbol, "QQQC")

    def test_partial_failure_and_known_alias(self):
        def request(url):
            return OTHER_ROWS if url == OTHER else b"truncated"

        with self.assertRaises(ListingUnavailable):
            find_listings("Alphabet", request=request)
        self.assertEqual(find_listings("BRK.B", request=request)[0].symbol, "BRK.B")
        listing, = find_listings("마이크로소프트", request=request)
        self.assertEqual(listing.symbol, "MSFT")
        self.assertFalse(listing.current_directory)

    def test_daily_price_uses_regular_and_early_closes_and_skips_holidays(self):
        index = pd.DatetimeIndex(["2026-11-25", "2026-11-26", "2026-11-27",
                                  "2026-11-27", "2026-11-28", "2026-11-30"], tz="America/New_York")
        frame = pd.DataFrame({"Open": [8, 8, 10, 11, 8, 13], "High": [10, 10, 13, 14, 10, 15],
                              "Low": [7, 7, 9, 10, 7, 12], "Close": [9, 99, 11, 12, 99, 14]}, index=index)
        before_early_close = completed_daily_bars(frame, pd.Timestamp("2026-11-27T17:59:59Z"))
        self.assertEqual(before_early_close["Close"].tolist(), [9])
        self.assertEqual(before_early_close.index[0].isoformat(), "2026-11-25T16:00:00-05:00")
        at_early_close = completed_daily_bars(frame, pd.Timestamp("2026-11-27T18:00Z"))
        self.assertEqual(at_early_close.iloc[-1].tolist(), [11, 14, 10, 12])
        self.assertEqual(at_early_close.index[-1].isoformat(), "2026-11-27T13:00:00-05:00")
        self.assertEqual(len(completed_daily_bars(frame, pd.Timestamp("2026-11-30T20:59:59Z"))), 2)
        self.assertEqual(len(completed_daily_bars(frame, pd.Timestamp("2026-11-30T21:00Z"))), 3)
        self.assertTrue(completed_daily_bars(pd.DataFrame(), CHECKED).empty)
        with self.assertRaises(ValueError):
            completed_daily_bars(frame.tz_localize(None), CHECKED)

    def test_daily_price_keeps_valid_close_with_missing_ohlc_and_uses_dst(self):
        index = pd.DatetimeIndex(["2026-07-06", "2026-07-07"], tz="America/New_York")
        frame = pd.DataFrame({"Close": [12, float("inf")]}, index=index)
        bars = completed_daily_bars(frame, pd.Timestamp("2026-07-07T21:00Z"))
        self.assertEqual(bars["Close"].tolist(), [12])
        self.assertTrue(bars["Open"].isna().all())
        self.assertEqual(bars.index[0].isoformat(), "2026-07-06T16:00:00-04:00")

    def test_news_relevance_and_deduplication_keep_original_metadata(self):
        listing = Listing("GOOG", "Alphabet Inc.", "Capital Stock", "Nasdaq")

        def item(title, url, *, tags=(), stamp="2026-12-08T17:30:00Z"):
            return {"content": {
                "title": title, "pubDate": stamp, "canonicalUrl": {"url": url},
                "provider": {"displayName": "Publisher"},
                "finance": {"stockTickers": [{"symbol": symbol} for symbol in tags]},
            }}

        rows = [
            item("Alphabet makes announcement", "https://example.org/one"),
            item("Alphabet makes announcement", "https://example.net/mirror", tags=("GOOG",)),
            item("Unrelated market story", "https://example.org/unrelated", tags=("GOOG",)),
            item("Another GOOG update", "https://example.org/two", tags=("GOOG",), stamp="2026-12-08"),
            {},
        ]
        articles, skipped = parse_articles(rows, listing, CHECKED)
        self.assertEqual(skipped, 1)
        first, second = unique_articles(articles, [])
        self.assertEqual(first.url, "https://example.org/one")
        self.assertEqual(first.source, "Publisher")
        self.assertEqual(first.published, datetime(2026, 12, 8, 17, 30, tzinfo=timezone.utc))
        self.assertIsNone(second.published)

    def test_situation_brief_leads_with_dated_event_and_attributes_viewpoint(self):
        day = CHECKED - timedelta(days=1)
        link = "https://example.org/official"
        issuer = News("Acme launches Project Orion AI", "Acme newsroom", link, "", day)
        duplicate = News("Introducing Project Orion AI", "Acme newsroom", "https://example.org/mirror", "", day)
        older = News("Acme reports 2026 financial results", "Acme newsroom", link, "", CHECKED - timedelta(days=15))
        viewpoint = Article("Is Acme stock underperforming the S&P 500?", "Example News",
                            "https://example.org/analysis", CHECKED)
        recommendation = Article("Why investors should buy Acme now", "Example News", link, CHECKED)
        unknown = Article("Acme up 12% since last earnings report", "Example News", link, None)
        first, second = situation_brief([older, issuer, duplicate], [viewpoint, recommendation, unknown], CHECKED)
        self.assertEqual((first.kind, first.url, first.day), ("회사 발표", link, "2026-12-07"))
        self.assertIn("Project Orion AI", first.text)
        self.assertEqual((second.kind, second.source, second.url), ("보도 관점", "Example News", viewpoint.url))
        self.assertIn("대비 성과를 비교", second.text)
        self.assertEqual(situation_brief([older], [unknown], CHECKED), [])

    def test_current_news_takes_recent_events_without_repeating_them_in_summary(self):
        recent = News("Acme launches Project Orion AI", "Acme newsroom", "https://example.org/orion", "",
                      CHECKED - timedelta(days=1))
        week_old = News("Acme reports 2026 financial results", "Acme newsroom", "https://example.org/results", "",
                        CHECKED - timedelta(days=10))
        reported = Article("Acme up 12% since last earnings report", "Example News",
                           "https://example.org/report", CHECKED - timedelta(days=2))
        viewpoint = Article("Is Acme stock underperforming the S&P 500?", "Example News",
                            "https://example.org/analysis", CHECKED)
        current, summary = search_briefs([recent, week_old], [reported, viewpoint], CHECKED)
        self.assertEqual([item.url for item in current], [recent.url, reported.url])
        self.assertEqual([item.kind for item in current], ["회사 발표", "보도"])
        summary_urls = {item.url for item in summary}
        self.assertFalse(summary_urls & {recent.url, reported.url})
        self.assertIn(week_old.url, summary_urls)
        self.assertIn(viewpoint.url, summary_urls)

        current, summary = search_briefs([week_old], [viewpoint], CHECKED)
        self.assertEqual(current, [])
        self.assertEqual(search_briefs([], [], CHECKED), ([], []))

    def test_daily_chart_uses_contiguous_sessions_and_tight_price_bounds(self):
        from equity_search_view import daily_chart

        index = pd.DatetimeIndex(["2026-12-03 16:00", "2026-12-04 16:00", "2026-12-07 16:00"],
                                 tz="America/New_York")
        bars = pd.DataFrame({"Open": [100, 102, float("nan")], "High": [104, 105, float("nan")],
                             "Low": [99, 101, float("nan")], "Close": [103, 101, 102],
                             "Volume": [1_000, 2_000, float("nan")]}, index=index)
        spec = daily_chart(bars).to_dict()
        # One layered view (not a stacked concat) so the chart fits narrow containers.
        self.assertNotIn("vconcat", spec)
        self.assertEqual(spec["resolve"]["scale"]["y"], "independent")
        volume, wick = spec["layer"][:2]
        x = wick["encoding"]["x"]
        self.assertEqual(x["scale"]["domain"], ["2026-12-03", "2026-12-04", "2026-12-07"])
        self.assertEqual(x["type"], "ordinal")
        self.assertEqual(volume["encoding"]["y"]["field"], "Volume")
        self.assertEqual(volume["encoding"]["y"]["scale"]["domain"], [0, 10_000])
        low, high = wick["encoding"]["y"]["scale"]["domain"]
        self.assertTrue(85 < low < 99 and 105 < high < 110)
        titles = [tip["title"] for tip in spec["layer"][-1]["encoding"]["tooltip"]]
        self.assertEqual(titles, ["거래일 (미 동부)", "시가", "고가", "저가", "종가", "거래량 (주)"])

        close_only = bars[["Close"]].reindex(columns=["Open", "High", "Low", "Close"])
        spec = daily_chart(close_only).to_dict()
        self.assertNotIn("resolve", spec)
        low, high = spec["layer"][0]["encoding"]["y"]["scale"]["domain"]
        self.assertTrue(100 < low < 101 and 103 < high < 104)

    @patch("equity_search_view.find_listings", side_effect=ListingUnavailable("종목 목록 조회에 실패했습니다."))
    def test_outage_stays_distinct_in_ui(self, directory):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(Path(__file__).resolve().parents[1] / "app.py").run()
        self.assertFalse(app.header)
        self.assertFalse(app.error)
        app.text_input[0].set_value("ORLY")
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.header)
        self.assertEqual(app.error[0].value, "종목 목록 조회에 실패했습니다.")


class ChartRangeTests(TestCase):
    def bars(self):
        index = pd.bdate_range("2025-12-01", "2026-12-04")
        return pd.DataFrame({"Close": range(len(index))}, index=index)

    def test_default_is_three_months_and_options_nest(self):
        import equity_search_view as view
        bars = self.bars()
        self.assertEqual(view.DEFAULT_CHART_RANGE, "3개월")
        sizes = [len(view.slice_range(bars, label)) for label in view.CHART_RANGES]
        self.assertEqual(sizes, sorted(sizes))
        self.assertEqual(len(set(sizes)), 4)
        default = view.slice_range(bars)
        self.assertEqual(default.index[-1], bars.index[-1])
        self.assertGreater(default.index[0], pd.Timestamp("2026-09-04"))
        self.assertLessEqual(default.index[0], pd.Timestamp("2026-09-08"))
        self.assertEqual(view.slice_range(bars, "1년").index[0], pd.Timestamp("2025-12-05"))
        self.assertEqual(len(view.slice_range(bars, "bogus")), len(default))
        self.assertTrue(view.slice_range(bars.iloc[0:0]).empty)


class EtfHistoryTests(TestCase):
    @staticmethod
    def prices(symbols):
        index = pd.bdate_range("2025-01-01", "2026-12-04")
        cols = pd.MultiIndex.from_product([["Open", "Close", "Volume"], symbols])
        frame = pd.DataFrame(index=index, columns=cols, dtype=float)
        for i, symbol in enumerate(symbols):
            week = pd.Series(index.to_period("W-SAT").start_time.factorize()[0], index=index)
            wave = (100 + i) * (1.05 ** (week % 2)).to_numpy()
            frame[("Close", symbol)] = wave
            frame[("Open", symbol)] = wave
            frame[("Volume", symbol)] = 1e6
        return frame

    def run_history(self, symbol):
        import equity_history

        def download(start, tickers=None, end=None):
            return self.prices(list(dict.fromkeys([*tickers, "SPY"])))

        def no_profile(_):
            raise AssertionError("ETFs must not fetch a stock profile")

        return equity_history.similar_history(symbol, pd.Timestamp("2026-12-06T00:00Z"), download=download,
                                              fetch=no_profile, profiles={}, earnings={}, weekly={}, etf=True)

    def test_etf_page_path_uses_same_ticker_cases_only(self):
        for symbol in ("SPY", "QQQ", "XLK", "TQQQ"):
            result = self.run_history(symbol)
            self.assertNotIn("error", result, symbol)
            self.assertTrue(result["etf"])
            self.assertEqual(result["vs_spy"], symbol != "SPY")
            self.assertTrue(result["cases"], symbol)
            self.assertTrue(all(c["tier"] == 1 and c["symbol"] == symbol for c in result["cases"]))
            self.assertIsNone(result["profile"].size)

    def test_spy_uses_plain_direction(self):
        cases = self.run_history("SPY")["cases"]
        self.assertTrue(cases)
        for case in cases:
            self.assertEqual(case["next_excess"], case["next_ret"])

    def test_etf_without_data_degrades_to_error_dict(self):
        import equity_history

        def empty(start, tickers=None, end=None):
            return self.prices(["SPY"]).reindex(columns=pd.MultiIndex.from_product(
                [["Open", "Close", "Volume"], ["SPY", "ZZZZ"]]))

        result = equity_history.similar_history("ZZZZ", pd.Timestamp("2026-12-06T00:00Z"), download=empty,
                                                profiles={}, earnings={}, weekly={}, etf=True)
        self.assertIn("error", result)

    def test_etf_ui_has_no_size_class_and_notes_spy_basis(self):
        from streamlit.testing.v1 import AppTest
        import equity_search_view

        for symbol in ("QQQ", "SPY"):
            history = self.run_history(symbol)
            listing = Listing(symbol, symbol + " Fund", symbol + " Fund", "NYSE Arca", etf=True)
            bars = pd.DataFrame({"Open": [1.0] * 6, "High": [1.0] * 6, "Low": [1.0] * 6, "Close": [1.0] * 6,
                                 "Volume": [1.0] * 6}, index=pd.date_range("2026-11-30", periods=6, tz="America/New_York"))
            result = (CHECKED, [], [], (bars, None), [], history)

            def script():
                import equity_search_view as view
                import streamlit as st
                view.show_equity(*st.session_state.args)

            app = AppTest.from_function(script)
            app.session_state["args"] = (listing, result)
            app.session_state["equity_sec_result"] = ([], Coverage("SEC EDGAR", None, "종목 미확인", "일치 항목 없음"))
            app.run()
            self.assertFalse(app.exception, app.exception)
            text = " ".join(str(el.value) for el in [*app.markdown, *app.caption])
            self.assertIn("ETF", text)
            self.assertNotIn("소형", text.replace("소형 $2B", ""))
            self.assertIn("SPY 자체" if symbol == "SPY" else "SPY보다 높았", text)


class SearchResultLayoutTests(TestCase):
    def test_main_news_lists_each_story_once_and_caps_at_five(self):
        from equity_search_view import main_news

        official = [News(f"Acme update {i}", "Acme IR", f"https://acme.example/{i}", "기타",
                         CHECKED - timedelta(hours=i)) for i in range(4)]
        mirrored = Article("Acme update 0", "Example News", "https://example.net/acme-0", CHECKED)
        other = [Article(f"Acme coverage {i}", "Example News", f"https://example.net/{i}", CHECKED - timedelta(days=i))
                 for i in range(4)]
        old = Article("Old story", "Example News", "https://example.net/old", CHECKED - timedelta(days=30))
        current, brief = search_briefs(official, [mirrored, *other, old], CHECKED)
        items = main_news(current, brief, official, [mirrored, *other, old], CHECKED)
        urls = [item.url for item in items]
        self.assertEqual(len(items), 5)
        self.assertEqual(len(set(urls)), 5)
        self.assertNotIn(mirrored.url, urls)
        self.assertNotIn(old.url, urls)

    def test_case_table_keeps_numbers_numeric_and_colours_signs(self):
        from equity_search_view import cases_table
        import ui_style

        case = {"tier": 1, "symbol": "ACME", "week": pd.Timestamp("2026-11-01"), "move": 0.05,
                "next_ret": -0.02, "next_excess": -0.01, "month_ret": float("nan"), "month_excess": float("nan")}
        styled = cases_table([case], vs_spy=True)
        frame = styled.data
        self.assertEqual(list(frame.columns), ["주 시작일", "종목", "그 주 (%)", "이후 1주 (%p)", "이후 1개월 (%p)", "구분"])
        self.assertAlmostEqual(frame["이후 1주 (%p)"].iloc[0], -1.0)
        rendered = styled.to_html()
        self.assertIn(ui_style.UP, rendered)
        self.assertIn(ui_style.DOWN, rendered)
        self.assertIn("진행 중", rendered)


class GoogleLinksTests(TestCase):
    def test_known_exchange(self):
        self.assertEqual(google_links(Listing("GOOG", "Alphabet Inc.", "x", "Nasdaq")),
                         ("https://www.google.com/search?q=GOOG+stock&tbm=nws",
                          "https://www.google.com/finance/quote/GOOG:NASDAQ"))
        self.assertTrue(google_links(Listing("SPY", "SPDR", "x", "NYSE Arca", etf=True))[1].endswith("SPY:NYSEARCA"))

    def test_unknown_exchange_falls_back_and_symbol_is_encoded(self):
        news, finance = google_links(Listing("A&B", "X", "x", "Cboe BZX"))
        self.assertEqual(news, "https://www.google.com/search?q=A%26B+stock&tbm=nws")
        self.assertEqual(finance, "https://www.google.com/finance?q=A%26B")
