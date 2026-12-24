from concurrent.futures import Future
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from functools import partial
from io import BytesIO
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pandas as pd
from streamlit.testing.v1 import AppTest

from equity_market import Article, finnhub_news
from equity_search import Listing
from official_news import Coverage, GOOGLE_NEWSROOM, ISSUER_FEEDS, SEC_SOURCE, lookup_filings, lookup_issuer


APP = Path(__file__).resolve().parents[1] / "app.py"
CHECKED = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
ORLY = Listing("ORLY", "O'Reilly Automotive", "Common Stock", "Nasdaq")
AMD = Listing("AMD", "Advanced Micro Devices", "Common Stock", "Nasdaq")
FIXTURE_ENV = {"STOCK_TREND_FINNHUB_ENABLED": "1", "STOCK_TREND_FINNHUB_API_KEY": "fixture-key"}
UNCONFIGURED_ENV = dict.fromkeys(FIXTURE_ENV, "")
FINNHUB_ROW = {"headline": " O'Reilly   update ", "source": " Example Wire ",
               "url": "https://example.org/story?id=4&utm_source=wire", "datetime": int(CHECKED.timestamp())}
YAHOO_ROW = Article("O'Reilly covered by another source", "Example News", "https://example.net/orly", None)
BARS = pd.DataFrame({"Open": [140.0], "High": [143.0], "Low": [139.0], "Close": [142.0]},
                    index=pd.to_datetime(["2026-12-07T16:00-05:00"]))


def search(app, symbol):
    app.text_input[0].set_value(symbol)
    return app.button[0].click().run()


def shows_latest_close(app, close="142.00"):
    # The header renders the latest close as HTML (`$` escaped so it is never read as math).
    return any('class="eq-price"' in item.value and close in item.value for item in app.markdown)


def sec_sections(app):
    return [item.label for item in app.expander if item.label.startswith("SEC 공시")]


def sec_denied(url):
    raise HTTPError(url, 403, "Forbidden", None, None)


class FinnhubTests(TestCase):
    def test_configuration_request_and_partial_response(self):
        def request(query, *, timeout):
            self.assertEqual(timeout, 5)
            self.assertNotIn("fixture-key", query.full_url)
            self.assertIn(("X-finnhub-token", "fixture-key"), query.header_items())
            self.assertEqual(parse_qs(urlsplit(query.full_url).query),
                             {"symbol": ["ORLY"], "from": ["2026-11-24"], "to": ["2026-12-08"]})
            return BytesIO(json.dumps([FINNHUB_ROW, {**FINNHUB_ROW, "headline": "Another update",
                                                     "url": "https://example.org/another", "datetime": None},
                                       {"headline": "broken"}]).encode())

        with patch.dict("os.environ", UNCONFIGURED_ENV):
            self.assertEqual(finnhub_news("ORLY", request=request)[1].status, "미설정")
        with patch.dict("os.environ", FIXTURE_ENV):
            articles, status = finnhub_news("ORLY", request=request, checked=CHECKED)
        self.assertEqual(status.status, "일부 확인")
        self.assertEqual(articles[0], Article("O'Reilly update", "Example Wire", FINNHUB_ROW["url"], CHECKED, "Finnhub"))
        self.assertIsNone(articles[1].published)

    def test_rate_limit_is_a_failure(self):
        def rate_limit(query, *, timeout):
            raise HTTPError(query.full_url, 429, "Too Many Requests", None, None)

        with patch.dict("os.environ", FIXTURE_ENV):
            rows, status = finnhub_news("ORLY", request=rate_limit, checked=CHECKED)
        self.assertEqual(rows, [])
        self.assertEqual((status.status, status.detail), ("실패", "HTTP 429"))

    def test_google_feed_is_shared_and_preserves_feed_links(self):
        url = "https://blog.google/company-news/example/?utm_source=rss"
        raw = f"""<rss><channel><item><title>Google update</title><link>{url}</link>
                  </item></channel></rss>"""
        for ticker in ("GOOG", "GOOGL"):
            with self.subTest(ticker=ticker):
                self.assertEqual(ISSUER_FEEDS[ticker], GOOGLE_NEWSROOM)
                rows, status = lookup_issuer(ticker, request=lambda _: raw, preserve_links=True)
                self.assertEqual(status.status, "확인")
                self.assertEqual(rows[0].url, url)
                self.assertIsNone(rows[0].published)


class TickerNewsAppTests(TestCase):
    def setUp(self):
        offline = patch("drop_model.fetch_prices", side_effect=RuntimeError("offline"))   # 하락 확률 카드는 네트워크 없이도 안내 문구로 끝난다
        offline.start()
        self.addCleanup(offline.stop)
        no_credit = patch("drop_model.fetch_credit", return_value=None)
        no_credit.start()
        self.addCleanup(no_credit.stop)
        import equity_search_view
        for cached in (equity_search_view.live_prices, equity_search_view.live_credit):
            cached.clear()

    def test_drop_probability_card_replaces_the_up_probability(self):
        import numpy as np
        import pandas as pd
        idx = pd.bdate_range("2025-01-01", periods=480)
        rng = np.random.default_rng(0)
        series = lambda s, v: pd.Series(100 * np.exp(np.cumsum(rng.normal(0, v, len(idx)))), index=idx)
        prices = {"AMD": series(1, 0.02), "SPY": series(2, 0.01), "^VIX": pd.Series(18 + rng.normal(0, 1, len(idx)), index=idx)}
        with (
            patch("equity_search_view.find_listings", return_value=[AMD]),
            patch("equity_search_view.SEC_WORKERS.submit", return_value=Future()),
            patch("equity_market.prices", return_value=(BARS, None)),
            patch("equity_market.history", return_value={"error": "fixture"}),
            patch("drop_model.fetch_prices", return_value=prices),
            patch("drop_model.fetch_credit", return_value=None),
        ):
            app = search(AppTest.from_file(APP).run(), "AMD")
        self.assertFalse(app.exception)
        self.assertIn("크게 떨어질 확률", [item.value for item in app.subheader])
        text = " ".join(item.value for item in app.markdown)
        self.assertIn("1주 안에 5% 넘게 떨어질 확률", text)
        self.assertIn("6개월 안에 20% 넘게 떨어질 확률", text)
        self.assertIn("전체 평균", text)
        self.assertIn("평소 한 주에", text)
        self.assertIn("신용 스프레드 자료를 받지 못해", text)
        self.assertNotIn("상승 확률", text + " ".join(item.value for item in app.subheader))
        self.assertNotIn("과거 예측 성적", [item.value for item in app.subheader])

    def test_drop_probability_card_says_when_it_cannot_be_computed(self):
        with (
            patch("equity_search_view.find_listings", return_value=[AMD]),
            patch("equity_search_view.SEC_WORKERS.submit", return_value=Future()),
            patch("equity_market.prices", return_value=(BARS, None)),
            patch("equity_market.history", return_value={"error": "fixture"}),
        ):
            app = search(AppTest.from_file(APP).run(), "AMD")
        self.assertFalse(app.exception)
        self.assertTrue(any("지금 계산할 수 없어요" in item.value for item in app.info))

    def test_amd_news_chart_and_summary_render_while_sec_is_pending_and_after_403(self):
        pending = Future()
        feed = ISSUER_FEEDS["AMD"][1]
        link = "https://ir.amd.com/news-events/press-releases/detail/1/amd-update"
        recent = format_datetime(datetime.now(timezone.utc) - timedelta(days=1))      # 고정 날짜를 쓰면 14일이 지난 뒤 이 시험이 깨진다
        fixture = f"""<rss><channel><item><title>AMD update</title><link>{link}</link>
                      <pubDate>{recent}</pubDate></item></channel></rss>"""
        mirrored = Article("AMD update", "Example News", "https://example.net/amd", CHECKED)
        with (
            patch("equity_search_view.find_listings", return_value=[AMD]),
            patch("equity_search_view.SEC_WORKERS.submit", return_value=pending),
            patch("equity_market.prices", return_value=(BARS, None)),
            patch("equity_market.history", return_value={"error": "fixture"}),
            patch("equity_market.lookup_issuer", partial(lookup_issuer, request={feed: fixture}.__getitem__)),
            patch("equity_market.publisher_news", return_value=([mirrored], Coverage("Yahoo Finance", None, "확인", ""))),
            patch("equity_market.finnhub_news") as api,
        ):
            app = search(AppTest.from_file(APP).run(), "AMD")
            self.assertFalse(app.exception)
            self.assertTrue(shows_latest_close(app))
            self.assertTrue(app.get("vega_lite_chart"))
            self.assertTrue(any("AMD update" in item.value and f"[AMD Investor Relations]({link})" in item.value
                                for item in app.markdown))
            self.assertEqual(app.dataframe[0].value["발행사 링크"].tolist(), [link])
            self.assertFalse(app.caption)
            self.assertFalse(any("[Example News]" in item.value for item in app.markdown))
            # The headline is listed once in the main view; full tables sit in closed expanders.
            self.assertEqual(sum("AMD update" in item.value for item in app.markdown), 1)
            self.assertIn("자세한 자료", [item.value for item in app.subheader])
            self.assertIn("발행사 공식 뉴스 (1건)", [item.label for item in app.expander])
            api.assert_not_called()
            pending.set_result(lookup_filings("AMD", request=sec_denied))
            app.run()
            self.assertFalse(app.exception)
            self.assertTrue(shows_latest_close(app))
            self.assertTrue(app.get("vega_lite_chart"))
            self.assertEqual(app.dataframe[0].value["발행사 링크"].tolist(), [link])
            self.assertTrue(any("SEC EDGAR · 실패 · HTTP 403" in item.value for item in app.warning))
            self.assertEqual(sec_sections(app), [])

    def test_sec_wait_expires_without_removing_available_news(self):
        pending = Future()
        with (
            patch("equity_search_view.find_listings", return_value=[ORLY]),
            patch("equity_search_view.SEC_WORKERS.submit", return_value=pending),
            patch("equity_search_view.monotonic", side_effect=[0, 17]),
            patch("equity_market.prices", return_value=(BARS, None)),
            patch("equity_market.history", return_value={"error": "fixture"}),
            patch.dict("os.environ", UNCONFIGURED_ENV),
            patch("equity_market.publisher_news", return_value=([YAHOO_ROW], Coverage("Yahoo Finance", None, "확인", ""))),
        ):
            app = search(AppTest.from_file(APP).run(), "ORLY")
        self.assertFalse(app.exception)
        self.assertTrue(pending.cancelled())
        self.assertTrue(app.get("vega_lite_chart"))
        self.assertEqual(app.dataframe[0].value["발행 매체"].tolist(), ["Example News"])
        self.assertTrue(any("SEC EDGAR · 실패 · 조회 제한 시간 초과" in item.value for item in app.warning))

    def test_orly_api_outcomes_preserve_yahoo_news_and_distinguish_sec_success(self):
        sec_data = json.dumps({"cik": 898173, "name": "O'Reilly Automotive", "tickers": ["ORLY"], "filings": {
            "recent": {"form": ["10-Q"], "items": [""], "accessionNumber": ["0000898173-26-000020"],
                       "acceptanceDateTime": ["2026-12-07T20:30:00Z"]},
        }})
        cases = [
            ("미설정", UNCONFIGURED_ENV, None, ["Yahoo Finance"]),
            ("결과 없음", FIXTURE_ENV, b"[]", ["Yahoo Finance"]),
            ("실패", FIXTURE_ENV, b'{"error": "Rate limit"}', ["Yahoo Finance"]),
            ("일부 확인", FIXTURE_ENV, json.dumps([FINNHUB_ROW, {}]).encode(), ["Finnhub", "Yahoo Finance"]),
        ]
        for expected, env, body, providers in cases:
            with self.subTest(expected=expected):
                pending = Future()
                # Supply a verified ticker mapping fixture before serving the submissions resource.
                def sec_request(url):
                    if url.endswith("company_tickers.json"):
                        return b'{"0":{"ticker":"ORLY","cik_str":898173}}'
                    return sec_data

                pending.set_result(lookup_filings("ORLY", request=sec_request))
                def api_request(*args, **kwargs):
                    self.assertIsNotNone(body)
                    return BytesIO(body)

                with (
                    patch.dict("os.environ", env),
                    patch("equity_search_view.find_listings", return_value=[ORLY]),
                    patch("equity_search_view.SEC_WORKERS.submit", return_value=pending),
                    patch("equity_market.prices", return_value=(BARS, None)),
                    patch("equity_market.history", return_value={"error": "fixture"}),
                    patch("equity_market.finnhub_news", partial(finnhub_news, request=api_request, checked=CHECKED)),
                    patch("equity_market.publisher_news", return_value=([YAHOO_ROW], Coverage("Yahoo Finance", None, "확인", ""))),
                ):
                    app = search(AppTest.from_file(APP).run(), "ORLY")
                self.assertFalse(app.exception)
                self.assertTrue(shows_latest_close(app))
                self.assertFalse(app.caption)
                self.assertEqual(any(f"Finnhub · {expected}" in item.value for item in app.warning),
                                 expected in {"실패", "일부 확인"})
                self.assertEqual(app.dataframe[0].value["제공 경로"].tolist(), providers)
                self.assertEqual(sec_sections(app), ["SEC 공시 (1건)"])
                self.assertIn("SEC EDGAR", app.dataframe[1].value["출처"].tolist())
                self.assertFalse(any("SEC EDGAR" in item.value for item in app.markdown))
