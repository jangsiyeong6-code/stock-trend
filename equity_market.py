"""Search-time market observations and attributed publisher coverage."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import os
import re
from urllib.parse import parse_qsl, urlencode, urlsplit
from urllib.request import Request, urlopen

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf
from curl_cffi.requests.exceptions import RequestException
from yfinance.exceptions import YFException

import earnings_results
import equity_history
from equity_search import LEGAL_SUFFIX, company_key
from official_news import Coverage, EASTERN, SOURCE_ERRORS, error_detail, lookup_issuer, result_status


PRICE_COLUMNS = ["Open", "High", "Low", "Close"]
PROVIDER_ERRORS = (*SOURCE_ERRORS, RequestException, YFException)
FINNHUB = "Finnhub"
FINNHUB_NEWS = "https://finnhub.io/api/v1/company-news"
YAHOO = "Yahoo Finance"


@dataclass(frozen=True)
class Article:
    title: str
    source: str
    url: str
    published: datetime | None
    provider: str = YAHOO


def completed_daily_bars(frame, checked):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Unexpected price response")
    if frame.empty:
        return pd.DataFrame(columns=PRICE_COLUMNS, dtype=float)
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Price bar timezone unavailable")
    if "Close" not in frame:
        raise ValueError("Price close unavailable")
    bars = frame.reindex(columns=PRICE_COLUMNS).apply(pd.to_numeric, errors="coerce")
    bars = bars.where(np.isfinite(bars) & bars.gt(0))
    if "Volume" in frame:
        volume = pd.to_numeric(frame["Volume"], errors="coerce")
        bars["Volume"] = volume.where(np.isfinite(volume) & volume.ge(0))
    bars = bars.loc[index.notna() & bars["Close"].notna()].sort_index(kind="stable")

    # Yahoo daily labels are exchange-local session dates. Use the shared US
    # core session schedule to replace those labels with actual close times.
    calendar = xcals.get_calendar("XNYS")
    bars.index = pd.DatetimeIndex([
        calendar.session_close(day).tz_convert(EASTERN)
        if calendar.first_session <= day <= calendar.last_session and calendar.is_session(day)
        else pd.NaT
        for day in bars.index.tz_convert(EASTERN).normalize().tz_localize(None)
    ], tz=EASTERN)
    bars = bars.loc[bars.index <= checked]
    return bars.loc[~bars.index.duplicated(keep="last")]


def prices(symbol):
    try:
        checked = datetime.now(timezone.utc)
        frame = yf.Ticker(symbol).history(period="1y", interval="1d", auto_adjust=False,
                                          prepost=False, timeout=8, raise_errors=True)
        return completed_daily_bars(frame, checked), None
    except PROVIDER_ERRORS as exc:
        return None, type(exc).__name__


def link_key(url):
    parts = urlsplit(url)
    query = sorted((key, value) for key, value in parse_qsl(parts.query, keep_blank_values=True)
                   if not key.casefold().startswith("utm_") and key.casefold() not in {"fbclid", "gclid"})
    return parts.hostname.removeprefix("www."), parts.path.rstrip("/"), tuple(query)


def article_metadata(title, publisher, url):
    title, publisher, url = " ".join(title.split()), " ".join(publisher.split()), url.strip()
    parts = urlsplit(url)
    if (not title or not publisher or parts.scheme not in {"http", "https"}
            or not parts.hostname or parts.username is not None or any(char.isspace() for char in url)):
        raise ValueError("Incomplete article")
    return title, publisher, url


def article_time(value, checked):
    if not isinstance(value, str):
        return None
    try:
        stamp = pd.Timestamp(value)
        return stamp if stamp.tzinfo is not None and stamp <= checked else None
    except (ValueError, TypeError, OverflowError):
        return None


def parse_articles(rows, listing, checked):
    if not isinstance(rows, list):
        raise ValueError("Unexpected publisher response")
    recent, skipped = [], 0
    issuer = LEGAL_SUFFIX.sub("", company_key(listing.issuer))
    ticker = re.compile(rf"(?<![\w]){re.escape(listing.symbol)}(?![\w])")
    for row in rows:
        try:
            item = row["content"]
            title, source, url = article_metadata(item["title"], item["provider"]["displayName"],
                                                  item["canonicalUrl"]["url"])
            tags = {tag["symbol"].upper() for tag in (item.get("finance") or {}).get("stockTickers") or []}
        except SOURCE_ERRORS:
            skipped += 1
            continue
        text = f"{title} {item.get('summary') or ''}"
        # Feed tags can be wrong. Require a textual issuer or ticker match too.
        ticker_match = ticker.search(text) and (len(listing.symbol) >= 3 or listing.yahoo_symbol in tags)
        if not ticker_match and f" {issuer} " not in f" {company_key(text)} ":
            continue
        published = article_time(item.get("pubDate"), checked)
        if published is not None and published < checked - pd.Timedelta(days=14):
            continue
        recent.append(Article(title, source, url, published))
    floor = pd.Timestamp("1970-01-01", tz="UTC")
    return sorted(recent, key=lambda row: row.published if row.published is not None else floor,
                  reverse=True), skipped


def publisher_news(listing):
    try:
        rows = yf.Ticker(listing.yahoo_symbol).get_news(count=25)
    except PROVIDER_ERRORS as exc:
        return [], Coverage(YAHOO, None, "실패", type(exc).__name__)
    try:
        articles, skipped = parse_articles(rows, listing, pd.Timestamp.now(tz="UTC"))
    except SOURCE_ERRORS as exc:
        return [], Coverage(YAHOO, None, "실패", error_detail(exc))
    # yfinance can return [] for both a valid empty list and an upstream error.
    if not rows:
        return [], Coverage(YAHOO, None, "미확인", "빈 응답 · 원본 응답 상태 확인 불가")
    return articles, Coverage(YAHOO, None, result_status(articles, skipped),
                              f"관련 보도 {len(articles)}건 · 필수 항목 누락 {skipped}건")


def finnhub_time(value, checked):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    try:
        published = datetime.fromtimestamp(value, timezone.utc)
    except (ValueError, OverflowError, OSError):
        return None
    return published if published <= checked else None


def finnhub_news(symbol, *, request=urlopen, checked=None):
    token = os.getenv("STOCK_TREND_FINNHUB_API_KEY", "").strip()
    if not token or os.getenv("STOCK_TREND_FINNHUB_ENABLED") != "1":
        return [], Coverage(FINNHUB, FINNHUB_NEWS, "미설정", "로컬 사용 설정 및 API 키 필요")
    checked = checked or datetime.now(timezone.utc)
    params = urlencode({"symbol": symbol, "from": (checked - timedelta(days=14)).date().isoformat(),
                        "to": checked.date().isoformat()})
    try:
        query = Request(f"{FINNHUB_NEWS}?{params}")
        query.add_unredirected_header("X-Finnhub-Token", token)
        with request(query, timeout=5) as response:
            rows = json.load(response)
        if not isinstance(rows, list):
            raise ValueError("Unexpected company news response")
    except SOURCE_ERRORS as exc:
        return [], Coverage(FINNHUB, FINNHUB_NEWS, "실패", error_detail(exc))

    articles, skipped = [], 0
    for row in rows:
        try:
            title, publisher, url = article_metadata(row["headline"], row["source"], row["url"])
        except SOURCE_ERRORS:
            skipped += 1
            continue
        published = finnhub_time(row.get("datetime"), checked)
        if published is None or published >= checked - timedelta(days=14):
            articles.append(Article(title, publisher, url, published, FINNHUB))
    return articles, Coverage(FINNHUB, FINNHUB_NEWS, result_status(articles, skipped),
                              f"관련 보도 {len(articles)}건 · 필수 항목 누락 {skipped}건")


def unique_articles(articles, official):
    urls = {link_key(item.url) for item in official}
    titles = {company_key(item.title) for item in official}
    for article in articles:
        url, title = link_key(article.url), company_key(article.title)
        if url not in urls and title not in titles:
            yield article
            urls.add(url)
            titles.add(title)


def history(listing, checked):
    try:
        return equity_history.similar_history(listing.yahoo_symbol, checked, fetch_earnings=earnings_results.fetch_raw,
                                              etf=listing.etf)
    except Exception as exc:  # the optional history block must never break the search result
        return {"error": type(exc).__name__}


def lookup_equity(listing):
    with ThreadPoolExecutor(max_workers=4) as pool:
        history_task = pool.submit(history, listing, datetime.now(timezone.utc))
        price_task = pool.submit(prices, listing.yahoo_symbol)
        publisher_task = pool.submit(publisher_news, listing)
        official_task = pool.submit(lookup_issuer, listing.symbol, preserve_links=True)
        official, issuer_status = official_task.result()
        official = list(unique_articles(official, []))
        api_articles, api_status = ([], None) if official else finnhub_news(listing.symbol)
        articles, publisher_status = publisher_task.result()
        coverage = [issuer_status, publisher_status]
        if api_status is not None:
            coverage.insert(1, api_status)
        merged = sorted([*api_articles, *articles],
                        key=lambda item: item.published or datetime.min.replace(tzinfo=timezone.utc),
                        reverse=True)
        return (datetime.now(timezone.utc), official, coverage, price_task.result(),
                list(unique_articles(merged, official)), history_task.result())
