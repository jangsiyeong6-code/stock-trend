"""Search-time market observations and attributed publisher coverage."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timezone
import re
from urllib.parse import urlsplit

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf
from curl_cffi.requests.exceptions import RequestException
from yfinance.exceptions import YFException

from equity_search import LEGAL_SUFFIX, company_key
from official_news import EASTERN, SOURCE_ERRORS, lookup


PRICE_INTERVAL = "30m"
BAR_LENGTH = pd.Timedelta(minutes=30)
PROVIDER_ERRORS = (*SOURCE_ERRORS, RequestException, YFException)


@dataclass(frozen=True)
class Article:
    title: str
    source: str
    url: str
    published: pd.Timestamp | None

    @property
    def syndicated(self):
        host, _ = link_key(self.url)
        return host.endswith(".yahoo.com") and not self.source.casefold().startswith("yahoo")


def completed_closes(frame, checked):
    if not isinstance(frame, pd.DataFrame):
        raise ValueError("Unexpected price response")
    if frame.empty:
        return pd.Series(dtype=float)
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is None:
        raise ValueError("Price bar timezone unavailable")
    close = pd.to_numeric(frame["Close"], errors="coerce")
    valid = np.isfinite(close) & (close > 0) & index.notna() & (index <= checked)
    close = close[valid].sort_index(kind="stable")
    close = close[~close.index.duplicated(keep="last")]
    if close.empty:
        return close

    # US core sessions share the NYSE schedule, including early closes. Yahoo
    # labels intraday rows by bar start. A bar's end bounds its last trade.
    calendar = xcals.get_calendar("XNYS")
    closes = {}
    for start, value in close.tz_convert(EASTERN).items():
        day = pd.Timestamp(start.date())
        if not calendar.is_session(day):
            continue
        opened, closed = calendar.session_open(day), calendar.session_close(day)
        end = min(start + BAR_LENGTH, closed)
        if opened <= start < closed and end <= checked:
            closes[end.tz_convert(EASTERN)] = value
    return pd.Series(closes, dtype=float, name="USD").sort_index()


def prices(symbol):
    try:
        frame = yf.Ticker(symbol).history(period="5d", interval=PRICE_INTERVAL, auto_adjust=False,
                                          prepost=False, timeout=8, raise_errors=True)
        return completed_closes(frame, datetime.now(timezone.utc)), None
    except PROVIDER_ERRORS as exc:
        return None, type(exc).__name__


def link_key(url):
    parts = urlsplit(url)
    return (parts.hostname.removeprefix("www."), parts.path.rstrip("/"))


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
            title = item["title"].strip()
            source = item["provider"]["displayName"].strip()
            url = item["canonicalUrl"]["url"].strip()
            parts = urlsplit(url)
            if not title or not source or parts.scheme not in {"http", "https"} or not parts.hostname:
                raise ValueError("Incomplete article")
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
        return (*parse_articles(rows, listing, pd.Timestamp.now(tz="UTC")), None)
    except PROVIDER_ERRORS as exc:
        return [], 0, type(exc).__name__


def unique_articles(articles, official):
    urls = {link_key(item.url) for item in official}
    titles = {company_key(item.title) for item in official}
    for article in articles:
        url, title = link_key(article.url), company_key(article.title)
        if url not in urls and title not in titles:
            yield article
            urls.add(url)
            titles.add(title)


def lookup_equity(listing):
    with ThreadPoolExecutor(max_workers=3) as pool:
        price_task = pool.submit(prices, listing.yahoo_symbol)
        publisher_task = pool.submit(publisher_news, listing)
        official_task = pool.submit(lookup, listing.symbol)
        checked, official, coverage = official_task.result()
        articles, skipped, news_error = publisher_task.result()
        return (checked, official, coverage, price_task.result(),
                list(unique_articles(articles, official)), skipped, news_error)
