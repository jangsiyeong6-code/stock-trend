"""Fetch company announcements and SEC submissions without a cached fallback."""

from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
import os
import re
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET


SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ISSUER_FEEDS = {
    "NVDA": ("NVIDIA Newsroom", "https://nvidianews.nvidia.com/cats/press_release.xml"),
    "AAPL": ("Apple Newsroom", "https://www.apple.com/newsroom/rss-feed.rss"),
}
UNCLASSIFIED = "유형 미확인"
RESULTS = "실적·재무 상태"
SEC_SOURCE = "SEC EDGAR"
ATOM = "{http://www.w3.org/2005/Atom}"
_sec_lock = Lock()
_last_sec_request = 0.0


@dataclass(frozen=True)
class News:
    title: str
    source: str
    url: str
    reason: str
    published: datetime | None
    updated: datetime | None = None
    accepted: datetime | None = None


@dataclass(frozen=True)
class Coverage:
    source: str
    endpoint: str | None
    status: str
    detail: str


def normalize_ticker(value):
    ticker = value.strip().upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", ticker):
        raise ValueError("미국 종목 코드(예: NVDA, AAPL)를 입력하세요.")
    return ticker


def fetch(url):
    global _last_sec_request
    sec = urlsplit(url).hostname in {"www.sec.gov", "data.sec.gov"}
    agent = os.getenv("STOCK_TREND_SEC_USER_AGENT") or "stock-trend https://github.com/Kst0302/stock-trend"
    request = Request(url, headers={"User-Agent": agent, "Cache-Control": "no-cache"})
    if sec:
        with _sec_lock:
            sleep(max(0, 0.2 - (monotonic() - _last_sec_request)))
            _last_sec_request = monotonic()
            with urlopen(request, timeout=8) as response:
                return response.read()
    with urlopen(request, timeout=8) as response:
        return response.read()


def timestamp(value, parser, as_of):
    try:
        stamp = parser(value)
    except (ValueError, TypeError, OverflowError):
        return None
    if stamp.tzinfo is None or stamp > as_of:
        return None
    return stamp.astimezone(timezone.utc)


def issuer_reason(title):
    if re.search(r"\breports?\b.*\b(financial results|quarterly results|earnings)\b", title, re.I):
        return RESULTS
    if re.search(r"\b(acquires|to acquire|merger|acquisition)\b", title, re.I):
        return "인수·합병"
    if re.search(r"\b(partners with|collaborates? with|partnership)\b", title, re.I):
        return "협력·제휴"
    if re.search(r"\b(launches|unveils|introduces)\b", title, re.I):
        return "제품·서비스 출시"
    return UNCLASSIFIED


def issuer_news(raw, source, endpoint, as_of):
    root = ET.fromstring(raw)
    if root.tag == "rss" and root.find("channel") is not None:
        entries = [(item.findtext("title"), item.findtext("link"),
                    timestamp(item.findtext("pubDate"), parsedate_to_datetime, as_of), None)
                   for item in root.findall("channel/item")]
    elif root.tag == f"{ATOM}feed":
        entries = []
        for item in root.findall(f"{ATOM}entry"):
            link = next((link.get("href") for link in item.findall(f"{ATOM}link")
                         if link.get("rel", "alternate") == "alternate"), None)
            entries.append((item.findtext(f"{ATOM}title"), link,
                            timestamp(item.findtext(f"{ATOM}published"), datetime.fromisoformat, as_of),
                            timestamp(item.findtext(f"{ATOM}updated"), datetime.fromisoformat, as_of)))
    else:
        raise ValueError("RSS/Atom 문서 형식을 확인할 수 없습니다.")
    items = []
    for title, link, published, updated in entries:
        if not title or not link:
            continue
        url = urlsplit(link)
        if url.scheme != "https" or url.netloc != urlsplit(endpoint).netloc:
            continue
        title = " ".join(title.split())
        if title:
            items.append(News(title, source, url._replace(query="", fragment="").geturl(),
                              issuer_reason(title), published, updated))
    return items, len(entries) - len(items)


def sec_news(raw, ticker, cik, as_of):
    payload = json.loads(raw)
    if int(payload["cik"]) != cik or ticker not in payload["tickers"]:
        raise ValueError("SEC 응답의 종목 코드 또는 CIK가 일치하지 않습니다.")
    recent = payload["filings"]["recent"]
    columns = [recent[key] for key in ("form", "items", "accessionNumber", "acceptanceDateTime")]
    if any(not isinstance(column, list) for column in columns) or len({len(col) for col in columns}) != 1:
        raise ValueError("SEC 공시 열의 형식 또는 길이가 일치하지 않습니다.")
    items, skipped = [], 0
    for form, codes, accession, accepted in zip(*columns):
        if form not in {"8-K", "6-K", "10-Q", "10-K", "20-F", "40-F", "NT 10-Q", "NT 10-K"}:
            continue
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
            skipped += 1
            continue
        code_set = {code.strip() for code in codes.split(",")}
        reason = UNCLASSIFIED
        if form == "8-K" and "2.02" in code_set:
            reason = RESULTS
        elif form in {"NT 10-Q", "NT 10-K"}:
            reason = "정기보고 지연"
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.html"
        title = f"{payload['name']} · {form}" + (f" · {codes}" if codes else "")
        items.append(News(title, SEC_SOURCE, url, reason, None,
                          accepted=timestamp(accepted, datetime.fromisoformat, as_of)))
    return items, skipped


def deduplicate(items):
    newest = datetime.min.replace(tzinfo=timezone.utc)
    ordered = sorted(items, key=lambda item: item.published or item.updated or item.accepted or newest, reverse=True)
    seen_urls, seen_titles, unique = set(), set(), []
    for item in ordered:
        title_key = (item.source, item.title.casefold(), item.published or item.updated)
        if item.url in seen_urls or (item.source != SEC_SOURCE and title_key in seen_titles):
            continue
        seen_urls.add(item.url)
        seen_titles.add(title_key)
        unique.append(item)
    return unique


def error_detail(exc):
    if isinstance(exc, HTTPError):
        exc.close()
        return f"HTTP {exc.code}"
    if isinstance(exc, OSError):
        return f"연결 오류 ({type(exc).__name__})"
    return "응답 형식을 확인할 수 없습니다."


def lookup(ticker, *, request=fetch, clock=lambda: datetime.now(timezone.utc)):
    """Return only items observed in this lookup, with independent source coverage."""
    ticker = normalize_ticker(ticker)
    coverage, items = [], []
    source, endpoint = ISSUER_FEEDS.get(ticker, ("발행사 뉴스룸", None))
    errors = (OSError, ValueError, KeyError, TypeError, ET.ParseError, AttributeError)
    if endpoint is None:
        coverage.append(Coverage(source, None, "미지원", "검증된 연결이 등록된 종목: AAPL, NVDA"))
    else:
        try:
            raw = request(endpoint)
            rows, skipped = issuer_news(raw, source, endpoint, clock())
            items.extend(rows)
            detail = f"피드 항목 {len(rows)}건 · 공개 시각 미확인 {sum(row.published is None for row in rows)}건"
            coverage.append(Coverage(source, endpoint, "일부 확인" if skipped else "확인", f"{detail} · 제외 {skipped}건"))
        except errors as exc:
            coverage.append(Coverage(source, endpoint, "실패", error_detail(exc)))

    endpoint = SEC_TICKERS
    try:
        mapping = json.loads(request(endpoint))
        cik = next((int(row["cik_str"]) for row in mapping.values() if row["ticker"] == ticker), None)
        if cik is None:
            coverage.append(Coverage(SEC_SOURCE, endpoint, "종목 미확인", "SEC 종목 목록에서 일치 항목 없음"))
        else:
            endpoint = SEC_SUBMISSIONS.format(cik=cik)
            raw = request(endpoint)
            rows, skipped = sec_news(raw, ticker, cik, clock())
            items.extend(rows)
            detail = f"CIK {cik:010d} · 최근 주요 양식 {len(rows)}건 · 제외 {skipped}건 · 공개 시각 미확인"
            coverage.append(Coverage(SEC_SOURCE, endpoint, "일부 확인" if skipped else "확인", detail))
    except errors as exc:
        coverage.append(Coverage(SEC_SOURCE, endpoint, "실패", error_detail(exc)))
    return clock(), deduplicate(items), coverage
