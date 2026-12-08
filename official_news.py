"""Fetch company announcements and SEC submissions without a cached fallback."""

from dataclasses import dataclass, replace
from datetime import date, datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from http.client import HTTPException
import json
import os
import re
from threading import Lock
from time import monotonic, sleep
from urllib.error import HTTPError
from urllib.parse import urljoin, urlsplit
from urllib.request import Request, urlopen
from xml.etree import ElementTree as ET
from zoneinfo import ZoneInfo

from bs4 import BeautifulSoup


SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
AMD_ARCHIVE = "https://ir.amd.com/news-events/press-releases"
MICROSOFT_PRESS_FEED = "https://news.microsoft.com/source/tag/press-releases/feed/"
GOOGLE_NEWSROOM = ("Google · The Keyword", "https://blog.google/rss/")
SEC_ACCESS = "https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data"
SEC_INDEX = "https://www.sec.gov/Archives/edgar/daily-index/{year}/QTR{quarter}/master.{day:%Y%m%d}.idx"
# Verified EDGAR identities keep the separately requested index independent of the live map.
ARCHIVE_CIKS = {"AAPL": 320193, "AMD": 2488, "MSFT": 789019, "NVDA": 1045810, "TSLA": 1318605}
ISSUER_FEEDS = {
    "AMD": ("AMD Investor Relations", f"{AMD_ARCHIVE}/rss"),
    "MSFT": ("Microsoft Source · Press releases", MICROSOFT_PRESS_FEED),
    "NVDA": ("NVIDIA Newsroom", "https://nvidianews.nvidia.com/cats/press_release.xml"),
    "AAPL": ("Apple Newsroom", "https://www.apple.com/newsroom/rss-feed.rss"),
    "GOOG": GOOGLE_NEWSROOM,
    "GOOGL": GOOGLE_NEWSROOM,
}
ISSUER_ARCHIVES = {
    "AAPL": "https://www.apple.com/newsroom/archive/{year}/?page={page}",
    "AMD": AMD_ARCHIVE + "?year={year}&page={page}",
    "NVDA": "https://nvidianews.nvidia.com/news?c=21926&year={year}&page={page}",
}
UNCLASSIFIED = "유형 미확인"
RESULTS = "실적·재무 상태"
SEC_SOURCE = "SEC EDGAR"
PERIODIC_FORMS = {"10-Q", "10-K", "20-F", "40-F"}
NEWS_FORMS = PERIODIC_FORMS | {"8-K", "6-K", "NT 10-Q", "NT 10-K"}
SOURCE_ERRORS = (OSError, HTTPException, ValueError, KeyError, TypeError, ET.ParseError, AttributeError)
EASTERN = ZoneInfo("America/New_York")
ATOM = "{http://www.w3.org/2005/Atom}"
_sec_lock = Lock()
_last_sec_request = 0.0
_microsoft_lock = Lock()
_last_microsoft_request = 0.0


@dataclass(frozen=True)
class News:
    title: str
    source: str
    url: str
    reason: str
    published: datetime | None
    updated: datetime | None = None
    accepted: datetime | None = None
    evidence_url: str | None = None
    public_index_date: date | None = None
    public_by: datetime | None = None
    issuer_date: date | None = None

    @property
    def public_window(self):
        if self.published:
            return self.published, self.published
        if self.issuer_date:
            day = datetime.combine(self.issuer_date, time.min, timezone.utc)
            # A date without a zone can represent any civil timezone (UTC+14 to UTC-12).
            return day - timedelta(hours=14), day + timedelta(hours=36)
        if self.public_index_date and self.public_by:
            start = datetime.combine(self.public_index_date, time.min, EASTERN)
            if self.public_by >= start:
                return start, self.public_by
        return None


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


def fetch(url, *, with_last_modified=False):
    global _last_sec_request, _last_microsoft_request
    sec = urlsplit(url).hostname in {"www.sec.gov", "data.sec.gov"}
    agent = os.getenv("STOCK_TREND_SEC_USER_AGENT") or "stock-trend https://github.com/Kst0302/stock-trend"
    request = Request(url, headers={"User-Agent": agent, "Cache-Control": "no-cache"})
    if sec:
        with _sec_lock:
            sleep(max(0, 0.2 - (monotonic() - _last_sec_request)))
            _last_sec_request = monotonic()
            with urlopen(request, timeout=8) as response:
                raw = response.read()
                if with_last_modified:
                    return raw, response.headers.get("Last-Modified")
                return raw
    if url == MICROSOFT_PRESS_FEED:
        # The Microsoft newsroom publishes a 10-second crawl delay in robots.txt.
        with _microsoft_lock:
            sleep(max(0, 10 - (monotonic() - _last_microsoft_request)))
            _last_microsoft_request = monotonic()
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
    results = re.search(r"\b(reports?|announces)\b.*\b(financial results|quarter(?:ly)? results|earnings)\b", title, re.I)
    if results and not re.search(r"\b(conference call|webcast|to report|to announce)\b", title, re.I):
        return RESULTS
    if re.search(r"\b(acquires|to acquire|merger|acquisition)\b", title, re.I):
        return "인수·합병"
    if re.search(r"\b(partners with|collaborates? with|partnership)\b", title, re.I):
        return "협력·제휴"
    if re.search(r"\b(launches|unveils|introduces)\b", title, re.I):
        return "제품·서비스 출시"
    return UNCLASSIFIED


def issuer_news(raw, source, endpoint, as_of, *, preserve_links=False):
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
        link = link.strip()
        try:
            url = urlsplit(link)
        except ValueError:
            continue
        if url.scheme != "https" or url.netloc != urlsplit(endpoint).netloc or any(char.isspace() for char in link):
            continue
        title = " ".join(title.split())
        if title:
            items.append(News(title, source, link if preserve_links else url._replace(query="", fragment="").geturl(),
                              issuer_reason(title), published, updated, evidence_url=endpoint))
    return items, len(entries) - len(items)


def sec_reason(form, codes=""):
    if form == "8-K" and "2.02" in {code.strip() for code in codes.split(",")}:
        return RESULTS
    if form in PERIODIC_FORMS:
        return "정기 재무보고"
    if form in {"NT 10-Q", "NT 10-K"}:
        return "정기보고 지연"
    return UNCLASSIFIED


def filing_url(cik, accession):
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{accession}-index.html"


def sec_news(raw, ticker, cik, as_of):
    payload = json.loads(raw)
    if int(payload["cik"]) != cik or ticker.replace("-", ".") not in {
        value.replace("-", ".") for value in payload["tickers"]
    }:
        raise ValueError("SEC 응답의 종목 코드 또는 CIK가 일치하지 않습니다.")
    recent = payload["filings"]["recent"]
    columns = [recent[key] for key in ("form", "items", "accessionNumber", "acceptanceDateTime")]
    if any(not isinstance(column, list) for column in columns) or len({len(col) for col in columns}) != 1:
        raise ValueError("SEC 공시 열의 형식 또는 길이가 일치하지 않습니다.")
    items, skipped = [], 0
    for form, codes, accession, accepted in zip(*columns):
        if not isinstance(form, str):
            skipped += 1
            continue
        if form not in NEWS_FORMS:
            continue
        if not isinstance(codes, str) or not isinstance(accession, str) or not re.fullmatch(
            r"\d{10}-\d{2}-\d{6}", accession
        ):
            skipped += 1
            continue
        url = filing_url(cik, accession)
        title = f"{payload['name']} · {form}" + (f" · {codes}" if codes else "")
        items.append(News(title, SEC_SOURCE, url, sec_reason(form, codes), None,
                          accepted=timestamp(accepted, datetime.fromisoformat, as_of)))
    return items, skipped


def deduplicate(items):
    newest = datetime.min.replace(tzinfo=timezone.utc)
    # Retain public evidence when the submissions feed has the same accession.
    preferred = sorted(items, key=lambda item: (item.published is not None, item.public_window is not None),
                       reverse=True)
    by_url, seen_titles = {}, set()
    for item in preferred:
        title_key = (item.source, item.title.casefold(), item.published or item.updated)
        if item.url in by_url:
            kept = by_url[item.url]
            by_url[item.url] = replace(kept, updated=kept.updated or item.updated,
                                      accepted=kept.accepted or item.accepted)
            continue
        if item.source != SEC_SOURCE and title_key in seen_titles:
            continue
        by_url[item.url] = item
        seen_titles.add(title_key)
    return sorted(by_url.values(), key=lambda item: (item.public_window[0] if item.public_window else
                                                     item.updated or item.accepted or newest), reverse=True)


def error_detail(exc):
    if isinstance(exc, HTTPError):
        exc.close()
        return f"HTTP {exc.code}"
    if isinstance(exc, (OSError, HTTPException)):
        return f"연결 오류 ({type(exc).__name__})"
    return "응답 형식을 확인할 수 없습니다."


def amd_archive_news(raw, endpoint, year, as_of):
    document = BeautifulSoup(raw, "html.parser")
    articles = document.select("article.media")
    if not articles:
        raise ValueError("AMD archive entries missing")
    items = []
    for article in articles:
        link = article.select_one(".media-heading a[href]")
        public_time = article.select_one("time[datetime]")
        if not link or not public_time:
            continue
        url = link["href"]
        if not url.startswith(f"{AMD_ARCHIVE}/detail/"):
            continue
        stamp = public_time["datetime"]
        zone = public_time.get_text(strip=True).rsplit(" ", 1)[-1]
        offset = {"EST": "-05:00", "EDT": "-04:00"}.get(zone)
        published = timestamp(stamp + offset, datetime.fromisoformat, as_of) if offset else None
        if published is None or published.astimezone(EASTERN).year != year:
            continue
        title = link.get_text(" ", strip=True)
        if title:
            items.append(News(title, ISSUER_FEEDS["AMD"][0], url, issuer_reason(title), published,
                              evidence_url=endpoint))
    return items, len(articles) - len(items)


def dated_issuer_archive(raw, ticker, endpoint, year, as_of):
    document = BeautifulSoup(raw, "html.parser")
    if ticker == "AAPL":
        links = document.select("a.result__item[href][aria-label]")
        entries = []
        for link in links:
            parts = link["aria-label"].split(" - ", 2)
            if len(parts) == 3:
                entries.append((link["href"], parts[0], parts[2]))
    else:
        cards = document.select(".index-item-wrapper")
        entries = []
        for card in cards:
            link = card.select_one(".index-item-text-title a[href]")
            day = card.select_one(".index-item-text-info-date")
            if link and day:
                entries.append((link["href"], day.get_text(strip=True), link.get_text(" ", strip=True)))
    if not entries:
        raise ValueError("Issuer archive entries missing")
    items = []
    for href, label, title in entries:
        try:
            day = datetime.strptime(label, "%B %d, %Y").date()
        except ValueError:
            continue
        url = urlsplit(urljoin(endpoint, href))
        if day.year != year or url.scheme != "https" or url.netloc != urlsplit(endpoint).netloc:
            continue
        title = " ".join(title.split())
        item = News(title, ISSUER_FEEDS[ticker][0], url._replace(query="", fragment="").geturl(),
                    issuer_reason(title), None, evidence_url=endpoint, issuer_date=day)
        if title and item.public_window[1] <= as_of:
            items.append(item)
    return items, len(entries) - len(items)


def sec_index_news(raw, cik, day, endpoint, public_by):
    heading = "CIK|Company Name|Form Type|Date Filed|Filename"
    _, marker, body = raw.decode("latin-1").partition(heading)
    if not marker:
        raise ValueError("SEC master index header missing")
    items = []
    for line in body.splitlines():
        fields = line.split("|")
        if len(fields) != 5:
            continue
        entity, name, form, filed, path = fields
        if entity != str(cik) or form not in NEWS_FORMS or filed != day.isoformat():
            continue
        accession = re.fullmatch(rf"edgar/data/{cik}/(\d{{10}}-\d{{2}}-\d{{6}})\.txt", path)
        if accession:
            items.append(News(f"{name} · {form}", SEC_SOURCE, filing_url(cik, accession[1]),
                              sec_reason(form), None, evidence_url=endpoint, public_index_date=day,
                              public_by=public_by))
    return items


def index_filing_detail(raw, item, as_of):
    document = BeautifulSoup(raw, "html.parser")
    fields = {label.get_text(strip=True): label.find_next_sibling("div")
              for label in document.select(".infoHead")}
    accepted = fields.get("Accepted")
    items = fields.get("Items")
    accession = item.url.rsplit("/", 1)[-1].removesuffix("-index.html")
    if accession not in document.get_text(" ", strip=True) or accepted is None:
        raise ValueError("SEC filing identity or detail missing")
    stamp = timestamp(accepted.get_text(strip=True),
                      lambda value: datetime.fromisoformat(value).replace(tzinfo=EASTERN), as_of)
    form = item.title.rsplit(" · ", 1)[-1]
    codes = re.findall(r"Item\s+(\d+\.\d+)\s*:", items.get_text(" ", strip=True)) if items else []
    return replace(item, accepted=stamp, reason=sec_reason(form, ",".join(codes)))


def fetch_index(url):
    return fetch(url, with_last_modified=True)


def archive_lookup(ticker, day, *, issuer_page=1, recent=(), request=fetch, index_request=fetch_index,
                   clock=lambda: datetime.now(timezone.utc)):
    """Query a dated archive independently of the current issuer feed and SEC submissions."""
    ticker = normalize_ticker(ticker)
    checked = clock()
    if day < date(1994, 7, 1) or day >= checked.astimezone(EASTERN).date() or not 1 <= issuer_page <= 20:
        raise ValueError("완료된 과거 날짜와 1~20 페이지를 선택하세요.")
    coverage, items = [], []
    if ticker in ISSUER_ARCHIVES:
        endpoint = ISSUER_ARCHIVES[ticker].format(year=day.year, page=issuer_page)
        source = f"{ISSUER_FEEDS[ticker][0]} 보관 자료"
        try:
            raw = request(endpoint)
            if ticker == "AMD":
                rows, skipped = amd_archive_news(raw, endpoint, day.year, checked)
            else:
                rows, skipped = dated_issuer_archive(raw, ticker, endpoint, day.year, checked)
            items.extend(rows)
            coverage.append(Coverage(source, endpoint, "일부 확인" if skipped else "확인",
                                     f"{day.year}년 {issuer_page}쪽 · 공개 근거 {len(rows)}건 · 제외 {skipped}건"))
        except SOURCE_ERRORS as exc:
            coverage.append(Coverage(source, endpoint, "실패", error_detail(exc)))

    source = "SEC EDGAR 일별 공개 색인"
    endpoint = SEC_INDEX.format(year=day.year, quarter=(day.month - 1) // 3 + 1, day=day)
    cik = ARCHIVE_CIKS.get(ticker)
    if cik is None:
        cik = next((int(urlsplit(item.url).path.split("/")[4]) for item in recent
                    if item.source == SEC_SOURCE), None)
    if cik is None:
        coverage.append(Coverage(source, None, "종목 미확인", "색인 검색에 검증된 CIK가 필요합니다."))
    else:
        try:
            raw, modified = index_request(endpoint)
            public_by = timestamp(modified, parsedate_to_datetime, checked) if modified else None
            rows = sec_index_news(raw, cik, day, endpoint, public_by)
        except SOURCE_ERRORS as exc:
            coverage.append(Coverage(source, endpoint, "실패", error_detail(exc)))
        else:
            bound = public_by.isoformat() if public_by else "미확인"
            coverage.append(Coverage(source, endpoint, "확인",
                                     f"{day} (미 동부) · 주요 공개 공시 {len(rows)}건 · 색인 Last-Modified {bound}"))
            known = {item.url: item for item in recent if item.source == SEC_SOURCE}
            for index, item in enumerate(rows):
                if item.url in known:
                    match = known[item.url]
                    item = replace(item, accepted=match.accepted, reason=match.reason)
                elif item.reason == UNCLASSIFIED and item.title.endswith(" · 8-K"):
                    try:
                        item = index_filing_detail(request(item.url), item, checked)
                    except SOURCE_ERRORS as exc:
                        coverage.append(Coverage("SEC 공시 상세", item.url, "실패", error_detail(exc)))
                        items.append(item)
                        # Keep the remaining public index entries even if details are unavailable.
                        items.extend(rows[index + 1:])
                        break
                items.append(item)
    return clock(), deduplicate(items), coverage


def result_status(rows, skipped):
    if skipped:
        return "일부 확인" if rows else "실패"
    return "확인" if rows else "결과 없음"


def lookup_issuer(ticker, *, request=fetch, clock=lambda: datetime.now(timezone.utc), preserve_links=False):
    source, endpoint = ISSUER_FEEDS.get(ticker, ("발행사 뉴스룸", None))
    if endpoint is None:
        return [], Coverage(source, None, "미지원", f"등록 종목: {', '.join(sorted(ISSUER_FEEDS))}")
    try:
        rows, skipped = issuer_news(request(endpoint), source, endpoint, clock(), preserve_links=preserve_links)
    except SOURCE_ERRORS as exc:
        return [], Coverage(source, endpoint, "실패", error_detail(exc))
    detail = f"피드 항목 {len(rows)}건 · 공개 시각 미확인 {sum(row.published is None for row in rows)}건 · 제외 {skipped}건"
    return deduplicate(rows), Coverage(source, endpoint, result_status(rows, skipped), detail)


def lookup_filings(ticker, *, request=fetch, clock=lambda: datetime.now(timezone.utc)):
    endpoint = SEC_TICKERS
    try:
        cik = ARCHIVE_CIKS.get(ticker)
        if cik is None:
            mapping = json.loads(request(endpoint))
            cik = next((int(row["cik_str"]) for row in mapping.values()
                        if row["ticker"].replace("-", ".") == ticker.replace("-", ".")), None)
        if cik is None:
            return [], Coverage(SEC_SOURCE, endpoint, "종목 미확인", "SEC 종목 목록에서 일치 항목 없음")
        endpoint = SEC_SUBMISSIONS.format(cik=cik)
        rows, skipped = sec_news(request(endpoint), ticker, cik, clock())
    except SOURCE_ERRORS as exc:
        return [], Coverage(SEC_SOURCE, endpoint, "실패", error_detail(exc))
    detail = f"CIK {cik:010d} · 최근 주요 양식 {len(rows)}건 · 제외 {skipped}건 · 공개 시각 미확인"
    return deduplicate(rows), Coverage(SEC_SOURCE, endpoint, result_status(rows, skipped), detail)


def lookup(ticker, *, request=fetch, clock=lambda: datetime.now(timezone.utc)):
    """Return the latest official materials for the standalone comparison view."""
    ticker = normalize_ticker(ticker)
    issuer, issuer_status = lookup_issuer(ticker, request=request, clock=clock)
    filings, sec_status = lookup_filings(ticker, request=request, clock=clock)
    return clock(), deduplicate([*issuer, *filings]), [issuer_status, sec_status]
