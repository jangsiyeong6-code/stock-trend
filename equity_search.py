"""Find exchange-listed equity issues independently of the historical universe."""

import csv
from dataclasses import dataclass
import io
import re
import threading
from time import monotonic
import unicodedata
from urllib.parse import quote_plus

from korean_names import (has_hangul, korean_listed_match, korean_listed_message,
                          search_names)
from official_news import SOURCE_ERRORS, fetch
from ticker_search import ISSUER_NAMES, name_key


DIRECTORY = "https://www.nasdaqtrader.com/dynamic/symdir/"
NASDAQ = DIRECTORY + "nasdaqlisted.txt"
OTHER = DIRECTORY + "otherlisted.txt"
EXCHANGES = {
    "A": "NYSE American", "N": "NYSE", "P": "NYSE Arca", "Z": "Cboe BZX",
    "V": "IEX", "M": "NYSE Texas", "H": "MIAX Pearl", "L": "LTSE",
    "U": "MEMX", "J": "Cboe EDGA", "K": "Cboe EDGX", "X": "Nasdaq PSX",
    "Y": "Cboe BYX", "B": "Nasdaq BX", "C": "NYSE National",
}
EQUITY = re.compile(
    r"\b(?:common (?:stock|shares?|units?)|ordinary shares?|capital stock|"
    r"american depo[sz]itary (?:shares?|receipts?)|shares? of beneficial interest|"
    r"shares? representing .*limited partner interests?)\b", re.I
)
# 보통주가 아닌 증권(우선주·워런트·권리·단위·채권·신탁 등)으로 보이는 이름
NON_COMMON = re.compile(r"\b(?:preferred|preference|warrants?|rights?|units?|notes?|bonds?|debentures?|depositary shares|"
                        r"trust|fund|etn|etf|due|subordinated|convertible|cumulative|series|class [a-z]\b.*(?:pref|note))\b|%", re.I)
CLASS_SUFFIX = re.compile(r"\s+(?:new|class [\w-]+|series [\w-]+)$", re.I)
LEGAL_SUFFIX = re.compile(r" (?:incorporated|inc|corporation|corp|company|co|limited|ltd|plc|llc|lp)$")


GOOGLE_FINANCE_EXCHANGES = {"Nasdaq": "NASDAQ", "NYSE": "NYSE", "NYSE Arca": "NYSEARCA", "NYSE American": "NYSEAMERICAN"}


def google_links(listing):
    """(Google News search URL, Google Finance URL) for a listing; plain links, no scraping."""
    news = f"https://www.google.com/search?q={quote_plus(listing.symbol + ' stock')}&tbm=nws"
    exchange = GOOGLE_FINANCE_EXCHANGES.get(listing.exchange)
    finance = (f"https://www.google.com/finance/quote/{quote_plus(listing.symbol)}:{exchange}" if exchange
               else f"https://www.google.com/finance?q={quote_plus(listing.symbol)}")
    return news, finance


MAX_RESULTS = 50
ETF_NAME = re.compile(r"\b(?:ETF|Trust|Fund|Shares|Notes)\b", re.I)


class ListingUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class Listing:
    symbol: str
    issuer: str
    security: str
    exchange: str
    current_directory: bool = True
    etf: bool = False
    loose: bool = False   # 이름에 "보통주/ADS" 같은 말이 없는 종목(예: TSM). 이름 검색에서는 정식 이름 종목보다 뒤에 나온다.

    @property
    def yahoo_symbol(self):
        return self.symbol.replace(".", "-")


def parse_directory(raw, endpoint):
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")), delimiter="|")
    symbol_column = "Symbol" if endpoint == NASDAQ else "ACT Symbol"
    required = {symbol_column, "Security Name", "ETF", "Test Issue"}
    if endpoint == OTHER:
        required.add("Exchange")
    if not required.issubset(reader.fieldnames or ()):
        raise ValueError("Unexpected listing directory columns")

    listings = []
    for row in reader:
        symbol = row[symbol_column]
        if symbol and symbol.startswith("File Creation Time:"):
            if not listings:
                raise ValueError("Empty listing directory")
            return listings
        if not all(row[column] for column in required) or None in row:
            raise ValueError("Incomplete listing row")
        security = row["Security Name"].strip()
        kind = security.rsplit(" - ", 1)[-1]
        is_etf = row["ETF"] == "Y"
        if row["ETF"] not in {"Y", "N"} or row["Test Issue"] != "N" or row.get("NextShares") == "Y":
            continue
        if is_etf:
            if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", symbol):
                continue
            exchange = "Nasdaq" if endpoint == NASDAQ else EXCHANGES.get(row["Exchange"])
            # Trailing " - Common Shares"-style descriptions are not part of the fund's name.
            issuer = security.rsplit(" - ", 1)[0] if " - " in security and EQUITY.search(kind) else security
            if issuer and exchange:
                listings.append(Listing(symbol, issuer, security, exchange, etf=True))
            continue
        equity = EQUITY.search(kind)
        if not equity:
            exchange = "Nasdaq" if endpoint == NASDAQ else EXCHANGES.get(row["Exchange"])
            if (exchange and " - " not in security and not NON_COMMON.search(security)
                    and re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", symbol)):
                listings.append(Listing(symbol, security, security, exchange, loose=True))
            continue
        # Some preferred/depositary issues mention common shares in their description.
        if re.search(r"\b(?:preferred|preference|warrants?|rights)\b", kind[:equity.end()], re.I):
            continue
        if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,9}", symbol):
            continue
        if " - " in security:
            issuer = security.rsplit(" - ", 1)[0]
        else:
            issuer = CLASS_SUFFIX.sub("", security[:equity.start()].rstrip(" ,-"))
        exchange = "Nasdaq" if endpoint == NASDAQ else EXCHANGES.get(row["Exchange"])
        if issuer and exchange:
            listings.append(Listing(symbol, issuer, security, exchange))
    raise ValueError("Truncated listing directory")


def company_key(value):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", value).casefold()))


DIRECTORY_TTL = 6 * 3600
_directory_cache = {"at": None, "value": None}
_directory_lock = threading.Lock()


def load_directory(request, *, clock=monotonic):
    """거래소 종목 목록. 기본 요청 함수일 때만, 둘 다 성공한 결과를 6시간 재사용한다(검색마다 3초씩 받던 것을 줄임)."""
    cacheable = request is fetch
    if cacheable:
        with _directory_lock:
            cached_at, value = _directory_cache["at"], _directory_cache["value"]
            if value is not None and clock() - cached_at < DIRECTORY_TTL:
                return list(value), set()
    listings, failures = [], set()
    for endpoint in (NASDAQ, OTHER):
        try:
            listings.extend(parse_directory(request(endpoint), endpoint))
        except SOURCE_ERRORS:
            failures.add(endpoint)
    if cacheable and not failures:
        with _directory_lock:
            _directory_cache["at"], _directory_cache["value"] = clock(), tuple(listings)
    return listings, failures


def korean_listings(entered, request):
    """Resolve a Korean company name through data/korean_names.csv."""
    matches = search_names(entered)
    if not matches:
        listed = korean_listed_match(entered)
        if listed:
            raise ValueError(korean_listed_message(listed))
        raise ValueError("일치하는 종목이 없습니다. 한글 회사명을 다시 확인하거나 미국 종목 코드를 입력하세요. "
                         "(한국 거래소 상장 종목은 지원하지 않습니다.)")
    listings, failures = load_directory(request)
    by_symbol = {}
    for listing in listings:
        by_symbol.setdefault(listing.symbol, listing)
    found = []
    for item in matches:
        symbol = item.symbol.replace("-", ".")
        listing = by_symbol.get(symbol)
        if listing is None and failures and item.english_name:
            listing = Listing(symbol, item.english_name, item.english_name, "미국 거래소", current_directory=False)
        elif listing is None and ETF_NAME.search(item.english_name):
            # The directory parser skips ETFs, so list them from the name table.
            listing = Listing(symbol, item.english_name, item.english_name, "미국 상장 ETF", etf=True)
        if listing is not None:
            found.append(listing)
    if not found:
        raise ListingUnavailable("미국 거래소 종목 목록 조회에 실패했습니다. 잠시 후 다시 시도하세요.")
    return found


def find_listings(value, *, request=fetch):
    entered = value.strip().lstrip("$").strip()   # "$AAPL" 처럼 앞에 $ 를 붙여 쓰는 사람도 있다
    query = company_key(entered)
    if not query or len(entered) > 150:
        raise ValueError("유효한 미국 종목 코드 또는 회사명을 입력하세요.")
    if has_hangul(entered) or re.fullmatch(r"\d{6}", entered):
        return korean_listings(entered, request)
    known = next((symbol for symbol, names in ISSUER_NAMES.items()
                  if entered.upper() == symbol or name_key(entered) in map(name_key, names)), None)
    listings, failures = load_directory(request)

    symbol = known or entered.upper().replace("-", ".")
    exact = [listing for listing in listings if listing.symbol == symbol]
    if exact:
        return sorted(exact, key=lambda listing: listing.loose)
    if known and NASDAQ in failures:
        # Keep the established issuer aliases usable during a directory outage.
        issuer = ISSUER_NAMES[known][1]
        return [Listing(known, issuer, issuer, "Nasdaq", current_directory=False)]
    if failures:
        raise ListingUnavailable("미국 거래소 종목 목록 조회에 실패했습니다. 잠시 후 다시 시도하세요.")

    short_query = LEGAL_SUFFIX.sub("", query)
    exact, partial = [], []
    for listing in listings:
        name = company_key(listing.issuer)
        short_name = LEGAL_SUFFIX.sub("", name)
        if query == name or short_query == short_name:
            exact.append(listing)
        elif len(query) >= 3 and f" {query} " in f" {name} ":
            partial.append(listing)
    # Stocks before ETFs so a plain company search is not flooded by funds.
    found = sorted(exact or partial, key=lambda listing: (listing.etf, listing.loose, listing.issuer.casefold(), listing.symbol))
    return found[:MAX_RESULTS]
