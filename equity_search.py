"""Find exchange-listed equity issues independently of the historical universe."""

import csv
from dataclasses import dataclass
import io
import re
import unicodedata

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
CLASS_SUFFIX = re.compile(r"\s+(?:new|class [\w-]+|series [\w-]+)$", re.I)
LEGAL_SUFFIX = re.compile(r" (?:incorporated|inc|corporation|corp|company|co|limited|ltd|plc|llc|lp)$")


class ListingUnavailable(ValueError):
    pass


@dataclass(frozen=True)
class Listing:
    symbol: str
    issuer: str
    security: str
    exchange: str
    current_directory: bool = True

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
        equity = EQUITY.search(kind)
        if row["ETF"] != "N" or row["Test Issue"] != "N" or row.get("NextShares") == "Y" or not equity:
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


def find_listings(value, *, request=fetch):
    entered = value.strip()
    query = company_key(entered)
    if not query or len(entered) > 150:
        raise ValueError("유효한 미국 종목 코드 또는 회사명을 입력하세요.")
    known = next((symbol for symbol, names in ISSUER_NAMES.items()
                  if entered.upper() == symbol or name_key(entered) in map(name_key, names)), None)
    listings, failures = [], set()
    for endpoint in (NASDAQ, OTHER):
        try:
            listings.extend(parse_directory(request(endpoint), endpoint))
        except SOURCE_ERRORS:
            failures.add(endpoint)

    symbol = known or entered.upper().replace("-", ".")
    exact = [listing for listing in listings if listing.symbol == symbol]
    if exact:
        return exact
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
    return sorted(exact or partial, key=lambda listing: (listing.issuer.casefold(), listing.symbol))
