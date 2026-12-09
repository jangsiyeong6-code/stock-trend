"""Korean-name lookup for US tickers, backed by data/korean_names.csv.

Add names by appending rows to the CSV (see data/DATA_LOG.md). Symbols need not
be in ticker_profiles.csv or any other universe file.
"""

import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

DATA = Path(__file__).parent / "data"
HANGUL = re.compile("[ᄀ-ᇿ㄰-㆏가-힣]")
MAX_MATCHES = 10


@dataclass(frozen=True)
class KoreanName:
    symbol: str
    korean_name: str
    english_name: str
    aliases: tuple
    rank: int


def has_hangul(value):
    return bool(HANGUL.search(value))


def key(value):
    """Casefolded, whitespace/punctuation-insensitive form for comparison."""
    text = unicodedata.normalize("NFKC", value).casefold()
    return "".join(ch for ch in text if ch.isalnum())


def _rows(filename):
    try:
        with open(DATA / filename, encoding="utf-8-sig", newline="") as handle:
            return list(csv.DictReader(handle))
    except FileNotFoundError:
        return []


@lru_cache(maxsize=1)
def load_names():
    names, seen = [], set()
    for rank, row in enumerate(_rows("korean_names.csv")):
        symbol = (row.get("symbol") or "").strip().upper()
        korean = (row.get("korean_name") or "").strip()
        if not symbol or not korean or symbol in seen:
            continue
        seen.add(symbol)
        aliases = tuple(a.strip() for a in (row.get("aliases") or "").split("|") if a.strip())
        names.append(KoreanName(symbol, korean, (row.get("english_name") or "").strip(), aliases, rank))
    return tuple(names)


@lru_cache(maxsize=1)
def load_korean_listed():
    listed = []
    for row in _rows("korean_listed.csv"):
        name = (row.get("korean_name") or "").strip()
        if name:
            aliases = [a.strip() for a in (row.get("aliases") or "").split("|") if a.strip()]
            listed.append((name, tuple(key(n) for n in (name, *aliases))))
    return tuple(listed)


def _tier(query, terms):
    """0 exact, 1 prefix, 2 contains (needs 2+ characters), None no match."""
    best = None
    for term in terms:
        if query == term:
            return 0
        if len(query) >= 2 and term.startswith(query):
            best = 1 if best is None else min(best, 1)
        elif len(query) >= 2 and query in term:
            best = 2 if best is None else best
    return best


def search_names(value):
    """US-ticker matches for a Korean query, best tier only, most popular first."""
    query = key(value)
    if not query:
        return []
    scored = []
    for item in load_names():
        tier = _tier(query, [key(t) for t in (item.korean_name, *item.aliases)])
        if tier is not None:
            scored.append((tier, item.rank, item))
    if not scored:
        return []
    best = min(tier for tier, _, _ in scored)
    return [item for tier, _, item in sorted(scored, key=lambda s: s[:2]) if tier == best][:MAX_MATCHES]


def korean_listed_match(value):
    """Name of a Korea-listed company the user probably meant, else None."""
    query = key(value)
    if not query:
        return None
    if re.fullmatch(r"\d{6}", query):
        for name, terms in load_korean_listed():
            if query in terms:
                return name
        return "한국 상장 종목"
    for name, terms in load_korean_listed():
        if _tier(query, terms) is not None:
            return name
    return None


def korean_listed_message(name):
    return (f"'{name}'은(는) 한국 거래소 상장 종목으로 보입니다. 이 앱은 미국 상장 주식만 지원합니다. "
            "미국 종목 코드나 회사명(한글 또는 영문)을 입력하세요.")
