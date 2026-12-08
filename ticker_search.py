"""Resolve exact US ticker symbols and company names."""

import json

from official_news import SEC_TICKERS, SOURCE_ERRORS, fetch


ISSUER_NAMES = {
    "AAPL": ("Apple", "Apple Inc.", "Apple Inc", "애플"),
    "AMD": ("Advanced Micro Devices", "Advanced Micro Devices, Inc.",
            "Advanced Micro Devices Inc", "어드밴스드 마이크로 디바이시스", "에이엠디"),
    "MSFT": ("Microsoft", "Microsoft Corporation", "Microsoft Corp.", "Microsoft Corp",
             "마이크로소프트"),
    "NVDA": ("NVIDIA", "NVIDIA Corporation", "NVIDIA Corp", "엔비디아"),
    "TSLA": ("Tesla", "Tesla, Inc.", "Tesla Inc.", "Tesla Inc", "테슬라"),
}


def name_key(value):
    return " ".join(value.casefold().split())


def resolve_ticker(value, *, request=None):
    entered = value.strip()
    if not entered:
        raise ValueError("종목 코드 또는 회사명을 입력하세요.")
    ticker = entered.upper()
    if ticker in ISSUER_NAMES:
        return ticker
    name = name_key(entered)
    for symbol, aliases in ISSUER_NAMES.items():
        if any(name == name_key(alias) for alias in aliases):
            return symbol

    try:
        rows = json.loads((request or fetch)(SEC_TICKERS)).values()
        symbols = {row["ticker"].upper() for row in rows}
        if ticker in symbols:
            return ticker
        matches = sorted({row["ticker"].upper() for row in rows if name_key(row["title"]) == name})
    except SOURCE_ERRORS as exc:
        raise ValueError("SEC 종목 목록 조회에 실패했습니다. 잠시 후 다시 시도하세요.") from exc

    if len(matches) > 1:
        raise ValueError(f"같은 회사명에 종목 코드가 여러 개 있습니다. 원하는 코드를 입력하세요: {', '.join(matches)}")
    if not matches:
        raise ValueError("일치하는 종목이 없습니다. 미국 종목 코드 또는 정확한 회사명을 확인하세요.")
    return matches[0]
