"""앱 점검(SITE_HEALTH)에서 고친 것들의 회귀 시험: 클래스 주식 가격 조회, 종목 목록 재사용, $ 입력."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import equity_search  # noqa: E402
import equity_search_view as view  # noqa: E402
from equity_search import NASDAQ, OTHER, find_listings  # noqa: E402

NASDAQ_ROWS = b"""Symbol|Security Name|ETF|Test Issue|NextShares
AAPL|Apple Inc. - Common Stock|N|N|N
File Creation Time: 1208202610||||
"""
OTHER_ROWS = b"""ACT Symbol|Security Name|Exchange|ETF|Test Issue
BRK.B|Berkshire Hathaway Inc. New Common Stock|N|N|N
File Creation Time: 1208202610||||
"""


def test_class_share_prices_are_fetched_with_yahoo_symbol_and_keyed_back(monkeypatch):
    seen = []
    series = pd.Series([1.0, 2.0])

    def fake_fetch(symbols):
        seen.append(list(symbols))
        return {s: series for s in symbols}

    monkeypatch.setattr(view.drop_model, "fetch_prices", fake_fetch)
    view.live_prices.clear()
    prices = view.live_prices("BRK.B")
    assert seen == [["BRK-B", "SPY", "^VIX"]]
    assert "BRK.B" in prices and "BRK-B" not in prices      # 모델은 원래 코드로 찾는다
    view.live_prices.clear()


def test_plain_symbol_keeps_its_name(monkeypatch):
    monkeypatch.setattr(view.drop_model, "fetch_prices", lambda s: {x: pd.Series([1.0]) for x in s})
    view.live_prices.clear()
    assert set(view.live_prices("AAPL")) == {"AAPL", "SPY", "^VIX"}
    view.live_prices.clear()


def test_directory_is_downloaded_once_then_reused():
    calls = []

    def request(url):
        calls.append(url)
        return {NASDAQ: NASDAQ_ROWS, OTHER: OTHER_ROWS}[url]

    now = [1000.0]
    equity_search._directory_cache.update(at=None, value=None)
    # 기본 요청 함수일 때만 재사용하므로 fetch 자리에 시험용 함수를 끼운다
    original = equity_search.fetch
    equity_search.fetch = request
    try:
        first = equity_search.load_directory(request, clock=lambda: now[0])
        second = equity_search.load_directory(request, clock=lambda: now[0] + 60)
        assert len(calls) == 2 and first[0] == second[0] and second[1] == set()
        equity_search.load_directory(request, clock=lambda: now[0] + equity_search.DIRECTORY_TTL + 1)
        assert len(calls) == 4          # 6시간이 지나면 다시 받는다
    finally:
        equity_search.fetch = original
        equity_search._directory_cache.update(at=None, value=None)


def test_failed_directory_is_never_cached():
    def broken(url):
        raise OSError("down")

    original = equity_search.fetch
    equity_search.fetch = broken
    equity_search._directory_cache.update(at=None, value=None)
    try:
        listings, failures = equity_search.load_directory(broken)
        assert listings == [] and failures == {NASDAQ, OTHER}
        assert equity_search._directory_cache["value"] is None
    finally:
        equity_search.fetch = original


@pytest.mark.parametrize("typed", ["$AAPL", " $aapl ", "AAPL"])
def test_dollar_prefix_is_ignored(typed):
    request = {NASDAQ: NASDAQ_ROWS, OTHER: OTHER_ROWS}.__getitem__
    assert [x.symbol for x in find_listings(typed, request=request)] == ["AAPL"]


DATA = Path(__file__).resolve().parents[1] / "data"


def test_price_range_table_is_ordered_and_positive():
    table = pd.read_csv(DATA / "price_ranges.csv")
    ok = table[table["status"] == "ok"]
    assert not ok.empty and not table["symbol"].duplicated().any()
    assert (ok["base_price"] > 0).all()
    for h in ("1m", "6m", "1y"):
        assert (ok[f"{h}_80_lo"] > 0).all()
        assert (ok[f"{h}_80_lo"] <= ok[f"{h}_50_lo"]).all()
        assert (ok[f"{h}_50_lo"] <= ok[f"{h}_50_hi"]).all()
        assert (ok[f"{h}_50_hi"] <= ok[f"{h}_80_hi"]).all()


def test_failure_risk_table_has_one_row_per_symbol_and_known_bands():
    table = pd.read_csv(DATA / "failure_risk.csv")
    assert not table["symbol"].duplicated().any()
    assert set(table.loc[table["status"] == "ok", "band"]) <= {"낮음", "보통", "높음", "매우 높음"}


def test_site_data_files_contain_no_tilde_ranges():
    for name in ("failure_risk.csv", "price_ranges.csv"):
        assert "~" not in (DATA / name).read_text(encoding="utf-8")
