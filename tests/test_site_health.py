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


# ---------------------------------------------------------------- 2차 점검 (남은 문제 해결)
import build_price_ranges as bpr  # noqa: E402
import failure_risk_view as frv  # noqa: E402
import price_ranges_view as prv  # noqa: E402
import analysis  # noqa: E402


def daily_bars(days=300, seed=0, start="2025-10-01"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=days).tz_localize("America/New_York") + pd.Timedelta(hours=16)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.012, days)))
    return pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close}, index=idx)


import numpy as np  # noqa: E402


def test_live_record_matches_table_math_on_same_weekly_closes():
    bars = daily_bars()
    weekly = prv.weekly_closes(bars, today=bars.index[-1].tz_localize(None) + pd.Timedelta(days=10))
    cal = {"1m": None, "6m": None, "1y": None}
    live = prv.live_record(bars, cal)
    panel = pd.DataFrame({"symbol": "X", "session": weekly.index, "close": weekly.to_numpy()})
    table = bpr.build(panel).iloc[0]
    # 같은 주간 종가면 표와 화면 계산이 같다 (마지막 주 포함 여부만 today 로 맞춘다)
    last_sigma = bpr.sigma_blend(weekly).iloc[-1]
    for k, h in bpr.HORIZONS.items():
        lo, hi = bpr.range_ratios(float(last_sigma), h, None)[80]
        assert abs(table[f"{k}_80_lo"] - round(lo, 4)) < 1e-9
    assert live["status"] == "ok" and live["live"] is True
    assert all(live[f"{h}_80_lo"] < live[f"{h}_50_lo"] < 1 < live[f"{h}_50_hi"] < live[f"{h}_80_hi"] for h in bpr.HORIZONS)


def test_short_history_gives_no_range_with_reason():
    live = prv.live_record(daily_bars(days=80), {"1m": None, "6m": None, "1y": None})
    assert live["status"] == "자료 부족"
    intro, rows = prv.card_text(live)
    assert rows == [] and intro == prv.NO_HISTORY


def test_incomplete_current_week_is_dropped():
    bars = daily_bars(days=10, start="2026-12-14")        # 월–금 + 다음 주 월–금
    bars = bars.iloc[:7]                                  # 두 번째 주는 수요일까지만
    full = prv.weekly_closes(bars, today=pd.Timestamp("2026-12-24"))
    assert len(full) == 1 and full.index[-1] == pd.Timestamp("2026-12-18")
    done = prv.weekly_closes(bars, today=pd.Timestamp("2027-01-05"))
    assert len(done) == 2                                  # 그 주의 금요일이 지났으면 포함


def test_latest_close_replaces_base_price_but_not_ratios():
    rec = {"status": "ok", "base_price": 100.0, "as_of": "2026-12-18", **{f"{h}_{lv}_{e}": v for h in bpr.HORIZONS
           for lv, (lo, hi) in {80: (0.8, 1.2), 50: (0.9, 1.1)}.items() for e, v in (("lo", lo), ("hi", hi))}}
    bars = daily_bars(days=5)
    new = prv.with_latest_price(rec, bars)
    assert new["base_price"] == float(bars["Close"].iloc[-1]) and new["as_of"] == bars.index[-1].date().isoformat()
    assert new["1m_80_lo"] == 0.8 and new["1y_50_hi"] == 1.1
    assert "최근 종가" in prv.card_text(new)[0]
    assert prv.with_latest_price(rec, None) is rec and prv.with_latest_price(None, bars) is None


def test_failure_card_explains_stock_missing_from_table():
    model = frv.load_model()
    title, lines, _ = frv.card_text(model, None, "Taiwan Semiconductor ADR")
    assert title == "자료 부족" and "외국 회사" in lines[0]
    title, lines, _ = frv.card_text(model, None, "Example Inc. Common Stock")
    assert lines == [frv.NOT_IN_TABLE]
    assert "~" not in " ".join(lines)


def test_unlabelled_foreign_filer_and_us_names_are_searchable_by_symbol_and_name():
    nasdaq = b"""Symbol|Security Name|ETF|Test Issue|NextShares
AAPL|Apple Inc. - Common Stock|N|N|N
File Creation Time: 1208202610||||
"""
    other = b"""ACT Symbol|Security Name|Exchange|ETF|Test Issue
TSM|Taiwan Semiconductor Manufacturing Company Ltd.|N|N|N
NEM|Newmont Corporation|N|N|N
XYZ.PR|Example Corp 6% Cumulative Preferred Stock|N|N|N
XYW|Example Holdings Warrants|N|N|N
XYU|Example Acquisition Units|N|N|N
XYT|Example Growth Fund|N|N|N
File Creation Time: 1208202610||||
"""
    request = {NASDAQ: nasdaq, OTHER: other}.__getitem__
    assert [x.symbol for x in find_listings("TSM", request=request)] == ["TSM"]
    assert [x.symbol for x in find_listings("newmont", request=request)] == ["NEM"]
    for bad in ("XYZ.PR", "XYW", "XYU", "XYT"):
        assert find_listings(bad, request=request) == []


def test_price_cache_reuses_fresh_serves_stale_on_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "PRICE_CACHE_DIR", tmp_path)
    frame = pd.DataFrame({"a": [1.0, 2.0]})
    calls = []

    def ok(start, tickers, end):
        calls.append(1)
        return frame

    def broken(start, tickers, end):
        raise OSError("offline")

    t0 = 1_000_000.0
    assert analysis.load_prices_cached("2025-01-01", loader=ok, now=t0).equals(frame)
    import os
    for p in tmp_path.glob("*.pkl"):
        os.utime(p, (t0, t0))
    analysis.load_prices_cached("2025-01-01", loader=ok, now=t0 + 60)
    assert len(calls) == 1                                                    # 신선하면 다시 받지 않는다
    stale = analysis.load_prices_cached("2025-01-01", loader=broken, now=t0 + 13 * 3600)
    assert stale.equals(frame)                                                # 실패하면 오래된 것이라도
    with pytest.raises(OSError):
        analysis.load_prices_cached("2030-01-01", loader=broken, now=t0)      # 저장본이 없으면 오류 그대로


def test_price_cache_ignores_empty_download(tmp_path, monkeypatch):
    monkeypatch.setattr(analysis, "PRICE_CACHE_DIR", tmp_path)
    with pytest.raises(ValueError):
        analysis.load_prices_cached("2025-01-01", loader=lambda *a: pd.DataFrame(), now=1.0)
    assert not list(tmp_path.glob("*.pkl"))


def test_build_writes_calibration_for_live_ranges():
    cal = prv.load_calibration.__wrapped__()
    assert cal["1y"] is None and set(cal["1m"]) == {0.1, 0.25, 0.75, 0.9}
    assert cal["1m"][0.1] < cal["1m"][0.25] < 0 < cal["1m"][0.75] < cal["1m"][0.9]
