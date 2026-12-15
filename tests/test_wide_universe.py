from pathlib import Path

import pandas as pd

import build_universe as bu
import equity_history

DATA = Path(__file__).resolve().parents[1] / "data"

NASDAQ = """Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares
GOOD|Good Corp - Common Stock|Q|N|N|100|N|N
QQQX|Some ETF Trust|G|N|N|100|Y|N
WARR|Good Corp - Warrants|G|N|N|100|N|N
SPAC|Big Acquisition Corp - Class A Ordinary Shares|G|N|N|100|N|N
ADRX|Foreign Co - American Depositary Shares|G|N|N|100|N|N
TEST|Test Co - Common Stock|G|Y|N|100|N|N
BADD|Delinquent Inc - Common Stock|G|N|D|100|N|N
File Creation Time: 1213202612:00|||||||
"""
OTHER = """ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol
BRK.B|Berkshire Hathaway Inc. Class B Common Stock|N|BRK.B|N|100|N|BRK.B
PREF$A|Some Corp Preferred Series A|N|PREF$A|N|100|N|PREF-A
ARCA|Arca Listed Thing|P|ARCA|N|100|N|ARCA
UNIT.U|Some Acquisition Units|N|UNIT.U|N|100|N|UNIT-U
File Creation Time: 1213202612:00|||||||
"""


def test_candidate_filter_drops_etfs_warrants_spacs_adrs_preferreds_and_tests():
    cand = bu.candidates(NASDAQ, OTHER)
    assert sorted(cand["symbol"]) == ["BRK.B", "GOOD"]
    assert cand.set_index("symbol").loc["BRK.B", "yf"] == "BRK-B"          # yfinance 표기


def test_stored_universe_meets_the_cutoffs_and_is_the_expected_size():
    u = pd.read_csv(DATA / "universe_300m.csv", encoding="utf-8-sig")
    assert len(u) > 2500 and u["symbol"].is_unique
    assert (u["market_cap"] >= bu.MIN_CAP).all() and (u["price"] >= bu.MIN_PRICE).all()
    assert (u["avg_dollar_volume"] >= bu.MIN_DOLLAR_VOLUME).all()
    assert set(u["target"]) == {"old", "new"} and (u["target"] == "new").sum() > 1000
    assert u["built"].str.match(r"\d{4}-\d{2}-\d{2}").all()
    assert not u["name"].str.contains(r"\b(?:Warrant|Preferred|ETF|Acquisition)\b", case=False).any()


def test_new_stocks_have_profiles_and_weekly_prices_for_search_peers_and_model():
    u = pd.read_csv(DATA / "universe_300m.csv", encoding="utf-8-sig")
    profiles = equity_history.load_profiles()
    bars = pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol"], dtype={"symbol": str})["symbol"].unique()
    new = u[u["target"] == "new"]["symbol"]
    assert new.isin(list(profiles)).mean() > 0.97 and new.isin(bars).mean() > 0.97
    assert all(profiles[s].sector for s in new if s in profiles) or sum(not profiles[s].sector for s in new if s in profiles) < 30
