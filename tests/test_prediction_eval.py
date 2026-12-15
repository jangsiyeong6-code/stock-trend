import numpy as np
import pandas as pd
import pytest

import equity_history as eh
import prediction_eval as pe


def case(tier, up, week="2024-01-07"):
    return {"tier": tier, "next_excess": 0.01 if up else -0.01, "week": pd.Timestamp(week)}


@pytest.fixture
def new_formula(monkeypatch):
    monkeypatch.setattr(eh, "FORMULA", "new")
    monkeypatch.setattr(eh, "SHRINK_K", 10.0)
    monkeypatch.setattr(eh, "HALF_LIFE_YEARS", float("inf"))


def test_old_probability_unchanged():
    cases = [case(1, True), case(2, False)]
    assert eh.FORMULA == "old"
    assert eh.probability(cases)["up"] == pytest.approx(3 / 5)


def test_shrinkage_formula_and_limits(new_formula):
    peers = [case(2, False)] * 8 + [case(3, True)] * 4          # peer rate = 4/(16+4)... see below
    p_peer = 4 * 1.0 / (8 * 2.0 + 4 * 1.0)
    few = eh.probability([case(1, True)] * 2 + peers)["up"]      # n=2, p_same=1
    assert few == pytest.approx((2 * 1.0 + 10 * p_peer) / 12)
    many = eh.probability([case(1, True)] * 400 + peers)["up"]
    assert many > 0.97                                           # leans to the stock itself
    assert few < 0.5                                             # leans to peers
    assert eh.probability([case(2, True)] * 3)["up"] == 1.0      # no same-ticker cases: peer rate
    assert eh.probability([case(1, False)] * 3)["up"] == 0.0     # no peers: same-ticker rate


def test_time_decay(new_formula, monkeypatch):
    monkeypatch.setattr(eh, "HALF_LIFE_YEARS", 2.0)
    monkeypatch.setattr(eh, "SHRINK_K", 1e-9)
    now = pd.Timestamp("2024-01-07")
    cases = [case(1, True, "2022-01-09"), case(1, False, "2024-01-07")]   # 2-year-old win vs fresh loss
    old = 0.5 ** ((now + pd.Timedelta(weeks=0) - pd.Timestamp("2022-01-09")).days / 365.25 / 2)
    up = eh.probability(cases, current_week=now)["up"]
    assert up == pytest.approx(old / (old + 1))
    assert up < 0.5


def weekly(returns, start="2020-01-05"):
    weeks = pd.date_range(start, periods=len(returns) + 1, freq="7D")
    close = 100 * np.cumprod(np.r_[1, 1 + np.asarray(returns)])
    prices = pd.DataFrame({"Open": close, "Close": close, "Volume": 1.0}, index=weeks + pd.Timedelta(days=5))
    prices.columns = pd.MultiIndex.from_product([prices.columns, ["X"]]) if False else prices.columns
    return prices


def moves_of(returns):
    weeks = pd.date_range("2020-01-05", periods=len(returns) + 1, freq="7D")
    close = 100 * np.cumprod(np.r_[1, 1 + np.asarray(returns)])
    cols = pd.MultiIndex.from_product([["Open", "Close", "Volume"], ["X"]])
    prices = pd.DataFrame(np.column_stack([close, close, np.ones_like(close)]), index=weeks + pd.Timedelta(days=5), columns=cols)
    return eh.weekly_moves(prices, "X")


def test_volatility_scaled_matching(new_formula):
    rng = np.random.default_rng(1)
    quiet = rng.normal(0, 0.01, 60)
    quiet[40] = 0.03                       # a 3% week for a quiet stock: z around 3
    moves = moves_of(quiet)
    z = moves["z"]
    assert abs(z.iloc[41]) > 2
    # the same raw move of a volatile stock is an ordinary week (z < MIN_Z) and is not a case
    wild_returns = rng.normal(0, 0.08, 60)
    wild_returns[40] = 0.03
    assert abs(moves_of(wild_returns)["z"].iloc[41]) < eh.MIN_Z
    assert eh.is_similar(z.iloc[41], 2.5)           # same direction, similar size in z
    assert not eh.is_similar(z.iloc[41], -2.5)      # direction rule kept
    assert not eh.is_similar(0.5, 0.55)             # minimum size rule in z units


def test_volatility_is_point_in_time():
    rng = np.random.default_rng(2)
    r = rng.normal(0, 0.03, 80)
    a = moves_of(r)
    r2 = r.copy()
    r2[60:] = 0.5                           # change the future
    b = moves_of(r2)
    cut = a.index[59]
    pd.testing.assert_series_equal(a["vol"][:cut], b["vol"][:cut])
    assert a["vol"].iloc[60] == b["vol"].iloc[60]       # the vol used for week 60 only reads weeks before it


def test_eval_has_no_lookahead(monkeypatch):
    """Changing every return after week T (and the result of week T+1... ) must not change predictions up to T."""
    base = pe.panel()
    symbol = "NVDA"
    ref = pe.predictions(symbol, start="2019-01-01", end="2021-01-01")
    cut = pd.Timestamp("2020-12-27")
    weeks = base["weeks"]
    ret, exc = base["ret"].copy(), base["excess_next"].copy()
    rng = np.random.default_rng(0)
    after = weeks > cut
    ret.loc[after] = rng.normal(0, 0.1, ret.loc[after].shape)
    exc.loc[weeks >= cut] = rng.normal(0, 0.1, exc.loc[weeks >= cut].shape)   # row cut = result of the week after the cut
    fake = {**base, "ret": ret, "excess_next": exc, "vol": {}}
    monkeypatch.setattr(pe, "panel", lambda: fake)
    got = pe.predictions(symbol, start="2019-01-01", end="2021-01-01")
    m = ref.merge(got, on=["ticker", "week"], suffixes=("", "_b"))
    early = m[m["week"] <= cut]
    assert len(early) > 30
    np.testing.assert_allclose(early[["p_old", "p_new"]].to_numpy(), early[["p_old_b", "p_new_b"]].to_numpy())


def test_old_matches_app_probability():
    """The vectorised old formula equals equity_history.probability built from the same weekly bars."""
    symbol, week = "NVDA", pd.Timestamp("2023-05-28")
    preds = pe.predictions(symbol, start="2023-05-01", end="2023-07-01")
    week = preds["week"].iloc[len(preds) // 2]
    got = preds.set_index("week").loc[week]
    peers = pe.peers_of(symbol)
    weekly_bars = dict(eh.load_weekly())
    spy = pd.read_csv(pe.SPY_WEEKLY, parse_dates=["session"]).set_index("session")
    spy["open"], spy["volume"] = spy["close"], 1
    weekly_bars["SPY"] = spy
    names = [symbol, *peers[2], *peers[3]]
    as_of = week + pd.Timedelta(days=6, hours=23)
    prices = eh.weekly_as_prices([*names, "SPY"], weekly_bars, as_of)
    cases = []
    for tier, group in ((1, [symbol]), (2, peers[2]), (3, peers[3])):
        for p in group:
            cases += eh.build_cases(p, prices, tier, float(got["move"]), as_of, week if p == symbol else None)
    expected = eh.probability(cases)
    assert got["p_old"] == pytest.approx(expected["up"], abs=1e-9)
    assert got["n_old"] == expected["n"]


def test_predictions_one_ticker_fast_and_columns():
    d = pe.predictions("TSLA")
    assert {"ticker", "week", "move", "z", "p_old", "p_new", "next_excess"} <= set(d.columns)
    assert d["p_old"].between(0, 1).all() and d["p_new"].between(0, 1).all()


def test_evaluate_runs_on_small_universe():
    d = pe.predictions(symbols=["NVDA", "TSLA", "AMD"])
    res = pe.evaluate(d, "2022-01-01", n_boot=50)
    assert res["old"]["n"] == res["new"]["n"] > 100
    assert res["cal_new"]["건수"].sum() == res["new"]["n"]
