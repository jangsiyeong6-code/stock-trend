"""단타 과거 시험(research/backtest_daytrade.py) 단위 시험 — 합성 자료만 쓴다 (네트워크·캐시 불필요)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "research"))
import backtest_daytrade as bd  # noqa: E402


def daily_df(n=400, seed=0, start="2000-01-03"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    c = 100 * np.cumprod(1 + rng.normal(0.0003, 0.01, n))
    o = c * (1 + rng.normal(0, 0.003, n))
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.002, "low": np.minimum(o, c) * 0.998, "close": c, "volume": 1e6}, index=idx)


def intraday_df(days=6, bars=7, seed=1):
    rng = np.random.default_rng(seed)
    idx = []
    for d in pd.bdate_range("2025-03-03", periods=days):
        idx += [d + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(hours=i) for i in range(bars)]
    n = len(idx)
    c = 100 * np.cumprod(1 + rng.normal(0, 0.003, n))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.001, "low": np.minimum(o, c) * 0.999, "close": c, "volume": 1e5}, index=pd.DatetimeIndex(idx))


def test_cost_is_charged_per_side_on_position_change():
    legs = bd.Legs([0.0, 0.01, 0.01, 0.0], [1, 1, 2, 2], [1, 1, 1, 1])
    net, turn, gross = bd.simulate(legs, np.array([0, 1, 1, 0.0]), 10)
    assert list(turn) == [0, 1, 0, 1]                      # 들어갈 때 1, 나올 때 1
    assert np.isclose(net.sum(), 0.02 - 2 * 0.001)         # 총이익 2% − 왕복 20bp
    assert np.isclose(gross.sum(), 0.02)


def test_session_end_forces_exit_cost_and_session_start_resets():
    legs = bd.Legs([0.01, 0.01, 0.01, 0.01], [1, 1, 2, 2], [1] * 4, start=[1, 0, 1, 0], end=[0, 1, 0, 1])
    _, turn, _ = bd.simulate(legs, np.ones(4), 10)
    assert list(turn) == [1, 1, 1, 1]                      # 날마다 새로 들어가고 날마다 청산


def test_from_next_open_has_no_lookahead_alignment():
    s = np.array([0, 1, 0, 0, 0.0])                        # 1일 종가에서 매수 판단, 2일 종가에서 청산 판단
    on, idp = bd.from_next_open(s)
    assert list(idp) == [0, 0, 1, 0, 0]                    # 2일 시가에 체결 → 2일 장중 보유
    assert list(on) == [0, 0, 0, 1, 0]                     # 2일 종가→3일 시가(청산 체결 시각까지) 보유
    assert on[1] == 0 and idp[1] == 0                      # 판단 당일에는 보유 없음


def test_from_close_holds_from_next_day():
    on, idp = bd.from_close(np.array([0, 1, 0, 0.0]))
    assert list(on) == list(idp) == [0, 0, 1, 0]


def test_rsi_uses_only_past_data():
    c = daily_df()["close"]
    c2 = c.copy()
    c2.iloc[200:] *= 3
    a, b = bd.rsi(c, 2), bd.rsi(c2, 2)
    assert np.allclose(a.iloc[:200].dropna(), b.iloc[:200].dropna())


def test_state_machine_enter_exit_and_max_hold():
    el = np.array([0, 1, 0, 0, 0, 0, 0], bool)
    xl = np.array([0, 0, 0, 1, 0, 0, 0], bool)
    assert list(bd.state_machine(el, xl)) == [0, 1, 1, 0, 0, 0, 0]
    assert list(bd.state_machine(el, np.zeros(7, bool), max_hold=3)) == [0, 1, 1, 1, 0, 0, 0]
    es = np.array([0, 0, 0, 1, 0, 0, 0], bool)
    assert list(bd.state_machine(el, xl, es, np.zeros(7, bool)))[3] == -1          # 청산과 같은 봉에 반대 진입


def test_trade_stats_counts_and_breakeven():
    legs = bd.Legs([0.02, 0.0, -0.01, 0.03], [1, 2, 3, 4], [1] * 4)
    pos = np.array([1, 0, 1, 1.0])
    net, turn, gross = bd.simulate(legs, pos, 0)
    ts = bd.trade_stats(legs, pos, gross, 10)
    assert ts["n_trades"] == 2
    assert np.isclose(ts["avg_gross_bps"], ((0.02) + (0.99 * 1.03 - 1)) / 2 * 1e4)
    assert np.isclose(ts["avg_net_bps"], ts["avg_gross_bps"] - 20)
    assert np.isclose(gross.sum() / turn.sum(), 0.04 / 3)                           # 손익분기 비용 (비율)


def test_hac_and_holm():
    rng = np.random.default_rng(0)
    t, p = bd.hac_t(rng.normal(0.5, 1, 500))
    assert t > 5 and p < 1e-5
    t0, p0 = bd.hac_t(rng.normal(0, 1, 500))
    assert abs(t0) < 4 and 0 <= p0 <= 1
    assert bd.hac_t(np.zeros(100)) == (0.0, 1.0)
    adj = bd.holm([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])
    assert (adj >= np.array([0.01, 0.04, 0.03])).all()


def test_orb_and_vwap_are_flat_at_session_end_and_never_peek():
    df = intraday_df()
    d = df.index.strftime("%Y%m%d").astype(int).to_numpy()
    for s in (bd.orb_state(df, d, 1, True, True, 7), bd.vwap_state(df, d, 0.001, True, 7)):
        for a, b in bd.sessions(d):
            assert s[b - 1] == 0                           # 마지막 봉 종가 상태는 항상 0
    # 미래 봉을 바꿔도 앞부분 판단은 그대로
    df2 = df.copy()
    df2.iloc[20:, df2.columns.get_loc("close")] *= 1.5
    s1, s2 = bd.orb_state(df, d, 1, True, False, 7), bd.orb_state(df2, d, 1, True, False, 7)
    assert np.array_equal(s1[:20], s2[:20])


def test_masks_follow_the_lock_file():
    df = daily_df(4500)
    legs = bd.daily_legs(df)
    m = bd.make_masks(legs, "us")
    cut = int(bd.LOCK["us_daily"]["train_end"].replace("-", ""))
    assert (legs.day[m["train"]] <= cut).all() and (legs.day[m["holdout"]] > cut).all()
    assert (m["train"] ^ m["holdout"]).all()
    mi = bd.make_masks(*[bd.intraday_legs(intraday_df(20))[0]], "intraday")
    assert abs(mi["train"].mean() - 0.7) < 0.1


def test_evaluate_runs_end_to_end_and_costs_reduce_results():
    df = daily_df(4500, seed=3)
    legs = bd.daily_legs(df)
    s = bd.state_machine((bd.rsi(df["close"], 2) < 10).to_numpy(), (df["close"] > df["close"].rolling(5).mean()).to_numpy(), max_hold=10)
    pos = bd.interleave(*bd.from_next_open(s))
    rec = bd.evaluate(legs, pos, bd.make_masks(legs, "us"), bd.US_COSTS, 10)
    for part in ("full", "train", "holdout"):
        assert set(rec[part]) >= {"0", "2", "5", "10", "25", "bh"}
    assert rec["full"]["0"]["total"] > rec["full"]["25"]["total"]
    assert rec["full"]["10"]["n_trades"] > 0 and "t" in rec["full"]["10"] and rec["full"]["0"]["breakeven_bps"] is not None


def test_tax_model():
    ys = {2020: 0.0, 2021: 0.0}
    assert bd.tax_after_cagr(ys) == 0.0
    small = {2020: 0.05}                                   # 3천만원 x 5% = 150만원 < 250만원 공제 → 세금 없음
    assert np.isclose(bd.tax_after_cagr(small), 0.05)
    big = {2020: 0.5}                                      # 이익 1500만원 → 세금 0.22 x 1250만원
    assert np.isclose(bd.tax_after_cagr(big), (30e6 + 15e6 - 0.22 * 12.5e6) / 30e6 - 1)
    assert bd.tax_after_cagr({2020: 0.5, 2021: 0.5}, deferred=True) > bd.tax_after_cagr({2020: 0.5, 2021: 0.5})


def test_reversal_portfolio_uses_prior_close_ranks():
    idx = pd.bdate_range("2020-01-01", periods=40)
    rng = np.random.default_rng(0)
    cl = pd.DataFrame(100 * np.cumprod(1 + rng.normal(0, 0.01, (40, 12)), axis=0), index=idx, columns=list("ABCDEFGHIJKL"))
    op = cl.shift(1).fillna(cl.iloc[0])
    r, b, exp, turn = bd.reversal_portfolio(op, cl, 1, 1, 2, False)
    assert exp > 0.85 and (turn >= 0).all() and len(r) == len(b) == 39
    cl2 = cl.copy()
    cl2.iloc[30:] *= 2
    r2, *_ = bd.reversal_portfolio(op, cl2, 1, 1, 2, False)
    assert np.allclose(r.iloc[:29], r2.iloc[:29])           # 미래 가격이 앞날 판단에 영향 없음


def test_saved_results_are_consistent():
    p = ROOT / "research" / "results_daytrade.json"
    res = json.loads(p.read_text(encoding="utf-8"))
    assert res["n_variants"] == len(res["variants"]) > 100
    ids = [v["id"] for v in res["variants"]]
    assert len(ids) == len(set(ids))                        # 변형 이름이 겹치지 않는다 (전부 센다)
    for v in res["variants"]:
        key = "12" if v["kind"] == "crypto" else "10"
        assert 0 <= v["stat"]["p_bonferroni"] <= 1 and v["verdict"] in ("A", "B", "-")
        assert v["stat"]["p_bonferroni"] >= v["stat"]["p_train"] - 1e-12
        assert key in v["full"] and v["full"]["0"]["cagr"] is not None
    assert bd.summary_markdown(res).startswith("변형 총")
