"""전략 연구실(research/strategy_lab.py) 단위 시험 — 합성 자료만 쓴다 (네트워크·캐시 불필요)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import backtest_famous as bf  # noqa: E402
import strategy_lab as sl  # noqa: E402

ASSETS = ["SPY", "TLT", "GLD", "IEF", "EFA", "BTC"]


def make_data(n=2000, seed=1, start="2004-06-01"):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(start, periods=n)
    R = pd.DataFrame({a: rng.normal(0.0003, 0.01, n) for a in ASSETS}, index=idx)
    R.loc[idx[:600], "BTC"] = np.nan                       # 코인은 늦게 상장
    px = (1 + R.fillna(0.0)).cumprod().where(R.ffill().notna())
    cash = pd.Series(0.00008, index=idx)
    c = px["SPY"]
    return bf.Data(px=px, R=R, cash=cash, ohlc=pd.DataFrame({"Open": c, "High": c, "Low": c, "Close": c}), vix=pd.Series(20.0, index=idx))


def test_simulate_trade_timing():
    """판단일 종가에 정하고 다음 거래일 종가에 거래, 그다음 날 수익부터 반영 (미래 자료를 쓰지 않는다)."""
    D = make_data()
    t = D.idx[600]
    W = bf.make_W(D.idx, ["SPY"], {t: {"SPY": 1.0}})
    sim = sl.simulate(W, D.R, D.cash, cost=0.0, start="2006-01-02")["df"]
    k = sim.index.get_loc(t)
    assert sim["net"].iloc[:k + 2].to_numpy() == pytest.approx(D.cash.loc[sim.index[:k + 2]].to_numpy())
    assert sim["net"].iloc[k + 2:].to_numpy() == pytest.approx(D.R["SPY"].loc[sim.index[k + 2:]].to_numpy())
    assert sim["turnover"].sum() == pytest.approx(1.0)


def test_cost_is_charged_on_traded_amount():
    D = make_data()
    t0, t1 = D.idx[600], D.idx[620]
    W = bf.make_W(D.idx, ["SPY", "TLT"], {t0: {"SPY": 1.0}, t1: {"TLT": 1.0}})
    a = sl.simulate(W, D.R, D.cash, cost=0.0, start="2006-01-02")["df"]
    b = sl.simulate(W, D.R, D.cash, cost=0.01, start="2006-01-02")["df"]
    assert b["turnover"].sum() == pytest.approx(a["turnover"].sum())
    loss = np.log((1 + a["net"]).prod() / (1 + b["net"]).prod())
    assert loss == pytest.approx(0.01 * a["turnover"].sum(), rel=0.05)


def test_band_skips_small_trades():
    D = make_data()
    rows = {D.idx[600]: {"SPY": 0.5, "TLT": 0.5}, D.idx[620]: {"SPY": 0.52, "TLT": 0.48}}
    W = bf.make_W(D.idx, ["SPY", "TLT"], rows)
    no_band = sl.simulate(W, D.R, D.cash, start="2006-01-02")["df"]["turnover"].sum()
    band = sl.simulate(W, D.R, D.cash, band=0.10, start="2006-01-02")["df"]["turnover"].sum()
    assert band < no_band


def test_realized_gain_tracking_and_tax():
    idx = pd.bdate_range("2020-01-01", periods=500)
    R = pd.DataFrame({"A": 0.0}, index=idx)
    R.iloc[100:110, 0] = 0.05                                 # 10일간 오른 뒤
    cash = pd.Series(0.0, index=idx)
    W = bf.make_W(idx, ["A"], {idx[50]: {"A": 1.0}, idx[300]: {}})
    sim = sl.simulate(W, R, cash, cost=0.0, start="2020-01-01")
    gain = (1.05 ** 10) - 1
    assert sim["realized"]["A"].sum() == pytest.approx(gain, rel=1e-6)
    assert sim["realized_pos"].sum() == pytest.approx(gain, rel=1e-6)
    assert sim["unreal"] == pytest.approx(0.0, abs=1e-9)
    years = (sim["df"].index[-1] - sim["df"].index[0]).days / 365.25
    g_krw = gain * sl.START_KRW
    exp_over = ((sl.START_KRW + g_krw - sl.TAX_OVERSEAS * (g_krw - sl.FREE_KRW)) / sl.START_KRW) ** (1 / years) - 1
    exp_kr = ((sl.START_KRW + g_krw - sl.TAX_KR_ETF * g_krw) / sl.START_KRW) ** (1 / years) - 1
    assert sl.after_tax_cagr(sim, "overseas") == pytest.approx(exp_over, rel=1e-6)
    assert sl.after_tax_cagr(sim, "kr_etf") == pytest.approx(exp_kr, rel=1e-6)


def test_buy_and_hold_defers_tax_to_liquidation():
    idx = pd.bdate_range("2020-01-01", periods=600)
    R = pd.DataFrame({"A": 0.001}, index=idx)
    W = bf.make_W(idx, ["A"], {idx[0]: {"A": 1.0}})
    sim = sl.simulate(W, R, pd.Series(0.0, index=idx), cost=0.0, start="2020-01-01")
    assert sim["realized"].to_numpy().sum() == pytest.approx(0.0, abs=1e-12)
    assert sim["unreal"] > 0.5
    pre = float((1 + sim["df"]["net"]).prod() ** (365.25 / (sim["df"].index[-1] - sim["df"].index[0]).days) - 1)
    assert sl.after_tax_cagr(sim, "overseas") < pre          # 청산 세금 반영


def test_spec_key_and_params():
    a = {"base": {"SPY": 0.5, "TLT": 0.5}, "rebal": "A"}
    assert sl.spec_key(a) == sl.spec_key(dict(reversed(list(a.items()))))
    assert sl.spec_key(a) != sl.spec_key(dict(a, rebal="Q"))
    assert sl.n_params({"base": {"SPY": 1.0}}) == 0
    assert sl.n_params({"base": {"SPY": .5, "TLT": .5}, "trend": {"months": 10}}) == 2
    assert sl.n_params({"ensemble": [{"base": "paa"}, {"base": {"SPY": 1.0}}]}) == 3


def test_build_W_is_causal():
    """자료를 중간에서 자르고 다시 계산해도 그 전의 판단이 같다 (미래 자료를 쓰지 않는다)."""
    D = make_data(n=2200)
    spec = {"base": {"SPY": .4, "TLT": .3, "GLD": .3}, "trend": {"months": 10}, "vt": {"target": 0.08}, "crypto": {"w": 0.05, "months": 10, "asset": "BTC"}}
    end = D.idx[1800]
    cutD = sl.cut(D, end)
    a = sl.build_W(D, spec, start="2006-01-02")
    b = sl.build_W(cutD, spec, start="2006-01-02")
    b = b.dropna(how="all").iloc[:-1]                      # 잘린 자료의 마지막 날은 '월말'로 잡히는 끝 효과라 뺀다
    a = a.loc[:b.index[-1]].reindex(columns=b.columns).dropna(how="all")
    pd.testing.assert_frame_equal(a, b, check_exact=False, atol=1e-12)


def test_trend_flag_uses_past_only():
    D = make_data()
    f1 = sl.trend_flags(D.px[["SPY"]], 10)
    D2 = sl.cut(D, D.idx[1500])
    f2 = sl.trend_flags(D2.px[["SPY"]], 10)
    assert (f1.loc[:D2.idx[-1]].iloc[:-30] == f2.iloc[:-30]).all().all()


def test_ensemble_averages_member_weights():
    D = make_data()
    e = {"ensemble": [{"base": {"SPY": 1.0}}, {"base": {"TLT": 1.0}}]}
    W = sl.build_W(D, e, start="2006-01-02").dropna(how="all")
    assert W["SPY"].iloc[0] == pytest.approx(0.5) and W["TLT"].iloc[0] == pytest.approx(0.5)


def test_rotation_picks_strongest():
    idx = pd.bdate_range("2010-01-01", periods=800)
    R = pd.DataFrame({"A": 0.0010, "B": 0.0001, "C": -0.0002}, index=idx)
    cash = pd.Series(0.00001, index=idx)
    c = (1 + R).cumprod()["A"]
    D = bf.Data(px=(1 + R).cumprod(), R=R, cash=cash, ohlc=pd.DataFrame({"Close": c}), vix=pd.Series(20.0, index=idx))
    W = sl.rotation_W(D, {"universe": ["A", "B", "C"], "top": 1, "lb": 12, "skip": 1}).dropna(how="all")
    assert (W["A"].iloc[-1] == 1.0) and W["B"].iloc[-1] == 0.0
    W2 = sl.rotation_W(D, {"universe": ["C"], "top": 1, "lb": 12, "skip": 1}).dropna(how="all")      # 현금보다 약하면 현금
    assert W2["C"].iloc[-1] == 0.0


def test_walk_forward_pick_ignores_the_future():
    idx = pd.bdate_range("2005-01-03", periods=252 * 10)
    rng = np.random.default_rng(3)
    a = pd.Series(rng.normal(0.0004, 0.01, len(idx)), index=idx)
    b = pd.Series(rng.normal(0.0002, 0.01, len(idx)), index=idx)
    cash = pd.Series(0.0, index=idx)
    _, picks1 = sl.walk_forward_pick({"a": a, "b": b}, cash, first_test=2012)
    b2 = b.copy()
    b2.loc["2014-01-01":] += 0.01                        # 미래만 바꿔도 2013 년까지의 선택은 같아야 한다
    _, picks2 = sl.walk_forward_pick({"a": a, "b": b2}, cash, first_test=2012)
    assert all(picks1[y] == picks2[y] for y in picks1 if y <= 2013)


def test_paired_bootstrap_detects_difference():
    rng = np.random.default_rng(0)
    base = rng.normal(0.0003, 0.01, 1500)
    better = base + 0.0005
    hi = sl.paired_bootstrap(better, base, B=300)
    same = sl.paired_bootstrap(base, base, B=300)
    assert hi["p_better"] > 0.95
    assert same["lo"] == pytest.approx(0.0, abs=1e-9)


def test_lab_counts_trials_and_cuts_holdout(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SIMS", tmp_path / "sims")
    D = make_data(n=5800, start="2004-01-01")
    lab = sl.Lab(D, None, state_path=tmp_path / "log.json")
    assert lab.D.idx[-1] <= pd.Timestamp(sl.DEV_END)             # 개발 때는 봉인 구간이 보이지 않는다
    assert lab.full.idx[-1] > pd.Timestamp(sl.HOLD_START)
    spec = {"base": {"SPY": .5, "TLT": .5}, "rebal": "A"}
    lab.register(1, "x", spec, "시험")
    lab.register(1, "x", spec, "시험")                            # 같은 이름은 한 번만 센다
    lab.register(1, "y", dict(spec, rebal="Q"), "시험")
    assert lab.n_trials() == 2
    saved = json.loads((tmp_path / "log.json").read_text(encoding="utf-8"))
    assert saved["n_trials"] == 2 and set(saved["variants"]) == {"x", "y"}


def test_holdout_opens_only_once(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SIMS", tmp_path / "sims")
    D = make_data(n=5800, start="2004-01-01")
    lab = sl.Lab(D, None, state_path=tmp_path / "log.json")
    spec = {"base": {"SPY": .5, "TLT": .5}, "rebal": "A"}
    lock, out = tmp_path / "lock.json", tmp_path / "out.json"
    res = sl.holdout_report(lab, {"f": spec}, {"b": {"base": {"SPY": 1.0}, "rebal": "A"}}, out_path=out, lock=lock)
    assert lock.exists() and "hold" in res["f"] and res["f"]["hold"]["years"] > 2
    with pytest.raises(RuntimeError):
        sl.holdout_report(lab, {"f": spec}, {}, out_path=out, lock=lock)


def test_check_improvement_rejects_identical_rule(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SIMS", tmp_path / "sims")
    D = make_data(n=5800, start="2004-01-01")
    lab = sl.Lab(D, None, state_path=tmp_path / "log.json")
    spec = {"base": {"SPY": .5, "TLT": .5}, "rebal": "A"}
    r = sl.check_improvement(lab, "same", spec, "base", spec)
    assert not r["pass"] and r["d_sharpe"] == pytest.approx(0.0)


def test_repo_log_is_consistent():
    """저장소의 lab_log.json·results_lab.json 이 서로 맞고, 봉인 구간은 한 번만 열렸다."""
    log = json.loads((ROOT / "research" / "lab_log.json").read_text(encoding="utf-8"))
    res = json.loads((ROOT / "research" / "results_lab.json").read_text(encoding="utf-8"))
    lock = json.loads((ROOT / "research" / "holdout_lock.json").read_text(encoding="utf-8"))
    assert log["n_trials"] == len(log["variants"]) == res["n_trials"] >= lock["n_trials"] == res["n_trials_at_holdout"] == 46
    assert all(v["decision"] for v in log["variants"].values())
    assert len([r for r in log["rounds"] if r["round"] >= 1]) >= 6
    assert set(res["holdout"]).issuperset({"최종 규칙 (코인 위성형, R6b)", "SPY 보유"})
    assert res["holdout_start"] == sl.HOLD_START


def test_fresh_lock_matches_code():
    lock = json.loads((ROOT / "research" / "fresh_lock.json").read_text(encoding="utf-8"))
    assert lock["markets"] == sl.FRESH_MARKETS and len(lock["markets"]) == 8
    log = json.loads((ROOT / "research" / "lab_log.json").read_text(encoding="utf-8"))
    assert len([r for r in log["rounds"] if r["round"] >= 11]) >= 4


def test_swap_applies_to_trend_assets():
    D = make_data()
    D.R["EWJ"] = D.R["EFA"]
    D.px = (1 + D.R.fillna(0.0)).cumprod().where(D.R.ffill().notna())
    sp = {"base": {"SPY": .5, "TLT": .5}, "trend": {"months": 10, "assets": ["SPY"]}, "swap": {"SPY": "EWJ"}}
    W = sl.build_W(D, sp, start="2006-01-02")
    assert "EWJ" in W.columns and "SPY" not in W.columns


def test_crypto_funded_from_equity_only():
    D = make_data(n=2600)
    D.R.loc[:, "BTC"] = 0.002
    D.px = (1 + D.R.fillna(0.0)).cumprod().where(D.R.ffill().notna())
    sp = {"base": {"SPY": .5, "TLT": .5}, "crypto": {"w": 0.05, "months": 10, "asset": "BTC", "fund": "equity"}}
    W = sl.build_W(D, sp, start="2009-01-02").dropna(how="all")
    r = W.iloc[-1]
    assert r["BTC"] == pytest.approx(0.05) and r["TLT"] == pytest.approx(0.5) and r["SPY"] == pytest.approx(0.45)


def test_krw_conversion_and_tax_modes():
    D = make_data()
    D.extra["fx"] = pd.Series(1000.0 * (1.0002 ** np.arange(len(D.idx))), index=D.idx)
    K = sl.krw_data(D)
    r = (1 + D.R["SPY"].iloc[10]) * (1 + D.extra["fx"].pct_change().iloc[10]) - 1
    assert K.R["SPY"].iloc[10] == pytest.approx(r)
    W = bf.make_W(D.idx, ["SPY"], {D.idx[0]: {"SPY": 1.0}})
    sim = sl.simulate(W, K.R, K.cash, start=str(D.idx[5].date()))
    big = sl.after_tax_cagr(sim, "overseas", 0.0, 300_000_000)
    small = sl.after_tax_cagr(sim, "overseas", 0.0, 1_000_000)
    assert small >= big                                    # 250만 원 공제는 작은 돈에 더 유리
