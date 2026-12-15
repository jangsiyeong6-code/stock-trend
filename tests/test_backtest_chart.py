"""차트 기법 과거 시험(research/backtest_chart.py) 단위 시험 — 합성 자료만 쓴다 (네트워크·캐시 불필요)."""
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import backtest_chart as bc  # noqa: E402


def synth(n=900, seed=1):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0004, 0.013, n)
    c = 100 * np.cumprod(1 + r)
    o = c / (1 + r) * (1 + rng.normal(0, 0.004, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.005, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.005, n)))
    v = rng.integers(1_000_000, 5_000_000, n).astype(float)
    return pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v}, index=pd.bdate_range("2015-01-01", periods=n))


def bars(rows):
    """(o,h,l,c) 목록 -> 표."""
    idx = pd.bdate_range("2020-01-01", periods=len(rows))
    return pd.DataFrame(rows, columns=["o", "h", "l", "c"], index=idx).assign(v=1e6)


# ---------------------------------------------------------------- 미래 자료 없음 (가장 중요)

def test_no_lookahead_for_every_variant():
    d = synth(900)
    full = bc.build_signals(d)
    T = 650
    cut = bc.build_signals(d.iloc[:T])
    assert set(full) == set(cut)
    for k in full:
        for key in ("pos", "bull", "bear"):
            assert np.array_equal(full[k][key][:T - 1], cut[k][key][:T - 1]), f"{k}.{key} 가 미래 자료를 쓴다"


def test_variant_count_and_unique_names():
    s = bc.build_signals(synth(500))
    assert len(s) == len(set(s)) >= 70
    for k, v in s.items():
        assert len(v["pos"]) == 500 and set(np.unique(v["pos"])) <= {0.0, 1.0}
        assert v["label"] and v["kind"] in ("state", "event")
        assert (v["pos"][:bc.START_BAR] == 0).all()                  # 지표 안정 전에는 거래 안 함


def test_every_technique_has_description_and_family():
    assert len(bc.TECHNIQUES) >= 30
    for name, (fam, desc, fn) in bc.TECHNIQUES.items():
        assert fam and desc and callable(fn)


def test_signals_do_not_depend_on_future_prices_pivot():
    d = synth(300)
    h, l = d["h"], d["l"]
    ph, pl = bc.pivot_conf(h, l, 5)
    for t in np.nonzero(ph)[0]:
        assert h.iloc[t - 5] == h.iloc[t - 10:t + 1].max()           # k 일 뒤에야 확정
    # 마지막 5일은 피벗이 될 수 없다
    assert not ph[-1] or h.iloc[-6] == h.iloc[-11:].max()


# ---------------------------------------------------------------- 체결·비용·정렬

def test_trade_executes_next_open_and_cost_applied():
    n = bc.START_BAR + 20
    O = np.full(n, 100.0)
    C = O.copy()
    O[bc.START_BAR + 3:] = 110.0                                    # 시가가 한 번 뛴다
    pos = np.zeros(n)
    pos[bc.START_BAR + 1] = 1                                       # t=START+1 종가에 '산다' 판단 -> START+2 시가에 체결
    cash = np.zeros(n)
    g, net, turn = bc.simulate_pos(pos, O, C, cash)
    j = bc.START_BAR + 2                                            # 체결 칸: 시가 START+2 -> START+3 = 100 -> 110
    assert g[j] == pytest.approx(0.10)
    assert net[j] == pytest.approx((1 - bc.COST) * 1.10 - 1)
    assert turn[j] == 1.0
    assert g[j - 1] == pytest.approx(0.0)                           # 판단 전 칸은 현금
    assert g[j + 1] == pytest.approx(0.0) or turn[j + 1] == 1.0     # 다음 칸은 청산(0 으로 바뀜)


def test_exit_costs_and_cash_interest_when_flat():
    n = bc.START_BAR + 10
    O = np.full(n, 100.0)
    cash = np.full(n, 0.0002)
    g, net, turn = bc.simulate_pos(np.zeros(n), O, O.copy(), cash)
    assert np.nanmax(turn) == 0.0
    assert np.nanmean(net) == pytest.approx(0.0002)


def test_buy_and_hold_close_mode_differs_from_open():
    d = synth(600)
    O, C = d["o"].to_numpy(), d["c"].to_numpy()
    z = np.zeros(len(d))
    a = bc.simulate_pos(np.ones(len(d)), O, C, z, mode="open")[1]
    b = bc.simulate_pos(np.ones(len(d)), O, C, z, mode="close")[1]
    assert np.isfinite(a).sum() == np.isfinite(b).sum() and not np.allclose(np.nan_to_num(a), np.nan_to_num(b))


# ---------------------------------------------------------------- 지표

def test_rsi_bounds_and_extremes():
    c = pd.Series(np.arange(1, 80, dtype=float))
    r = bc.rsi(c, 14).dropna()
    assert (r > 99).all()                                            # 계속 오르면 100 근처
    r2 = bc.rsi(c[::-1].reset_index(drop=True), 14).dropna()
    assert (r2 < 1).all()
    r3 = bc.rsi(synth(400)["c"], 14).dropna()
    assert ((r3 >= 0) & (r3 <= 100)).all()


def test_psar_flips_after_a_reversal():
    up = np.linspace(100, 130, 40)
    dn = np.linspace(130, 90, 40)
    c = np.r_[up, dn]
    h, l = pd.Series(c + 0.5), pd.Series(c - 0.5)
    tr = bc._psar(h, l)
    assert tr[30] == 1 and tr[-1] == -1


def test_heikin_ashi_color_in_straight_trends():
    c = np.r_[np.linspace(100, 150, 60), np.linspace(150, 100, 60)]
    d = pd.DataFrame({"o": c - 0.2, "h": c + 0.5, "l": c - 0.5, "c": c, "v": 1.0})
    ho, hc, hl = bc._heikin(d)
    assert (hc[20:50] > ho[20:50]).all() and (hc[80:110] < ho[80:110]).all()


def test_ichimoku_cloud_is_shifted_26_days():
    d = synth(200)
    ten, kij, top, bot = bc._ichimoku(d)
    sa = ((ten + kij) / 2)
    assert top.iloc[120] >= np.minimum(sa.iloc[120 - 26], 1e12) - 1e-9 or np.isnan(top.iloc[120])
    assert top.iloc[:26 + 51].isna().all()                          # 52+26 일 전에는 구름 없음


def test_adx_high_in_clean_trend_low_in_noise():
    n = 300
    c = pd.Series(100 + np.arange(n) * 0.5 + np.random.default_rng(0).normal(0, 0.05, n))
    d = pd.DataFrame({"o": c, "h": c + 0.3, "l": c - 0.3, "c": c, "v": 1.0})
    pdi, mdi, adx = bc._dmi(d)
    assert adx.iloc[-1] > 40 and pdi.iloc[-1] > mdi.iloc[-1]
    rng = np.random.default_rng(2)
    e = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)) * 0)             # 제자리 잡음
    e = pd.Series(100 + rng.normal(0, 1, n))
    d2 = pd.DataFrame({"o": e, "h": e + 0.5, "l": e - 0.5, "c": e, "v": 1.0})
    assert bc._dmi(d2)[2].iloc[-1] < 30


def test_hold_state_enter_exit_logic():
    enter = np.array([0, 1, 0, 0, 1, 0, 0], bool)
    exit_ = np.array([0, 0, 0, 1, 0, 0, 1], bool)
    assert bc.hold_state(enter, exit_).tolist() == [0, 1, 1, 0, 1, 1, 0]
    # 같은 날 진입·청산 신호가 겹치면 보유 중일 땐 청산이 먼저
    assert bc.hold_state(np.array([1, 1, 0], bool), np.array([0, 1, 0], bool)).tolist() == [1, 0, 0]


def test_hold_days_window():
    ev = np.array([0, 1, 0, 0, 0, 0, 1, 0], bool)
    assert bc.hold_days(ev, 3).tolist() == [0, 1, 1, 1, 0, 0, 1, 1]


# ---------------------------------------------------------------- 캔들 패턴

def pad(rows):
    """앞에 6일 하락 추세를 붙여 맥락(직전 5일 하락)을 만든다."""
    pre = [(110 - i, 110.5 - i, 109 - i, 109.5 - i) for i in range(8)]
    return bars(pre + rows)


def test_bullish_engulfing_detected_in_downtrend():
    d = pad([(101.5, 102, 100.5, 101.0),                 # 음봉 (시 101.5 종 101)
             (100.6, 103.5, 100.4, 103.0)])              # 양봉이 몸통을 감쌈 (시 100.6<=101, 종 103>=101.5)
    s = bc.TECHNIQUES["engulfing"][2](d)["engulfing.pair"]
    assert s["bull"][-1] and not s["bear"][-1]


def test_hammer_and_doji_shapes():
    d = pad([(100.0, 100.2, 97.0, 100.1)])               # 몸통 작고 아랫꼬리 긴 망치
    s = bc.TECHNIQUES["hammer"][2](d)["hammer.hammer_hanging"]
    assert s["bull"][-1]
    d2 = pad([(100.0, 101.0, 99.0, 100.05)])
    assert bc.TECHNIQUES["doji"][2](d2)["doji.context"]["bull"][-1]


def test_morning_star_detected():
    d = pad([(104.0, 104.2, 99.8, 100.0),                # 큰 음봉
             (99.0, 99.4, 98.5, 99.1),                    # 작은 별, 종가보다 아래
             (99.5, 103.5, 99.3, 103.0)])                 # 큰 양봉이 1일 몸통 중간(102) 위로
    s = bc.TECHNIQUES["morning_star"][2](d)["morning_star.pair"]
    assert s["bull"][-1]


def test_three_white_soldiers_and_black_crows():
    up = [(98, 100.6, 97.9, 100.5), (100, 102.1, 99.9, 102), (101.5, 104.1, 101.4, 104), (103.5, 106.1, 103.4, 106)]
    s = bc.TECHNIQUES["three_soldiers"][2](bars(up))["three_soldiers.pair"]
    assert s["bull"][-1]
    dn = [(107.5, 107.6, 105.4, 105.5), (106, 106.1, 103.9, 104), (104.5, 104.6, 101.9, 102), (102.5, 102.6, 99.9, 100)]
    s2 = bc.TECHNIQUES["three_soldiers"][2](bars(dn))["three_soldiers.pair"]
    assert s2["bear"][-1]


def test_inside_bar_breakout_and_nr7():
    d = bars([(100, 105, 95, 102), (101, 103, 97, 100), (100, 106, 99, 105.5)])    # 모봉 -> 인사이드 -> 돌파
    s = bc.TECHNIQUES["inside_outside_bar"][2](d)["inside_outside_bar.inside_break"]
    assert s["bull"][-1]
    rows = [(100, 100 + r, 100 - r, 100) for r in (3, 3.5, 4, 3.2, 3.8, 3.6, 1.0)] + [(100, 103, 99.5, 102.5)]
    s2 = bc.TECHNIQUES["nr4_nr7"][2](bars(rows))
    assert s2["nr4_nr7.nr7"]["bull"][-1] and s2["nr4_nr7.nr4"]["bull"][-1]


def test_gap_rules_and_fill_flag():
    rows = [(100 + 0.1 * (i % 2), 101, 99, 100) for i in range(40)]
    rows += [(104.0, 105.0, 103.5, 104.8)]                # 위 갭 (고점 101 위 시가 104), 종가도 갭 위
    rows += [(104.5, 104.9, 100.5, 101.0)] + [(101, 102, 100.5, 101.5)] * 12   # 다음날 메워짐
    d = bars(rows)
    d.iloc[:40, d.columns.get_loc("v")] = 1e6
    d.iloc[40, d.columns.get_loc("v")] = 5e6                 # 큰 거래량
    s = bc.TECHNIQUES["gap"][2](d)["gap.breakaway"]
    assert s["bull"][40] and s["fill"][0][40]                 # 이탈 갭이고 10일 안에 메워졌다 (설명용 표지)


def test_lmw_classify_known_shapes():
    # 머리어깨: E1 고점 5, 저점 3, 머리 6, 저점 3, 어깨 5 (E1~E5)
    E_ = np.array([[5.0, 3.0, 6.0, 3.0, 5.0], [3.0, 5.0, 2.0, 5.0, 3.0]])
    pos = np.array([[2.0, 8.0, 14.0, 20.0, 26.0]] * 2)
    fm = np.array([True, False])
    c = bc.lmw_classify(E_, pos, fm)
    assert c["HS"][0] and not c["HS"][1]
    assert c["IHS"][1] and not c["IHS"][0]
    # 삼각 천정: 고점 내려가고 저점 올라감
    E2 = np.array([[10.0, 4.0, 9.0, 5.0, 8.0]])
    c2 = bc.lmw_classify(E2, np.array([[1.0, 5, 9, 13, 17]]), np.array([True]))
    assert c2["TTOP"][0] and not c2["BTOP"][0]
    # 쌍봉: 위치 차이 22 이상, 두 고점 1.5% 안
    E3 = np.array([[10.0, 7.0, 10.05, 8.0, 9.0]])
    c3 = bc.lmw_classify(E3, np.array([[2.0, 12, 26, 30, 33]]), np.array([True]))
    assert c3["DTOP"][0]


def test_lmw_patterns_runs_causally_and_finds_something_in_wave():
    c = synth(2500, seed=5)["c"].reset_index(drop=True)
    a = bc.lmw_patterns(c)
    b = bc.lmw_patterns(c.iloc[:2000])
    for k in a:
        assert np.array_equal(a[k][:1999], b[k][:1999])
    assert sum(int(v.sum()) for v in a.values()) > 0


# ---------------------------------------------------------------- 지표 계산·세금

def test_perf_basic_numbers_and_split():
    idx = pd.bdate_range("2005-01-03", periods=252 * 12)
    r = pd.Series(0.0004, index=idx)
    cash = pd.Series(0.0, index=idx)
    m = bc.perf(r, cash)
    assert m["cagr_net"] == pytest.approx((1.0004) ** 252 - 1, rel=0.02)
    assert m["mdd"] == pytest.approx(0.0, abs=1e-12) and m["pre_cagr"] is not None and m["post_cagr"] is not None
    assert m["cagr_tax"] < m["cagr_net"]
    bad = r.copy()
    bad[(bad.index.year == 2008)] = -0.002
    m2 = bc.perf(bad, cash)
    assert m2["worst_year_n"] == 2008 and m2["y2008"] < 0 and m2["mdd"] < -0.3


def test_event_stats_uses_next_open_and_declusters():
    n = 200
    O = np.full(n, 100.0)
    O[51:] = 101.0                                                   # t=50 신호 -> 51 시가 매수, 52(h=1) 시가 매도
    O[52:] = 103.0
    side = np.zeros(n, bool)
    side[50] = side[51] = True                                       # 겹치는 신호 두 개 (h=5, 21 에서는 하나만)
    dates = pd.bdate_range("2015-01-01", periods=n).to_numpy()
    st = bc.event_stats(side, O, 10, dates)["all"]
    assert st[1][0] == 2 and st[5][0] == 1 and st[21][0] == 1
    assert st[1][1] == pytest.approx((103 / 101 - 1) + 0.0)          # 50: 101->103, 51: 103->103
    base = bc.uncond_stats(O, 10, dates)["all"]
    assert base[1][0] > 100 and 0 <= base[1][2] <= 1


# ---------------------------------------------------------------- 다중비교

def test_reality_check_rejects_real_edge_but_not_noise():
    rng = np.random.default_rng(0)
    T, K = 3000, 60
    noise = rng.normal(0, 0.01, (T, K))
    assert bc.reality_check(noise, B=300)["p"] > 0.05
    edge = noise.copy()
    edge[:, 7] += 0.002                                              # 한 변형은 하루 +0.2% 우위
    r = bc.reality_check(edge, B=300)
    assert r["p"] < 0.05 and r["best"] == 7


def test_deflated_sharpe_drops_with_more_trials():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0006, 0.01, 2500)
    few = bc.deflated_sharpe(x, 2, 0.0004 ** 2)
    many = bc.deflated_sharpe(x, 500, 0.0004 ** 2)
    assert many < few
    assert bc.deflated_sharpe(rng.normal(0, 0.01, 2500), 100, 0.0004 ** 2) < 0.9
    assert bc.deflated_sharpe(np.zeros(100), 10, 1e-6) is None


def test_walk_forward_pick_uses_only_past_data():
    idx = pd.bdate_range("2000-01-03", "2012-12-31")
    rng = np.random.default_rng(3)
    a = pd.Series(rng.normal(0.0003, 0.01, len(idx)), index=idx)
    b = pd.Series(rng.normal(0.0003, 0.01, len(idx)), index=idx)
    net = pd.DataFrame({"a": a, "b": b})
    cash = pd.Series(0.0, index=idx)
    wf, picks = bc.walk_forward_pick(net, cash, first_year=2005, lookback=5)
    assert min(picks) == 2005 and wf.index.min().year == 2005
    for Y, name in picks.items():                                    # 그 해 선택은 그 해 이전 5년 샤프로만 정해졌다
        tr = net[(net.index.year >= Y - 5) & (net.index.year < Y)]
        sr = tr.mean() / tr.std()
        assert name == sr.idxmax()
    tampered = net.copy()
    tampered.loc[tampered.index.year >= 2008, "a"] += 0.01             # 미래를 바꿔도 2005~2007 선택은 그대로
    _, p2 = bc.walk_forward_pick(tampered, cash, 2005, 5)
    assert all(p2[y] == picks[y] for y in (2005, 2006, 2007))


def test_spearman():
    assert bc.spearman([1, 2, 3, 4, 5, 6], [2, 4, 6, 8, 10, 12]) == pytest.approx(1.0)
    assert bc.spearman([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]) == pytest.approx(-1.0)


# ---------------------------------------------------------------- 자료

def test_clean_prices_adjusts_ohlc_by_adj_factor():
    idx = pd.bdate_range("2020-01-01", periods=5)
    cols = pd.MultiIndex.from_product([["Adj Close", "Close", "High", "Low", "Open", "Volume"], ["X"]])
    raw = pd.DataFrame(np.array([[50, 100, 102, 98, 99, 1000]] * 5, float), index=idx, columns=cols)
    d = bc.clean_prices(raw)
    assert d["c"].iloc[0] == 50 and d["o"].iloc[0] == pytest.approx(49.5) and d["h"].iloc[0] == pytest.approx(51)
    raw.iloc[2, 0] = np.nan                                           # 가격이 없는 날은 뺀다
    assert len(bc.clean_prices(raw)) == 4


def test_pick_stocks_filters_symbols(tmp_path):
    p = tmp_path / "u.csv"
    p.write_text("built,symbol,name,exchange,market_cap,price,avg_dollar_volume,sector,target\n"
                 "x,AAA,a,NYSE,300,1,1,,old\nx,BRK.B,b,NYSE,900,1,1,,old\nx,ZZZ,z,NYSE,1000,1,1,,new\nx,W^X,w,NYSE,800,1,1,,old\n", encoding="utf-8")
    assert bc.pick_stocks(p, pool=5) == ["BRK-B", "AAA"]


def test_json_clean_handles_nan():
    out = bc._clean({"a": float("nan"), "b": [1.0, float("inf")], "c": {"d": np.float64("nan")}})
    assert out == {"a": None, "b": [1.0, None], "c": {"d": None}}
