import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))
import backtest_regime as br  # noqa: E402
import regime_lib as rl  # noqa: E402


def make_df(close, noise=0.004, seed=0):
    rng = np.random.default_rng(seed)
    close = np.asarray(close, float)
    op = np.r_[close[0], close[:-1]] * (1 + rng.normal(0, noise / 4, len(close)))
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, noise, len(close))))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, noise, len(close))))
    idx = pd.bdate_range("2000-01-03", periods=len(close))
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close}, index=idx)


def random_walk(n, drift=0.0, vol=0.01, seed=1):
    r = np.random.default_rng(seed).normal(drift, vol, n)
    return 100 * np.exp(np.cumsum(r))


def trending(n=1500):
    return make_df(100 * np.exp(np.linspace(0, 3, n)) * (1 + 0.003 * np.sin(np.arange(n))), seed=2)


def sideways(n=1500):
    rng = np.random.default_rng(3)
    x = np.zeros(n)
    for i in range(1, n):                                           # 평균으로 되돌아오는 과정 (OU)
        x[i] = 0.85 * x[i - 1] + rng.normal(0, 1.0)
    return make_df(100 + 2.0 * x, seed=3)


# ── 지표 ──
def test_indicator_ranges():
    df = make_df(random_walk(800))
    c, h, l = df["close"], df["high"], df["low"]
    r = rl.rsi(c).dropna()
    assert ((r >= 0) & (r <= 100)).all()
    adx, pdi, mdi = rl.adx_di(h, l, c)
    assert ((adx.dropna() >= 0) & (adx.dropna() <= 100)).all()
    assert ((rl.efficiency_ratio(c).dropna() >= 0) & (rl.efficiency_ratio(c).dropna() <= 1 + 1e-9)).all()
    st = rl.stochastic_k(h, l, c).dropna()
    assert ((st >= -1e-9) & (st <= 100 + 1e-9)).all()
    wr = rl.williams_r(h, l, c).dropna()
    assert ((wr <= 1e-9) & (wr >= -100 - 1e-9)).all()
    assert rl.choppiness(h, l, c).dropna().between(0, 100).all()


def test_rsi_extremes():
    up = pd.Series(np.arange(1, 60, dtype=float))
    assert rl.rsi(up).iloc[-1] > 99
    assert rl.rsi(up[::-1].reset_index(drop=True)).iloc[-1] < 1


# ── 과거 자료만 쓰는가 (미래를 잘라도 과거 값은 그대로) ──
def test_no_lookahead_in_regime_and_signals():
    df = make_df(random_walk(1200, seed=5))
    cut = 900
    a_full = rl.Asset("x", df, 252, 0.0)
    a_cut = rl.Asset("x", df.iloc[:cut], 252, 0.0)
    for clf in rl.CLASSIFIERS:
        assert (a_full.regime[clf][:cut] == a_cut.regime[clf]).all(), clf
    for osc in rl.OSCILLATORS:
        for mode in rl.OSC_MODES:
            assert (a_full.osc_pos("vote_major", osc, mode)[:cut] == a_cut.osc_pos("vote_major", osc, mode)).all()
            assert (a_full.osc_pos(None, osc, mode)[:cut] == a_cut.osc_pos(None, osc, mode)).all()
    for t in rl.TREND_ENGINES:
        assert (a_full.trend[t][:cut] == a_cut.trend[t]).all()


def test_fill_at_next_open_and_cost():
    df = make_df(np.linspace(100, 200, 700), noise=0.0)
    a = rl.Asset("x", df, 252, 0.0)
    p = np.zeros(a.n, dtype=np.int8)
    k = a.warm + 10
    p[k:k + 5] = 1                                     # 봉 k 종가에서 결정 -> 봉 k+1 시가 매수 -> 봉 k+6 시가 매도
    g, t, pp, h = a.sim(p)
    r = g - 0.001 * t
    o = a.o
    i = k - a.warm
    expected = o[k + 2] / o[k + 1] - 1 - 0.001                      # 첫 보유 봉: 진입 비용
    assert r[i] == pytest.approx(expected)
    assert g[i - 1] == 0 and g[i + 5] == 0                             # 결정 전·후는 현금
    assert t[i] == 1 and t[i + 5] == 1                                 # 진입·청산 회전
    assert a.times[i] == df.index[k + 1]                               # 수익은 보유 시작 봉에 귀속


def test_short_cost_and_flip_turnover():
    df = make_df(random_walk(600, seed=7), noise=0.0)
    a = rl.Asset("x", df, 252, 0.05)
    p = np.zeros(a.n, dtype=np.int8)
    p[a.warm + 5] = 1
    p[a.warm + 6] = -1
    g, t, _, _ = a.sim(p)
    assert t[5] == 1 and t[6] == 2 and t[7] == 1                      # 롱->숏은 두 번 거래한 셈
    assert g[6] == pytest.approx(-a.hold[a.warm + 6] - 0.05 / 252)


# ── 장세 판정 ──
def test_trending_data_is_mostly_up_and_sideways_data_mostly_not_trend():
    up = rl.Asset("u", trending(), 252, 0.0)
    sd = rl.Asset("s", sideways(), 252, 0.0)
    for clf in ("adx", "ma200", "vote_major"):
        reg_up = up.regime[clf][400:]
        assert (reg_up == rl.UP).mean() > 0.5, clf
        assert (reg_up == rl.DOWN).mean() < 0.05
    assert (sd.regime["er"][400:] == rl.SIDE).mean() > 0.6
    assert (sd.regime["ma200"][400:] == rl.UP).mean() < 0.2


def test_vote_requires_agreement_and_unclear_is_default():
    a = rl.Asset("u", trending(), 252, 0.0)
    four = np.stack([a.raw[k] for k in ("adx", "ma200", "er", "chop")])
    for i in range(400, 1400, 37):
        v = four[:, i]
        for r in (rl.UP, rl.DOWN, rl.SIDE):
            if a.raw["vote_strict"][i] == r:
                assert (v == r).sum() >= 3
            if a.raw["vote_major"][i] == r:
                assert (v == r).sum() >= 2 and all(x in (r, rl.UNC) for x in v)
    assert (a.raw["adx"][:20] == rl.UNC).all()                          # 워밍업은 불분명 = 현금


def test_hysteresis_confirm_and_min_hold():
    U, S = rl.UP, rl.SIDE
    raw = np.array([U] * 10 + [S, U, S, U, S, U] + [S] * 10)         # 번갈아 나오는 것은 무시
    out = rl.hysteresis(raw, confirm=3, min_hold=5)
    assert out[0] == rl.UNC and out[2] == U                           # 3봉 연속 후 UP
    assert (out[10:16] == U).all()                                    # 깜빡임에 안 바뀜
    assert out[-1] == S
    # 불분명은 즉시 반영
    raw2 = np.array([U] * 10 + [rl.UNC] + [U] * 2)
    o2 = rl.hysteresis(raw2, 3, 5)
    assert o2[9] == U and o2[10] == rl.UNC and o2[11] == rl.UNC and o2[12] == rl.UNC
    # min_hold: 막 바뀐 직후엔 반대 신호가 3번 연속 나와도 min_hold 봉 전에는 못 바꾼다
    raw3 = np.array([U] * 3 + [S] * 3 + [U] * 20)
    o3 = rl.hysteresis(raw3, 3, 5)
    assert o3[2] == U and o3[5] == U


# ── 엔진 ──
def test_oscillator_only_trades_in_sideways_and_exits_when_regime_leaves():
    x = np.array([50, 25, 28, 45, 55, 20, 25, 40, 60, 80, 60, 45.0])
    side = np.array([rl.SIDE] * 12)
    p = rl.gated_oscillator(x, side, "rsi", "long")
    assert list(p) == [0, 1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0]            # 30 아래에서 사고 50 위에서 판다 (공매도 없음)
    p2 = rl.gated_oscillator(x, side, "rsi", "longshort")
    assert p2[9] == -1 and p2[10] == -1 and p2[11] == 0               # 70 위에서 공매도, 50 아래에서 청산
    reg = side.copy()
    reg[2:] = rl.UP                                                    # 장세가 바뀌면 즉시 정리
    p3 = rl.gated_oscillator(x, reg, "rsi", "long")
    assert list(p3) == [0, 1] + [0] * 10
    assert (rl.gated_oscillator(x, np.full(12, rl.UNC), "rsi", "long") == 0).all()


def test_trend_gating_by_regime():
    state = np.array([1, 1, -1, -1, 1, -1])
    reg = np.array([rl.UP, rl.DOWN, rl.DOWN, rl.UP, rl.SIDE, rl.UNC])
    assert list(rl.gated_trend(state, reg, "cash")) == [1, 0, 0, 0, 0, 0]
    assert list(rl.gated_trend(state, reg, "short")) == [1, 0, -1, 0, 0, 0]


def test_trend_engine_beats_oscillator_on_trend_and_reverse_on_sideways():
    for df, trend_wins in ((trending(), True), (sideways(), False)):
        a = rl.Asset("x", df, 252, 0.0)
        fam = rl.Family("f", [a], 252, "2100-01-01", "2101-01-01")
        tr = fam.evaluate(("always_trend", "macross", "long"), 0.0, "dev")["cagr"]
        osc = fam.evaluate(("always_osc", "rsi", "long"), 0.0, "dev")["cagr"]
        assert (tr > osc) == trend_wins


def test_all_specs_unique_and_counted():
    specs = rl.all_specs()
    keys = [rl.spec_key(s) for s in specs]
    assert len(keys) == len(set(keys))
    n_combo = len(rl.CLASSIFIERS) * len(rl.OSCILLATORS) * len(rl.OSC_MODES) * len(rl.TREND_ENGINES) * len(rl.DOWN_MODES)
    assert sum(s[0] == "combo" for s in specs) == n_combo == 420
    assert len(specs) == 1 + 10 + 6 + 7 * (10 + 6) + 420


def test_position_never_in_wrong_regime():
    a = rl.Asset("x", make_df(random_walk(1500, seed=11)), 252, 0.0)
    for clf in ("adx", "vote_major"):
        reg = a.regime[clf]
        osc = a.osc_pos(clf, "rsi", "longshort")
        tr = a.trend_pos(clf, "macross", "short")
        assert (osc[reg != rl.SIDE] == 0).all()
        assert (tr[(reg != rl.UP) & (reg != rl.DOWN)] == 0).all()
        assert (tr[reg == rl.UP] >= 0).all() and (tr[reg == rl.DOWN] <= 0).all()
        assert (np.abs(a.position(("combo", clf, "rsi", "longshort", "macross", "short"))) <= 1).all()
        assert ((osc != 0) & (tr != 0)).sum() == 0


# ── 성과·통계 ──
def test_perf_and_drawdown():
    r = np.array([0.1, -0.5, 0.2] + [0.0] * 40)
    assert rl.max_drawdown(r) == pytest.approx(-0.5)
    p = rl.perf(np.full(252, 0.001), 252)
    assert p["cagr"] == pytest.approx(1.001 ** 252 - 1)


def test_episodes_win_rate():
    p = np.array([0, 1, 1, 0, -1, -1, 0, 1, 0.0])
    h = np.array([0, .02, .01, 0, .03, .01, 0, .01, 0])
    n, w = rl.episodes(p, h, 0.0)
    assert (n, w) == (3, 2)                                           # 롱 +3% 승, 숏 -4% 패, 롱 +1% 승


def test_holm_and_newey_west():
    adj = rl.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert all(a >= p for a, p in zip(adj, [0.01, 0.04, 0.03]))
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 4000)
    y = 0.5 * x + 0.0005 + rng.normal(0, 0.002, 4000)
    res = rl.newey_west_alpha(y, x, 10)
    assert res["beta"] == pytest.approx(0.5, abs=0.05) and res["t"] > 3 and res["p"] < 0.01
    null = rl.newey_west_alpha(0.5 * x + rng.normal(0, 0.002, 4000), x, 10)
    assert abs(null["t"]) < 3.5


def test_family_basket_and_break_even():
    a = rl.Asset("x", make_df(random_walk(1500, drift=0.0004, seed=4)), 252, 0.0)
    b = rl.Asset("y", make_df(random_walk(1300, drift=0.0004, seed=5)), 252, 0.0)
    fam = rl.Family("f", [a, b], 252, "2004-12-31", "2005-01-01")
    spec = ("always_trend", "macross", "long")
    G, Tn, parts = fam.basket(spec)
    m0 = fam.summarize(G, Tn, parts, 0.0, "all", with_trades=True)
    m1 = fam.summarize(G, Tn, parts, 0.01, "all")
    assert m1["cagr"] < m0["cagr"] and m0["trades"] > 0 and 0 <= m0["time_in_market"] <= 1
    be = fam.break_even(G, Tn, "all")
    assert be["zero_bp"] is None or be["zero_bp"] >= 0
    # 윈도우 분할은 겹치지 않는다
    assert not (fam.dev & fam.hold).any()
    assert br.calmar({"cagr": 0.1, "mdd": -0.2}) == pytest.approx(0.5)


def test_classifier_diag_shares_sum_to_one():
    a = rl.Asset("x", trending(), 252, 0.0)
    fam = rl.Family("f", [a], 252, "2100-01-01", "2101-01-01")
    d = fam.classifier_diag("adx", "dev")
    assert sum(v["share"] for v in d.values()) == pytest.approx(1.0)
    assert d["UP"]["fwd_up_share"] is None or d["UP"]["fwd_up_share"] > 0.5


def test_lock_matches_code_and_cannot_be_opened_twice(tmp_path):
    lock = br.load_lock()
    br.check_lock(lock)                                                # 코드 선언 = 잠근 값
    assert lock["opened"] is None or isinstance(lock["opened"], str)
    p = tmp_path / "lock.json"
    p.write_text(json.dumps({**lock, "opened": None}), encoding="utf-8")
    t = br.open_holdout(p)
    assert json.loads(p.read_text(encoding="utf-8"))["opened"] == t
    with pytest.raises(SystemExit):
        br.open_holdout(p)
    bad = {**lock, "split": {"dev_end": "2020-12-31", "holdout_start": "2021-01-01"}}
    with pytest.raises(SystemExit):
        br.check_lock(bad)


def test_replica_portfolio_runs_and_rebalances_yearly():
    idx = pd.bdate_range("2019-01-01", periods=600)
    def fr(seed):
        c = random_walk(600, 0.0003, 0.008, seed)
        return pd.DataFrame({"open": c, "close": c}, index=idx)
    frames = {t: fr(i) for i, t in enumerate(("SPY", "TLT", "GLD", "IEF"))}
    s = rl.replica_portfolio(frames, None)
    assert len(s) == 599 and s.notna().all()
    btc = fr(9)
    s2 = rl.replica_portfolio(frames, btc)
    assert len(s2) == len(s)
    assert (s.values != s2.values).any()


def test_pick_finalists_uses_only_given_rows():
    rows = {"bh": {"spec": ["bh"], "cagr": .1, "sharpe": .5, "mdd": -.5, "alpha_t": 0.0}}
    for i, sp in enumerate([("always_osc", "rsi", "long"), ("always_trend", "macd", "long"), ("combo", "adx", "rsi", "long", "macd", "cash"),
                            ("combo", "er", "rsi", "long", "macd", "cash"), ("osc_only", "er", "cci", "long"), ("trend_only", "er", "macd", "cash")]):
        rows["|".join(sp)] = {"spec": list(sp), "cagr": .06 + .01 * i, "sharpe": .3 + .1 * i, "mdd": -.2 - .01 * i, "alpha_t": float(i)}
    fin, base = br.pick_finalists(rows, 0.1)
    assert len({f["key"] for f in fin}) == len(fin) and 3 <= len(fin) <= 6
    assert [b["key"] for b in base][0] == "bh" and len(base) == 3
