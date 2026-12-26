import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import market_drop_risk as m  # noqa: E402


def test_holm_basic():
    out = m.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(out["a"] - 0.03) < 1e-12
    assert abs(out["c"] - 0.06) < 1e-12
    assert abs(out["b"] - 0.06) < 1e-12
    assert all(v <= 1 for v in out.values())


def test_forward_drawdown_path_min_not_endpoint():
    dates = pd.date_range("2020-01-01", periods=400, freq="D").values
    lvl = np.full(400, 100.0)
    lvl[50] = 80.0            # 중간에 바닥, 끝에서는 회복
    wk = dates[[0, 10]]
    dd = m.forward_drawdown(dates, lvl, wk, 26)        # 26주 = 182일
    assert abs(dd[0] - (-0.20)) < 1e-12 and abs(dd[1] - (-0.20)) < 1e-12
    # 자료가 그 기간을 다 덮지 못하면 NaN (미래를 모르면 라벨을 만들지 않는다)
    late = m.forward_drawdown(dates, lvl, dates[[300]], 26)
    assert np.isnan(late[0])
    # 오늘 종가 자체는 포함하지 않는다: 오늘이 바닥이면 이후 낙폭은 0 이하가 아닌 0 이상 쪽
    lvl2 = np.linspace(100, 200, 400)
    assert m.forward_drawdown(dates, lvl2, dates[[0]], 26)[0] > 0


def test_sahm_gap_matches_definition():
    idx = pd.date_range("2000-01-01", periods=30, freq="MS")
    un = pd.Series([4.0] * 20 + [4.0, 4.3, 4.6, 5.0, 5.4, 5.8, 6.0, 6.0, 6.0, 6.0], index=idx)
    g = m.sahm_gap(un)
    assert g.iloc[:14].isna().all()                      # 15개월 전에는 값이 없다
    a3 = un.rolling(3).mean()
    assert abs(g.iloc[25] - (a3.iloc[25] - a3.iloc[13:25].min())) < 1e-12   # 직전 12개월의 최저(자신 제외)
    assert g.iloc[25] >= 0.5


def test_expanding_pct_uses_no_future():
    x = np.array([1.0, 5.0, 3.0, np.nan, 2.0, 9.0])
    a = m.expanding_pct(x)
    y = x.copy()
    y[4:] = [100.0, -100.0]                              # 미래 값을 바꿔도
    b = m.expanding_pct(y)
    assert np.allclose(a[:4], b[:4], equal_nan=True)    # 과거 값은 그대로
    assert a[0] == 1.0 and a[1] == 1.0 and abs(a[2] - 2 / 3) < 1e-12 and np.isnan(a[3])


def test_auc_score_perfect_random_ties():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert m.auc_score([1, 2, 3, 4, 5, 6], y) == 1.0
    assert m.auc_score([6, 5, 4, 3, 2, 1], y) == 0.0
    assert m.auc_score(np.zeros(6), y) == 0.5
    assert np.isnan(m.auc_score([1, 2, 3], [0, 0, 0]))


def test_episodes_and_alarm_stats():
    y = np.zeros(100, int)
    y[10:15] = 1
    y[20:22] = 1                  # 틈 5주 -> 같은 사건
    y[80:85] = 1                  # 새 사건
    assert m.episodes(y == 1, 26) == [(10, 21), (80, 84)]
    alarm = np.zeros(100, bool)
    alarm[12] = True              # 첫 사건 포착
    alarm[40:45] = True           # 헛경보
    alarm[60] = True              # 헛경보 (틈 15주 > 8)
    s = m.alarm_stats(alarm, y)
    assert s["crash_episodes"] == 2 and s["caught"] == 1
    assert s["alarm_episodes"] == 3 and s["false_alarm_episodes"] == 2
    assert abs(s["false_per_caught"] - 2.0) < 1e-12 and abs(s["false_per_crash"] - 1.0) < 1e-12


def test_state_probs_shrinks_to_base():
    st = np.array([0] * 100 + [1] * 100)
    y = np.array([0] * 100 + [1] * 50 + [0] * 50)
    p, base = m.state_probs(st, y, np.array([0, 1, 2]))
    assert abs(base - 0.25) < 1e-12
    assert p[0] < base < p[1]
    assert abs(p[2] - base) < 1e-12                      # 본 적 없는 상태는 기본 비율


def test_brier_logloss():
    assert m.brier([0.5, 0.5], [0, 1]) == 0.25
    assert abs(m.logloss([0.5, 0.5], [0, 1]) - np.log(2)) < 1e-12


def _synthetic_panel():
    idx = pd.date_range("1985-01-04", "2019-12-27", freq="7D")
    rng = np.random.default_rng(1)
    P = pd.DataFrame({"date": idx, "y_sp500_26_10": rng.integers(0, 2, len(idx)).astype(float)}, index=idx)
    state = rng.integers(0, 2, len(idx))
    return P, {"r": (state, state.astype(float))}


def test_walk_forward_never_trains_on_unfinished_outcomes():
    P, cols = _synthetic_panel()
    df = m.walk_forward(P, "sp500", 26, 0.10, "r", cols)
    assert len(df) > 0 and df["year"].min() >= 1995       # 최소 10년 학습
    y = P["y_sp500_26_10"].to_numpy()
    st = cols["r"][0]
    Y = 2010
    start = np.datetime64("2010-01-01")
    tr = (P["date"].to_numpy() + np.timedelta64(7 * 26, "D")) <= start
    te = (P["date"].dt.year == Y).to_numpy()
    p, base = m.state_probs(st[tr], y[tr], st[te])
    got = df[df["year"] == Y]
    assert np.allclose(got["p_rule"].to_numpy(), p) and np.allclose(got["p_base"].to_numpy(), base)
    # 시험 연도 안/이후의 결과를 바꿔도 그 해 예측은 변하지 않는다
    P2 = P.copy()
    P2.loc[P2["date"] >= "2009-07-10", "y_sp500_26_10"] = 1.0 - P2.loc[P2["date"] >= "2009-07-10", "y_sp500_26_10"]
    got2 = m.walk_forward(P2, "sp500", 26, 0.10, "r", cols)
    g2 = got2[got2["year"] == Y]
    assert np.allclose(g2["p_rule"].to_numpy(), got["p_rule"].to_numpy())


def test_boot_brier_skill_signs():
    rng = np.random.default_rng(0)
    y = (rng.random(800) < 0.3).astype(float)
    base = np.full(800, 0.3)
    good = np.where(y == 1, 0.6, 0.15)                   # 정답을 아는 척하는 예측(누수 예시)
    bad = np.where(y == 1, 0.1, 0.5)
    g = m.boot_brier_skill(good, base, y, 52, 200)
    b = m.boot_brier_skill(bad, base, y, 52, 200)
    assert g["bss"] > 0 and g["p"] < 0.05
    assert b["bss"] < 0 and b["p"] > 0.5


def test_asof_series_respects_lag():
    s = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-01", "2020-02-01"]))
    when = pd.to_datetime(["2020-01-31", "2020-02-03", "2020-03-10"])
    out = m.asof_series(s, when, 5)                      # 2월 1일 값은 2월 6일부터
    assert out.tolist() == [1.0, 1.0, 2.0]
    assert np.isnan(m.asof_series(s, pd.to_datetime(["2020-01-02"]), 5)[0])


def test_criteria_are_fixed_before_results():
    assert m.CRIT_ALPHA == 0.05 and m.CRIT_AUC == 0.60 and m.CRIT_ERA_MIN == 2 and m.CRIT_LOO is True
    assert m.CRIT_CATCH == 0.60 and m.CRIT_FALSE_PER_CATCH == 3.0
    assert len(m.TARGETS) == 8 and len(m.RULES) == 12


def test_verdict_requires_every_criterion():
    res = {"bss": 0.05, "auc": 0.7, "auc_lo": 0.55, "eras": {"a": {"crash_episodes": 2, "bss": 0.1}, "b": {"crash_episodes": 3, "bss": 0.1}},
           "leave_one_episode_out": [{"bss_without": 0.02}], "alarm": {"crash_episodes": 5, "caught": 4, "false_per_caught": 1.0}}
    v = m.verdict(res, 0.01)
    assert v["beats_base_rate_stably"] and v["usable_as_risk_line"]
    assert not m.verdict(res, 0.2)["beats_base_rate_stably"]                      # Holm p 가 크면 탈락
    res2 = dict(res, eras={"a": {"crash_episodes": 2, "bss": 0.1}, "b": {"crash_episodes": 3, "bss": -0.01}})
    assert not m.verdict(res2, 0.01)["beats_base_rate_stably"]                   # 한 시대라도 음수면 탈락
    res3 = dict(res, leave_one_episode_out=[{"bss_without": -0.01}])
    assert not m.verdict(res3, 0.01)["beats_base_rate_stably"]


def test_markdown_tables_have_no_tilde():
    src = (ROOT / "research" / "market_drop_risk.py").read_text(encoding="utf-8")
    body = src.split("def markdown_tables", 1)[1].split("def update_doc", 1)[0]
    assert "~" not in body
    assert "~" not in m.RULE_KO.__repr__()
