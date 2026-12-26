import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import rise_signals as rs  # noqa: E402


def test_holm_basic():
    out = rs.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(out["a"] - 0.03) < 1e-12          # 3 * 0.01
    assert abs(out["c"] - 0.06) < 1e-12          # max(0.03, 2*0.03)
    assert abs(out["b"] - 0.06) < 1e-12          # 단조: 앞선 값보다 작아지지 않는다
    assert all(v <= 1 for v in out.values())


def test_weekly_auc_perfect_and_random():
    idx = pd.date_range("2020-01-05", periods=3, freq="7D")
    cols = list("abcdef")
    score = pd.DataFrame([[1, 2, 3, 4, 5, 6]] * 3, index=idx, columns=cols, dtype=float)
    rose = pd.DataFrame([[0, 0, 0, 1, 1, 1]] * 3, index=idx, columns=cols, dtype=float)
    valid = score.notna()
    auc, P, N = rs.weekly_auc(score, rose, valid)
    assert np.allclose(auc, 1.0) and np.allclose(P, 3) and np.allclose(N, 3)
    inv, _, _ = rs.weekly_auc(-score, rose, valid)
    assert np.allclose(inv, 0.0)
    tie, _, _ = rs.weekly_auc(score * 0, rose, valid)
    assert np.allclose(tie, 0.5)                  # 동점이면 동전 던지기
    # 유효하지 않은 칸은 무시
    v2 = valid.copy()
    v2.iloc[0, 0] = False
    a2, P2, N2 = rs.weekly_auc(score, rose, v2)
    assert P2.iloc[0] == 3 and N2.iloc[0] == 2


def test_weekly_auc_matches_bruteforce():
    rng = np.random.default_rng(3)
    s = rng.normal(size=60)
    y = (rng.uniform(size=60) < 0.5).astype(float)
    df = pd.DataFrame([s], columns=range(60))
    r = pd.DataFrame([y], columns=range(60))
    a, _, _ = rs.weekly_auc(df, r, df.notna())
    pos, neg = s[y == 1], s[y == 0]
    brute = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg])
    assert abs(a.iloc[0] - brute) < 1e-12


def test_size_cost_tiers():
    c = rs.size_cost([5e8, 5e9, 5e10, np.nan])
    assert np.allclose(c, [0.0060, 0.0025, 0.0010, 0.0060])


def test_boot_mean_detects_shift_and_null():
    rng = np.random.default_rng(0)
    x = rng.normal(0.02, 0.05, 400)
    r = rs.boot_mean(x, 8, B=500)
    assert r["p"] < 0.01 and r["lo"] > 0
    z = rng.normal(0.0, 0.05, 400)
    assert rs.boot_mean(z, 8, B=500)["p"] > 0.05
    assert rs.boot_mean(np.array([0.1, 0.2]), 8)["p"] != rs.boot_mean(np.array([0.1, 0.2]), 8)["p"]      # 표본이 모자라면 NaN


def test_quintile_and_leg_cost():
    pr = pd.DataFrame([np.linspace(0.1, 1.0, 10)], columns=range(10))
    valid = pr.notna()
    top, bot = rs.quintile_masks(pr, valid)
    assert top.sum(axis=1).iloc[0] == 2 and bot.sum(axis=1).iloc[0] == 2
    fwd = pd.DataFrame([np.arange(10) / 100.0], columns=range(10))
    cost = pd.DataFrame([[0.01] * 10], columns=range(10))
    prev = pd.DataFrame(False, index=top.index, columns=top.columns)
    g, c = rs.leg_return_cost(top, prev, fwd, cost)
    assert abs(g.iloc[0] - 0.085) < 1e-12 and abs(c.iloc[0] - 0.02) < 1e-12    # 둘 다 새로 담음: 0.01 x 2
    prev2 = top.copy()
    g2, c2 = rs.leg_return_cost(top, prev2, fwd, cost)
    assert c2.iloc[0] == 0.0                                                   # 그대로 들고 있으면 비용 없음


def test_asof_snapshots_no_lookahead():
    rows = []
    ends = pd.to_datetime(["2020-03-31", "2020-06-30", "2020-09-30", "2020-12-31", "2021-03-31"])
    avail = pd.to_datetime(["2020-05-10", "2020-08-10", "2020-11-10", "2021-02-20", "2021-05-10"])
    for e, a, ni in zip(ends, avail, [10, 20, 30, 40, 50]):
        rows.append({"key": "AAA", "end": e, "avail": a, "ni": float(ni), "opinc": float(ni), "assets": 100.0, "equity": 50.0})
    rows = pd.DataFrame(rows)
    weeks = pd.date_range("2021-01-03", "2021-07-04", freq="7D")
    m = rs.asof_snapshots(rows, weeks)
    ttm = m["ttm_ni"]["AAA"]
    # 4분기 합(10+20+30+40=100)은 마지막 분기 공시일(2021-02-20) 뒤에야 보인다
    assert ttm[weeks < pd.Timestamp("2021-02-28")].isna().all()
    assert ttm[(weeks >= pd.Timestamp("2021-02-28")) & (weeks < pd.Timestamp("2021-05-17"))].eq(100).all()
    assert ttm[weeks >= pd.Timestamp("2021-05-17")].eq(140).all()               # 20+30+40+50
    # 기준일이 너무 오래되면(460일 넘게) 버린다
    far = pd.date_range("2022-08-07", periods=2, freq="7D")
    assert rs.asof_snapshots(rows, far)["ttm_ni"]["AAA"].isna().all()


def test_walk_select_uses_only_past():
    weeks = pd.date_range("2018-01-07", periods=300, freq="7D")
    good = pd.Series(0.55, index=weeks)
    bad = pd.Series(0.45, index=weeks)
    sel = rs.ols_walk_select({"momentum": good, "size": bad}, 4, [2018, 2019, 2020])
    assert sel[2018] == []                                           # 과거가 없다
    assert sel[2019] == [] or sel[2019] == ["momentum"]
    assert sel[2020] == ["momentum"]
    # 미래 값이 바뀌어도 앞선 해의 선택은 안 바뀐다
    flipped = good.copy()
    flipped[weeks >= pd.Timestamp("2020-01-01")] = 0.3
    sel2 = rs.ols_walk_select({"momentum": flipped, "size": bad}, 4, [2019, 2020])
    assert sel2[2020] == ["momentum"] and sel2[2019] == sel[2019]


def test_combo_requires_min_signals():
    idx = pd.date_range("2020-01-05", periods=1, freq="7D")
    cols = list("abc")
    full = pd.DataFrame([[0.1, 0.5, 0.9]], index=idx, columns=cols)
    part = pd.DataFrame([[np.nan, 0.5, 0.9]], index=idx, columns=cols)
    ranks = {"momentum": full, "reversal": full, "lowvol": full, "size": part, "quality": part, "value": part}
    valid = full.notna()
    sc = rs.make_combo(ranks, rs.SIGNALS, valid, min_n=4)
    assert np.isnan(sc["a"].iloc[0])                   # a 는 신호가 3개뿐이라 합성에서 빠진다
    assert abs(sc["c"].iloc[0] - 0.9) < 1e-12
    assert abs(sc["b"].iloc[0] - (3 * 0.5 + 3 * 0.5) / 6) < 1e-12
    sc2 = rs.make_combo(ranks, rs.SIGNALS, valid, min_n=6)
    assert np.isnan(sc2["a"].iloc[0]) and not np.isnan(sc2["c"].iloc[0])


def test_dilute_moves_toward_coin_flip():
    idx = pd.date_range("2020-01-05", periods=3, freq="7D")
    df = pd.DataFrame({"auc": 0.6, "n": 100.0, "rose_rate": 0.5, "ls_net": 0.05, "top_net": 0.07, "mkt": 0.03}, index=idx)
    C = {"fail_cnt": {4: pd.Series(20.0, index=idx)}, "merge_cnt": {4: pd.Series(0.0, index=idx)}, "merger_rate": {4: 0.5},
         "terminal": {"파산": -0.7, "상장 요건 미달·자진": -0.3, "기타(사유 불명)": -0.3, "인수합병": 0.0},
         "synth_reason": {"파산": 1, "상장 요건 미달·자진": 1, "기타(사유 불명)": 0, "인수합병": 5}}
    auc_d, ls_d, top_d, mkt_d, rf = rs.dilute(df, C, 4, pd.Series(1.0, index=idx))
    assert (auc_d < 0.6).all() and (auc_d > 0.5).all()
    assert (ls_d < 0.05).all() and (ls_d > 0).all()
    assert abs(rf - (-0.5)) < 1e-12
    assert (mkt_d < 0.03).all()
