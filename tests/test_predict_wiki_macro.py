import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "research"))
import predict_wiki_macro as pw  # noqa: E402


def wide(n=80, seed=0):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2016-01-03", periods=n, freq="7D")
    return pd.DataFrame({"AAA": rng.integers(80, 120, n), "BBB": rng.integers(1000, 1200, n)}, index=weeks)


def test_wiki_features_use_only_past_for_baselines_and_lag_shifts_by_one_week():
    w = wide()
    base = pw.wiki_features(w, None).set_index(["week", "ticker"])
    w2 = w.copy()
    w2.iloc[-1, 0] = 100000                                         # 마지막 주 값만 바꿔도
    chg = pw.wiki_features(w2, None).set_index(["week", "ticker"])
    early = base.index.get_level_values("week") < w.index[-1]
    same = base[early].fillna(-1).equals(chg[early].fillna(-1))     # 그 전 주의 어떤 특성도 달라지면 안 된다 (미래 누설 없음)
    assert same
    last = (w.index[-1], "AAA")
    assert chg.loc[last, "spike"] == 1.0 and chg.loc[last, "rel8"] > 5
    nxt = base.xs("AAA", level="ticker")
    assert np.allclose(nxt["rel8_lag1"].iloc[1:].to_numpy(float), nxt["rel8"].iloc[:-1].to_numpy(float), equal_nan=True)


def test_spike_needs_2x_baseline_and_not_tiny_baseline():
    w = wide()
    w.iloc[60, 0] = 105 * 3
    f = pw.wiki_features(w, None).set_index(["week", "ticker"])
    assert f.loc[(w.index[60], "AAA"), "spike"] == 1.0
    assert f.loc[(w.index[59], "AAA"), "spike"] == 0.0
    w3 = wide()
    w3.iloc[:60, 0] = 1                                              # 평소 1 -> 52주 최고의 5% 에 못 미치는 기준선이어도 최고가 1 이면 기준선 >= 5% 지만
    w3.iloc[30, 0] = 1000                                            # 큰 값이 있었던 뒤 평소가 낮아지면 (기준선 < 최고의 5%) 급증으로 치지 않는다
    w3.iloc[40:60, 0] = 2
    w3.iloc[61, 0] = 9
    f3 = pw.wiki_features(w3, None).set_index(["week", "ticker"])
    assert f3.loc[(w3.index[61], "AAA"), "spike"] == 0.0


def test_macro_features_are_point_in_time(tmp_path, monkeypatch):
    idx = pd.date_range("2000-01-02", periods=120, freq="7D")
    m = pd.DataFrame({"T10Y2Y": 1.0, "T10Y3M": 1.0, "DGS10": np.arange(120.0), "ICSA": 200000.0, "UNRATE": 4.0, "SAHMREALTIME": 0.0,
                      "NFCI": -0.5, "DTWEXBGS": 100.0}, index=idx)
    m.index.name = "week"
    p = tmp_path / "m.csv"
    m.to_csv(p)
    monkeypatch.setattr(pw, "MACRO_FILE", p)
    f = pw.macro_features(idx)
    assert np.isclose(f["dgs10_c13"].iloc[50], 13.0)                 # 과거 값과의 차이만
    assert np.isnan(f["dgs10_c13"].iloc[5])
    m2 = m.copy()
    m2.iloc[-1] = m2.iloc[-1] * 3
    m2.to_csv(p)
    g = pw.macro_features(idx)
    assert f.iloc[:-1].fillna(-9).equals(g.iloc[:-1].fillna(-9))       # 마지막 주를 바꿔도 앞선 주의 특성은 그대로


def test_compare_counts_and_signs():
    pw.TALLY.clear()
    rng = np.random.default_rng(1)
    n = 4000
    y = (rng.random(n) < 0.3).astype(float)
    weeks = pd.date_range("2022-01-02", periods=n, freq="1D")
    good = np.where(y == 1, 0.5, 0.2)
    base = np.full(n, 0.3)
    r = pw.compare(good, base, y, weeks, 4, "t|1")
    assert r["Brier 차이(새-기준)"] < 0 and r["p(개선)"] < 0.05 and r["AUC 차이"] > 0.2
    r2 = pw.compare(base, base, y, weeks, 4, "t|2")
    assert r2["Brier 차이(새-기준)"] == 0
    assert pw.TALLY == ["t|1", "t|2"]


def test_finish_applies_bonferroni_over_old_and_new():
    pw.TALLY.clear()
    pw.TALLY.extend(["a"] * 10)
    res = {"x": {"p(개선)": 0.001, "Brier 차이(새-기준)": -0.001, "AUC 차이": 0.0, "ECE 차이": 0.0},
           "y": {"p(개선)": 0.9, "Brier 차이(새-기준)": 0.001, "AUC 차이": 0.0, "ECE 차이": 0.0}}
    s = pw.finish(res)
    assert s["합계"] == pw.PRIOR_COMPARISONS + 10
    assert s["본페로니(합계) 통과"] == 0 and s["본페로니(이번 묶음) 통과"] == 1 and s["Brier 가 나빠진 비교"] == 1
