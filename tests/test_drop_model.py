import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import drop_model as dm  # noqa: E402
import equity_search_view as view  # noqa: E402
import predict_experiments as px  # noqa: E402


def daily(n=600, seed=0, drift=0.0004, vol=0.015):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-01", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(drift, vol, n))), index=idx)


@pytest.fixture(scope="module")
def model():
    return dm.load_model()


def test_logit_matches_research_implementation():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(2000, 4))
    y = (rng.random(2000) < 1 / (1 + np.exp(-(X[:, 0] - 1)))).astype(float)
    mine, ref = dm.fit_logit(X, y, lam=10.0), px.fit_logit(X, y, lam=10.0)
    assert np.allclose(dm.predict_logit(mine, X[:50]).ravel(), px.predict_logit(ref, X[:50]))
    json_ready = {k: list(v) for k, v in mine.items()}                 # JSON 으로 저장해도 같은 값
    assert np.allclose(dm.predict_logit(json_ready, X[:50]), dm.predict_logit(mine, X[:50]))


def test_weekly_close_uses_last_session_of_each_week_including_partial_week():
    d = daily(30)
    w = dm.weekly_close(d)
    assert w.index[0].weekday() == 6                                    # 일요일 시작
    assert w.iloc[-1] == d.iloc[-1]                                     # 이번 주(미완료)는 지금까지 마지막 값


def test_stock_features_definitions():
    d, spy = daily(600, 1), daily(600, 2)
    f = dm.stock_features(d, spy)
    cw = dm.weekly_close(d)
    ret = cw / cw.shift(1) - 1
    last = f.iloc[-1]
    assert last["max4"] == pytest.approx(ret.iloc[-4:].max())
    assert last["low52"] == pytest.approx(cw.iloc[-1] / cw.iloc[-52:].min() - 1)
    assert last["mom"] == pytest.approx(cw.iloc[-5] / cw.iloc[-53] - 1)
    assert last["lvol"] == pytest.approx(np.log(ret.iloc[-26:].std()))
    assert np.isfinite(last[dm.STOCK_FEATURES]).all()


def test_features_ignore_future_values():
    d, spy, vix = daily(600, 1), daily(600, 2), daily(600, 3, 0, 0.03).abs() * 0.2
    t = d.index[-30]
    a = dm.current_features(d[:t], spy[:t], vix[:t])
    b = dm.current_features(d[:t], spy[:t], vix[:t])
    assert a == b
    d2 = d.copy()
    d2[d2.index > t] *= 5                                               # t 이후 값이 달라도 t 까지의 계산은 그대로
    c = dm.current_features(d2[:t], spy[:t], vix[:t])
    assert a == c


def test_market_features_and_credit_fallback():
    spy, vix = daily(400, 2), daily(400, 3, 0, 0.02).abs() * 0.2 + 10
    credit = pd.Series(np.linspace(1.5, 2.5, 300), index=spy.index[:300])        # 뒤쪽은 비어 있어도 마지막 값이 이어진다
    mk = dm.market_features(spy, vix, credit)
    assert list(mk.columns) == ["vix_l", "credit", "spy_tr", "spy_dd", "spy13"]
    assert mk["credit"].iloc[-1] == pytest.approx(2.5)
    assert "credit" not in dm.market_features(spy, vix, None).columns
    assert (mk["spy_dd"].dropna() <= 1e-12).all()


def test_unavailable_when_data_missing_or_short():
    d, spy, vix = daily(600, 1), daily(600, 2), daily(600, 3, 0, 0.02).abs() * 0.2 + 10
    with pytest.raises(dm.Unavailable):
        dm.current_features(d.iloc[:150], spy, vix)                       # 상장 1년 미만
    with pytest.raises(dm.Unavailable):
        dm.current_features(d, spy, None)                                 # VIX 없음
    with pytest.raises(dm.Unavailable):
        dm.compute_live("ZZZ", {}, prices={"SPY": spy, "^VIX": vix})      # 종목 가격 없음


def test_stored_model_shape(model):
    assert set(model["horizons"]) == {"1", "4", "12", "26"}
    for spec in model["horizons"].values():
        assert len(spec["part1"]["full"]["w"]) == 1 + 5 and len(spec["part1"]["no_credit"]["w"]) == 1 + 4
        extra = len(spec.get("regime_features", []))                      # 12주·6개월: 시장 국면 특성이 2단계에 직접 들어간다
        assert len(spec["part2"]["full"]["w"]) == len(spec["part2"]["no_credit"]["w"]) == 1 + 9 + extra
        assert 0.05 < spec["base_rate"] < 0.4


def test_probabilities_sane_and_respond_to_stress(model):
    calm = {"vix_l": np.log(13), "credit": 1.2, "spy_tr": 0.05, "spy_dd": -0.01, "spy13": 0.06}
    storm = {"vix_l": np.log(40), "credit": 3.0, "spy_tr": -0.12, "spy_dd": -0.25, "spy13": -0.2}
    stock = {"lvol": -3.4, "ivol": -3.5, "beta": 1.0, "max4": 0.03, "low52": 0.3, "mom": 0.1}
    p_calm, p_storm = dm.drop_probabilities(model, calm, stock), dm.drop_probabilities(model, storm, stock)
    for h in dm.HORIZONS:
        assert 0 < p_calm[h]["p"] < 1 and p_calm[h]["variant"] == "full"
        assert p_storm[h]["p_market"] > p_calm[h]["p_market"]
        if h != 26:                                                    # 6개월(구간으로만 보여줌)은 이 종목에서 시장 효과가 거의 평평하다
            assert p_storm[h]["p"] > p_calm[h]["p"]
    wild = {**stock, "lvol": -2.4, "ivol": -2.5}
    assert dm.drop_probabilities(model, calm, wild)[4]["p"] > p_calm[4]["p"]            # 더 출렁이는 종목이 더 높다
    no_credit = dm.drop_probabilities(model, {**calm, "credit": None}, stock)
    assert all(v["variant"] == "no_credit" and abs(v["p"] - p_calm[h]["p"]) < 0.08 for h, v in no_credit.items())


def test_text_helpers():
    assert dm.percent(0.123) == "12%"
    assert dm.range_text(0.20, 0.07) == "15–25%" and dm.range_text(0.01, 0.07) == "0–10%"
    assert dm.comparison_text(0.30, 0.19) == "평균보다 높습니다" and dm.comparison_text(0.19, 0.19) == "평균과 비슷합니다"
    assert dm.comparison_text(0.10, 0.19) == "평균보다 낮습니다"
    assert "±3.5%" in dm.move_line(0.0345, 0.05) and "3% 미만" in dm.move_line(0.0345, 0.01)
    assert "3–5%p" in dm.ACCURACY_LINE and "약속하지 않습니다" in dm.ACCURACY_LINE


def test_stored_scorecard_is_point_in_time_holdout_build():
    card = dm.load_scorecard()
    expected_ece = {"1": 0.0119, "4": 0.0216, "12": 0.0210, "26": 0.0301}       # 그때 시가총액 3억 달러 이상 종목(낙오·폐지 포함), 2022+ 바깥 표본, 보정 후
    for h, t in card["targets"].items():
        assert t["ECE"] == pytest.approx(expected_ece[h], abs=0.001)
        assert sum(r["건수"] for r in t["구간"]) == t["건수"]
        assert [y["연도"] for y in t["연도별"]][:4] == [2022, 2023, 2024, 2025]


def test_recalibration_raises_probabilities_and_keeps_order(model):
    for h, spec in model["horizons"].items():
        r = spec["recalibration"]
        assert r["b"] == 1.0 and r["a"] > 0
        ps = np.array([0.05, 0.2, 0.5])
        out = np.array([dm.recalibrate(p, r) for p in ps])
        assert np.all(out > ps) and np.all(np.diff(out) > 0)
    assert dm.recalibrate(0.3, None) == 0.3


def test_drop_probabilities_apply_recalibration(model):
    calm = {"vix_l": np.log(13), "credit": 1.2, "spy_tr": 0.05, "spy_dd": -0.01, "spy13": 0.06}
    stock = {"lvol": -3.4, "ivol": -3.5, "beta": 1.0, "max4": 0.03, "low52": 0.3, "mom": 0.1}
    out = dm.drop_probabilities(model, calm, stock)
    for h in dm.HORIZONS:
        assert out[h]["p"] == pytest.approx(dm.recalibrate(out[h]["p_raw"], model["horizons"][str(h)]["recalibration"]))
        assert out[h]["p"] > out[h]["p_raw"]


def test_recalibration_check_in_scorecard_does_not_hurt_old_universe_much():
    check = dm.load_scorecard()["check"]
    for h, r in check.items():
        pit_b, pit_a = r["그때 목록"]["보정 전"], r["그때 목록"]["보정 후"]
        old_b, old_a = r["오늘 목록"]["보정 전"], r["오늘 목록"]["보정 후"]
        assert pit_a["ECE"] <= pit_b["ECE"] and pit_a["최악 연도 ECE"] <= pit_b["최악 연도 ECE"]
        assert abs(pit_a["AUC"] - pit_b["AUC"]) < 1e-9                         # 절편만 보정: 순위는 그대로
        assert old_a["ECE"] <= old_b["ECE"] + 0.002 and old_a["Brier"] <= old_b["Brier"] + 0.0002


def fake_result(p=0.12):
    return {"probabilities": {h: {"p": p * (h + 1) / 2, "average": 0.19, "range_half": 0.07 if h == 26 else 0.0} for h in dm.HORIZONS},
            "usual_move": 0.04, "week_move": 0.05, "credit_used": True}


def test_cards_show_four_targets_with_average_and_range_for_six_months():
    html = view.drop_cards_html(fake_result(0.1))
    for h in dm.HORIZONS:
        assert dm.LABELS[h] + " 떨어질 확률" in html
    assert html.count("전체 평균 19%") == 4
    assert "–" in html.split("6개월")[1] and "<div class=\"num\">10%</div>" not in html.split("6개월")[1]
    assert "상승" not in html


def test_drop_result_falls_back_without_credit_and_reports_failure(monkeypatch, model):
    d, spy, vix = daily(600, 1), daily(600, 2), daily(600, 3, 0, 0.02).abs() * 0.2 + 10
    prices = {"AAA": d, "SPY": spy, "^VIX": vix}
    monkeypatch.setattr(view, "live_prices", lambda s: prices)
    monkeypatch.setattr(view, "stored_model", lambda: model)

    def no_credit():
        raise RuntimeError("down")
    monkeypatch.setattr(view, "live_credit", no_credit)
    result, reason = view.drop_result("AAA")
    assert reason is None and result["credit_used"] is False and set(result["probabilities"]) == set(dm.HORIZONS)
    monkeypatch.setattr(view, "live_credit", lambda: spy * 0 + 1.5)
    assert view.drop_result("AAA")[0]["credit_used"] is True
    monkeypatch.setattr(view, "live_prices", lambda s: {"SPY": spy})
    result, reason = view.drop_result("AAA")
    assert result is None and reason
    monkeypatch.setattr(view, "live_prices", lambda s: (_ for _ in ()).throw(RuntimeError("net")))
    assert view.drop_result("AAA")[0] is None


def test_scorecard_page_loads_with_all_four_targets():
    page = AppTest.from_file(str(next((ROOT / "pages").glob("9_*.py")))).run(timeout=30)
    assert not page.exception
    assert len(page.metric) == 12 and len(page.dataframe) == 8
    assert "상승" not in " ".join(m.value for m in page.markdown)


def test_refit_horizons_use_regime_features(model):
    for h in ("12", "26"):
        assert model["horizons"][h]["regime_features"] == ["spy_tr", "spy_dd", "spy13", "vix_l"]
        assert model["horizons"][h]["recalibration"]["b"] == 1.0 and "part2_before_refit" in model["horizons"][h]
    for h in ("1", "4"):
        assert "regime_features" not in model["horizons"][h]


def test_regime_features_change_the_answer(model):
    stock = {"lvol": -3.5, "ivol": -4.0, "beta": 1.0, "max4": 0.03, "low52": 0.4, "mom": 0.1}
    calm = {"vix_l": np.log(13), "credit": None, "spy_tr": 0.05, "spy_dd": -0.01, "spy13": 0.06}
    bear = {"vix_l": np.log(30), "credit": None, "spy_tr": -0.10, "spy_dd": -0.20, "spy13": -0.15}
    a, b = dm.drop_probabilities(model, calm, stock), dm.drop_probabilities(model, bear, stock)
    for h in (12, 26):
        assert 0 < a[h]["p"] < b[h]["p"] < 1
