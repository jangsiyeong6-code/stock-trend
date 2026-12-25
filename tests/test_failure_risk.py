"""실패 위험 연구(research/failure_panel.py, research/failure_risk.py, collect_failure_inputs.py)의 순수 함수 시험. 네트워크·큰 자료 없이 돈다."""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import collect_failure_inputs as cfi  # noqa: E402
import failure_panel as fp  # noqa: E402
import failure_risk as fr  # noqa: E402

T = pd.Timestamp


def test_month_ends_are_month_ends():
    m = fp.month_ends(T("2020-01-31"), T("2020-04-30"))
    assert list(m) == [T("2020-01-31"), T("2020-02-29"), T("2020-03-31"), T("2020-04-30")]


def test_trailing_sum_counts_only_published_window():
    tab = pd.DataFrame({"key": ["a", "a", "a", "b"], "avail": [T("2020-01-10"), T("2020-03-01"), T("2020-06-01"), T("2020-02-01")],
                        "x": [1.0, 2.0, 4.0, 8.0]})
    grid = pd.DataFrame({"key": ["a", "a", "b"], "t": [T("2020-03-31"), T("2020-06-30"), T("2020-03-31")]})
    out = fp.trailing_sum(tab, "key", "avail", ["x"], grid, 91)
    assert out["x"].tolist() == [3.0, 4.0, 8.0]          # a@3/31: 1/10 + 3/1 (둘 다 91일 안), a@6/30: 6/1 만, b: 2/1


def test_trailing_sum_does_not_use_future():
    tab = pd.DataFrame({"key": ["a"], "avail": [T("2020-05-01")], "x": [5.0]})
    out = fp.trailing_sum(tab, "key", "avail", ["x"], pd.DataFrame({"key": ["a"], "t": [T("2020-04-30")]}), 91)
    assert out["x"].iloc[0] == 0.0


def test_price_proxy_values_and_missing():
    d = np.array(["2020-01-01", "2020-03-01", "2020-05-01"], dtype="datetime64[ns]")
    pvol, pdd, pret = fp.price_proxy(d, np.array([10.0, 20.0, 5.0]), T("2020-06-01"))
    assert pdd == pytest.approx(5 / 20 - 1) and pret == pytest.approx(-0.5) and pvol > 0
    assert all(np.isnan(fp.price_proxy(d[:1], np.array([10.0]), T("2020-06-01"))))                      # 점 1개
    assert all(np.isnan(fp.price_proxy(d, np.array([10.0, 20.0, 5.0]), T("2020-01-20"))))                 # t 이전 점 1개
    assert all(np.isnan(fp.price_proxy(d, np.array([10.0, 20.0, 5.0]), T("2022-01-01"))))                 # 400일 밖
    # 미래 점은 쓰지 않는다
    a = fp.price_proxy(d, np.array([10.0, 20.0, 5.0]), T("2020-03-15"))
    assert a[1] == pytest.approx(0.0) and a[2] == pytest.approx(1.0)


def test_price_proxy_caps_points_and_span():
    d = pd.date_range("2020-01-01", periods=10, freq="30D").to_numpy()
    p = np.arange(1.0, 11.0)
    pvol, pdd, pret = fp.price_proxy(d, p, T("2020-12-30"))
    assert pret == pytest.approx(p[-1] / p[-6] - 1)                                                     # 마지막 6점
    d2 = np.array(["2020-01-01", "2020-01-20"], dtype="datetime64[ns]")
    assert all(np.isnan(fp.price_proxy(d2, np.array([1.0, 2.0]), T("2020-03-01"))))                      # 간격 45일 미만


def test_monthly_points_keeps_last_per_month():
    dt, px = fp.monthly_points(["2020-01-03", "2020-01-20", "2020-02-02"], [1.0, 2.0, 3.0])
    assert px.tolist() == [2.0, 3.0] and len(dt) == 2


def test_altman_book_known_value():
    z = fp.altman_book(pd.Series([0.2]), pd.Series([0.3]), pd.Series([0.1]), pd.Series([0.5]))
    assert z.iloc[0] == pytest.approx(6.56 * 0.2 + 3.26 * 0.3 + 6.72 * 0.1 + 1.05 * 0.5)


def test_failure_label_rules():
    t = T("2022-01-31")
    assert fp.failure_label("failure", "파산", T("2022-09-01"), t, 365) == (1, True)
    assert fp.failure_label("failure", "파산", T("2023-09-01"), t, 365) == (0, True)                     # 1년 밖
    assert fp.failure_label("merger", "인수합병", T("2022-06-01"), t, 365) == (0, True)                  # 합병은 실패가 아니다
    assert fp.failure_label("merger", "인수합병", T("2022-06-01"), t, 365, censor_merger=True) == (0, False)
    assert fp.failure_label("failure", "기타(사유 불명)", T("2022-06-01"), t, 365, strict=True) == (0, False)
    assert fp.failure_label("failure", "기타(사유 불명)", T("2022-06-01"), t, 365, strict=False) == (1, True)
    assert fp.failure_label(None, None, pd.NaT, t, 365) == (0, True)                                    # 살아남은 종목
    assert fp.failure_label(None, None, pd.NaT, T("2026-11-30"), 365)[1] is False                       # 결과를 알 수 없는 끝자락


def test_make_labels_matches_scalar_rule():
    rows = [("failure", "파산", T("2022-09-01")), ("failure", "파산", T("2023-09-01")), ("merger", "인수합병", T("2022-06-01")),
            ("failure", "기타(사유 불명)", T("2022-06-01")), (None, None, pd.NaT)]
    df = pd.DataFrame(rows, columns=["outcome", "reason", "delist"])
    df["t"] = T("2022-01-31")
    for strict in (True, False):
        for cm in (False, True):
            y, u = fr.make_labels(df, 365, strict, cm)
            exp = [fp.failure_label(o, r, d, T("2022-01-31"), 365, strict, cm) for o, r, d in rows]
            assert y.tolist() == [float(a) for a, _ in exp] and u.tolist() == [b for _, b in exp]


def test_auc_and_brier_sanity():
    y = np.array([0, 0, 0, 1, 1])
    assert fr.auc(np.array([.1, .2, .3, .8, .9]), y) == 1.0
    assert fr.auc(np.array([.9, .8, .7, .2, .1]), y) == 0.0
    assert fr.auc(np.full(5, .5), y) == 0.5
    assert np.isnan(fr.auc(np.ones(3), np.zeros(3)))


def test_metrics_top_and_thresholds():
    rng = np.random.default_rng(0)
    n = 2000
    df = pd.DataFrame({"t": np.repeat(pd.date_range("2022-01-31", periods=2, freq="ME"), n // 2), "key": np.arange(n)})
    y = (rng.random(n) < 0.05).astype(float)
    p = np.clip(0.02 + 0.5 * y + rng.normal(0, 0.05, n), 0.001, 0.99)                              # 실패를 잘 가려내는 점수
    m = fr.metrics(df, p, y)
    assert m["AUC"] > 0.95
    assert m["위험 상위 5%"]["정밀도"] > 0.8 and m["위험 상위 5%"]["배율(정밀도/기본 비율)"] > 10
    assert m["위험 상위 1%"]["뽑힌 행"] == 20                                                          # 달마다 상위 1%: 1000 x 0.01 x 2
    assert m["확률 10% 이상"]["재현율"] > 0.9
    assert m["실패 회사 중 한 번이라도 상위 5%"] > 0.3


def test_month_ranks_within_month():
    df = pd.DataFrame({"t": [T("2022-01-31")] * 4 + [T("2022-02-28")] * 2})
    r = fr.month_ranks(df, [0.1, 0.4, 0.3, 0.2, 0.5, 0.1])
    assert r.tolist() == [0.75, 0.0, 0.25, 0.5, 0.0, 0.5]


def test_holm_and_paired_test():
    assert fr.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    rng = np.random.default_rng(1)
    n = 3000
    df = pd.DataFrame({"key": rng.integers(0, 300, n)})
    y = (rng.random(n) < 0.1).astype(float)
    good = np.clip(0.1 + 0.6 * (y - 0.1), 0.01, 0.99)
    bad = np.full(n, 0.1)
    r = fr.paired_test(df, bad, good, y, n_boot=500)
    assert r["개선(Brier A-B, 클수록 B 가 좋음)"] > 0 and r["p(B 가 더 좋다는 한쪽)"] < 0.01
    r2 = fr.paired_test(df, bad, bad, y, n_boot=500)
    assert r2["개선(Brier A-B, 클수록 B 가 좋음)"] == 0.0


def _toy(n=6000, seed=2):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n), "c": rng.integers(0, 2, n).astype(float)})
    z = -4 + 1.5 * d["a"] - 1.0 * d["b"] + 1.0 * d["c"]
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(float)
    return d, y


def test_logit_and_scorecard_learn_signal_and_points_are_integers():
    d, y = _toy()
    tr, te = d.iloc[:4000], d.iloc[4000:]
    p, _ = fr.fit_predict_logit(tr, te, ["a", "b", "c"], y[:4000])
    assert fr.auc(p, y[4000:]) > 0.8
    pred, info = fr.fit_scorecard(tr, y[:4000], ["a", "b", "c"])
    ps = pred(te)
    assert fr.auc(ps, y[4000:]) > 0.75 and ((ps > 0) & (ps < 1)).all()
    for rows in info["점수표"].values():
        pts = [r["점수"] for r in rows]
        assert min(pts) == 0 and all(isinstance(x, int) for x in pts)
    assert info["점수표"]["a"][-1]["점수"] > info["점수표"]["a"][0]["점수"]                              # a 가 클수록 위험 -> 점수도 큼
    assert info["점수표"]["b"][-1]["점수"] < info["점수표"]["b"][0]["점수"]


def test_choose_compact_picks_informative_features():
    d, y = _toy()
    d["noise"] = np.random.default_rng(5).normal(size=len(d))
    old = fr.ALL_NEW
    try:
        fr.ALL_NEW = ["a", "b", "c", "noise"]
        cols, _ = fr.choose_compact(d, y, k=2)
    finally:
        fr.ALL_NEW = old
    assert "noise" not in cols and "a" in cols


def test_folds_never_train_on_unfinished_outcomes():
    df = pd.DataFrame({"t": pd.date_range("2019-01-31", "2026-06-30", freq="ME")})
    for days in (182, 365):
        for scheme in ("고정", "해마다 굴리기"):
            for name, tr, te in fr.folds(df, days, scheme):
                assert (df.loc[tr, "t"] + pd.Timedelta(days=days)).max() < df.loc[te, "t"].min()       # 학습 라벨은 시험 시작 전에 끝났다
                assert df.loc[tr, "t"].max() < df.loc[te, "t"].min()


def test_pick_uniform_and_form4_list():
    assert cfi.pick_uniform(list(range(10)), 20) == list(range(10))
    got = cfi.pick_uniform(list(range(100)), 5)
    assert len(got) == 5 and got[0] == 0 and got[-1] == 99
    sub = {"filings": {"recent": {"form": ["4", "8-K", "4/A", "4"], "filingDate": ["2020-02-01", "2020-02-02", "2020-03-01", "2021-01-01"],
                                   "accessionNumber": ["a1", "a2", "a3", "a4"], "primaryDocument": ["xsl/f4.xml", "x.htm", "f4a.xml", "f4.xml"]},
                      "files": []}}
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("CIK0000000007.json", json.dumps(sub))
    with zipfile.ZipFile(buf) as z:
        out = cfi.form4_list(z, set(z.namelist()), 7, T("2020-01-01"), T("2020-12-31"))
    assert out == [("2020-02-01", "a1", "f4.xml"), ("2020-03-01", "a3", "f4a.xml")]                  # 8-K·범위 밖·문서가 xml 이 아닌 것은 뺀다


def test_no_user_agent_is_never_printed(monkeypatch, capsys):
    monkeypatch.delenv("STOCK_TREND_SEC_USER_AGENT", raising=False)
    with pytest.raises(Exception):
        cfi.base.sec_headers()
    monkeypatch.setenv("STOCK_TREND_SEC_USER_AGENT", "secret-contact-string")
    assert cfi.base.sec_headers()["User-Agent"] == "secret-contact-string"
    assert "secret-contact-string" not in capsys.readouterr().out


def test_scorecard_handles_missing_values_with_own_bin():
    d, y = _toy()
    d.loc[d.index % 5 == 0, "a"] = np.nan
    tr, te = d.iloc[:4000], d.iloc[4000:]
    pred, info = fr.fit_scorecard(tr, y[:4000], ["a", "b"])
    assert info["점수표"]["a"][-1]["구간"] == "자료 없음" and len(info["점수표"]["b"]) == 3
    p = pred(te)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_paired_auc_test_detects_better_model():
    rng = np.random.default_rng(3)
    n = 4000
    df = pd.DataFrame({"key": rng.integers(0, 400, n)})
    y = (rng.random(n) < 0.1).astype(float)
    good = y * 0.5 + rng.random(n) * 0.6
    bad = rng.random(n)
    r = fr.paired_auc_test(df, bad, good, y, n_boot=60)
    assert r["AUC 차이(B-A)"] > 0.2 and r["p(B 가 더 좋다는 한쪽)"] < 0.05
    assert fr.paired_auc_test(df, bad, bad, y, n_boot=20)["AUC 차이(B-A)"] == 0.0


def test_firm_level_precision_counts_distinct_firms():
    df = pd.DataFrame({"t": np.repeat(pd.date_range("2022-01-31", periods=3, freq="ME"), 100), "key": np.tile(np.arange(100), 3)})
    y = np.zeros(300)
    p = np.zeros(300)
    p[:300:100] = 0.9                       # 3 달 모두 키 0 이 가장 위험
    y[0] = 1
    m = fr.metrics(df, p + np.random.default_rng(0).random(300) * 0.01, y)
    assert m["회사 단위 상위 1%"]["한 번이라도 든 회사 수"] == 1 and m["회사 단위 상위 1%"]["비율"] == 1.0


def _fund(rows):
    base = {"ticker": "S:A", "end": pd.Timestamp("2025-12-31"), "avail": pd.Timestamp("2026-02-15"), "assets": 1000.0, "equity": 300.0, "liab": 700.0, "tl": 700.0, "leverage": 0.7,
            "intcov": 5.0, "ohlson_o": 0.0, "gc_proxy": 0.0, "wc_ta": 0.1, "re_ta": 0.2, "ebit_ta": 0.05, "opinc": 10.0, "pretax": 8.0, "intexp": 2.0, "ni": 6.0,
            "opinc_ttm": np.nan, "pretax_ttm": np.nan, "intexp_ttm": np.nan, "ni_ttm": np.nan}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_altman_fallback_no_change_when_inputs_present():
    out = fp.altman_fallbacks(_fund([{}]))
    assert out["altman_fb"].iloc[0] == 0
    assert out["altman_z"].iloc[0] == pytest.approx(fp.altman_book(pd.Series([0.1]), pd.Series([0.2]), pd.Series([0.05]), pd.Series([300 / 700.0])).iloc[0])


def test_altman_fallback_unclassified_balance_sheet_and_pretax_ebit():
    out = fp.altman_fallbacks(_fund([{"wc_ta": np.nan, "ebit_ta": np.nan, "pretax_ttm": 80.0, "intexp_ttm": 20.0}]))        # 은행형: 유동 구분 없음, 영업이익 없음
    assert out["altman_fb"].iloc[0] == fp.FB_WC | fp.FB_EBIT
    want = fp.altman_book(pd.Series([0.0]), pd.Series([0.2]), pd.Series([0.1]), pd.Series([300 / 700.0])).iloc[0]            # (80 + 20) / 1000 = 0.1
    assert out["altman_z"].iloc[0] == pytest.approx(want)


def test_altman_fallback_new_listing_uses_latest_quarter_times_four_and_equity_from_assets():
    out = fp.altman_fallbacks(_fund([{"ebit_ta": np.nan, "equity": np.nan, "opinc": 10.0}]))
    assert out["altman_fb"].iloc[0] == fp.FB_QTR
    assert np.isfinite(out["altman_z"].iloc[0])                                                       # 자기자본 줄이 없어도 자산 - 부채로 채운다


def test_altman_fallback_missing_stays_missing_and_carry_forward_is_limited():
    nothing = fp.altman_fallbacks(_fund([{"assets": np.nan, "wc_ta": np.nan, "ebit_ta": np.nan, "re_ta": np.nan, "equity": np.nan, "liab": np.nan, "tl": np.nan}]))
    assert np.isnan(nothing["altman_z"].iloc[0])                                                      # 총자산이 없으면 만들지 않는다
    a = {"end": pd.Timestamp("2025-06-30")}
    b = {"end": pd.Timestamp("2025-09-30"), "avail": pd.Timestamp("2026-03-01"), "assets": np.nan, "wc_ta": np.nan, "ebit_ta": np.nan, "re_ta": np.nan, "equity": np.nan, "liab": np.nan, "tl": np.nan}
    out = fp.altman_fallbacks(_fund([a, b]))
    assert out["altman_z"].iloc[1] == out["altman_z"].iloc[0] and out["altman_fb"].iloc[1] & fp.FB_CARRY    # 지난 분기 값을 이어 쓴다
    c = {**b, "end": pd.Timestamp("2027-06-30")}
    assert np.isnan(fp.altman_fallbacks(_fund([a, c]))["altman_z"].iloc[1])                           # 400일 넘으면 이어 쓰지 않는다
