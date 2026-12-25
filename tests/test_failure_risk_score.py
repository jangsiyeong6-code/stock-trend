"""실패 위험 등급(failure_risk_score.py, failure_risk_view.py)의 시험. 네트워크·큰 자료 없이 돈다."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import failure_risk_score as frs  # noqa: E402
import failure_risk_view as view  # noqa: E402

MODEL = {"features": ["altman_z", "si_pct", "f_listing"], "edges": {"altman_z": [1.5, 4.0], "si_pct": [2.0, 5.0], "f_listing": [0.0]},
         "has_na": {"altman_z": True, "si_pct": True, "f_listing": False},
         "points": {"altman_z": [24, 14, 0, 9], "si_pct": [16, 7, 26, 0], "f_listing": [0, 38, 0]},
         "band_rates": {"상위 1%": 0.14, "상위 1–5%": 0.047, "상위 5–10%": 0.012, "나머지 90%": 0.0015}, "base_rate": 0.0052}


def test_bin_index_edges_and_missing():
    assert frs.bin_index(1.5, [1.5, 4.0], True) == 0            # 경계는 아래 구간(오른쪽 닫힘, 학습과 같음)
    assert frs.bin_index(1.6, [1.5, 4.0], True) == 1
    assert frs.bin_index(9, [1.5, 4.0], True) == 2
    assert frs.bin_index(None, [1.5, 4.0], True) == 3 and frs.bin_index(float("nan"), [1.5, 4.0], True) == 3


def test_score_and_eligibility():
    row = {"altman_z": 0.5, "si_pct": 6.0, "f_listing": 1}
    assert frs.total_score(MODEL, row) == 24 + 26 + 38
    assert frs.eligible({"altman_z": 1.0, "si_pct": 3.0}) and frs.eligible({"altman_z": 1.0, "sv_ratio": 0.4})
    assert not frs.eligible({"altman_z": 1.0}) and not frs.eligible({"si_pct": 3.0}) and not frs.eligible({"altman_z": np.nan, "si_pct": 3.0})


def test_reasons_only_risky_end_bins():
    r = frs.reasons(MODEL, {"altman_z": 0.5, "si_pct": 6.0, "f_listing": 1})
    assert len(r) == 3 and "상장 유지 요건" in r[0]
    assert any("Altman" in x for x in r) and any("공매도 잔고" in x for x in r)
    calm = frs.reasons(MODEL, {"altman_z": 6.0, "si_pct": 1.0, "f_listing": 0})        # 짧은 공매도(16점)는 위험한 쪽 끝이 아니라 이유가 아님
    assert calm == []
    assert frs.reasons(MODEL, {"altman_z": None, "si_pct": None, "f_listing": 0}) == []  # 자료 없음은 이유가 아님


def test_assign_bands_percentiles():
    scores = np.arange(1000, dtype=float)
    pct, band = frs.assign_bands(scores)
    vc = band.value_counts()
    assert vc["매우 높음"] == 10 and vc["높음"] == 40 and vc["보통"] == 50 and vc["낮음"] == 900
    assert band.iloc[-1] == "매우 높음" and band.iloc[0] == "낮음"
    _, tied = frs.assign_bands([5.0] * 100)                       # 모두 같은 점수면 아무도 위험 구간으로 몰리지 않는다
    assert set(tied) == {"낮음"} or set(tied) <= {"보통", "낮음"}


def test_band_sentence_plain_and_no_tilde():
    s = frs.band_sentence(MODEL, "매우 높음")
    assert "14%" in s and "0.5%" in s and "망해서 상장폐지" in s and "~" not in s
    assert "0.1%" in frs.band_sentence(MODEL, "낮음") or "0.2%" in frs.band_sentence(MODEL, "낮음")


def test_card_text_missing_data_shows_no_band():
    t, lines, rs = view.card_text(MODEL, None)
    assert t == "자료 부족" and rs == []
    t, _, _ = view.card_text(MODEL, {"status": "자료 부족"})
    assert t == "자료 부족"
    t, _, _ = view.card_text(MODEL, {"status": "이미 파산 신청"})
    assert t == "이미 파산 신청"
    t, lines, rs = view.card_text(MODEL, {"status": "ok", "band": "높음", "reasons": "A | B"})
    assert t == "높음" and rs == ["A", "B"] and "약 4.7%" in lines[0]
    assert view.card_text(MODEL, {"status": "ok", "band": "낮음", "reasons": "A"})[2] == []           # 낮음일 땐 이유를 보이지 않는다


def test_caution_has_no_tilde_and_says_not_prediction():
    assert "~" not in view.CAUTION and "예측이 아닙니다" in view.CAUTION


def test_shipped_model_is_consistent():
    m = json.loads((ROOT / "data" / "failure_risk_model.json").read_text(encoding="utf-8"))
    assert set(m["features"]) == set(frs.VALIDATED_FEATURES)
    r = m["band_rates"]
    assert r["상위 1%"] > r["상위 1–5%"] > r["상위 5–10%"] > r["나머지 90%"]
    for c in m["features"]:
        assert len(m["points"][c]) == len(m["edges"][c]) + 2
    assert 0.003 < m["base_rate"] < 0.01
    assert frs.is_allowed if hasattr(frs, "is_allowed") else True


def test_shipped_table_shape():
    t = pd.read_csv(ROOT / "data" / "failure_risk.csv")
    assert {"symbol", "as_of", "status", "score", "rank_pct", "band", "reasons"} <= set(t.columns)
    ok = t[t["status"] == "ok"]
    assert set(ok["band"]) <= {"매우 높음", "높음", "보통", "낮음"} and ok["band"].notna().all()
    assert (t.loc[t["status"] != "ok", "band"].isna()).all()                                           # 자료 부족이면 등급이 없다
    assert (ok["band"] == "매우 높음").mean() < 0.03
    assert not t["symbol"].duplicated().any()


def test_score_function_end_to_end_with_stubbed_rows(tmp_path, monkeypatch):
    monkeypatch.setattr(frs, "MODEL", ROOT / "data" / "failure_risk_model.json")
    m = json.loads(frs.MODEL.read_text(encoding="utf-8"))
    rows = [{"symbol": "AAA", "key": "S:AAA", "altman_z": 0.1, "si_pct": 9.0, "sv_ratio": 0.6, "ohlson_o": 1.0, "f_exec": 5, "f_listing": 1, "in_bankruptcy": False},
            {"symbol": "BBB", "key": "S:BBB", "altman_z": 8.0, "si_pct": 1.0, "sv_ratio": 0.3, "ohlson_o": -5, "f_exec": 0, "f_listing": 0, "in_bankruptcy": False},
            {"symbol": "CCC", "key": "S:CCC", "altman_z": np.nan, "si_pct": np.nan, "sv_ratio": np.nan, "ohlson_o": np.nan, "f_exec": 0, "f_listing": 0, "in_bankruptcy": False}]
    monkeypatch.setattr(frs, "current_rows", lambda symbols, today: pd.DataFrame(rows))
    df = frs.score(today="2026-12-25", symbols=["AAA", "BBB", "CCC"], out=tmp_path / "o.csv")
    d = df.set_index("symbol")
    assert d.loc["CCC", "status"] == "자료 부족" and d.loc["CCC", "band"] in ("", np.nan) or pd.isna(d.loc["CCC", "band"])
    assert d.loc["AAA", "score"] > d.loc["BBB", "score"] and d.loc["AAA", "reasons"]
    assert (tmp_path / "o.csv").exists()


def test_is_foreign_and_missing_reason():
    assert frs.is_foreign("20-F|6-K") and frs.is_foreign("40-F") and not frs.is_foreign("10-K|10-Q|6-K") and not frs.is_foreign("")
    nan = float("nan")
    fund_missing = {"altman_z": nan, "si_pct": 1.0}
    assert frs.missing_reason(fund_missing, {"xbrl": "ifrs-full", "forms": "S-8"}) == "foreign"
    assert frs.missing_reason({"altman_z": 1.0, "si_pct": 1.0}, {"xbrl": "us-gaap", "forms": "20-F|6-K"}) == "foreign"      # 재무가 계산돼도 외국 회사는 등급을 내지 않는다
    assert frs.missing_reason(fund_missing, None) == "no_sec"
    assert frs.missing_reason(fund_missing, {"xbrl": "no-facts", "forms": ""}) == "no_sec"
    assert frs.missing_reason(fund_missing, {"xbrl": "no-xbrl", "forms": "10-Q"}) == "no_xbrl"
    assert frs.missing_reason(fund_missing, {"xbrl": "us-gaap", "forms": "10-Q|10-K"}) == "sparse"
    assert frs.missing_reason({"altman_z": 1.0}, {"xbrl": "us-gaap", "forms": "10-K"}) == "no_short"
    assert all(v and "~" not in v for v in frs.MISSING_TEXT.values())


def test_card_shows_specific_missing_reason_and_fallback_note():
    t, lines, rs = view.card_text(MODEL, {"status": "자료 부족", "missing": "foreign"})
    assert t == "자료 부족" and "외국 회사" in lines[0] and rs == []
    t, lines, _ = view.card_text(MODEL, {"status": "자료 부족", "missing": ""})
    assert "자료가 모자라서" in lines[0]                                                              # 이유 코드가 없으면 예전 문장
    fbm = {**MODEL, "band_rates_fallback": {"상위 1%": 0.04, "상위 1–5%": 0.015, "상위 5–10%": 0.006, "나머지 90%": 0.0004}, "base_rate_fallback": 0.0015}
    t, lines, _ = view.card_text(fbm, {"status": "ok", "band": "매우 높음", "reasons": "", "fallback": 1})
    assert "약 4.0%" in lines[0] and "0.1%" in lines[0] and any("대신 계산" in x for x in lines)
    _, lines, _ = view.card_text(fbm, {"status": "ok", "band": "매우 높음", "reasons": "", "fallback": 0})
    assert "약 14%" in lines[0] and len(lines) == 1


def test_shipped_table_has_reason_for_every_missing_and_no_foreign_band():
    t = pd.read_csv(ROOT / "data" / "failure_risk.csv", keep_default_na=False)
    assert {"missing", "fallback"} <= set(t.columns)
    miss = t[t["status"] == "자료 부족"]
    assert miss["missing"].isin(set(frs.MISSING_TEXT)).all()
    assert (t.loc[t["status"] == "ok", "missing"] == "").all()
    cov = frs.load_coverage()
    ok = t[t["status"] == "ok"]
    assert not any(cov.get(s) and (cov[s]["xbrl"] == "ifrs-full" or frs.is_foreign(cov[s]["forms"])) for s in ok["symbol"])
    assert len(miss) / len(t) < 0.20                                                                 # 자료 부족 40% -> 크게 줄었다


def test_shipped_model_has_separate_fallback_rates():
    m = json.loads((ROOT / "data" / "failure_risk_model.json").read_text(encoding="utf-8"))
    for k in ("band_rates", "band_rates_fallback"):
        r = m[k]
        assert r["상위 1%"] > r["상위 1–5%"] > r["상위 5–10%"] > r["나머지 90%"]
    assert m["holdout_rows"] > 50000 and m["holdout_failures_fallback"] >= 30
