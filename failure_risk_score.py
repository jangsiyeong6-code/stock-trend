"""종목별 '실패 위험 등급'(낮음 · 보통 · 높음 · 매우 높음) 계산 — 규칙 기반 점수표, AI/LLM 없음. 설명: docs/FAILURE_RISK.md, docs/FAILURE_RISK_BAND.md

    python failure_risk_score.py score    # 지금 값으로 등급 계산 -> data/failure_risk.csv (주간 업데이트가 부른다)
    python failure_risk_score.py train    # 점수표를 다시 학습 -> data/failure_risk_model.json (연구용 표를 다시 만들기 때문에 오래 걸린다, 수동)

등급은 그날 전체 종목의 위험 순위(점수 높은 순) 비율로 정한다: 상위 1% = 매우 높음, 1–5% = 높음, 5–10% = 보통, 나머지 = 낮음.
각 등급의 과거 실패 비율은 시험 구간(2022년 이후)에서 잰 값(연구 결과 JSON)을 모델 파일에 넣어 두었다.
자료 부족: 공매도 자료(잔고 또는 거래량 비율)나 재무(Altman Z)가 없으면 등급을 내지 않는다. 이유는 data/failure_risk.csv 의 missing 열(코드)과 MISSING_TEXT 에 있다.
재무는 Altman Z 입력이 빠진 회사(은행·리츠 등 유동 구분이 없는 재무제표 등)에 대체 계산을 쓴다 (research/failure_panel.altman_fallbacks). 대체 계산에 기댄 종목은
fallback = 1 로 표시하고, 시험 구간에서 따로 잰 등급별 비율(band_rates_fallback)을 보여준다. 근거: research/failure_risk_coverage.py, docs/FAILURE_RISK_BAND.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODEL = DATA / "failure_risk_model.json"
OUT = DATA / "failure_risk.csv"
BANDS = [("매우 높음", 0.01, "상위 1%"), ("높음", 0.05, "상위 1–5%"), ("보통", 0.10, "상위 5–10%"), ("낮음", 1.01, "나머지 90%")]
BAND_KEY = {"매우 높음": "상위 1%", "높음": "상위 1–5%", "보통": "상위 5–10%", "낮음": "나머지 90%"}
LOW_IS_RISKY = {"altman_z"}
MIN_REASON_POINTS = 8
MAX_REASONS = 3
VALIDATED_FEATURES = ["altman_z", "si_pct", "ohlson_o", "f_exec", "f_listing", "sv_ratio"]
NEEDS_SHORT, NEEDS_FUND = ("si_pct", "sv_ratio"), "altman_z"
COVERAGE = DATA / "fundamentals_coverage.csv.gz"
FOREIGN_FORMS = ("20-F", "40-F", "6-K", "F-1", "F-3", "F-4", "F-10")
DOMESTIC_FORMS = ("10-K", "10-Q")
# 자료 부족 이유 코드 -> 화면 문장 (쉬운 말)
MISSING_TEXT = {
    "foreign": "외국 회사라 재무 자료 형식이 달라요(미국 회사용 점수표로 검증하지 못해 등급을 내지 않아요).",
    "no_sec": "미국 SEC에 재무 보고서를 내지 않는 회사라 재무 자료가 없어요.",
    "no_xbrl": "SEC에 낸 보고서에 재무제표 숫자 자료(XBRL)가 없어요.",
    "sparse": "새로 상장했거나 재무 보고서가 모자라거나 오래돼서 재무 점수를 낼 수 없어요.",
    "no_short": "공매도 자료가 없어서 등급을 낼 수 없어요.",
}


# ---------------------------------------------------------------- 순수 함수 (tests/test_failure_risk_score.py)

def bin_index(value, edges, has_na):
    """값 -> 구간 번호 (학습 때와 같은 규칙: 오른쪽 닫힘 구간, 값이 없으면 마지막 '자료 없음' 번호)."""
    if value is None or not np.isfinite(value):
        return len(edges) + 1
    return int(np.digitize(value, edges, right=True))


def eligible(row):
    """공매도 자료(잔고 또는 거래량 비율)와 재무(Altman Z)가 모두 있어야 등급을 낸다."""
    ok = lambda v: v is not None and np.isfinite(v)  # noqa: E731
    return any(ok(row.get(c)) for c in NEEDS_SHORT) and ok(row.get(NEEDS_FUND))


def is_foreign(forms):
    """최근 접수 서식에 외국 회사용(20-F · 40-F · 6-K ...)만 있고 미국 회사용(10-K · 10-Q)이 없으면 외국 회사."""
    fs = {x for x in str(forms or "").split("|") if x}
    return any(f.startswith(FOREIGN_FORMS) for f in fs) and not any(f.startswith(DOMESTIC_FORMS) for f in fs)


def missing_reason(row, cov):
    """등급을 못 낸 종목의 이유 코드. cov = 그 종목의 fundamentals_coverage 한 줄(dict) 또는 None.
    외국 회사는 재무가 계산돼도 등급을 내지 않는다: 시험 자료의 실패 회사 176곳이 모두 미국 회사용 서식이라 외국 회사에서는 등급별 실패 비율을 검증할 수 없다."""
    ok = lambda v: v is not None and np.isfinite(v)  # noqa: E731
    foreign = cov is not None and (cov.get("xbrl") == "ifrs-full" or is_foreign(cov.get("forms")))
    if foreign:
        return "foreign"
    if not ok(row.get(NEEDS_FUND)):
        if cov is None or cov.get("xbrl") == "no-facts":
            return "no_sec"
        if cov.get("xbrl") == "no-xbrl":
            return "no_xbrl"
        return "sparse"
    return "no_short"


def feature_points(model, row):
    """{특성: (점수, 자료 없음 여부)}"""
    out = {}
    for c in model["features"]:
        e = model["edges"][c]
        v = row.get(c)
        i = bin_index(v, e, model["has_na"][c])
        out[c] = (int(model["points"][c][i]), i == len(e) + 1)
    return out


def total_score(model, row):
    return sum(p for p, _ in feature_points(model, row).values())


def reason_text(feature, row):
    v = row.get(feature)
    if feature == "f_listing":
        return "최근 1년 안에 상장 유지 요건 미달 통지를 받았어요"
    if feature == "altman_z":
        return f"재무 건전성 점수(Altman Z)가 {v:.1f}로 낮아요"
    if feature == "ohlson_o":
        return "부실 가능성 점수(Ohlson O)가 높아요"
    if feature == "si_pct":
        return f"공매도 잔고가 발행주식의 {v:.1f}%로 높아요"
    if feature == "sv_ratio":
        return f"최근 4주 공매도 거래 비율이 {v * 100:.0f}%로 높아요"
    if feature == "f_exec":
        return f"최근 1년 임원·이사 변동 공시가 {int(v)}건으로 잦아요"
    return feature


def reasons(model, row):
    """점수에 가장 크게 보탠 특성 순으로 쉬운 문장 (자료 없음 구간은 이유로 쓰지 않는다)."""
    fp = feature_points(model, row)
    def risky(c):                                              # 위험한 쪽 끝 구간에 든 특성만 이유로 쓴다 (Altman Z 는 낮은 쪽, 나머지는 높은 쪽)
        i = bin_index(row.get(c), model["edges"][c], model["has_na"][c])
        return i == (0 if c in LOW_IS_RISKY else len(model["edges"][c]))
    top = sorted(((p, c) for c, (p, na) in fp.items() if not na and p >= MIN_REASON_POINTS and risky(c)), reverse=True)
    return [reason_text(c, row) for _, c in top[:MAX_REASONS]]


def assign_bands(scores):
    """점수(높을수록 위험) -> 위험 순위 비율(0 = 가장 위험)과 등급. 같은 점수는 평균 순위."""
    s = pd.Series(scores, dtype=float)
    pct = (s.rank(ascending=False, method="average") - 1) / len(s) if len(s) else s
    band = pct.map(lambda x: next(n for n, hi, _ in BANDS if x < hi))
    return pct, band


def band_sentence(model, band, fallback=False):
    """등급의 과거 실패 비율을 쉬운 문장으로. fallback=True 면 재무 대체 계산을 쓴 종목의 시험 구간 비율(model 에 있을 때)."""
    if fallback and "band_rates_fallback" in model:
        rate, base = model["band_rates_fallback"][BAND_KEY[band]] * 100, model["base_rate_fallback"] * 100
    else:
        rate, base = model["band_rates"][BAND_KEY[band]] * 100, model["base_rate"] * 100
    txt = f"{rate:.1f}%" if rate < 1 else f"{rate:.0f}%" if rate >= 10 else f"{rate:.1f}%"
    return f"이 단계 종목은 과거(2022–2025년)에 1년 안에 망해서 상장폐지된 비율이 약 {txt}였어요 (전체 평균 {base:.1f}%)."


# ---------------------------------------------------------------- 학습 (수동)

def train():
    """점수표는 쓸 수 있는 모든 행으로 학습하고, 등급별 실패 비율은 '2022 전에 끝난 행으로만 학습한 점수표를 2022+ 에 시험한 값'을 쓴다.
    시험은 화면에 실제로 등급이 나가는 종목(공매도 자료 + 재무 있음)만 그 달 안에서 줄 세워 센다. 재무 대체 계산이 든 종목은 따로 센다 (research/failure_risk_coverage.py)."""
    sys.path.insert(0, str(ROOT / "research"))
    import failure_panel as fpn
    import failure_risk as fr
    import failure_risk_coverage as frc
    panel = fpn.build_scoring_panel()
    main = panel[~panel["in_bankruptcy"]].reset_index(drop=True)
    y, usable = fr.make_labels(main, 365, True)
    use = main[usable].reset_index(drop=True)
    yy = y[usable]
    cols = VALIDATED_FEATURES
    _, info = fr.fit_scorecard(use, yy, cols)
    te, _, _, _ = frc.fit_and_score(panel, cols)
    _, e = frc.evaluate(te, frc.eligible_rows(te), "등급이 나가는 종목")
    fb = e["altman_fb"].fillna(0).astype(int) > 0
    std, alt = frc.group_bands(e, ~fb, "대체 계산 없음"), frc.group_bands(e, fb, "대체 계산 있음")
    model = {"features": cols, "edges": info["_edges"], "points": info["_points"], "has_na": info["_has_na"], "점수표": info["점수표"],
             "band_rates": {k: v["비율"] for k, v in std["등급"].items()}, "band_rows": {k: {"행": v["행"], "실패": v["실패"]} for k, v in std["등급"].items()},
             "base_rate": std["기본 비율"], "holdout_rows": std["행"], "holdout_failures": std["실패 행"],
             "band_rates_fallback": {k: v["비율"] for k, v in alt["등급"].items()}, "band_rows_fallback": {k: {"행": v["행"], "실패": v["실패"]} for k, v in alt["등급"].items()},
             "base_rate_fallback": alt["기본 비율"], "holdout_rows_fallback": alt["행"], "holdout_failures_fallback": alt["실패 행"], "holdout_failed_companies_fallback": alt["실패 회사 수"],
             "trained_rows": int(len(use)), "trained_failures": int(yy.sum()), "trained_through": str(use["t"].max().date()),
             "설명": "점수표(3분위 구간, 10점 = 위험 2배). 등급별 비율: 등급이 나가는 종목만 그 달 안에서 줄 세워 2022+ 시험 구간에서 잰 값 (research/results_failure_risk_coverage.json). "
                    "band_rates = 재무 대체 계산 없이 계산된 종목, band_rates_fallback = 대체 계산이 든 종목"}
    MODEL.write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장", MODEL, cols)


# ---------------------------------------------------------------- 매주 계산

def load_coverage():
    """{심볼: 한 줄(dict)} (collect_filings_earnings 의 facts 단계가 만든 표). 없으면 빈 dict."""
    if not COVERAGE.exists():
        return {}
    c = pd.read_csv(COVERAGE, dtype={"symbol": str})
    return {r["symbol"]: r for r in c.to_dict("records")}


def current_rows(symbols, today):
    sys.path.insert(0, str(ROOT / "research"))
    import failure_panel as fpn
    uni = pd.read_csv(DATA / "universe_300m.csv").drop_duplicates("symbol").set_index("symbol")["market_cap"]
    g = pd.DataFrame({"key": ["S:" + s for s in symbols], "t": today, "cap": [float(uni.get(s, np.nan)) for s in symbols], "group": "S"})
    for f in (fpn.add_short, fpn.add_13f, fpn.add_insider, fpn.add_filings, fpn.add_fundamentals):
        g = f(g)
    g["symbol"] = g["key"].str[2:]
    return g


def score(today=None, symbols=None, out=OUT):
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    today = pd.Timestamp(today or pd.Timestamp.today().normalize())
    if symbols is None:
        symbols = sorted(pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol"], dtype=str)["symbol"].unique())
    g = current_rows(symbols, today)
    cov = load_coverage()
    rows = []
    for r in g.to_dict("records"):
        rec = {"symbol": r["symbol"], "as_of": str(today.date()), "status": "자료 부족", "score": np.nan, "rank_pct": np.nan, "band": "", "reasons": "", "missing": "", "fallback": 0}
        c = cov.get(r["symbol"])
        if bool(r.get("in_bankruptcy")):
            rec["status"] = "이미 파산 신청"
        elif eligible(r) and not (c is not None and (c.get("xbrl") == "ifrs-full" or is_foreign(c.get("forms")))):
            rec["status"], rec["score"] = "ok", float(total_score(model, r))
            rec["reasons"] = " | ".join(reasons(model, r))
            rec["fallback"] = int((r.get("altman_fb") or 0) > 0)
        else:
            rec["missing"] = missing_reason(r, c)
        rows.append(rec)
    df = pd.DataFrame(rows)
    ok = df["status"] == "ok"
    if ok.any():
        pct, band = assign_bands(df.loc[ok, "score"])
        df.loc[ok, "rank_pct"], df.loc[ok, "band"] = pct.round(5), band
    df.sort_values("symbol").to_csv(out, index=False)
    return df


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "score"
    if cmd == "train":
        train()
    else:
        d = score()
        print(d["status"].value_counts().to_dict(), d["band"].value_counts().to_dict())
