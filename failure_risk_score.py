"""종목별 '실패 위험 등급'(낮음 · 보통 · 높음 · 매우 높음) 계산 — 규칙 기반 점수표, AI/LLM 없음. 설명: docs/FAILURE_RISK.md, docs/FAILURE_RISK_BAND.md

    python failure_risk_score.py score    # 지금 값으로 등급 계산 -> data/failure_risk.csv (주간 업데이트가 부른다)
    python failure_risk_score.py train    # 점수표를 다시 학습 -> data/failure_risk_model.json (연구용 표를 다시 만들기 때문에 오래 걸린다, 수동)

등급은 그날 전체 종목의 위험 순위(점수 높은 순) 비율로 정한다: 상위 1% = 매우 높음, 1–5% = 높음, 5–10% = 보통, 나머지 = 낮음.
각 등급의 과거 실패 비율은 시험 구간(2022년 이후)에서 잰 값(연구 결과 JSON)을 모델 파일에 넣어 두었다.
자료 부족: 공매도 자료(잔고 또는 거래량 비율)나 재무(Altman Z)가 없으면 등급을 내지 않는다.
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


def band_sentence(model, band):
    """등급의 과거 실패 비율을 쉬운 문장으로."""
    rate = model["band_rates"][BAND_KEY[band]] * 100
    base = model["base_rate"] * 100
    txt = f"{rate:.1f}%" if rate < 1 else f"{rate:.0f}%" if rate >= 10 else f"{rate:.1f}%"
    return f"이 단계 종목은 과거(2022–2025년)에 1년 안에 망해서 상장폐지된 비율이 약 {txt}였어요 (전체 평균 {base:.1f}%)."


# ---------------------------------------------------------------- 학습 (수동)

def train():
    sys.path.insert(0, str(ROOT / "research"))
    import failure_panel as fpn
    import failure_risk as fr
    panel = fr.load_panel()
    main = panel[~panel["in_bankruptcy"]].reset_index(drop=True)
    y, usable = fr.make_labels(main, 365, True)
    use = main[usable].reset_index(drop=True)
    yy = y[usable]
    cols = VALIDATED_FEATURES                               # 연구(docs/FAILURE_RISK.md)에서 시험 구간 숫자를 낸 6개 특성 그대로
    _, info = fr.fit_scorecard(use, yy, cols)
    res = json.loads((ROOT / "research" / "results_failure_risk.json").read_text(encoding="utf-8"))
    cell = res["결과"]["엄격(파산·상장요건 미달)|12개월|고정"]["tier1"]["점수표"]
    bands = {k: v["비율"] for k, v in cell["위험 구간별 실제 실패 비율"].items()}
    model = {"features": cols, "edges": info["_edges"], "points": info["_points"], "has_na": info["_has_na"], "점수표": info["점수표"],
             "band_rates": bands, "band_rows": {k: {"행": v["행"], "실패": v["실패"]} for k, v in cell["위험 구간별 실제 실패 비율"].items()},
             "base_rate": cell["기본 비율"], "trained_rows": int(len(use)), "trained_failures": int(yy.sum()), "trained_through": str(use["t"].max().date()),
             "설명": "점수표(3분위 구간, 10점 = 위험 2배). 등급별 과거 비율은 research/results_failure_risk.json (엄격 12개월, 시험 2022+)"}
    MODEL.write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
    print("저장", MODEL, cols)


# ---------------------------------------------------------------- 매주 계산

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
    rows = []
    for r in g.to_dict("records"):
        rec = {"symbol": r["symbol"], "as_of": str(today.date()), "status": "자료 부족", "score": np.nan, "rank_pct": np.nan, "band": "", "reasons": ""}
        if bool(r.get("in_bankruptcy")):
            rec["status"] = "이미 파산 신청"
        elif eligible(r):
            rec["status"], rec["score"] = "ok", float(total_score(model, r))
            rec["reasons"] = " | ".join(reasons(model, r))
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
