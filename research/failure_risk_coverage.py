"""실패 위험 등급의 '자료 부족' 줄이기 검증 (규칙 기반, AI 없음). docs/FAILURE_RISK_BAND.md

질문: 재무·공매도 자료가 모자라 등급을 못 내던 종목을 대체 계산(Altman Z 입력 대체, 발행주식수 대체, FINRA 코드 고치기)으로 등급 내면, 등급이 여전히 믿을 만한가?
방법: 같은 학습·시험 분할(결과가 2022-01-01 전에 끝난 행으로 학습, 2022+ 시험), 1년 안 '엄격한 실패'(파산·상장 요건 미달).
      '화면에 실제로 등급이 나가는 종목'(공매도 자료와 재무가 있는 종목)만 그 달 안에서 줄 세워 등급을 나누고, 등급별 실제 실패 비율을 센다.
      - 이전: 예전 표(research/cache/failure_panel.pkl, 대체 계산 전 자료) + 예전 규칙
      - 이후: 대체 계산을 넣은 표(가벼운 표, build_scoring_panel) + 새 규칙
      - 대체 계산에 기댄 행만 따로: 대체 계산 없이도 등급이 났을 행 / 대체 계산 때문에 등급이 난 행의 등급별 실패 비율
    python research/failure_risk_coverage.py        # 결과: research/results_failure_risk_coverage.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import failure_panel as fpn  # noqa: E402
import failure_risk as fr  # noqa: E402

OUT = HERE / "results_failure_risk_coverage.json"
COLS = ["altman_z", "si_pct", "ohlson_o", "f_exec", "f_listing", "sv_ratio"]
BAND_EDGES = [(0.0, 0.01, "상위 1%"), (0.01, 0.05, "상위 1–5%"), (0.05, 0.10, "상위 5–10%"), (0.10, 1.01, "나머지 90%")]


def eligible_rows(df):
    """화면 규칙: 공매도 자료(잔고 비율 또는 거래량 비율)와 재무(Altman Z) 둘 다 있어야 등급을 낸다."""
    return (df["si_pct"].notna() | df["sv_ratio"].notna()) & df["altman_z"].notna()


def month_pct(df, p):
    """그 달 안에서 위험 순위 비율 (0 = 가장 위험, 같은 점수는 평균 순위; failure_risk_score.assign_bands 와 같은 식)."""
    s = pd.Series(np.asarray(p, float), index=df.index)
    r = s.groupby(df["t"]).rank(ascending=False, method="average")
    n = s.groupby(df["t"]).transform("size")
    return ((r - 1) / n).to_numpy()


def band_rates(pct, y):
    out = {}
    for lo, hi, name in BAND_EDGES:
        m = (pct >= lo) & (pct < hi)
        k, f = int(m.sum()), int(y[m].sum())
        out[name] = {"행": k, "실패": f, "비율": f / k if k else None}
    return out


def fit_and_score(panel, cols=COLS, days=365):
    """학습(결과가 2022 전에 끝난 행) -> 시험(2022+) 점수. 반환 (시험 표, 점수, 라벨, 점수표 정보)."""
    main = panel[~panel["in_bankruptcy"]].reset_index(drop=True)
    y, usable = fr.make_labels(main, days, True)
    use = main[usable].reset_index(drop=True)
    use["y"] = y[usable]
    tr = use[use["t"] + pd.Timedelta(days=days) < fr.SPLIT]
    te = use[use["t"] >= fr.SPLIT].copy()
    predict, info = fr.fit_scorecard(tr, tr["y"].to_numpy(), cols)
    te["p"] = predict(te)
    return te, info, len(tr), int(tr["y"].sum())


def evaluate(te, elig, label):
    """시험 표에서 elig 인 행만 그 달 안에서 줄 세워 등급별 실패 비율."""
    e = te[elig].copy()
    pct = month_pct(e, e["p"])
    y = e["y"].to_numpy()
    res = {"이름": label, "시험 행": int(len(e)), "실패 행": int(y.sum()), "기본 비율": float(y.mean()) if len(y) else None, "종목·회사 수": int(e["key"].nunique()),
           "실패 회사 수": int(e.loc[e["y"] == 1, "key"].nunique()), "AUC": fr.auc(e["p"], y), "등급": band_rates(pct, y)}
    return res, e.assign(pct=pct)


def group_bands(e, mask, label):
    """이미 줄 세운 표 e(pct 열 포함)에서 mask 인 행만 등급별 실패 비율 (순위는 전체 기준을 그대로 쓴다)."""
    s = e[mask]
    y = s["y"].to_numpy()
    return {"이름": label, "행": int(len(s)), "실패 행": int(y.sum()), "기본 비율": float(y.mean()) if len(y) else None, "실패 회사 수": int(s.loc[s["y"] == 1, "key"].nunique()),
            "AUC": fr.auc(s["p"], y) if y.sum() else None, "등급": band_rates(s["pct"].to_numpy(), y)}


def boot_auc(s, n=300, seed=0):
    """회사 단위 군집 부트스트랩 AUC 95% 구간 (실패 회사가 몇 곳 안 되는 집단의 불확실성을 보이려고)."""
    groups = pd.Series(np.arange(len(s))).groupby(s["key"].to_numpy()).apply(lambda x: x.to_numpy()).tolist()
    p, y = s["p"].to_numpy(), s["y"].to_numpy()
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        a = fr.auc(p[idx], y[idx])
        if np.isfinite(a):
            v.append(a)
    return [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] if v else None


def run():
    old = pd.read_pickle(fr.PANEL_CACHE)
    new = fpn.build_scoring_panel()
    new_nofb = fpn.build_scoring_panel(verbose=False, fallbacks=False)
    res = {"설명": __doc__.split("\n")[0]}
    te_o, info_o, n_o, f_o = fit_and_score(old)
    te_n, info_n, n_n, f_n = fit_and_score(new)
    te_x, _, _, _ = fit_and_score(new_nofb)
    res["학습"] = {"이전": {"행": n_o, "실패 행": f_o}, "이후": {"행": n_n, "실패 행": f_n}}
    r_old_all, _ = evaluate(te_o, np.ones(len(te_o), bool), "이전 모델 · 시험 구간 전체 행 (연구에서 낸 숫자와 같은 모집단)")
    r_old, e_old = evaluate(te_o, eligible_rows(te_o), "이전: 예전 자료 · 등급이 나가던 종목만")
    r_nofb, e_nofb = evaluate(te_x, eligible_rows(te_x), "새 자료(발행주식수·FINRA 코드 고침) · 재무 대체 계산 없음")
    r_new, e_new = evaluate(te_n, eligible_rows(te_n), "이후: 새 자료 + 재무 대체 계산 · 등급이 나가는 종목만")
    res["전체 모집단"], res["이전"], res["새 자료만(재무 대체 없음)"], res["이후"] = r_old_all, r_old, r_nofb, r_new
    # 대체 계산에 기댄 행 vs 아닌 행 (이후 모델의 같은 줄 세우기 안에서)
    fb = e_new["altman_fb"].fillna(0).astype(int)
    key_old = set(zip(e_old["key"], e_old["t"]))
    was = pd.Series([(k, t) in key_old for k, t in zip(e_new["key"], e_new["t"])], index=e_new.index)
    res["이후 안에서 나눔"] = {"예전 규칙으로도 등급이 났던 행": group_bands(e_new, was, "예전 규칙으로도 등급이 났던 행"),
                         "새로 등급이 난 행": group_bands(e_new, ~was, "새로 등급이 난 행"),
                         "대체 계산 없이 계산된 행(altman_fb = 0)": group_bands(e_new, fb == 0, "대체 계산 없음"),
                         "대체 계산이 하나라도 든 행": group_bands(e_new, fb > 0, "대체 계산 있음")}
    names = {1: "운전자본 0(유동 구분 없음)", 2: "세전이익+이자로 EBIT 대신", 4: "최근 분기x4", 8: "지난 분기 값 이어 씀", 16: "이익잉여금 0", 32: "순이익+이자로 EBIT 대신"}
    for nm in ("새로 등급이 난 행", "대체 계산이 하나라도 든 행"):
        m = (~was) if nm.startswith("새로") else (fb > 0)
        res["이후 안에서 나눔"][nm]["AUC 95% 구간(회사 군집 부트스트랩)"] = boot_auc(e_new[m])
    res["대체 종류별"] = {n: group_bands(e_new, (fb & b) > 0, n) for b, n in names.items()}
    res["점수표"] = {"이전": info_o["점수표"], "이후": info_n["점수표"], "이후 edges": info_n["_edges"], "이후 points": info_n["_points"], "이후 has_na": info_n["_has_na"]}
    # 집단별(은행·리츠 등 업종은 표에 업종이 없어 여기서는 못 나눈다) : 시험 구간 연도별 실패 비율
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return res


if __name__ == "__main__":
    r = run()
    for k in ("전체 모집단", "이전", "새 자료만(재무 대체 없음)", "이후"):
        v = r[k]
        print(k, v["시험 행"], v["실패 행"], round(v["AUC"], 3), {b: (x["행"], x["실패"], None if x["비율"] is None else round(x["비율"] * 100, 2)) for b, x in v["등급"].items()})
    for k, v in {**r["이후 안에서 나눔"], **r["대체 종류별"]}.items():
        print(k, v["행"], v["실패 행"], {b: (x["행"], x["실패"]) for b, x in v["등급"].items()})
