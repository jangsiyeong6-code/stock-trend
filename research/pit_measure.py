"""시점별 종목 목록으로 다시 재기 — 오늘 목록(A) vs 그때 목록(B, C, D) (규칙 기반, AI 호출 없음).

세계 (같은 주(週), 같은 기간 2017-12 ~ 지금):
  A  오늘 목록: 오늘 3억 달러 이상인 2,740개 전부 (지금 앱)
  B  A 중 그 주에 시가총액(주간 종가 x 그때 발행주식수)이 3억 이상이던 것만
  C  B + 오늘은 3억 밑(또는 목록 밖)이지만 그때는 3억 이상이던 '살아 있는' 종목(야후 가격 있음)
  D  C + 폐지된 종목 (사건표 + FINRA 에서 사라진 회사). 가격이 없으면 폐지일 수익률 규칙(파산 -70%, 요건 미달·기타 -30%, 인수합병 0%)으로만 들어옴

    python research/pit_measure.py [--rule default|mild|severe] [--out research/results_pit.json]
앞서 research/pit_fetch.py all, pit_universe.py listing/prices/recover/build 를 돌려 둬야 한다 (docs/POINT_IN_TIME.md 의 '다시 만드는 법').
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))
import delisted_measure as dmz  # noqa: E402
import pit_universe as pu  # noqa: E402
import drop_model as dm  # noqa: E402

DATA = ROOT / "data"
dmz.CACHE = pu.CACHE                       # vix.csv, credit.csv (큰 하락 모델 입력)
WORLDS = ("A", "B", "C", "C+가격없음")      # 'C+가격없음' = 위 설명의 D 세계


def build_world_pit(rule=None):
    rule = rule or dmz.TERMINAL
    P = pu.build_pit(verbose=False)
    weeks = P["weeks"]
    spy = dmz.load_spy(weeks)
    ev = P["events"]
    priced = dmz.load_priced()
    close = pd.concat([P["S_close"], P["X_close"]], axis=1)
    kind = {c: "S" for c in P["S_close"].columns}
    kind.update({c: "X" for c in P["X_close"].columns})
    ciks = {c: None for c in close.columns}
    elig_cols = {c: P["S_elig"][c] for c in P["S_close"].columns}
    elig_cols.update({c: P["X_elig"][c] for c in P["X_close"].columns})
    n_priced, extra = 0, {}
    for r in ev.itertuples():
        if r.cik in priced and r.src == "sec_25nse":
            s = dmz.with_terminal(priced[r.cik], r.delist_date, r.reason, rule)
            name = f"D{r.cik}"
            extra[name] = s.reindex(weeks)
            kind[name], ciks[name] = "D", r.cik
            elig_cols[name] = P["D_elig"][r.cik]
            n_priced += 1
    if extra:
        close = pd.concat([close, pd.DataFrame(extra)], axis=1)
    elig = pd.DataFrame(elig_cols).reindex(columns=close.columns).fillna(False).astype(bool)
    synth = ev[~ev["cik"].isin({ciks[c] for c in ciks if kind[c] == "D"})].copy()
    W = dmz.World(close, kind, ciks, elig, synth, spy)
    W.em, W.ev, W.n_priced, W.P = P["D_elig"], ev, n_priced, P
    return dmz.prepare(W)


# ---------------------------------------------------------------- 통계: 덩어리 부트스트랩과 다중비교 보정

def block_bootstrap_diff(a, b, block=4, B=2000, seed=20261225):
    """같은 날짜의 두 수익률 열 a, b (같은 길이)의 평균 차이 (b - a): 덩어리(block) 부트스트랩. 반환 (차이, 95% 구간, 양쪽 p)."""
    d = np.asarray(b, float) - np.asarray(a, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 8:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan"), "n": int(n)}
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    means = np.empty(B)
    for i in range(B):
        st = rng.integers(0, n, nb)
        idx = (st[:, None] + np.arange(block)[None, :]) % n
        means[i] = d[idx.ravel()[:n]].mean()
    c = d - d.mean()                                   # 귀무(차이 0)에서의 분포로 p 값
    nulls = np.empty(B)
    for i in range(B):
        st = rng.integers(0, n, nb)
        idx = (st[:, None] + np.arange(block)[None, :]) % n
        nulls[i] = c[idx.ravel()[:n]].mean()
    p = float((np.abs(nulls) >= abs(d.mean())).mean())
    return {"diff": float(d.mean()), "lo": float(np.percentile(means, 2.5)), "hi": float(np.percentile(means, 97.5)), "p": max(p, 1 / B), "n": int(n)}


def holm(ps):
    """Holm-Bonferroni 보정 p 값 (입력 순서 유지)."""
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    m = len(ps)
    out = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * ps[i]))
        out[i] = run
    return out


def weekly_rate_pairs(W, h, cut, wa, wb, sel):
    """주마다 (오름/하락) 비율 두 세계의 차이를 부트스트랩하기 위한 주별 비율 Series 둘. wa, wb: bool 마스크 (주 x 열)."""
    _, rise, drop = dmz.outcomes(W, h, cut)
    out = {}
    for lab, y in (("rise", rise), ("drop", drop)):
        ra = y.where(wa).loc[sel].mean(axis=1)
        rb = y.where(wb).loc[sel].mean(axis=1)
        out[lab] = (ra, rb)
    return out


def base_rate_tests(W):
    """A->B, B->C 의 큰 하락·오름 비율 차이(주별 평균의 차이)의 부트스트랩. (C->D 는 규칙값이라 검정하지 않는다)"""
    masks = dmz.world_masks(W)
    last = W.weeks[-1]
    rows = []
    for h, cut in dmz.BASE_H.items():
        wk_ok = (W.weeks >= dmz.EVAL_START) & (W.weeks <= last - pd.Timedelta(weeks=h))
        for pair in (("A", "B"), ("B", "C")):
            pr = weekly_rate_pairs(W, h, cut, masks[pair[0]], masks[pair[1]], wk_ok)
            for lab in ("drop", "rise"):
                ra, rb = pr[lab]
                t = block_bootstrap_diff(ra.to_numpy(), rb.to_numpy(), block=max(4, h))
                rows.append({"h": h, "pair": f"{pair[0]}→{pair[1]}", "target": lab, **t})
    ps = holm([r["p"] for r in rows])
    for r, p in zip(rows, ps):
        r["p_holm"] = float(p)
    return rows


def strategy_tests(W):
    """A→B, B→C 의 4주 수익률 차이 (같은 재조정일끼리) 부트스트랩: 평균 4주 수익률 차이 (비율)."""
    rows = []
    for name in dmz.STRATS:
        rets = {w: dmz.run_strategy(W, name, w)[0] for w in ("A", "B", "C")}
        for a, b in (("A", "B"), ("B", "C")):
            ix = rets[a].index.intersection(rets[b].index)
            t = block_bootstrap_diff(rets[a].loc[ix].to_numpy(), rets[b].loc[ix].to_numpy(), block=3)
            rows.append({"strategy": name, "pair": f"{a}→{b}", **t, "diff_annual_approx": float((1 + t["diff"]) ** dmz.PER_YEAR - 1) if np.isfinite(t["diff"]) else None})
    ps = holm([r["p"] for r in rows])
    for r, p in zip(rows, ps):
        r["p_holm"] = float(p)
    return rows


def famous_section(W):
    """마법공식·F 점수·다우의 개들: 오늘 목록 vs 그때 목록, 가격 없는 실패 종목 민감도, 부트스트랩."""
    import pit_famous as pf
    P = W.P
    fq = pf.quarterly_ttm(pd.read_csv(DATA / "fundamentals_quarterly.csv.gz", parse_dates=["end", "avail"]))
    out, series = {}, {}
    for name, picker in (("마법공식 상위 30", pf.pick_magic), ("피오트로스키 F 점수", pf.pick_fscore)):
        row = {}
        for lab, world, adj in (("A", "A", None), ("B", "B", None), ("B+실패 -30% (무작위 담김)", "B", (1.0, -0.30)), ("B+실패 -70% (무작위 담김)", "B", (1.0, -0.70)),
                                ("B+실패 -70% (2배 담김)", "B", (2.0, -0.70)), ("B+실패 -100% (무작위 담김)", "B", (1.0, -1.0))):
            r, npk = pf.annual_run(W, fq, picker, world, P, adj)
            row[lab] = {**pf.stats_row(r), "picks_by_year": npk, "cash_years": int(sum(v == 0 for v in npk.values()))}
            series[(name, lab)] = r
        out[name] = row
    members = pf.dow_membership()
    today = list(__import__("famous_data").DOW30)
    yf_data = pf.dow_dividends(sorted(set(today) | set().union(*members.values())))
    rowD = {}
    for lab, mem in (("A", None), ("B", members)):
        r, info = pf.dogs_run(W, mem, yf_data, today)
        rowD[lab] = {**pf.stats_row(r), "years": info}
        series[("다우의 개들", lab)] = r
    out["다우의 개들"] = rowD
    tests = []
    for name in out:
        a, b = series[(name, "A")], series[(name, "B")]
        ix = a.index.intersection(b.index)
        t = block_bootstrap_diff(a.loc[ix].to_numpy(), b.loc[ix].to_numpy(), block=13)
        tests.append({"strategy": name, "pair": "A→B", **t, "diff_annual_approx": float((1 + t["diff"]) ** pf.PER_YEAR - 1) if np.isfinite(t["diff"]) else None})
    return out, tests


def count_variants(res):
    """본 비교 칸 수: 기준 비율 + 큰 하락 모델 + 전략 + 검정 (docs 에 그대로 옮긴다)."""
    n_base = sum(len(v) for v in res["base_rates"].values())
    n_model = sum(len(v) for v in res["drop_model"].values())
    n_strat = sum(len([k for k in v if k != "hit_rate"]) for v in res["strategies"].values())
    n_fam = sum(len(v) for v in res["famous"].values())
    n_tests = len(res.get("tests_base_rates", [])) + len(res.get("tests_strategies", []))
    return {"base_rate_cells": n_base, "drop_model_cells": n_model, "price_strategy_cells": n_strat, "famous_strategy_cells": n_fam, "bootstrap_tests": n_tests,
            "total_cells": n_base + n_model + n_strat + n_fam, "holm_family_sizes": {"base_rates": len(res.get("tests_base_rates", [])), "strategies": len(res.get("tests_strategies", []))}}


def world_sizes(W):
    """주마다 평균 종목 수 (세계별) — 연도별."""
    masks = dmz.world_masks(W)
    out = {}
    for y in range(2018, int(W.weeks[-1].year) + 1):
        sel = (W.weeks.year == y) & (W.weeks >= dmz.EVAL_START)
        row = {n: float(m.loc[sel].sum(axis=1).mean()) for n, m in masks.items()}
        row["C+가격없음(가격 없는 폐지 포함)"] = row["C"] + float(sum(dmz.synth_weight(W, 1, dmz.FAIL + dmz.MERGE)[sel]) / max(1, sel.sum()))
        out[y] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "results_pit.json"))
    ap.add_argument("--rule", choices=["default", "mild", "severe"], default="default")
    ap.add_argument("--skip-tests", action="store_true")
    a = ap.parse_args()
    rule = dict(dmz.TERMINAL)
    if a.rule == "mild":
        rule.update({"파산": -0.30})
    elif a.rule == "severe":
        rule.update({"파산": -1.0, "상장 요건 미달·자진": -0.50, "기타(사유 불명)": -0.50})
    W = build_world_pit(rule)
    model = dm.load_model()
    P, nrows = dmz.model_predictions(W, model)
    res = {"rule": a.rule, "terminal_rule": rule,
           "world": {"columns": int(W.close.shape[1]), "S": int(sum(k == "S" for k in W.kind.values())), "X": int(sum(k == "X" for k in W.kind.values())),
                     "D_priced": int(W.n_priced), "events": int(len(W.ev)), "events_by_src": W.ev["src"].value_counts().to_dict(), "unpriced_events": int(len(W.synth)),
                     "events_by_reason": W.ev["reason"].value_counts().to_dict(),
                     "sizes_by_year": world_sizes(W)},
           "base_rates": dmz.base_rates(W), "drop_model": dmz.drop_model_eval(W, model, P), "strategies": dmz.strategy_table(W)}
    res["famous"], ftests = famous_section(W)
    if not a.skip_tests:
        res["tests_base_rates"] = base_rate_tests(W)
        st = strategy_tests(W) + ftests
        for r, p in zip(st, holm([r["p"] for r in st])):
            r["p_holm"] = float(p)
        res["tests_strategies"] = st
        res["x_glitch_excluded"] = W.P["x_glitch_excluded"]
        res["variants_counted"] = count_variants(res)
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print("저장:", a.out)


if __name__ == "__main__":
    main()
