"""뉴스 감성 효과 분석을 v5 상위 1,000건까지 넓혀 다시 돌린다 (분석 보조 스크립트, 앱 기능 아님).

실행:  python news_effect_v5.py [old|v5|all]    # 기본 all. 결과 -> data/_effect_v5_<이름>.pkl (git 제외), 문서는 `python news_effect_v5.py report`
        python news_effect_v5.py report         # 세 결과를 합쳐 docs/NEWS_SENTIMENT_EFFECT_V5.md 작성

기존 문서(docs/NEWS_SENTIMENT_EFFECT.md, v3·v4 977건)는 그대로 두고, 같은 방법(news_sentiment_effect.run_analysis)을
  old = v3·v4 표본만 (기존 문서 재현), v5 = v5 상위 1,000건만, all = 둘을 합친 표본
에 각각 돌려 비교한다.

v5 패널: data/weekly_us_stock_search_v5.csv 의 모든 종목 (급증 아닌 주 = 대조군 포함) x 저장된 주간 가격(weekly_prices.csv.gz) + SPY.
급증 정의·다음 주/4주 초과수익률·실적 주 정의는 search_spike_effect.py 와 같다. v5 급증 주 중 뉴스를 조사한 1,000건 밖의 급증 주는
분석에서 뺀다 (라벨이 없으므로 급증 주로도 대조군으로도 쓰지 않는다).
"""

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
import news_sentiment_effect as nse
import search_spike_effect as sse

DATA = analysis.DATA_DIR
ROOT = Path(__file__).parent
REPORT = ROOT / "docs" / "NEWS_SENTIMENT_EFFECT_V5.md"
OLD_PANEL = sse.PANEL_FILE
PRICES = DATA / "weekly_prices.csv.gz"
SEARCH_V5 = DATA / "weekly_us_stock_search_v5.csv"


def frame_from_weekly(bars, symbols):
    """저장된 주간 막대 -> yfinance 일봉과 같은 열 구조 (인덱스 = 그 주 마지막 거래일)."""
    b = bars[bars["symbol"].isin(symbols)].copy()
    b["session"] = pd.to_datetime(b["session"])
    cols = {}
    for field, name in (("open", "Open"), ("close", "Close"), ("volume", "Volume")):
        cols[name] = b.pivot(index="session", columns="symbol", values=field)
    return pd.concat(cols, axis=1)


def build_v5_panel(labelled=None):
    wide = pd.read_csv(SEARCH_V5, index_col=0, encoding="utf-8-sig")
    wide.index = pd.to_datetime(wide.index)
    today = pd.Timestamp.today().normalize()
    wide = wide[wide.index + pd.Timedelta(days=6) < today]
    labelled = nse.load_groups(("v5",)) if labelled is None else labelled
    tickers = sorted(set(labelled["ticker"]) & set(wide.columns))
    # 대조군이 되는 같은 종목의 급증 아닌 주도 필요하므로 라벨이 있는 종목의 전 기간을 쓴다
    bars = pd.read_csv(PRICES)
    tickers = [t for t in tickers if t in set(bars["symbol"])]
    first = wide.index.min() - pd.Timedelta(weeks=2)
    spy = analysis.load_prices(first.strftime("%Y-%m-%d"), tickers=[])      # SPY 일봉 (MARKET 만)
    stock = frame_from_weekly(bars, tickers)
    spy = spy.copy()
    spy.index = pd.DatetimeIndex(spy.index).tz_localize(None) if spy.index.tz is not None else spy.index
    prices = pd.concat([stock, spy.loc[:, (slice(None), [analysis.MARKET])]], axis=1)
    prices = prices.sort_index()
    er = pd.read_csv(DATA / "earnings_results.csv")
    days = {s: g["report_date"].tolist() for s, g in er.groupby("symbol")}
    as_of = pd.Timestamp.now(tz="UTC")
    frames = []
    for t in tickers:
        search = wide[t].dropna()
        search = search.astype(float)
        if search.empty or prices["Close"][t].dropna().empty:
            continue
        f = sse.ticker_panel(t, search, prices, days.get(t, []), as_of)
        f["sample"] = "v5"
        frames.append(f)
    panel = pd.concat(frames, ignore_index=True)
    panel["as_of"] = as_of.strftime("%Y-%m-%d")
    return panel


TOP_N = 1000        # PR #51 에서 조사한 상위 1,000건


def v5_groups(part):
    """v5 라벨 그룹. part: 'top' = 상위 1,000건(#51), 'rest' = 그 뒤 나머지, 'full' = 전부."""
    g = nse.load_groups(("v5",))
    if part == "full":
        return g
    top = pd.read_csv(DATA / "news_v5_targets.csv", encoding="utf-8-sig").head(TOP_N)
    keys = set(zip(top["종목"], pd.to_datetime(top["급증한 주"])))
    in_top = [k in keys for k in zip(g["ticker"], g["week"])]
    return g[in_top] if part == "top" else g[[not x for x in in_top]]


def run(which):
    """which: old | v5 (= 상위 1,000건, #51 결과) | all (= old + 상위 1,000건, #51 결과) |
    rest | full | fullall (= old + v5 전부)"""
    old_panel = pd.read_csv(OLD_PANEL, encoding="utf-8-sig")
    if which in ("rest", "full", "fullall"):
        v5_panel = build_v5_panel(v5_groups("full"))
        v5_panel["week"] = pd.to_datetime(v5_panel["week"])
        if which == "fullall":
            old_panel["week"] = pd.to_datetime(old_panel["week"])
            res = nse.run_analysis(pd.concat([old_panel, v5_panel], ignore_index=True),
                                   pd.concat([nse.load_groups(("v3", "v4")), v5_groups("full")], ignore_index=True))
        else:
            res = nse.run_analysis(v5_panel, v5_groups(which))
    elif which == "old":
        res = nse.run_analysis(old_panel, nse.load_groups(("v3", "v4")))
    else:
        v5_panel = build_v5_panel()
        v5_panel["week"] = pd.to_datetime(v5_panel["week"])
        if which == "v5":
            res = nse.run_analysis(v5_panel, v5_groups("top"))
        else:
            old_panel["week"] = pd.to_datetime(old_panel["week"])
            res = nse.run_analysis(pd.concat([old_panel, v5_panel], ignore_index=True), pd.concat([nse.load_groups(("v3", "v4")), v5_groups("top")], ignore_index=True))
    res["p"] = res["p"][["ticker", "week", "grp"]]       # 저장 크기 줄이기
    with open(DATA / f"_effect_v5_{which}.pkl", "wb") as f:
        pickle.dump(res, f)
    print(which, "done", res["n_by_group"], flush=True)


# ---------------------------------------------------------------- 보고서
def load(which):
    with open(DATA / f"_effect_v5_{which}.pkl", "rb") as f:
        return pickle.load(f)


def cell(tab, g, kind):
    r = tab.set_index("구분").loc[g]
    if kind == "beat":
        return f"{r['이긴비율 차이(%p)']:+.1f}%p {r['이긴비율 95% 구간']}"
    return f"{r['평균초과 차이(%p)']:+.2f}%p {r['평균초과 95% 구간']}"


def compare_table(res, key, kind, groups):
    names = {"old": "v3·v4 (기존 문서)", "v5": "v5 상위 1,000건", "all": "합친 표본"}
    rows = []
    for g in groups:
        row = {"그룹": g}
        for w in ("old", "v5", "all"):
            r = res[w]
            n = r["n_by_group"].get(g, 0)
            row[names[w]] = f"N={n}: " + (cell(r[key], g, kind) if n else "-")
        rows.append(row)
    return nse.md(pd.DataFrame(rows))


def report():
    res = {w: load(w) for w in ("old", "v5", "all")}
    groups = ["긍정", "부정", "중립", "뉴스 없음"]
    pair = {w: res[w]["pair"].set_index("구분") for w in res}
    prow = []
    for lab in ["다음 주 · 전체", "4주 · 전체", "다음 주 · 하락 주만"]:
        row = {"비교": f"긍정 − 부정, {lab}"}
        for w, nm in (("old", "v3·v4"), ("v5", "v5"), ("all", "합친 표본")):
            r = pair[w].loc[lab]
            row[nm] = f"N={int(r['N(긍정)'])}/{int(r['N(부정)'])}: 이긴비율 {r['이긴비율 차이(%p)']:+.1f}%p {r['이긴비율 95% 구간']}, 초과수익률 {r['평균초과 차이(%p)']:+.2f}%p {r['평균초과 95% 구간']}"
        prow.append(row)
    sig_all = nse.significant_cells(res["all"])
    sig_txt = "; ".join(f"{nse.TABLE_NAMES[t]} · {lab} · {tag} {v:+.1f}%p {ci}" for t, lab, tag, v, ci in sig_all) or "없음"
    a = res["all"]
    pa = pair["all"].loc["다음 주 · 전체"]
    n = {w: res[w]["n_by_group"] for w in res}
    dirs = {w: res[w]["crosstab"].set_index("구분") for w in res}
    neg_dn = {w: dirs[w].loc["부정", "하락"] / dirs[w].loc["부정", ["상승", "하락"]].sum() * 100 for w in res}
    conclude_sig = nse.ci_excludes_zero(pa["이긴비율 95% 구간"]) or nse.ci_excludes_zero(pa["평균초과 95% 구간"])
    text = f"""# 뉴스 호재·악재 효과: v5 상위 1,000건을 더해 다시 본 결과 (NEWS_SENTIMENT_EFFECT_V5)

> `python news_effect_v5.py all` 등으로 만든 결과를 `python news_effect_v5.py report` 가 문서로 쓴다. 기존 문서 `docs/NEWS_SENTIMENT_EFFECT.md`(v3·v4 977건)는 그대로 둔다.
> 분석 전용이다. 앱의 확률은 바꾸지 않았다.

## 한 줄 답

**{'표본을 넓혀도 결론은 같지 않다: 긍정 − 부정 비교의 구간이 0을 벗어난다.' if conclude_sig else '표본을 넓혀도 결론은 같다: 호재/악재 라벨이 다음 주 SPY 대비 성과를 믿을 만하게 가르지 못한다.'}**
합친 표본(v3·v4 + v5 상위 1,000건)의 긍정 − 부정은 이긴 비율 {pa['이긴비율 차이(%p)']:+.1f}%p {pa['이긴비율 95% 구간']}, 평균 초과수익률 {pa['평균초과 차이(%p)']:+.2f}%p {pa['평균초과 95% 구간']} (긍정 {int(pa['N(긍정)'])}건 · 부정 {int(pa['N(부정)'])}건). 기존 v3·v4만으로는 {pair['old'].loc['다음 주 · 전체', '이긴비율 차이(%p)']:+.1f}%p {pair['old'].loc['다음 주 · 전체', '이긴비율 95% 구간']}였다.

## 표본

| 그룹 | v3·v4 | v5 상위 1,000건 | 합친 표본 |
|---|---|---|---|
""" + "\n".join(f"| {g} | {n['old'].get(g, 0)} | {n['v5'].get(g, 0)} | {n['all'].get(g, 0)} |" for g in groups) + f"""

(다음 주 수익률이 있고 기준선이 있는 급증 주만 센다. v5 라벨은 `news_v5.py`가 붙였다: 실적은 EPS 서프라이즈 규칙, SEC 공시는 규칙, 헤드라인은 사람이 고른 것. v3·v4 라벨은 사람이 요약을 읽고 붙였다 — 라벨링 방식이 다르다는 점이 두 표본의 큰 차이다.)

- 부정 뉴스 중 하락 주 비율: v3·v4 {neg_dn['old']:.0f}%, v5 {neg_dn['v5']:.0f}%, 합친 표본 {neg_dn['all']:.0f}%.
- 합친 표본에서 95% 구간이 0을 벗어난 칸: {sig_txt}.

## 같은 방향·크기·실적 주 칸의 평범한 주 대비 — 다음 주 이긴 비율 차이 (95% 종목 단위 구간)

{compare_table(res, 'matched_1w', 'beat', groups)}

## 같은 칸 대비 — 다음 주 평균 초과수익률 차이

{compare_table(res, 'matched_1w', 'ex', groups)}

## 같은 칸 대비 — 4주 이긴 비율 차이

{compare_table(res, 'matched_4w', 'beat', groups)}

## 긍정 − 부정 직접 비교

{nse.md(pd.DataFrame(prow))}

## 합친 표본 상세 (기존 문서와 같은 표)

실적 주 제외, 다음 주:

{nse.md(a['noearn_1w'].drop(columns=['순열 p']), 2)}

같은 방향 안:

{nse.md(a['by_dir_1w'].drop(columns=['순열 p']), 2)}

## 읽는 법과 한계

- v3·v4 열은 이번에 같은 패널·같은 코드로 다시 계산한 값이라 기존 문서(PR #47)의 숫자와 같아야 하며, 그 문서는 보존했다.
- 방법은 `news_sentiment_effect.py` 와 같다 (같은 칸의 평범한 주와 비교, 종목 단위 부트스트랩 {nse.N_BOOT}회, 순열검정). 비교 표의 N은 그룹의 급증 주 수다.
- **v5 라벨의 출처**: 실적(EPS 서프라이즈 규칙)과 SEC 공시는 자동 규칙, Google News 헤드라인은 #47처럼 사람이 읽고 골랐다 (`data/news_v5_keep_headlines.txt`). 공시 기반 중립이 많고 키워드 규칙은 거칠다. 실적 라벨은 v3·v4와 같은 규칙이다.
- v5는 검색 강도(검색량/기준선)가 가장 큰 1,000건만이다. 급증이 약한 나머지 약 9,500건에는 같은 결론이 적용되는지 모른다.
- v5 종목은 S&P 1500 구성과 인기 종목이라 v3·v4와 겹치는 점이 많지만, 같은 종목이 여러 번 급증하므로(AMRX 16주 등) 종목 단위 구간으로 보정했다.
- 다중비교, 라벨 사후성, 비용 미반영 등 기존 문서 7절의 한계가 그대로 적용된다.
"""
    REPORT.write_text(text, encoding="utf-8")
    print("report ->", REPORT)


REPORT_FULL = ROOT / "docs" / "NEWS_SENTIMENT_EFFECT_V5_FULL.md"


def report_full():
    """docs/NEWS_SENTIMENT_EFFECT_V5_FULL.md: v5 전체(10,491주)를 더한 결과를 이전 결과들과 나란히."""
    names = {"old": "v3·v4", "v5": "v5 상위 1,000건 (#51)", "rest": "v5 나머지", "full": "v5 전체", "fullall": "v3·v4 + v5 전체"}
    order = list(names)
    res = {w: load(w) for w in order}
    groups = ["긍정", "부정", "중립", "뉴스 없음"]

    def tab(key, kind):
        rows = []
        for g in groups:
            row = {"그룹": g}
            for w in order:
                n = res[w]["n_by_group"].get(g, 0)
                row[names[w]] = f"N={n}: " + (cell(res[w][key], g, kind) if n else "-")
            rows.append(row)
        return nse.md(pd.DataFrame(rows))

    pair = {w: res[w]["pair"].set_index("구분") for w in order}
    prow = []
    for lab in ["다음 주 · 전체", "4주 · 전체", "다음 주 · 하락 주만"]:
        row = {"비교": f"긍정 − 부정, {lab}"}
        for w in order:
            r = pair[w].loc[lab]
            row[names[w]] = (f"N={int(r['N(긍정)'])}/{int(r['N(부정)'])}: 이긴비율 {r['이긴비율 차이(%p)']:+.1f}%p {r['이긴비율 95% 구간']}, "
                           f"초과수익률 {r['평균초과 차이(%p)']:+.2f}%p {r['평균초과 95% 구간']}")
        prow.append(row)
    nrow = [{"그룹": g, **{names[w]: res[w]["n_by_group"].get(g, 0) for w in order}} for g in groups]
    pair["all"] = load("all")["pair"].set_index("구분")      # #51 의 합친 결과
    a = res["fullall"]
    pa = pair["fullall"].loc["다음 주 · 전체"]
    pf = pair["full"].loc["다음 주 · 전체"]
    p1 = pair["v5"].loc["다음 주 · 전체"]
    sig = nse.significant_cells(a)
    sig_txt = "; ".join(f"{nse.TABLE_NAMES[t]} · {lab} · {tag} {v:+.1f}%p {ci}" for t, lab, tag, v, ci in sig) or "없음"
    zero = not (nse.ci_excludes_zero(pa["이긴비율 95% 구간"]) or nse.ci_excludes_zero(pa["평균초과 95% 구간"]))
    m1 = {w: res[w]["matched_1w"].set_index("구분") for w in order}
    text = f"""# 뉴스 호재·악재 효과: v5 전체 {res['full']['n_by_group'].get('긍정', 0) + res['full']['n_by_group'].get('부정', 0) + res['full']['n_by_group'].get('중립', 0) + res['full']['n_by_group'].get('뉴스 없음', 0):,}건 (NEWS_SENTIMENT_EFFECT_V5_FULL)

> `python news_effect_v5.py rest|full|fullall` 후 `python news_effect_v5.py report_full`. #51의 결과(`docs/NEWS_SENTIMENT_EFFECT_V5.md`, 상위 1,000건)와 기존 문서(`docs/NEWS_SENTIMENT_EFFECT.md`, v3·v4)는 그대로 둔다. 분석 전용, 앱 확률은 바꾸지 않았다.

## 한 줄 답

**{'전체 표본으로 넓혀도 결론은 같다: 호재/악재 라벨이 다음 주 SPY 대비 성과를 믿을 만하게 가르지 못한다.' if zero else '전체 표본에서는 긍정 − 부정 비교의 구간이 0을 벗어난다: 아래 표를 보라.'}**
v3·v4 + v5 전체의 긍정 − 부정: 이긴 비율 {pa['이긴비율 차이(%p)']:+.1f}%p {pa['이긴비율 95% 구간']}, 평균 초과수익률 {pa['평균초과 차이(%p)']:+.2f}%p {pa['평균초과 95% 구간']} (긍정 {int(pa['N(긍정)'])}건 · 부정 {int(pa['N(부정)'])}건). 비교: #51(상위 1,000건 + v3·v4) {pair['all'].loc['다음 주 · 전체', '이긴비율 차이(%p)']:+.1f}%p {pair['all'].loc['다음 주 · 전체', '이긴비율 95% 구간']}, v5 전체만 {pf['이긴비율 차이(%p)']:+.1f}%p {pf['이긴비율 95% 구간']}.

## 표본 (다음 주 수익률이 있는 급증 주)

{nse.md(pd.DataFrame(nrow), 0)}

- 합친 표본에서 95% 구간이 0을 벗어난 칸: {sig_txt}.
- 주가 자료가 없는 종목(저장된 주간 가격에 없음)의 급증 주는 분석에서 빠진다.

## 같은 방향·크기·실적 주 칸의 평범한 주 대비 — 다음 주 이긴 비율 차이

{tab('matched_1w', 'beat')}

## 같은 칸 대비 — 다음 주 평균 초과수익률 차이

{tab('matched_1w', 'ex')}

## 같은 칸 대비 — 4주 이긴 비율 차이

{tab('matched_4w', 'beat')}

## 긍정 − 부정 직접 비교

{nse.md(pd.DataFrame(prow))}

## 합친 표본(v3·v4 + v5 전체) 상세

실적 주 제외, 다음 주:

{nse.md(a['noearn_1w'].drop(columns=['순열 p']), 2)}

같은 방향 안:

{nse.md(a['by_dir_1w'].drop(columns=['순열 p']), 2)}

## 읽는 법과 한계

- 방법은 `news_sentiment_effect.py`와 같다 (같은 칸 평범한 주와 비교, 종목 단위 부트스트랩 {nse.N_BOOT}회, 순열검정). v5 전체는 검색 강도가 2.0~20배로 넓어서 앞의 1,000건(6.4배 이상)보다 약한 급증이 대부분이다.
- v5 라벨은 실적(EPS 서프라이즈 규칙)·SEC 공시(규칙)·사람이 고른 Google News 헤드라인이 섞여 있고 v3·v4는 요약을 읽고 붙인 라벨이라 방식이 다르다. 헤드라인 기반은 검토했지만 놓친 것이 많고(대략 사람이 읽은 후보 중 일부만 채택), `조사했지만 뉴스 없음` 중에는 실제 뉴스가 있었으나 못 찾은 주가 섞여 있을 수 있다.
- 같은 종목이 여러 번 급증하므로 종목 단위 구간으로 보정했다. 다중비교, 라벨 사후성, 비용 미반영 등 기존 문서의 한계가 그대로 적용된다.
"""
    REPORT_FULL.write_text(text, encoding="utf-8")
    print("report ->", REPORT_FULL)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    {"report": report, "report_full": report_full}.get(cmd, lambda: run(cmd))()
