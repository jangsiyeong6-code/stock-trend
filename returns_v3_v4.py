"""
v3·v4 뉴스 분류 행마다 '다음 주 초과수익률'을 붙이고, 요약 표를 docs/RETURNS_SUMMARY.md 로 저장한다.

실행: python returns_v3_v4.py

수익률 정의 (처음 정한 기준, PR #9 이전 방식):
  급증한 주 '다음 주'의 첫 거래일 시가 -> 마지막 거래일 종가 수익률 - 같은 구간 SPY 수익률.
  (PR #9 이후 analysis.next_week_performance 는 종가->종가라서 여기서는 쓰지 않는다.)
  analysis.load_prices / weekly_stats / detect_spikes 를 쓴다.
  다음 주가 아직 끝나지 않은 행(토요일이 오늘 이후)은 빈칸.
베이스라인: 같은 종목들의 '급증이 아닌 주'(급증 첫 주와 연속 급증 주 제외, 직전 8주 평균이 있는 주).
뉴스 분류 파일의 분류는 고치지 않는다.
"""

from pathlib import Path

import numpy as np
import pandas as pd

import analysis

DATA = analysis.DATA_DIR
DOCS = Path(__file__).parent / "docs"
NEWS_FILE = DATA / "news_classification_v3_v4_with_earnings.csv"
OUT_FILE = DATA / "news_returns_v3_v4.csv"
SUMMARY_FILE = DOCS / "RETURNS_SUMMARY.md"
WEEK = "급증한 주(일요일 시작)"
COL = "다음주_초과수익률"
GROUPS = ["대형", "중형", "소형"]
SMALL_N = 15
N_BOOT = 10_000
SEED = 0


def load_weekly(version):
    w = pd.read_csv(DATA / f"weekly_us_stock_search_{version}.csv", index_col=0, encoding="utf-8-sig")
    w.index = pd.to_datetime(w.index)
    today = pd.Timestamp.today().normalize()
    return w[w.index + pd.Timedelta(days=6) < today]  # 마지막 미완성 주 제외


def next_week_open_to_close(prices, ticker, weeks):
    """각 주 기준 다음 주 첫 시가 -> 마지막 종가 수익률 (종목, SPY). 끝나지 않은 다음 주는 NaN."""
    def ret(symbol):
        if prices["Close"][symbol].dropna().empty:
            return pd.Series(np.nan, index=weeks)
        w = analysis.weekly_stats(prices, symbol)
        nxt = weeks + pd.Timedelta(weeks=1)
        r = w["close"].reindex(nxt).to_numpy() / w["open"].reindex(nxt).to_numpy() - 1
        return pd.Series(r, index=weeks)

    stock, spy = ret(ticker), ret(analysis.MARKET)
    excess = stock - spy
    today = pd.Timestamp.today().normalize()
    unfinished = weeks + pd.Timedelta(days=13) >= today  # 다음 주 토요일이 오늘 이후
    excess[unfinished] = np.nan
    return excess


def stats(x, with_ci=False, rng=None):
    x = pd.Series(x).dropna() * 100
    n = len(x)
    row = {
        "n": n,
        "평균(%)": x.mean() if n else np.nan,
        "중앙값(%)": x.median() if n else np.nan,
        "양(+) 비율(%)": (x > 0).mean() * 100 if n else np.nan,
    }
    if with_ci:
        if n >= 2:
            boots = rng.choice(x.to_numpy(), size=(N_BOOT, n), replace=True).mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
        else:
            lo = hi = np.nan
        row["평균 95% CI(%)"] = f"[{lo:.2f}, {hi:.2f}]" if n >= 2 else ""
        row["CI가 0 포함"] = ("예" if lo <= 0 <= hi else "아니오") if n >= 2 else ""
    row["n<15"] = "⚠" if n < SMALL_N else ""
    return row


def fmt(df):
    out = df.copy()
    for c in ["평균(%)", "중앙값(%)", "양(+) 비율(%)"]:
        out[c] = out[c].map(lambda v: "" if pd.isna(v) else f"{v:.2f}" if "비율" not in c else f"{v:.1f}")
    return out


def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def main():
    news = pd.read_csv(NEWS_FILE, encoding="utf-8-sig")
    news[WEEK] = pd.to_datetime(news[WEEK])
    weekly = {v: load_weekly(v) for v in ["v3", "v4"]}
    groups = {
        v: pd.read_csv(DATA / f"ticker_groups_{v}.csv", index_col=0, encoding="utf-8-sig")["그룹"]
        for v in ["v3", "v4"]
    }
    tickers = sorted(set(news["종목"]))
    first_week = min(w.index.min() for w in weekly.values())
    print(f"종목 {len(tickers)}개 주가 받는 중...")
    prices = analysis.load_prices((first_week - pd.Timedelta(weeks=1)).strftime("%Y-%m-%d"), tickers=tickers)
    first_price = {t: prices["Close"][t].dropna().index.min() for t in tickers}
    late = {t: d for t, d in first_price.items() if pd.isna(d) or d > first_week + pd.Timedelta(weeks=2)}
    late_text = ", ".join(f"{t} ({'없음' if pd.isna(d) else d.date()}부터)" for t, d in late.items()) or "없음"
    print("주가가 없거나 늦게 시작하는 종목:", late_text)

    # ---- 1. 각 행의 다음 주 초과수익률 ----
    excess_rows = []
    baseline_rows = []
    for v in ["v3", "v4"]:
        for t in sorted(set(news.loc[news["차수"] == v, "종목"])):
            search = weekly[v][t]
            ex = next_week_open_to_close(prices, t, search.index)
            excess_rows.append(pd.DataFrame({"차수": v, "종목": t, WEEK: ex.index, COL: ex.to_numpy()}))
            sp = analysis.detect_spikes(search, **analysis.DEFAULT_SPIKE_SETTINGS)
            normal = sp["baseline"].notna() & ~sp["spike"] & ~sp["spike_continued"]
            baseline_rows.append(pd.DataFrame({"그룹": groups[v][t], COL: ex[normal].to_numpy()}))
    excess = pd.concat(excess_rows, ignore_index=True)
    baseline = pd.concat(baseline_rows, ignore_index=True)

    out = news.merge(excess, on=["차수", "종목", WEEK], how="left", validate="one_to_one")
    assert len(out) == len(news) and (out["분류"].values == news["분류"].values).all()
    out[COL] = out[COL].round(6)
    out_save = out.copy()
    out_save[WEEK] = out_save[WEEK].dt.strftime("%Y-%m-%d")
    out_save.to_csv(OUT_FILE, index=False, encoding="utf-8-sig")
    blank = out[out[COL].isna()]
    print(f"\n전체 {len(out)}행, 다음주_초과수익률 빈칸 {len(blank)}건")
    if len(blank):
        print(blank[["차수", "종목", WEEK]].assign(**{WEEK: blank[WEEK].dt.date}).to_string(index=False))

    rng = np.random.default_rng(SEED)

    # a. 실적주여부(예/아니오) x 그룹
    a_rows = []
    for e in ["예", "아니오"]:
        for g in GROUPS + ["전체"]:
            s = out[(out["실적주여부"] == e) & ((out["그룹"] == g) | (g == "전체"))][COL]
            a_rows.append({"실적주여부": e, "그룹": g, **stats(s, True, rng)})
    table_a = fmt(pd.DataFrame(a_rows))

    no = out[out["실적주여부"] == "아니오"]
    # b. 분류별 (미확인은 맨 아래 별도 줄)
    cats = [c for c in no["분류"].value_counts().index if c != "미확인"]
    b_rows = [{"분류": c, **stats(no.loc[no["분류"] == c, COL])} for c in cats]
    b_rows.append({"분류": "(소계) 미확인 제외", **stats(no.loc[no["분류"] != "미확인", COL])})
    b_rows.append({"분류": "미확인", **stats(no.loc[no["분류"] == "미확인", COL])})
    table_b = fmt(pd.DataFrame(b_rows))

    # c. 확신도
    hi = no["확신도"].isin(["높음", "중간"])
    lo = no["확신도"].isin(["낮음", "없음"])
    table_c = fmt(pd.DataFrame([
        {"확신도": "높음/중간", **stats(no.loc[hi, COL])},
        {"확신도": "낮음/없음", **stats(no.loc[lo, COL])},
    ]))
    other_conf = len(no) - hi.sum() - lo.sum()

    # d. 베이스라인
    d_rows = [{"그룹": g, **stats(baseline.loc[(baseline["그룹"] == g) | (g == "전체"), COL], True, rng)}
              for g in GROUPS + ["전체"]]
    table_d = fmt(pd.DataFrame(d_rows))

    excluded_unknown = (out["실적주여부"] == "알수없음").sum()
    md = f"""# 다음 주 초과수익률 요약 (v3·v4)

- 입력: `data/news_classification_v3_v4_with_earnings.csv` (977행, 분류는 고치지 않음) → 결과 `data/news_returns_v3_v4.csv`
- 수익률: 급증한 주 다음 주의 첫 거래일 시가 → 마지막 거래일 종가 수익률 − 같은 구간 SPY 수익률 (처음 정한 기준). PR #9 이후 `analysis.next_week_performance`는 종가→종가이며, 여기서는 쓰지 않았다.
- 다음 주가 끝나지 않았거나 주가가 없는 행은 빈칸이며 표에서 빠진다 (빈칸 {len(blank)}건).
  - 다음 주가 아직 안 끝난 행 (급증한 주 2026-11-29): {int((blank[WEEK] == blank[WEEK].max()).sum()) if len(blank) else 0}건
  - 그 밖의 빈칸 종목: {", ".join(f"{t} {n}건" for t, n in blank[blank[WEEK] != blank[WEEK].max()]["종목"].value_counts().items()) or "없음"}
  - yfinance 주가가 없거나 늦게 시작하는 종목: {late_text}. 이 종목들의 해당 기간은 베이스라인에서도 빠진다.
- 95% CI: 평균의 부트스트랩 신뢰구간 ({N_BOOT:,}회 재추출, 시드 {SEED}). ⚠ = n<{SMALL_N}.
- 만든 스크립트: `returns_v3_v4.py`

## a. 실적주여부 × 그룹

실적주여부 "예"는 v4만 해당한다 (v3 실적 주는 입력 파일에 없음). "알수없음" {excluded_unknown}건은 이 표에서 뺐다.

{md_table(table_a)}

## b. 실적주여부=아니오: 분류별

{md_table(table_b)}

## c. 실적주여부=아니오: 확신도

{md_table(table_c)}
{f"(확신도가 위 네 값이 아닌 행 {other_conf}건은 뺐다.)" if other_conf else ""}

## d. 베이스라인: 급증이 아닌 주 (같은 종목들, 그룹별)

같은 v3·v4 종목들({len(tickers)}개)에서 급증 첫 주와 연속 급증 주를 뺀, 직전 8주 평균이 있는 모든 주.

{md_table(table_d)}
"""
    DOCS.mkdir(exist_ok=True)
    SUMMARY_FILE.write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    main()
