"""
v3·v4 뉴스 분류 행마다 '다음 주 초과수익률'을 붙이고, 요약 표를 docs/RETURNS_SUMMARY.md 로 저장한다.

실행: python returns_v3_v4.py

급증 주 마지막 거래일 수정 종가부터 다음 주 마지막 거래일 수정 종가까지
종목과 SPY의 수익률을 비교한다. PR #9과 같은 analysis.next_week_performance를 사용한다.
베이스라인: 같은 종목들의 '급증이 아닌 주'(급증 첫 주와 연속 급증 주 제외, 직전 8주 평균이 있는 주).
뉴스 분류 파일의 분류는 고치지 않는다.
"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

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
REASON = "수익률_빈칸_사유"
GROUPS = ["대형", "중형", "소형"]
SMALL_N = 15
N_BOOT = 10_000
SEED = 0


def load_weekly(version):
    w = pd.read_csv(DATA / f"weekly_us_stock_search_{version}.csv", index_col=0, encoding="utf-8-sig")
    w.index = pd.to_datetime(w.index)
    today = pd.Timestamp.today().normalize()
    return w[(w.index <= analysis.ARCHIVED_EXTRA_LAST_WEEK) & (w.index + pd.Timedelta(days=6) < today)]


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
            values = x.to_numpy()
            boots = np.concatenate([
                rng.choice(values, size=(min(256, N_BOOT - i), n), replace=True).mean(axis=1)
                for i in range(0, N_BOOT, 256)
            ])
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


def describe_absent(news, universe):
    """뉴스 분류 파일에 없는 종목과 그 사정 (급증 주 수, 실적주여부)."""
    rows = []
    for v, tickers in universe.items():
        flags = pd.read_csv(DATA / f"new_spikes_{v}_earnings.csv", encoding="utf-8-sig")
        in_news = set(news.loc[news["차수"] == v, "종목"])
        for t in tickers:
            if t in in_news:
                continue
            f = flags.loc[flags["종목"] == t, "실적주여부"]
            if f.empty:
                reason = "급증 주 없음"
            else:
                counts = ", ".join(f"{k} {n}건" for k, n in f.value_counts().items())
                reason = f"급증 주 {len(f)}건이 모두 실적 주 ({counts}). v3는 실적 주를 뉴스 분류에서 뺐다"
            rows.append({"차수": v, "종목": t, "사정": reason})
    return pd.DataFrame(rows, columns=["차수", "종목", "사정"])


def main(out_file=OUT_FILE, summary_file=SUMMARY_FILE):
    news = pd.read_csv(NEWS_FILE, encoding="utf-8-sig")
    news[WEEK] = pd.to_datetime(news[WEEK])
    weekly = {v: load_weekly(v) for v in ["v3", "v4"]}
    groups = {
        v: pd.read_csv(DATA / f"ticker_groups_{v}.csv", index_col=0, encoding="utf-8-sig")["그룹"]
        for v in ["v3", "v4"]
    }
    # 베이스라인 대상: v3·v4 전체 종목 (기존 30종목과 겹친 TXN 제외)
    universe = {v: [t for t in weekly[v].columns if t not in analysis.TICKERS] for v in ["v3", "v4"]}
    tickers = sorted(set(universe["v3"]) | set(universe["v4"]))
    absent = describe_absent(news, universe)
    first_week = min(w.index.min() for w in weekly.values())
    print(f"종목 {len(tickers)}개 주가 받는 중...")
    prices = analysis.load_prices((first_week - pd.Timedelta(weeks=1)).strftime("%Y-%m-%d"), tickers=tickers)
    if prices["Close"][analysis.MARKET].dropna().empty:
        raise RuntimeError("SPY 수정 종가를 받지 못했습니다. 결과를 갱신할 수 없습니다.")
    first_price = {t: prices["Close"][t].dropna().index.min() for t in tickers}
    late = {t: d for t, d in first_price.items() if pd.isna(d) or d > first_week + pd.Timedelta(weeks=2)}
    late_text = ", ".join(f"{t} ({'없음' if pd.isna(d) else d.date()}부터)" for t, d in late.items()) or "없음"
    print("주가가 없거나 늦게 시작하는 종목:", late_text)

    # ---- 1. 각 행의 다음 주 초과수익률 ----
    as_of = pd.Timestamp.now(tz="UTC")
    excess_rows = []
    baseline_rows = []
    for v in ["v3", "v4"]:
        for t in universe[v]:
            search = weekly[v][t]
            weeks = search.index.union(news.loc[(news["차수"] == v) & (news["종목"] == t), WEEK])
            performance = analysis.next_week_performance(weeks, prices, t, as_of=as_of)
            excess_rows.append(pd.DataFrame({
                "차수": v, "종목": t, WEEK: weeks,
                COL: performance["excess"].to_numpy(),
                REASON: performance["unavailable_reason"].to_numpy(),
            }))
            sp = analysis.detect_spikes(search, **analysis.DEFAULT_SPIKE_SETTINGS)
            normal = sp["baseline"].notna() & ~sp["spike"] & ~sp["spike_continued"]
            baseline_rows.append(pd.DataFrame({
                "그룹": groups[v][t], COL: performance.loc[sp.index[normal], "excess"].to_numpy(),
            }))
    excess = pd.concat(excess_rows, ignore_index=True)
    baseline = pd.concat(baseline_rows, ignore_index=True)

    out = news.merge(excess, on=["차수", "종목", WEEK], how="left", validate="one_to_one")
    assert len(out) == len(news) and (out["분류"].values == news["분류"].values).all()
    assert out[REASON].notna().all()
    out_save = out.copy()
    out_save[WEEK] = out_save[WEEK].dt.strftime("%Y-%m-%d")
    out_save[COL] = out_save[COL].round(6)
    blank = out[out[COL].isna()]
    blank_table = blank.groupby([REASON, "종목"]).agg(
        건수=(WEEK, "size"),
        급증주=(WEEK, lambda w: ", ".join(d.strftime("%Y-%m-%d") for d in sorted(w))),
    ).reset_index().rename(columns={REASON: "이유", "급증주": "급증한 주"})
    blank_table = blank_table[["종목", "건수", "급증한 주", "이유"]]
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

- 입력: `data/news_classification_v3_v4_with_earnings.csv` ({len(news)}행) → 결과 `data/news_returns_v3_v4.csv`
- 주가 조회 기준일 (UTC): {as_of.date().isoformat()}
- 수익률은 급증 주 마지막 거래일 수정 종가 → 다음 주 마지막 거래일 수정 종가로 계산한다. 종목과 SPY에 같은 NYSE 거래일을 적용하고, 종목 수익률에서 SPY 수익률을 뺀다. 급증이 아닌 주의 베이스라인에도 같은 계산을 적용한다.
- 전체 {out[COL].count()}건에서 비교 가능하며 평균 초과수익률은 {out[COL].mean() * 100:+.2f}%p, SPY 상회 비율은 {out[COL].dropna().gt(0).mean() * 100:.1f}%다.
- 다음 주가 끝나지 않았거나 주가가 없는 행은 빈칸이며 표에서 빠진다 (빈칸 {len(blank)}건, 이유는 아래 "빈칸과 빠진 종목" 참고).
- 95% CI: 평균의 부트스트랩 신뢰구간 ({N_BOOT:,}회 재추출, 시드 {SEED}). ⚠ = n<{SMALL_N}.
- 만든 스크립트: `returns_v3_v4.py`

## 빈칸과 빠진 종목

### 다음주_초과수익률 빈칸 {len(blank)}건

{md_table(blank_table)}

- 주가가 없거나 늦게 시작하는 종목 전체: {late_text}. 이 종목들의 주가 없는 기간은 베이스라인에서도 빠진다.

### 뉴스 분류 파일에 없는 종목 {len(absent)}개

아래 종목은 표 a~c에는 행이 없고, 표 d(베이스라인)에만 들어간다.

{md_table(absent) if len(absent) else "없음"}

## a. 실적주여부 × 그룹

실적주여부 "예"는 v4만 해당한다 (v3 실적 주는 입력 파일에 없음). "알수없음" {excluded_unknown}건은 이 표에서 뺐다.

{md_table(table_a)}

## b. 실적주여부=아니오: 분류별

{md_table(table_b)}

## c. 실적주여부=아니오: 확신도

{md_table(table_c)}
{f"(확신도가 위 네 값이 아닌 행 {other_conf}건은 뺐다.)" if other_conf else ""}

## d. 베이스라인: 급증이 아닌 주 (v3·v4 전체 종목, 그룹별)

v3·v4 전체 {len(tickers)}종목(v3 {len(universe["v3"])} + v4 {len(universe["v4"])}, 기존 종목과 겹친 TXN 제외)에서, 급증 첫 주와 연속 급증 주를 뺀 주 가운데 직전 8주 평균이 있는 모든 주.

{md_table(table_d)}
"""
    if out[COL].count() == 0:
        raise RuntimeError("비교 가능한 사례가 없어 결과를 갱신할 수 없습니다.")
    summary_file.parent.mkdir(exist_ok=True)
    out_save.to_csv(out_file, index=False, encoding="utf-8-sig")
    summary_file.write_text(md, encoding="utf-8")
    print("\n" + md)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="v3·v4 수정 종가 기준 결과를 다시 계산합니다.")
    parser.add_argument("--output-dir", type=Path, help="검토용 결과를 저장할 새 폴더")
    args = parser.parse_args()
    if args.output_dir is None:
        main()
    else:
        destination = args.output_dir.resolve()
        if destination.exists():
            parser.error(f"이미 있는 폴더입니다: {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as staging:
            candidate = Path(staging) / "results"
            candidate.mkdir()
            main(candidate / OUT_FILE.name, candidate / SUMMARY_FILE.name)
            candidate.rename(destination)
