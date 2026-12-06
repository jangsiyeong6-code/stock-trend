"""
급증한 주에 실적 발표가 있었는지 표시한다. (수익률은 계산하지 않는다)

실행:  python earnings_flag.py          (yfinance 에서 실적일을 새로 받아 data/earnings_dates.csv 에 저장)
       python earnings_flag.py --cached (저장된 data/earnings_dates.csv 를 그대로 사용)

판정 (급증한 주 = 일요일 ~ 토요일, 미국 동부 시간 기준 날짜):
  - 예      : 그 주 안에 실적 발표일이 있다
  - 아니오  : 그 주 안에는 없고, 그 주 앞뒤의 실적일 간격이 MAX_GAP_DAYS 이하라
              사이에 빠진 분기가 없다고 볼 수 있다
  - 알수없음: 실적일을 못 받았거나, 그 주가 받은 기간 밖이거나, 앞뒤 간격이 너무 커서
              빠진 실적일이 있을 수 있다 (추측하지 않는다)
"""

import sys

import pandas as pd
import yfinance as yf

import analysis

EARNINGS_FILE = analysis.DATA_DIR / "earnings_dates.csv"
START = pd.Timestamp("2021-11-21")
LIMIT = 100  # 분기마다 1개 -> 100개면 약 25년치
MAX_GAP_DAYS = 120  # 분기 간격(약 91일)보다 넉넉하게. 이보다 크면 중간이 빠졌을 수 있다

YES, NO, UNKNOWN = "예", "아니오", "알수없음"


def fetch_earnings_dates(tickers):
    """yfinance 에서 종목별 실적 발표 날짜만 받아온다 (EPS 등 숫자는 버린다)."""
    rows = []
    for t in tickers:
        try:
            d = yf.Ticker(t).get_earnings_dates(limit=LIMIT)
        except Exception as exc:  # 못 받으면 그 종목은 '알수없음'
            print(f"{t}: 실적일을 받지 못함 ({exc})")
            continue
        if d is None or d.empty:
            print(f"{t}: 실적일이 비어 있음")
            continue
        dates = sorted({ts.date() for ts in d.index})  # 미국 동부 시간 기준 날짜
        rows += [{"종목": t, "실적일": day.isoformat()} for day in dates]
    return pd.DataFrame(rows, columns=["종목", "실적일"])


def coverage_report(earnings, tickers, last_week_end):
    """종목별 개수와 2021-11-21 ~ 마지막 급증 주까지 빠진 기간이 있는지."""
    rows = []
    for t in tickers:
        days = pd.to_datetime(earnings.loc[earnings["종목"] == t, "실적일"]).sort_values()
        in_range = days[(days >= START - pd.Timedelta(days=MAX_GAP_DAYS)) & (days <= last_week_end + pd.Timedelta(days=MAX_GAP_DAYS))]
        gaps = [
            f"{a.date()}~{b.date()}" for a, b in zip(in_range[:-1], in_range[1:])
            if (b - a).days > MAX_GAP_DAYS
        ]
        problems = []
        if days.empty:
            problems.append("실적일 없음")
        else:
            if days.min() > START:
                problems.append(f"시작이 늦음({days.min().date()})")
            if days.max() < last_week_end:
                problems.append(f"끝이 이름({days.max().date()})")
            if gaps:
                problems.append("간격 큼: " + ", ".join(gaps))
        rows.append({
            "종목": t,
            "가져온 개수": len(days),
            "가장 이른 날": days.min().date() if len(days) else None,
            "가장 늦은 날": days.max().date() if len(days) else None,
            "2021-11-21 이후 개수": int((days >= START).sum()),
            "빠진 기간": "; ".join(problems) or "없음",
        })
    return pd.DataFrame(rows)


def flag_week(ticker, week_start, earnings):
    """급증한 주 하나 -> (실적일 문자열, 예/아니오/알수없음)."""
    days = pd.to_datetime(earnings.loc[earnings["종목"] == ticker, "실적일"]).sort_values()
    if days.empty:
        return "", UNKNOWN
    week_end = week_start + pd.Timedelta(days=6)  # 토요일
    inside = days[(days >= week_start) & (days <= week_end)]
    if len(inside):
        return ";".join(d.date().isoformat() for d in inside), YES
    before, after = days[days < week_start], days[days > week_end]
    if before.empty or after.empty:
        return "", UNKNOWN  # 받은 기간 밖
    if (after.iloc[0] - before.iloc[-1]).days > MAX_GAP_DAYS:
        return "", UNKNOWN  # 사이에 빠진 실적일이 있을 수 있음
    return "", NO


def flag_spikes(spikes, earnings):
    """spikes: 종목, 급증한 주(일요일 시작) 컬럼이 있는 표."""
    out = spikes[["종목", "급증한 주(일요일 시작)"]].copy()
    flags = [
        flag_week(t, pd.Timestamp(w), earnings)
        for t, w in zip(out["종목"], out["급증한 주(일요일 시작)"])
    ]
    out["실적일"] = [f[0] for f in flags]
    out["실적주여부"] = [f[1] for f in flags]
    return out


def main():
    if "--cached" in sys.argv:
        earnings = pd.read_csv(EARNINGS_FILE, encoding="utf-8-sig")
    else:
        earnings = fetch_earnings_dates(analysis.TICKERS)
        earnings.to_csv(EARNINGS_FILE, index=False, encoding="utf-8-sig")

    new_spikes = pd.read_csv(analysis.DATA_DIR / "new_spikes.csv", encoding="utf-8-sig")
    news = pd.read_csv(analysis.DATA_DIR / "news_classification.csv", encoding="utf-8-sig")
    all_weeks = pd.to_datetime(pd.concat([new_spikes["급증한 주(일요일 시작)"], news["급증한 주(일요일 시작)"]]))
    last_week_end = all_weeks.max() + pd.Timedelta(days=6)

    print("== 종목별 실적일 ==")
    print(coverage_report(earnings, analysis.TICKERS, last_week_end).to_string(index=False))

    flagged = flag_spikes(new_spikes, earnings)
    flagged.to_csv(analysis.DATA_DIR / "new_spikes_earnings.csv", index=False, encoding="utf-8-sig")
    print("\n== 새 종목 급증 후보 ==")
    print(flagged["실적주여부"].value_counts().reindex([YES, NO, UNKNOWN], fill_value=0).to_string())

    # 검증: 원래 3종목 19건 vs 뉴스 분류 '실적·매출 전망'
    check = flag_spikes(news, earnings)
    check["뉴스 분류가 실적"] = (news["분류"] == analysis.EARNINGS).map({True: "예", False: "아니오"})
    print("\n== 검증: 원래 3종목 19건 ==")
    print(pd.crosstab(check["실적주여부"], check["뉴스 분류가 실적"], margins=True, margins_name="합계").to_string())
    mismatch = check[check["실적주여부"] != check["뉴스 분류가 실적"]]
    print("\n불일치:")
    print(mismatch.merge(news[["종목", "급증한 주(일요일 시작)", "분류"]]).to_string(index=False) if len(mismatch) else "없음")


if __name__ == "__main__":
    main()
