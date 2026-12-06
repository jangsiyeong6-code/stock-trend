"""
v3 새 종목 68개: 급증 주 찾기 + 실적 발표 주 표시. (수익률은 계산하지 않는다. 주가도 받지 않는다)

실행:  python spikes_v3.py           (실적일을 yfinance 에서 새로 받아 data/earnings_dates_v3.csv 에 저장)
       python spikes_v3.py --cached  (저장된 data/earnings_dates_v3.csv 사용)

급증 규칙은 analysis.detect_spikes + analysis.DEFAULT_SPIKE_SETTINGS 그대로 (8주, 2배, 기준선 5, 연속이면 첫 주만).
실적 판정은 earnings_flag.py 의 함수 그대로.
"""

import sys

import pandas as pd

import analysis
import earnings_flag

DATA = analysis.DATA_DIR
WEEKLY_FILE = DATA / "weekly_us_stock_search_v3.csv"
GROUPS_FILE = DATA / "ticker_groups_v3.csv"
EARNINGS_FILE = DATA / "earnings_dates_v3.csv"
SPIKES_FILE = DATA / "new_spikes_v3.csv"
FLAGS_FILE = DATA / "new_spikes_v3_earnings.csv"
GROUP_ORDER = ["대형", "중형", "소형"]


def load_weekly():
    """주 시작일(일요일) x 종목 검색량 표. 아직 끝나지 않은 주는 load_trends 와 똑같이 뺀다."""
    w = pd.read_csv(WEEKLY_FILE, index_col=0, encoding="utf-8-sig")
    w.index = pd.to_datetime(w.index)
    today = pd.Timestamp.today().normalize()
    return w[w.index + pd.Timedelta(days=6) < today]


def find_spikes(weekly, groups):
    rows = []
    for t in weekly.columns:
        d = analysis.detect_spikes(weekly[t], **analysis.DEFAULT_SPIKE_SETTINGS)
        d = d[d["spike"]]
        rows.append(pd.DataFrame({
            "종목": t,
            "그룹": groups[t],
            "급증한 주": d.index.strftime("%Y-%m-%d"),
            "검색량": d["search"].to_numpy(),
            "기준선": d["baseline"].round(2).to_numpy(),
        }))
    return pd.concat(rows, ignore_index=True)


def main():
    weekly = load_weekly()
    groups = pd.read_csv(GROUPS_FILE, index_col=0, encoding="utf-8-sig")["그룹"]
    assert set(weekly.columns) == set(groups.index), "검색량 파일과 그룹 파일의 종목이 다릅니다"
    tickers = list(weekly.columns)
    print(f"종목 {len(tickers)}개, 주 {len(weekly)}개 ({weekly.index.min().date()} ~ {weekly.index.max().date()})")

    spikes = find_spikes(weekly, groups)
    spikes.to_csv(SPIKES_FILE, index=False, encoding="utf-8-sig")

    if "--cached" in sys.argv:
        earnings = pd.read_csv(EARNINGS_FILE, encoding="utf-8-sig")
    else:
        earnings = earnings_flag.fetch_earnings_dates(tickers)
        earnings.to_csv(EARNINGS_FILE, index=False, encoding="utf-8-sig")

    last_week_end = weekly.index.max() + pd.Timedelta(days=6)
    report = earnings_flag.coverage_report(earnings, tickers, last_week_end)
    print("\n== 실적일 받은 상태 ==")
    print(report.to_string(index=False))

    flags = earnings_flag.flag_spikes(
        spikes.rename(columns={"급증한 주": "급증한 주(일요일 시작)"}), earnings
    )
    flags.to_csv(FLAGS_FILE, index=False, encoding="utf-8-sig")

    table = pd.crosstab(
        spikes["그룹"], flags["실적주여부"], margins=True, margins_name="합계"
    ).reindex(index=GROUP_ORDER + ["합계"])
    print("\n== 급증 주 개수 (그룹 x 실적주여부) ==")
    print(table.to_string())


if __name__ == "__main__":
    main()
