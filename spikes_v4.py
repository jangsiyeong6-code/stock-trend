"""
v4 새 종목: 급증 주 찾기 + 실적 발표 주 표시. (수익률은 계산하지 않는다. 주가도 받지 않는다)

실행:  python spikes_v4.py           (실적일을 yfinance 에서 새로 받아 data/earnings_dates_v4.csv 에 저장)
       python spikes_v4.py --cached  (저장된 data/earnings_dates_v4.csv 사용)

규칙은 spikes_v3.py 와 똑같다:
  - 급증: analysis.detect_spikes + analysis.DEFAULT_SPIKE_SETTINGS (8주, 2배, 기준선 5, 연속이면 첫 주만)
  - 아직 끝나지 않은 마지막 주는 뺀다 (load_trends 와 같은 방식)
  - 실적 판정: earnings_flag.py 의 함수 그대로
추가: 저장소의 기존 종목(analysis.TICKERS)과 겹치는 종목은 급증 계산에서 뺀다 (TXN, DATA_LOG 참고).
"""

import sys

import pandas as pd

import analysis
import earnings_flag
from spikes_v3 import GROUP_ORDER, find_spikes

DATA = analysis.DATA_DIR
WEEKLY_FILE = DATA / "weekly_us_stock_search_v4.csv"
GROUPS_FILE = DATA / "ticker_groups_v4.csv"
EARNINGS_FILE = DATA / "earnings_dates_v4.csv"
SPIKES_FILE = DATA / "new_spikes_v4.csv"
FLAGS_FILE = DATA / "new_spikes_v4_earnings.csv"


def load_weekly():
    """주 시작일(일요일) x 종목 검색량 표. 아직 끝나지 않은 주는 뺀다."""
    w = pd.read_csv(WEEKLY_FILE, index_col=0, encoding="utf-8-sig")
    w.index = pd.to_datetime(w.index)
    today = pd.Timestamp.today().normalize()
    return w[w.index + pd.Timedelta(days=6) < today]


def main():
    weekly = load_weekly()
    groups = pd.read_csv(GROUPS_FILE, index_col=0, encoding="utf-8-sig")["그룹"]
    assert set(weekly.columns) == set(groups.index), "검색량 파일과 그룹 파일의 종목이 다릅니다"

    overlap = [t for t in weekly.columns if t in analysis.TICKERS]
    if overlap:
        print(f"기존 종목과 겹쳐서 제외: {overlap}")
    weekly = weekly.drop(columns=overlap)
    groups = groups.drop(index=overlap)
    tickers = list(weekly.columns)
    print(f"종목 {len(tickers)}개 {groups.value_counts().reindex(GROUP_ORDER).to_dict()}, "
          f"주 {len(weekly)}개 ({weekly.index.min().date()} ~ {weekly.index.max().date()})")

    spikes = find_spikes(weekly, groups)
    spikes.to_csv(SPIKES_FILE, index=False, encoding="utf-8-sig")

    if "--cached" in sys.argv:
        earnings = pd.read_csv(EARNINGS_FILE, encoding="utf-8-sig")
    else:
        earnings = earnings_flag.fetch_earnings_dates(tickers)
        earnings.to_csv(EARNINGS_FILE, index=False, encoding="utf-8-sig")

    last_week_end = weekly.index.max() + pd.Timedelta(days=6)
    print("\n== 실적일 받은 상태 ==")
    print(earnings_flag.coverage_report(earnings, tickers, last_week_end).to_string(index=False))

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
