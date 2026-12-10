"""data/new_spikes_v5.csv 에서 뉴스 조사 대상 급증 주를 고른다 (분석 보조 스크립트, 앱 기능 아님).

실행:  python select_news_v5.py [N]      # 기본 1000 -> data/news_v5_targets.csv

급증 강도 = 검색량 / 기준선 (기준선 = 직전 8주 평균; analysis.detect_spikes 가 급증을 정의할 때 쓰는 값).
순서: 강도 내림차순, 같으면 검색량 큰 것, 그래도 같으면 종목·주 순 (항상 같은 순서). 그래서 N을 키우면
이전 목록이 그대로 앞부분에 들어간다 (같은 파일을 더 길게 다시 쓰면 이어서 조사할 수 있다).
"""

import sys

import pandas as pd

import analysis

SRC = analysis.DATA_DIR / "new_spikes_v5.csv"
OUT = analysis.DATA_DIR / "news_v5_targets.csv"


def ranked():
    s = pd.read_csv(SRC, encoding="utf-8-sig")
    s["강도"] = (s["검색량"] / s["기준선"]).round(3)
    s = s.sort_values(["강도", "검색량", "종목", "급증한 주"], ascending=[False, False, True, True], kind="mergesort")
    s.insert(0, "순위", range(1, len(s) + 1))
    return s.reset_index(drop=True)


def main(n=1000):
    top = ranked().head(n)
    top.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{len(top)}개 -> {OUT.name} (강도 {top['강도'].min():.2f} ~ {top['강도'].max():.2f}, 종목 {top['종목'].nunique()}개)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
