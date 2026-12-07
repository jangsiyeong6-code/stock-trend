"""
v3·v4 뉴스 분류에 실적주여부(예/아니오/알수없음)를 붙인다. (수익률은 쓰지 않는다)

실행: python attach_earnings_v3_v4.py
  입력: data/news_classification_v3_v4.csv, data/new_spikes_v3_earnings.csv, data/new_spikes_v4_earnings.csv
  출력: data/news_classification_v3_v4_with_earnings.csv
키: (차수, 종목, 급증한 주(일요일 시작)). 붙지 않은 행은 실적주여부가 빈칸으로 남는다.
"""

import pandas as pd

from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"  # analysis.py 를 불러오지 않는다 (수익률 계산 코드와 분리)

WEEK = "급증한 주(일요일 시작)"
KEY = ["차수", "종목", WEEK]


def main():
    news = pd.read_csv(DATA_DIR / "news_classification_v3_v4.csv", encoding="utf-8-sig")
    flags = pd.concat([
        pd.read_csv(DATA_DIR / f"new_spikes_{v}_earnings.csv", encoding="utf-8-sig").assign(차수=v)
        for v in ["v3", "v4"]
    ])[KEY + ["실적주여부"]]

    merged = news.merge(flags, on=KEY, how="left", validate="one_to_one")
    merged.to_csv(DATA_DIR / "news_classification_v3_v4_with_earnings.csv", index=False, encoding="utf-8-sig")

    missing = merged[merged["실적주여부"].isna()]
    print(f"전체 {len(merged)}행, 실적주여부가 붙지 않은 행 {len(missing)}건")
    if len(missing):
        print(missing[KEY].to_string(index=False))

    # 실적 표시 파일에는 있는데 뉴스 분류에 없는 급증 주 (참고용)
    extra = flags.merge(news[KEY], on=KEY, how="left", indicator=True)
    extra = extra[extra["_merge"] == "left_only"]
    print("\n뉴스 분류에 없는 급증 주 (차수 x 실적주여부):")
    print(extra.groupby(["차수", "실적주여부"]).size().to_string() if len(extra) else "없음")

    table = pd.crosstab(
        [merged["차수"], merged["실적주여부"].fillna("(안 붙음)")], merged["분류"],
        margins=True, margins_name="합계",
    )
    print("\n== 분류 개수 (차수 x 실적주여부) ==")
    print(table.to_string())


if __name__ == "__main__":
    main()
