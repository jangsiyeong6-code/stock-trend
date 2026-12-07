"""저장된 뉴스 요약과 직접 입력한 글에서 방향성 표현을 찾는다."""
import json

import pandas as pd
import streamlit as st

from analysis import DATA_DIR, load_news_returns
from import_trends import snapshot_path
from refresh_news import DOJ_SCOPE_NOTE

WEEK = "급증한 주(일요일 시작)"
POSITIVE = ("목표가 상향", "목표가를 올", "투자의견 상향", "예상을 웃돌", "기대치를 웃돌", "전망을 상향")
NEGATIVE = ("목표가 하향", "목표가를 낮", "투자의견 하향", "예상을 밑돌", "기대치를 밑돌", "전망을 하향")


def cues(text):
    positive = [term for term in POSITIVE if term in text]
    negative = [term for term in NEGATIVE if term in text]
    if positive and negative:
        label = "양방향 표현"
    elif positive:
        label = "긍정 표현"
    elif negative:
        label = "부정 표현"
    else:
        label = "판단 보류"
    return label, ", ".join(positive + negative)


st.title("뉴스 요약과 글의 방향성 표현")
mode = st.radio("자료", ["저장된 뉴스 요약", "직접 입력한 글", "미국 법무부 자료"], horizontal=True)
if mode != "미국 법무부 자료":
    st.caption(
        "목표가·투자의견 변경, 실적 기대치 대비 결과, 전망 변경에 관한 정해진 한국어 표현을 찾습니다. "
        "문맥, 인용, 부정 표현은 해석에 한계가 있으며 집계는 선택한 글에 나타난 표현의 빈도입니다."
    )
if mode == "직접 입력한 글":
    with st.form("text-to-review"):
        source = st.text_input("출처 또는 원문 URL")
        published = st.date_input("게시일")
        article = st.text_area("분석할 한국어 글", max_chars=20000)
        submitted = st.form_submit_button("표현 확인")
    if submitted:
        if not source.strip() or not article.strip():
            st.info("출처와 글을 입력하세요.")
        else:
            label, matches = cues(article)
            st.caption(f"표본 1건 · 게시일 {published:%Y-%m-%d} · 출처 {source.strip()}")
            st.write(label)
            if matches:
                st.write(matches)
    st.stop()

if mode == "미국 법무부 자료":
    st.subheader("미국 법무부 공식 자료")
    st.caption(DOJ_SCOPE_NOTE)
    path = snapshot_path() / "news" / "AAPL.json"
    if not path.is_file():
        st.info("이 폴더에 저장된 법무부 보도자료가 없습니다.")
        st.stop()
    try:
        feed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        st.error(f"법무부 자료를 읽지 못했습니다. {exc}")
        st.stop()
    st.caption(
        f"{feed['ticker']} · {feed['since']} ~ {feed['through']} · {len(feed['items'])}건 · "
        f"조회 시각(UTC) {feed['retrieved_at']}"
    )
    st.markdown("[미국 법무부 뉴스 API](https://www.justice.gov/developer) · 제목에 Apple Inc.가 명시된 보도자료·공식 블로그")
    if feed["items"]:
        items = pd.DataFrame(feed["items"]).assign(kind=[row.get("kind", "보도자료") for row in feed["items"]])
        st.dataframe(items[["published_on", "kind", "title", "url"]], hide_index=True)
    else:
        st.info("조회 기간에 회사명이 제목에 명시된 보도자료·공식 블로그가 없습니다.")
    st.stop()

sample = st.selectbox("표본", ["기존 30종목", "v3·v4 추가 표본"])
if sample == "기존 30종목":
    news = pd.read_csv(DATA_DIR / "news_classification.csv", encoding="utf-8-sig")
    news[WEEK] = pd.to_datetime(news[WEEK])
    news = news.rename(columns={"그 주의 뉴스 요약": "뉴스 요약"})
else:
    news = load_news_returns().rename(columns={"뉴스 성격/요약": "뉴스 요약"})
ticker = st.selectbox("종목", ["전체", *sorted(news["종목"].unique())])
cutoff = st.date_input("급증 주 시작일 기준", value=news[WEEK].max().date(), max_value=news[WEEK].max().date())
rows = news[news[WEEK].le(pd.Timestamp(cutoff))]
if ticker != "전체":
    rows = rows[rows["종목"].eq(ticker)]
linked = rows["링크"].fillna("").str.contains(r"https?://", regex=True)
eligible = rows.loc[
    linked & rows["확신도"].isin(["높음", "중간"]) & rows["뉴스 요약"].fillna("").str.strip().ne("")
].copy()
st.caption(
    f"보관 뉴스 요약 · 분류일은 기록에 없습니다. {cutoff:%Y-%m-%d}까지 선택 사례 {len(rows)}건 중 출처 링크와 중간 이상 확신도가 있는 요약 "
    f"{len(eligible)}건 · 출처는 저장소 뉴스 분류 CSV와 각 행에 기록된 원문 링크"
)
if eligible.empty:
    st.info("조건에 맞는 뉴스 요약이 없습니다.")
    st.stop()
matches = eligible["뉴스 요약"].map(cues)
eligible["표현 분류"] = matches.map(lambda result: result[0])
eligible["찾은 표현"] = matches.map(lambda result: result[1])
counts = eligible["표현 분류"].value_counts().rename_axis("표현 분류").reset_index(name="요약 수")
st.dataframe(counts, hide_index=True)
eligible[WEEK] = eligible[WEEK].dt.date
st.dataframe(
    eligible.sort_values(WEEK, ascending=False)[
        [WEEK, "종목", "표현 분류", "찾은 표현", "뉴스 요약", "출처(날짜)", "링크"]
    ],
    hide_index=True,
)
