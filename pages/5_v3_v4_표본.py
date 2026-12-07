"""v3·v4 추가 표본(108종목): 검색량, 급증 주, 뉴스 분류, 실적주여부, 다음 주 초과수익률."""
import pandas as pd
import streamlit as st

import analysis

WEEK = "급증한 주(일요일 시작)"
SETTINGS = analysis.DEFAULT_SPIKE_SETTINGS

st.title("v3·v4 추가 표본: 급증 주와 뉴스 분류")
st.caption(
    f"급증 기준은 고정입니다: 직전 {SETTINGS['window']}주 평균의 {SETTINGS['multiplier']:.0f}배 이상, "
    f"직전 평균 {SETTINGS['min_baseline']} 이상, 연속 급증은 첫 주만. "
    "급증 주 마지막 거래일 수정 종가부터 다음 주 마지막 거래일 수정 종가까지 종목과 SPY를 비교합니다. "
    "초과수익률은 같은 구간의 종목 수익률에서 SPY 수익률을 뺀 값입니다."
)
st.caption(analysis.ARCHIVED_EXTRA_NOTE)
st.info(analysis.UNVERIFIED_NOTE)

tickers = analysis.load_extra_tickers()
news = analysis.load_news_returns()

# ---- 종목 고르기 (그룹으로 거르기) ----
c1, c2 = st.columns([2, 3])
groups = c1.multiselect("그룹", analysis.EXTRA_GROUPS, default=analysis.EXTRA_GROUPS)
pool = tickers[tickers["그룹"].isin(groups)]
if pool.empty:
    st.warning("그룹을 하나 이상 골라 주세요.")
    st.stop()
label = {r.종목: f"{r.종목} ({r.그룹} · {r.차수})" for r in pool.itertuples()}
ticker = c2.selectbox(f"종목 ({len(pool)}개)", sorted(label), format_func=label.get)
row = pool[pool["종목"] == ticker].iloc[0]

# ---- 검색량과 급증 기준선 ----
search = analysis.load_extra_trends(ticker, row["차수"])
spikes = analysis.detect_spikes(search, **SETTINGS)
st.subheader(f"{ticker} 주간 검색량")
st.line_chart(pd.DataFrame({
    "검색량": spikes["search"],
    "급증 기준선": spikes["baseline"] * SETTINGS["multiplier"],
}))
st.caption("검색량은 종목별로 따로 0~100 정규화한 값이라 종목끼리 크기를 비교할 수 없어요.")

# ---- 급증 주 목록 ----
events = news[(news["종목"] == ticker) & (news["차수"] == row["차수"])].sort_values(WEEK)
st.caption(
    f"이 종목의 보관 뉴스 분류 {len(events)}건 중 {events['다음주_초과수익률'].count()}건 비교 가능 · "
    f"Yahoo Finance 주가 조회 기준일(UTC) {analysis.load_returns_snapshot_date()}"
)
n_spikes = int(spikes["spike"].sum())
st.subheader(f"{ticker} 급증한 주 ({n_spikes}건)")
if events.empty:
    if n_spikes:
        st.write(
            "이 종목의 급증 주는 모두 실적 발표 주라서, v3 뉴스 분류 대상에서 빠졌어요 "
            "(v3는 실적 주를 분류하지 않았습니다)."
        )
    else:
        st.write("기본 기준에서 급증한 주가 없어요.")
else:
    table = pd.DataFrame({
        WEEK: events[WEEK].dt.date,
        "실적주여부": events["실적주여부"],
        "분류": events["분류"],
        "확신도": events["확신도"],
        "검색상태": events["검색상태"].fillna(""),
        "다음 주 초과수익률(%p)": (events["다음주_초과수익률"] * 100).round(2),
        "빈칸 사유": events["수익률_빈칸_사유"].fillna(""),
        "뉴스 성격/요약": events["뉴스 성격/요약"],
        "출처(날짜)": events["출처(날짜)"],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    if row["차수"] == "v3" and n_spikes > len(events):
        st.caption(f"v3는 실적 주를 분류하지 않아서, 급증 주 {n_spikes}건 중 {len(events)}건만 표에 있어요.")
