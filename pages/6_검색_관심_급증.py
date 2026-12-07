"""완료된 주의 검색 관심 급증을 원본 Google Trends 표본에서 확인한다."""
import pandas as pd
import streamlit as st

import analysis


@st.cache_data(ttl=3600)
def spike_snapshot(as_of):
    tickers = [(ticker, "기존", analysis.load_trends(ticker)) for ticker in analysis.TICKERS]
    tickers.extend(
        (row.종목, row.차수, analysis.load_extra_trends(row.종목, row.차수))
        for row in analysis.load_extra_tickers().itertuples(index=False)
    )
    frames = []
    for ticker, sample, search in tickers:
        if not search.empty:
            weeks = pd.date_range(search.index.min(), search.index.max(), freq="W-SUN", name="week")
            frames.append(
                analysis.detect_spikes(search.reindex(weeks), **analysis.DEFAULT_SPIKE_SETTINGS)
                .assign(종목=ticker, 표본=sample)
            )
    return pd.concat(frames).rename_axis("주 시작일").reset_index()


st.title("검색 관심 급증 종목")
st.caption(
    "출처는 저장소에 보관된 미국 Google Trends 주간 검색 지수입니다. "
    "직전 8주 평균이 5 이상이고 이번 주 지수가 그 평균의 2배 이상이면 급증으로 표시하며, "
    "연속 급증은 첫 주만 표시합니다. 주간 지수는 종목별로 정규화됩니다."
)
st.caption(analysis.ARCHIVED_TRENDS_NOTE)
st.caption(analysis.ARCHIVED_EXTRA_NOTE)
data = spike_snapshot(pd.Timestamp.today().date())
samples = st.multiselect("표본", ["기존", "v3", "v4"], default=["기존", "v3", "v4"])
pool = data[data["표본"].isin(samples)]
weeks = pool.loc[pool["search"].notna(), "주 시작일"].sort_values(ascending=False).drop_duplicates()
if weeks.empty:
    st.info("확인할 검색 지수가 있는 표본을 선택하세요.")
    st.stop()
week = st.selectbox("완료된 주 시작일", weeks.dt.date.tolist())
current = pool[pool["주 시작일"].eq(pd.Timestamp(week))]
eligible = current.dropna(subset=["search", "baseline"])
spikes = eligible[eligible["spike"]].copy()
st.caption(f"{week:%Y-%m-%d} 시작 주 · 선택 표본 {pool['종목'].nunique()}종목 중 {len(eligible)}종목 비교 가능")
st.subheader(f"검색 관심 급증 {len(spikes)}종목")
if spikes.empty:
    st.info("선택한 주에는 기준을 충족한 신규 급증 종목이 없습니다.")
else:
    spikes["직전 평균 대비 배수"] = (spikes["search"] / spikes["baseline"]).round(2)
    spikes = spikes.rename(columns={"search": "검색 지수", "baseline": "직전 8주 평균"})
    st.dataframe(
        spikes.sort_values("종목")[["종목", "표본", "검색 지수", "직전 8주 평균", "직전 평균 대비 배수"]],
        hide_index=True,
    )
