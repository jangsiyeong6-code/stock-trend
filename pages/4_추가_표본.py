"""Compare the recorded v2, v3 and v4 search spikes to SPY."""

import pandas as pd
import streamlit as st

import analysis

WEEK = "급증한 주"
KEY = ["종목", WEEK]
SAMPLES = {
    "추가 27종목": "new_spikes",
    "v3": "new_spikes_v3",
    "v4": "new_spikes_v4",
}


@st.cache_data(ttl=3600, show_spinner="종목과 SPY 주가를 받는 중...")
def sample_performance(sample):
    events = pd.read_csv(
        analysis.DATA_DIR / f"{sample}.csv", encoding="utf-8-sig"
    ).rename(columns={"급증한 주(일요일 시작)": WEEK})
    flags = pd.read_csv(
        analysis.DATA_DIR / f"{sample}_earnings.csv", encoding="utf-8-sig"
    ).rename(columns={"급증한 주(일요일 시작)": WEEK})
    for frame in (events, flags):
        frame[WEEK] = pd.to_datetime(frame[WEEK])
    events = events.merge(flags, on=KEY, how="left", validate="one_to_one")
    start = events[WEEK].min().date().isoformat()
    end = (events[WEEK].max() + pd.Timedelta(days=14)).date().isoformat()
    prices = analysis.load_prices(start, events["종목"].unique(), end)
    results = [
        group.join(
            analysis.next_week_performance(group.index, prices, ticker)
        ).reset_index()
        for ticker, group in events.set_index(WEEK).groupby("종목", sort=False)
    ]
    return pd.concat(results, ignore_index=True), pd.Timestamp.now(tz="UTC")


st.title("추가 표본의 급증 다음 주 성과")
st.caption(
    "급증한 주 마지막 거래일과 다음 주 마지막 거래일의 배당·분할 조정 종가를 비교합니다. "
    "종목과 SPY에는 같은 날짜를 적용합니다. 종료 거래가 끝나지 않았거나 해당 종가가 "
    "없으면 수익률을 비워 둡니다. 수익률이 같으면 SPY 초과로 집계하지 않습니다."
)
sample = st.selectbox("표본", list(SAMPLES))
events, price_checked = sample_performance(SAMPLES[sample])
st.caption(analysis.ARCHIVED_TRENDS_NOTE if sample == "추가 27종목" else analysis.ARCHIVED_EXTRA_NOTE)
st.caption(f"보관된 급증 주와 실적일 · Yahoo Finance 수정 종가 조회 시각(UTC) {price_checked:%Y-%m-%d %H:%M}")
valid = events["beat_spy"].notna().sum()
hits = events["beat_spy"].sum()
st.write(f"전체 {len(events)}건 · 비교 가능 {valid}건 · SPY 초과 {hits}건")
table = events.rename(columns={
    "start_session": "시작 거래일",
    "end_session": "종료 거래일",
    "stock_ret": "종목 수익률(%)",
    "spy_ret": "SPY 수익률(%)",
    "excess": "초과수익률(%p)",
    "beat_spy": "SPY 초과",
})
date_columns = [WEEK, "시작 거래일", "종료 거래일"]
return_columns = ["종목 수익률(%)", "SPY 수익률(%)", "초과수익률(%p)"]
for column in date_columns:
    table[column] = table[column].dt.date
table[return_columns] = (table[return_columns] * 100).round(2)
st.dataframe(table, hide_index=True, width="stretch")
