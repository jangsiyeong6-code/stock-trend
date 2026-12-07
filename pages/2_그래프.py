"""종목별 주간 종가 + 급증한 주, 다음 주 초과수익률 분포."""
import altair as alt
import pandas as pd
import streamlit as st

import analysis

# 그래프 색 (검증된 기본 팔레트 1번 파랑, 2번 주황)
BLUE = "#257de0"
ORANGE = "#f47230"
SETTINGS = analysis.DEFAULT_SPIKE_SETTINGS
ALL = "3종목 합산"

st.title("그래프: 종가와 급증한 주, 다음 주 초과수익률 분포")
st.caption(
    f"이 페이지는 항상 기본 급증 기준(직전 {SETTINGS['window']}주 평균의 "
    f"{SETTINGS['multiplier']:.0f}배 이상, 직전 평균 최소 {SETTINGS['min_baseline']})으로 "
    "계산합니다. 메인 화면의 슬라이더와는 상관없어요. "
    "초과수익률 = 다음 주 종목 수익률 − SPY 수익률 (급증한 주 마지막 거래일 종가 → 다음 주 마지막 거래일 종가)."
)


@st.cache_data(ttl=60 * 60 * 12, show_spinner=False)
def get_prices(start):
    prices = analysis.load_prices(start)
    return prices, pd.Timestamp.now(tz="UTC")


first_week = min(analysis.load_trends(t).index.min() for t in analysis.TICKERS)
with st.spinner("주가 데이터를 받는 중..."):
    prices, price_checked = get_prices((first_week - pd.Timedelta(weeks=6)).strftime("%Y-%m-%d"))
st.caption(analysis.ARCHIVED_TRENDS_NOTE)
st.caption(f"Yahoo Finance 수정 종가 조회 시각(UTC) {price_checked:%Y-%m-%d %H:%M}")

results = {t: analysis.analyze(t, prices, **SETTINGS) for t in analysis.TICKERS}
spikes = {t: df[df["spike"]] for t, df in results.items()}

# ---- 1. 주간 종가 + 급증한 주 ----
st.header("1. 주간 종가와 급증한 주")
ticker = st.selectbox("종목", analysis.TICKERS)

weekly = analysis.weekly_stats(prices, ticker)
weekly = weekly[weekly.index >= first_week]
line_df = pd.DataFrame({"주": weekly.index, "종가": weekly["close"].round(2)})

s = spikes[ticker]
dots_df = pd.DataFrame({
    "주": s.index,
    "종가": weekly["close"].reindex(s.index).round(2).to_numpy(),
    "검색량": s["search"].to_numpy(),
    "다음 주 초과수익률(%)": (s["excess"] * 100).round(2).to_numpy(),
}).dropna(subset=["종가"])

x = alt.X("주:T", title=None)
y = alt.Y("종가:Q", title="주간 종가 (달러)")
hover = alt.selection_point(fields=["주"], nearest=True, on="pointerover", empty=False)

line = alt.Chart(line_df).mark_line(color=BLUE, strokeWidth=2).encode(x=x, y=y)
# 마우스 위치를 잡는 투명한 점 + 십자선 + 툴팁
catcher = alt.Chart(line_df).mark_point(opacity=0, size=200).encode(
    x=x, y=y,
    tooltip=[alt.Tooltip("주:T", title="주 시작일(일요일)", format="%Y-%m-%d"),
             alt.Tooltip("종가:Q", format=",.2f")],
).add_params(hover)
rule = alt.Chart(line_df).mark_rule(color="gray", strokeDash=[3, 3]).encode(x=x).transform_filter(hover)
dots = alt.Chart(dots_df).mark_point(
    filled=True, color=ORANGE, size=110, stroke="white", strokeWidth=2, opacity=1,
).encode(
    x=x, y=y,
    tooltip=[alt.Tooltip("주:T", title="급증한 주(일요일 시작)", format="%Y-%m-%d"),
             alt.Tooltip("종가:Q", format=",.2f"),
             alt.Tooltip("검색량:Q"),
             alt.Tooltip("다음 주 초과수익률(%):Q", format=".2f")],
)
chart = (line + catcher + rule + dots).properties(
    height=380, title=f"{ticker} 주간 종가 (선) · 급증한 주 (주황 점, {len(dots_df)}개)"
)
st.altair_chart(chart, width="stretch")
st.caption("점은 급증한 주의 마지막 종가 위치예요. 점에 마우스를 올리면 다음 주 초과수익률이 보여요.")

# ---- 2. 다음 주 초과수익률 분포 ----
st.header("2. 다음 주 초과수익률 분포")


def stats_row(name, excess):
    e = excess.dropna() * 100
    return {
        "종목": name,
        "건수": len(e),
        "평균(%)": e.mean(),
        "중앙값(%)": e.median(),
        "표준편차(%)": e.std(),  # 건수가 1건이면 계산할 수 없어 빈칸
        "참고": "표본이 적어 참고만 하세요" if len(e) < analysis.SMALL_SAMPLE else "",
    }


excess_by = {t: s["excess"] for t, s in spikes.items()}
excess_by[ALL] = pd.concat(excess_by.values())
stats = pd.DataFrame([stats_row(n, e) for n, e in excess_by.items()])

choice = st.selectbox("분포를 볼 종목", [*analysis.TICKERS, ALL])
row = stats[stats["종목"] == choice].iloc[0]
hist_df = pd.DataFrame({"초과수익률(%)": (excess_by[choice].dropna() * 100).round(2)})

if row["건수"] < analysis.SMALL_SAMPLE:
    st.warning(f"{choice}: {row['건수']}건 — 표본이 적어 참고만 하세요")

c1, c2, c3, c4 = st.columns(4)
c1.metric("건수", f"{row['건수']}건")
c2.metric("평균", f"{row['평균(%)']:.2f}%")
c3.metric("중앙값", f"{row['중앙값(%)']:.2f}%")
c4.metric("표준편차", "—" if pd.isna(row["표준편차(%)"]) else f"{row['표준편차(%)']:.2f}%")

if len(hist_df):
    bars = alt.Chart(hist_df).mark_bar(
        color=BLUE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4,
        stroke="white", strokeWidth=2,  # 막대 사이 2px 틈
    ).encode(
        x=alt.X("초과수익률(%):Q", bin=alt.Bin(step=2), title="다음 주 초과수익률 (%, 2%p 간격)"),
        y=alt.Y("count():Q", title="건수", axis=alt.Axis(tickMinStep=1)),
        tooltip=[alt.Tooltip("초과수익률(%):Q", bin=alt.Bin(step=2), title="구간(%)"),
                 alt.Tooltip("count():Q", title="건수")],
    )
    zero = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="gray", strokeDash=[4, 3]).encode(x="x:Q")
    st.altair_chart((bars + zero).properties(
        height=300, title=f"{choice} 급증 다음 주 초과수익률 분포"
    ), width="stretch")
    st.caption("회색 점선 = 0% (SPY와 같음). 오른쪽은 SPY보다 더 오른 경우, 왼쪽은 덜 오른 경우예요.")

st.subheader("종목별 요약")
st.dataframe(stats.round(2), hide_index=True, width="stretch")
st.caption("표준편차는 초과수익률이 평균에서 얼마나 흩어져 있는지를 보여줘요. 클수록 결과가 들쭉날쭉하다는 뜻이에요.")
