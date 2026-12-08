"""
실행 방법 (이 폴더에서):  python -m streamlit run app.py
"""

import pandas as pd
import streamlit as st

import analysis
import official_news_view

st.set_page_config(page_title="검색량 급증 vs SPY", layout="wide")
st.title("검색량이 급증한 다음 주, 시장(SPY)보다 더 올랐을까?")
st.page_link("pages/8_갱신_데이터.py", label="갱신 데이터 보기")
official_news_view.render()


@st.cache_data(ttl=60 * 60 * 12)  # 주가는 12시간 동안 다시 받지 않는다
def get_prices(start):
    prices = analysis.load_prices(start)
    return prices, pd.Timestamp.now(tz="UTC")


def pct(series):
    """0.0123 -> 1.23 (%)"""
    return (series * 100).round(2)


# ---- 왼쪽 설정 ----
st.sidebar.header("급증 기준")
window = st.sidebar.slider("비교할 직전 기간 (주)", 4, 12, 8)
multiplier = st.sidebar.slider("평균의 몇 배 이상이면 급증?", 1.5, 3.0, 2.0, step=0.1)
min_baseline = st.sidebar.slider("직전 평균 검색량 최소값", 0, 20, 5)
st.sidebar.caption(
    f"이번 주 검색량이 직전 {window}주 평균의 {multiplier:.1f}배 이상이면 급증. "
    f"단, 직전 {window}주 평균이 {min_baseline} 미만이면 제외. "
    "연속 급증은 첫 주만 셉니다. 급증한 주 마지막 거래일 종가 → 다음 주 마지막 거래일 종가."
)

st.sidebar.header("급증 전 흐름 그룹")
trend_pct = st.sidebar.slider("급증 전 4주 흐름 기준 (±%)", 1, 15, 8)
st.sidebar.caption(
    f"직전 4주 수익률이 −{trend_pct}% 미만 = 하락 후, "
    f"+{trend_pct}% 초과 = 상승 후, 그 사이 = 가격 변화 작음."
)

# ---- 데이터 준비 ----
first_week = min(analysis.load_trends(t).index.min() for t in analysis.TICKERS)
# 급증 전 4주 흐름을 보려면 첫 주보다 6주 앞의 주가도 필요하다
price_start = first_week - pd.Timedelta(weeks=6)
with st.spinner("주가 데이터를 받는 중..."):
    prices, price_checked = get_prices(price_start.strftime("%Y-%m-%d"))
st.caption(analysis.ARCHIVED_TRENDS_NOTE)
st.caption(f"Yahoo Finance 수정 종가 조회 시각(UTC) {price_checked:%Y-%m-%d %H:%M}")

results = {
    t: analysis.analyze(t, prices, window, multiplier, min_baseline, trend_pct / 100)
    for t in analysis.TICKERS
}

# ---- 1. 세 종목 요약 ----
st.header("1. 요약")
summary = pd.concat(
    [analysis.summarize(df).assign(종목=t) for t, df in results.items()]
)[["종목", "구분", "횟수", "비교 가능 건수", "평균 초과수익률(%)", "SPY보다 더 오른 비율(%)"]]
st.dataframe(summary.round(2), hide_index=True, width="stretch")
st.caption("비교 가능 건수는 종목과 SPY 수익률이 모두 있는 경우의 수이며, SPY보다 더 오른 비율의 분모입니다.")
st.caption(
    "초과수익률 = 종목 다음 주 수익률 − SPY 다음 주 수익률. "
    "'급증한 주'가 '평범한 주'보다 확실히 높아야 의미가 있습니다. 횟수가 적으면 우연일 수 있어요."
)

# ---- 2. 종목별 자세히 ----
st.header("2. 종목별 자세히")
ticker = st.selectbox("종목", analysis.TICKERS)
df = results[ticker]

chart = pd.DataFrame({
    "검색량": df["search"],
    "급증 기준선": df["baseline"] * multiplier,
})
st.line_chart(chart)

st.subheader(f"{ticker} 급증한 주 목록")
events = df[df["spike"]]
events = pd.DataFrame({
    "급증한 주(일요일 시작)": events.index.strftime("%Y-%m-%d"),
    "검색량": events["search"],
    f"직전 {window}주 평균": events["baseline"].round(1),
    "직전 1주 수익률(%)": pct(events["prev_1w_ret"]),
    "직전 4주 수익률(%)": pct(events["prev_4w_ret"]),
    "직전 1주 거래량 변화(%)": pct(events["prev_1w_vol_change"]),
    "급증 전 4주 흐름": events["trend_group"],
    "시작 거래일": events["start_session"].dt.date,
    "종료 거래일": events["end_session"].dt.date,
    f"{ticker} 다음 주(%)": pct(events["stock_ret"]),
    "SPY 다음 주(%)": pct(events["spy_ret"]),
    "초과(%p)": pct(events["excess"]),
    "SPY 초과": events["beat_spy"],
})
st.dataframe(events, hide_index=True, width="stretch")
st.caption(
    "'직전'은 급증한 주의 앞 주까지입니다 (급증한 주 자체는 포함하지 않음). "
    "종목과 SPY는 같은 거래일로 비교하며, 해당 종가가 없으면 수익률이 비어 있습니다. "
    "거래량 변화 = 앞 주 하루 평균 거래량 ÷ 그 앞 4주 하루 평균 거래량 − 1."
)

# ---- 3. 급증 전 가격 흐름별 ----
st.header("3. 급증 전 가격 흐름별")
st.caption(
    "급증한 주를 직전 4주 수익률로 나눴습니다: "
    f"−{trend_pct}% 미만 = 하락 후 관심 증가, −{trend_pct}%~+{trend_pct}% = 가격 변화 작음, "
    f"+{trend_pct}% 초과 = 상승 후 관심 증가. (기준은 왼쪽 슬라이더로 바꿀 수 있어요)"
)
by_trend = analysis.summarize_by_trend(results)
st.dataframe(by_trend.round(2), hide_index=True, width="stretch")
st.caption("그룹마다 횟수가 매우 적습니다. 3종목 합산 행을 중심으로 보세요.")

# ---- 4. 급증 이유별 ----
st.header("4. 급증 이유별")
d = analysis.DEFAULT_SPIKE_SETTINGS
st.caption(
    f"이 섹션은 왼쪽 슬라이더와 상관없이 항상 기본 급증 기준(직전 {d['window']}주, "
    f"{d['multiplier']:.0f}배, 직전 평균 최소 {d['min_baseline']})으로 계산합니다. "
    "뉴스 분류가 이 기준에서 찾은 급증에 맞춰 만들어졌기 때문이에요. "
    "분류는 결과를 보기 전에 확정했습니다."
)
default_results = {
    t: analysis.analyze(t, prices, **d) for t in analysis.TICKERS
}
news = analysis.load_news_classification()
merged, only_spikes, only_news = analysis.merge_spikes_with_news(default_results, news)

if len(only_spikes) or len(only_news):
    st.warning("합쳐지지 않은 행이 있어요. 이 행들은 아래 표에서 빠졌습니다.")
    if len(only_spikes):
        st.write("급증 표에만 있고 분류가 없는 행:")
        st.dataframe(only_spikes.assign(week=only_spikes["week"].dt.strftime("%Y-%m-%d")),
                     hide_index=True)
    if len(only_news):
        st.write("분류 표에만 있고 급증 표에 없는 행:")
        st.dataframe(only_news.assign(week=only_news["week"].dt.strftime("%Y-%m-%d")),
                     hide_index=True)
else:
    st.caption(f"급증 {len(merged)}건이 모두 분류 표와 합쳐졌습니다.")

st.subheader("실적 주 vs 그 외")
by_group = analysis.summarize_earnings_vs_other(merged)
st.dataframe(by_group.round(2), hide_index=True, width="stretch")
for _, row in by_group.iterrows():
    if row["건수"] < analysis.SMALL_SAMPLE:
        st.warning(f"{row['그룹']}: {row['건수']}건 — 표본이 적어 참고만 하세요")
st.caption("'실적 주' = 분류가 '실적·매출 전망'인 급증, '그 외' = 나머지 분류 전부.")

st.subheader("분류 다섯 개별")
st.dataframe(analysis.summarize_by_reason(merged), hide_index=True, width="stretch")
st.caption(f"건수가 {analysis.MIN_COUNT_FOR_MEAN}건 미만인 분류는 평균 대신 '건수 부족'으로 표시합니다.")

# ---- 5. v3·v4 추가 표본 요약 ----
st.header("5. v3·v4 추가 표본 요약 (108종목)")
st.caption(
    "급증 주 마지막 거래일 수정 종가부터 다음 주 마지막 거래일 수정 종가까지 종목과 SPY를 비교합니다. "
    "베이스라인에도 같은 구간을 적용합니다. 급증 기준은 기본값(8주, 2배, 최소 5)으로 고정입니다. "
    "종목별 자세한 내용은 왼쪽 메뉴의 'v3 v4 표본' 페이지에서 그룹별로 골라 볼 수 있어요."
)
extra_returns = analysis.load_news_returns()["다음주_초과수익률"]
st.caption(
    f"뉴스 분류 {len(extra_returns)}건 중 {extra_returns.count()}건을 비교할 수 있습니다. "
    f"보관된 뉴스 분류와 사전 계산 수익률입니다. 주가 조회 기준일(UTC) {analysis.load_returns_snapshot_date()}."
)
st.subheader("실적주여부 × 그룹 (표 a)")
st.dataframe(analysis.load_summary_table("a"), hide_index=True, width="stretch")
st.caption("실적주여부 '예'는 v4만 해당합니다 (v3 실적 주는 뉴스 분류 파일에 없음). ⚠ = 표본 15건 미만.")
st.subheader("베이스라인: 급증이 아닌 주 (표 d)")
st.dataframe(analysis.load_summary_table("d"), hide_index=True, width="stretch")
st.caption("v3·v4 전체 108종목에서 급증 첫 주와 연속 급증 주를 뺀 모든 주입니다. " + analysis.UNVERIFIED_NOTE)
