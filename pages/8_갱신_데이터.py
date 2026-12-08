"""Inspect one ticker and cutoff across search, sourced text and historical returns."""
from datetime import datetime, timedelta
import re
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

import analysis
from import_trends import snapshot_path
from refresh_status import recent_refreshes
from refresh_news import COMPANIES, DOJ_SCOPE_NOTE
from snapshot_analysis import imported_search, news_for_week, observed_search

EASTERN = ZoneInfo("America/New_York")


@st.cache_data(ttl=3600, show_spinner=False)
def prices_for(ticker, first_date, end_date):
    prices = analysis.load_prices(first_date, tickers=[ticker], end=end_date)
    return prices, pd.Timestamp.now(tz="UTC")


st.title("갱신 데이터 한눈에 보기")
root = snapshot_path()
st.caption(f"로컬 갱신 폴더 · {root.resolve()}")
try:
    refresh_events = recent_refreshes(root)
except (OSError, ValueError) as exc:
    st.warning(f"갱신 기록을 읽지 못했습니다. {exc}")
else:
    if refresh_events:
        latest = refresh_events[0]
        if latest["status"] == "실패":
            st.warning(f"최근 갱신 실패 · {latest['operation']} · {latest['ticker']} · {latest['detail']}")
        with st.expander("최근 갱신 기록 (UTC)"):
            frame = pd.DataFrame(refresh_events).rename(columns={
                "time_utc": "기록 시각", "operation": "자료", "ticker": "종목", "status": "상태", "detail": "상세",
            })
            st.dataframe(frame, hide_index=True)

imports = {}
for folder in (root / "trends").glob("*"):
    if folder.is_dir() and re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", folder.name):
        missing = [name for name in ("provenance.json", "original.csv") if not (folder / name).is_file()]
        if missing:
            st.warning(f"{folder.name} 가져온 자료의 파일 누락 · {', '.join(missing)}")
        else:
            imports[folder.name] = folder
options = ["가져온 Google Trends", "저장소의 기존 30종목"] if imports else ["저장소의 기존 30종목"]
sample = st.selectbox("검색량 자료", options)
if not imports:
    st.info("새 Google Trends CSV를 가져오면 여기에서 선택할 수 있습니다.")
is_imported = sample == "가져온 Google Trends"
ticker = st.selectbox("종목", sorted(imports) if is_imported else sorted(analysis.TICKERS))
today = datetime.now(EASTERN).date()
cutoff = st.date_input("공통 기준일 (미국 동부)", value=today, max_value=today)
st.caption(f"{ticker} · 공통 기준일 {cutoff:%Y-%m-%d} (미국 동부)")
try:
    if is_imported:
        source, downloaded, search = imported_search(imports[ticker], ticker)
        st.markdown(f"[Google Trends 원본]({source}) · 다운로드일 {downloaded:%Y-%m-%d} · 가져온 자료")
    else:
        search = analysis.load_trends(ticker)
        downloaded = None
        st.caption(analysis.ARCHIVED_TRENDS_NOTE)
    weekly = observed_search(search, cutoff, downloaded)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"검색량 자료를 읽지 못했습니다. {exc}")
    st.stop()
eligible = weekly.dropna(subset=["search", "baseline"])
if eligible.empty:
    st.info("기준일까지 급증을 비교할 수 있는 완료 주가 없습니다.")
    st.stop()
week = st.selectbox("검색량·관련 자료를 볼 주", eligible.index[::-1].date.tolist())
current = eligible.loc[pd.Timestamp(week)]
events = eligible[eligible["spike"]]
st.subheader("검색 관심 급증")
status = "새 급증" if current["spike"] else "연속 급증" if current["spike_continued"] else "기준 미충족"
st.metric(f"{week:%Y-%m-%d} 시작 주 · {status}", f"{current['search']:g}", f"직전 8주 평균 {current['baseline']:.2f}", delta_color="off")
st.caption(f"사용한 마지막 완료 주 {weekly.index.max():%Y-%m-%d} 시작 · 기준일까지 비교 가능 {len(eligible)}주 · 신규 급증 {len(events)}주")

st.subheader("주간 관련 자료 · 미국 법무부")
st.caption(DOJ_SCOPE_NOTE)
st.markdown("[출처: 미국 법무부 뉴스 API](https://www.justice.gov/developer)")
try:
    feed, items = news_for_week(root, ticker, week, cutoff)
except (OSError, ValueError, KeyError) as exc:
    st.error(f"보도자료를 읽지 못했습니다. {exc}")
else:
    if feed is None:
        if ticker in COMPANIES:
            st.info(f"{ticker}의 법무부 자료를 아직 가져오지 않았습니다.")
        else:
            st.info(f"{ticker}에 연결된 법무부 자료가 없습니다.")
    else:
        mismatches = sum(item["ticker"] != ticker for item in feed["items"])
        if mismatches:
            st.warning(f"공식 자료 종목 불일치 · {ticker}와 다른 항목 {mismatches}건을 제외했습니다.")
        st.caption(
            f"미국 법무부 자료 · 조회 범위 {feed['since']} ~ {feed['through']} · "
            f"조회 시각(UTC) {feed['retrieved_at']} · 선택한 주 제목 {len(items)}건"
        )
        if items:
            text = pd.DataFrame(items)[["published_on", "title", "url"]].assign(자료=[row.get("kind", "보도자료") for row in items])
            st.dataframe(text, hide_index=True, column_config={"url": st.column_config.LinkColumn("원문")})
        elif feed["through"] < (week + timedelta(days=6)).isoformat() or feed["since"] > week.isoformat():
            st.info("보도자료 조회 기간에 선택한 주 전체가 포함되지 않습니다.")
        else:
            st.info("선택한 주에 회사명이 제목에 명시된 법무부 자료가 없습니다.")

st.subheader("과거 급증 사례 성과")
if events.empty:
    st.info("기준일까지 기록된 신규 급증이 없습니다.")
    st.stop()
exclusive = cutoff + timedelta(days=1)
as_of = min(pd.Timestamp.now(tz="UTC"), pd.Timestamp(exclusive, tz=EASTERN))
st.caption("Yahoo Finance 배당·분할 조정 종가 · 급증 주 마지막 거래일에서 다음 주 마지막 거래일까지 같은 날짜의 SPY와 비교")
try:
    with st.spinner("과거 종가를 조회하고 있습니다."):
        prices, price_checked = prices_for(ticker, events.index.min().date().isoformat(), exclusive.isoformat())
        results = analysis.next_week_performance(events.index, prices, ticker, as_of=as_of)
except Exception as exc:
    st.error(f"과거 종가를 확인하지 못했습니다. {exc}")
    st.stop()
st.caption(f"수정 종가 조회 시각(UTC) {price_checked:%Y-%m-%d %H:%M}")
comparable = results.dropna(subset=["excess"])
n = len(comparable)
hits = int(comparable["beat_spy"].sum())
mean_excess = f"{comparable['excess'].mean() * 100:.2f}%p" if n else "—"
outperformance = f"{hits / n:.2%} ({hits}/{n})" if n else "—"

mean_column, rate_column = st.columns(2)
mean_column.metric("평균 초과수익률", mean_excess)
rate_column.metric("SPY 상회 비율", outperformance)
st.caption(f"{ticker} · 신규 급증 {len(results)}건 중 비교 가능 {n}건 · SPY 상회 {hits}건")
if not n:
    st.info("종목과 SPY 수익률을 모두 확인할 수 있는 사례가 없습니다.")

table = results.rename_axis("급증 주 시작일").reset_index()
for column in ["급증 주 시작일", "start_session", "end_session"]:
    table[column] = table[column].dt.date
return_columns = {"stock_ret": "종목 수익률(%)", "spy_ret": "SPY 수익률(%)", "excess": "초과수익률(%p)"}
table[list(return_columns)] = (table[list(return_columns)] * 100).round(2)
st.dataframe(
    table.sort_values("급증 주 시작일", ascending=False)[
        ["급증 주 시작일", "start_session", "end_session", *return_columns, "unavailable_reason"]
    ].rename(columns={
        "start_session": "비교 시작일",
        "end_session": "비교 종료일",
        **return_columns,
        "unavailable_reason": "빈칸 사유",
    }),
    hide_index=True,
)
