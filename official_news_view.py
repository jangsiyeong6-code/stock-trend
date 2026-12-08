"""Streamlit view for an explicitly requested official-source lookup."""

from collections import Counter
from dataclasses import asdict

import pandas as pd
import streamlit as st

import analysis
from import_trends import snapshot_path
from official_news import UNCLASSIFIED, lookup, normalize_ticker
from official_news_comparison import (
    compare_cases,
    comparison_cutoff,
    completed_search,
    historical_cases,
    load_search_observations,
    post_news_search,
)


def display_time(value):
    return f"{value:%Y-%m-%d %H:%M:%S} UTC" if value is not None else "미확인"


def compare(ticker, observations, items, current, checked):
    st.caption("같은 종목·공식 자료 유형의 과거 급증 사례에서 종목과 SPY의 수정 종가 수익률을 비교합니다. "
               "급증 주 바로 다음 주의 첫 신호 이후 종가부터 그 주의 마지막 예정 종가까지 비교합니다. "
               "신호 시점은 급증 주가 끝나고 검색 자료를 확인할 수 있었던 때입니다.")
    if current.reason == UNCLASSIFIED:
        st.info("SPY 초과 N/M · 집계 불가 (유형 미확인)")
        st.warning("비교 가능 표본 20건 미만")
        return
    if current.published is None and current.accepted is None:
        st.info("SPY 초과 N/M · 집계 불가 (비교 기준 시각 미확인)")
        st.warning("비교 가능 표본 20건 미만")
        return
    cases = historical_cases(observations, items, current, checked)
    if not cases:
        st.info("SPY 초과 N/M · 집계 불가 (시점과 유형을 확인한 과거 급증 사례 0건)")
        st.warning("비교 가능 표본 20건 미만")
        return
    cutoff = comparison_cutoff(current, checked)
    try:
        prices = analysis.load_prices(
            (cases[0].week + pd.Timedelta(days=7)).date().isoformat(), [ticker],
            end=(cutoff.date() + pd.Timedelta(days=1)).isoformat(),
        )
        results = compare_cases(cases, prices, ticker, cutoff)
    except (OSError, ValueError, KeyError) as exc:
        st.info(f"SPY 초과 N/M · 집계 불가 (가격 데이터 오류 · {type(exc).__name__})")
        st.warning("비교 가능 표본 20건 미만")
        return
    m = len(results)
    if m:
        n = sum(beat for _, _, _, beat in results)
        st.write(f"SPY 초과 {n}/{m} ({100 * n / m:.1f}%)")
        st.dataframe(pd.DataFrame([
            {"급증 시작 주": case.week.date(), "신호 확인 상한 (UTC)": case.signal.tz_convert("UTC"),
             "진입일": entry.date(), "종료일": end.date(), "SPY 초과": beat, "공식 근거": case.evidence_url}
            for case, entry, end, beat in results
        ]), hide_index=True, column_config={"공식 근거": st.column_config.LinkColumn()})
    else:
        st.info("SPY 초과 N/M · 집계 불가 (공통 거래일 종가 또는 완료된 비교 구간 없음)")
    st.caption(f"공식 근거가 있는 급증 {len(cases)}건 중 비교 가능 {m}건")
    if m < 20:
        st.warning("비교 가능 표본 20건 미만")


def render():
    st.header("최신 공식 뉴스")
    with st.form("official_news_lookup"):
        entered = st.text_input("미국 종목 코드", value="NVDA")
        submitted = st.form_submit_button("최신 뉴스 분석")
    if submitted:
        st.session_state.pop("official_news_result", None)
        try:
            ticker = normalize_ticker(entered)
        except ValueError as exc:
            st.error(str(exc))
            return
        with st.spinner("발행사·SEC 공식 자료 조회 중…"):
            st.session_state["official_news_result"] = (ticker, *lookup(ticker))
    if "official_news_result" not in st.session_state:
        return
    ticker, checked, items, coverage = st.session_state["official_news_result"]
    st.subheader(ticker)
    st.caption(f"뉴스 조회 완료 시각 {display_time(checked)}")
    st.dataframe(pd.DataFrame([asdict(row) for row in coverage]).rename(columns={
        "source": "출처", "endpoint": "공식 요청 주소", "status": "조회 결과", "detail": "조회 범위"}),
        hide_index=True, column_config={"공식 요청 주소": st.column_config.LinkColumn()})

    observations, error = load_search_observations(snapshot_path(), ticker, checked)
    if error:
        st.warning(error)
    available = [(values.index[-1], observation) for observation in observations
                 if not (values := completed_search(observation, checked)).empty]
    if available:
        week, observation = max(available, key=lambda row: row[0])
        downloaded = observation.downloaded or "미확인"
        st.caption(f"최신 {ticker} 검색 자료 주간 (미국) {week:%Y-%m-%d} ~ "
                   f"{week + pd.Timedelta(days=6):%Y-%m-%d} · 다운로드일 {downloaded} · {observation.source}")
    else:
        st.caption(f"최신 {ticker} 검색 자료 시점 미확인")

    if not items:
        st.info("이번 조회에서 표시할 공식 자료가 없습니다.")
        st.info("검색 반응 확인 불가")
        st.info("SPY 초과 N/M · 집계 불가 (공식 자료 없음)")
        return

    displayed = []
    counts = Counter()
    for item in items:
        if counts[item.source] < 10:
            displayed.append(item)
            counts[item.source] += 1
    st.caption("출처별 최대 10건 · 유형은 제목 또는 공시 항목에서 추정합니다. 유형과 검색 지수의 시간 순서는 인과관계를 확인해 주지 않습니다.")
    st.dataframe(pd.DataFrame([
        {"제목": item.title, "출처": item.source, "공개 시각": display_time(item.published),
         "업데이트 시각": display_time(item.updated), "SEC 접수 시각": display_time(item.accepted),
         "유형 (추정)": item.reason, "공식 링크": item.url}
        for item in displayed
    ]), hide_index=True, column_config={"공식 링크": st.column_config.LinkColumn()})
    current = st.selectbox("과거 사례를 비교할 자료", displayed, format_func=lambda item: f"{item.source} · {item.title}",
                           key=f"official_news_selected_{ticker}")
    later = post_news_search(observations, current.published, checked)
    if later is None:
        st.info("검색 반응 확인 불가 · 공개 시각과 그 이후 시작한 완료 검색 주간이 모두 필요합니다.")
    else:
        week, value, source = later
        st.write(f"공개 이후 완료 검색 주간 {week:%Y-%m-%d} 시작 · 검색 지수 {value:g} · {source}")
    compare(ticker, observations, items, current, checked)
