"""Streamlit view for an explicitly requested official-source lookup."""

from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from datetime import timedelta

import pandas as pd
import streamlit as st

import analysis
from import_trends import snapshot_path
from official_news import ISSUER_ARCHIVES, SEC_ACCESS, UNCLASSIFIED, archive_lookup, deduplicate, lookup, normalize_ticker
from official_news_comparison import (
    compare_cases,
    comparison_cutoff,
    completed_search,
    historical_cases,
    historical_signals,
    load_search_observations,
    post_news_search,
)


NO_HISTORICAL_CASES = "이 종목의 과거 사례 데이터가 아직 없습니다"


def display_time(value):
    return pd.Timestamp(value).tz_convert("UTC").isoformat() if value is not None else "미확인"


def compare(ticker, observations, items, current, checked):
    st.caption("같은 종목·공식 자료 유형의 과거 급증 사례에서 종목과 SPY의 수정 종가 수익률을 비교합니다. "
               "급증 주 바로 다음 주의 첫 신호 이후 종가부터 그 주의 마지막 예정 종가까지 비교합니다. "
               "신호 시점은 급증 주가 끝나고 검색 자료를 확인할 수 있었던 때입니다.")
    if current.reason == UNCLASSIFIED:
        st.info("SPY 초과 N/M · 0/0 (유형 미확인)")
        st.warning("비교 가능 표본 20건 미만")
        return
    cutoff = comparison_cutoff(current, checked)
    if cutoff is None:
        st.info("SPY 초과 N/M · 0/0 (공개 근거 미확인)")
        st.warning("비교 가능 표본 20건 미만")
        return
    cases = historical_cases(observations, items, current, checked)
    dated_signals = {week for week, *_ in historical_signals(observations, cutoff)}
    matching = [item for item in items if item.url != current.url and item.reason == current.reason
                and item.public_window and item.public_window[1] < cutoff]
    st.caption(f"비교 기준 {display_time(cutoff)} · 조회 범위 내 이전 동일 유형 공개 자료 {len(matching)}건 · "
               f"당시 확인 가능한 검색 급증 주 {len(dated_signals)}개 · 두 조건을 충족한 주 {len(cases)}개. "
               "최근 다운로드로 확인한 이전 주 값은 당시 검색 자료를 확인할 수 있었다는 근거가 아닙니다.")
    if not cases:
        st.info("SPY 초과 N/M · 0/0 (시점과 유형을 확인한 과거 급증 사례 0건)")
        st.warning("비교 가능 표본 20건 미만")
        return
    try:
        prices = analysis.load_prices(
            (cases[0].week + pd.Timedelta(days=7)).date().isoformat(), [ticker],
            end=(cutoff.date() + pd.Timedelta(days=1)).isoformat(),
        )
        results = compare_cases(cases, prices, ticker, cutoff)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        st.info(f"SPY 초과 N/M · 0/0 (가격 데이터 오류 · {type(exc).__name__})")
        st.warning("비교 가능 표본 20건 미만")
        return
    m = len(results)
    if m:
        n = sum(beat for _, _, _, beat in results)
        st.write(f"SPY 초과 {n}/{m} ({100 * n / m:.1f}%)")
        st.dataframe(pd.DataFrame([
            {"급증 시작 주": case.week.date(), "신호 확인 상한 (UTC)": display_time(case.signal),
             "진입 종가 (UTC)": display_time(entry), "종료 종가 (UTC)": display_time(end),
             "SPY 초과": beat, "공식 자료": case.evidence_url, "공개 근거": case.publication_evidence,
             "공개 구간 시작": display_time(case.public_window[0]), "공개 구간 상한": display_time(case.public_window[1]),
             "검색 출처": case.search_source, "검색 시점 기록": case.search_provenance}
            for case, entry, end, beat in results
        ]), hide_index=True, column_config={column: st.column_config.LinkColumn()
                                            for column in ("공식 자료", "공개 근거")})
    else:
        st.info("SPY 초과 N/M · 0/0 (공통 거래일 종가 또는 완료된 비교 구간 없음)")
    st.caption(f"공식 근거가 있는 급증 {len(cases)}건 중 비교 가능 {m}건")
    if m < 20:
        st.warning("비교 가능 표본 20건 미만")


def show_coverage(coverage):
    st.dataframe(pd.DataFrame([asdict(row) for row in coverage]).rename(columns={
        "source": "출처", "endpoint": "공식 요청 주소", "status": "조회 결과", "detail": "조회 범위"}),
        hide_index=True, column_config={"공식 요청 주소": st.column_config.LinkColumn()})


def news_table(items):
    st.dataframe(pd.DataFrame([
        {"제목": item.title, "출처": item.source, "공개 시각": display_time(item.published),
         "발행사 공개 날짜 (시간대 미확인)": item.issuer_date,
         "SEC 공개 색인 날짜 (미 동부)": item.public_index_date,
         "SEC 공개 확인 상한 (색인)": display_time(item.public_by),
         "업데이트 시각": display_time(item.updated), "SEC 접수 시각": display_time(item.accepted),
         "유형 (추정)": item.reason, "공식 링크": item.url, "시각 출처": item.evidence_url}
        for item in items
    ]), hide_index=True, column_config={column: st.column_config.LinkColumn()
                                        for column in ("공식 링크", "시각 출처")})


def render_archive(ticker, checked, recent, box=None):
    today = pd.Timestamp(checked).tz_convert("America/New_York").date()
    with box if box is not None else st.expander("과거 공식 자료 조회"):
        st.caption("발행사 보관 자료는 선택 날짜의 연도와 페이지를, SEC는 그 날짜의 일별 공개 색인을 조회합니다. "
                   "발행사 공개 날짜에 시간대가 없으면 가능한 공개 구간 전체를 사용합니다. "
                   "SEC는 색인 날짜와 서버의 Last-Modified를 공개 구간 근거로 사용합니다. "
                   f"[EDGAR 색인 안내]({SEC_ACCESS})")
        with st.form(f"official_archive_{ticker}"):
            day = st.date_input("SEC 공개 날짜 (미 동부)", today - timedelta(days=365),
                                min_value=pd.Timestamp("1994-07-01").date(), max_value=today - timedelta(days=1))
            page = st.number_input("발행사 보관 자료 페이지", min_value=1, max_value=20,
                                   value=1) if ticker in ISSUER_ARCHIVES else 1
            submitted = st.form_submit_button("과거 공식 자료 조회")
        key = f"official_archives_{ticker}"
        archives = st.session_state.get(key, {})
        if submitted:
            with st.spinner("과거 공식 자료 조회 중"):
                archives[(day, page)] = archive_lookup(ticker, day, issuer_page=page, recent=recent)
                st.session_state[key] = archives
        items = []
        for (day, page), (archived_at, rows, coverage) in reversed(archives.items()):
            st.caption(f"{day} · {display_time(archived_at)}")
            show_coverage(coverage)
            items.extend(rows)
        if items:
            news_table(deduplicate(items))
        return items, max([checked, *(row[0] for row in archives.values())])


def render():
    st.header("최신 공식 뉴스")
    result_key = "official_news_result"
    with st.form(f"{result_key}_form"):
        entered = st.text_input("미국 종목 코드", value="NVDA")
        submitted = st.form_submit_button("최신 뉴스 분석")
    if submitted:
        st.session_state.pop(result_key, None)
        with st.spinner("발행사·SEC 공식 자료 조회 중…"):
            try:
                ticker = normalize_ticker(entered)
            except ValueError as exc:
                st.error(str(exc))
                return
            st.session_state[result_key] = (ticker, *lookup(ticker))
    if result_key in st.session_state:
        show_result(*st.session_state[result_key])


def recent_by_source(items):
    displayed = []
    counts = Counter()
    for item in items:
        if counts[item.source] < 10:
            displayed.append(item)
            counts[item.source] += 1
    return displayed


def show_result(ticker, checked, items, coverage):
    st.header(f"{ticker} 최신 공식 뉴스")
    displayed = recent_by_source(items)
    if displayed:
        news_table(displayed)
        st.caption("출처별 최대 10건 · 유형은 제목 또는 공시 항목에서 추정합니다. 유형과 검색 지수의 시간 순서는 인과관계를 확인해 주지 않습니다.")
    elif any(source.status in {"결과 없음", "종목 미확인"} for source in coverage):
        st.info("이번 조회에서 표시할 최신 공식 자료가 없습니다.")
    failures = [f"{source.source} ({source.detail})" for source in coverage if source.status == "실패"]
    if failures:
        st.warning(f"공식 출처 조회 실패 · {' · '.join(failures)}")
    st.caption(f"뉴스 조회 완료 시각 {display_time(checked)}")
    show_coverage(coverage)

    show_comparison(ticker, checked, items, displayed)


def show_comparison(ticker, checked, items, displayed, *, equity_search=False, archive_box=None, compare_box=None):
    """`archive_box`/`compare_box` let the search page place both parts in its own expanders."""
    if not equity_search:
        st.header("같은 이유의 과거 사례 비교")
    archive, checked = render_archive(ticker, checked, items, archive_box)
    with compare_box if compare_box is not None else nullcontext():
        compare_evidence(ticker, checked, items, displayed, archive, equity_search)


def compare_evidence(ticker, checked, items, displayed, archive, equity_search):
    evidence = deduplicate([*archive, *items])

    observations, error = load_search_observations(snapshot_path(), ticker, checked)
    if error:
        st.warning(error)
    available = [(values.index[-1], observation) for observation in observations
                 if not (values := completed_search(observation, checked)).empty]
    if equity_search and not available:
        st.info(NO_HISTORICAL_CASES)
        return
    if available:
        week, observation = max(available, key=lambda row: row[0])
        downloaded = observation.downloaded or "미확인"
        st.caption(f"최신 {ticker} 검색 자료 주간 (미국) {week:%Y-%m-%d} ~ "
                   f"{week + pd.Timedelta(days=6):%Y-%m-%d} · 다운로드일 {downloaded} · {observation.source}")
    else:
        st.caption(f"최신 {ticker} 검색 자료 시점 미확인")

    if not evidence:
        st.info("이번 조회에서 표시할 공식 자료가 없습니다.")
        st.info("검색 반응 확인 불가")
        st.info(NO_HISTORICAL_CASES if equity_search else "SPY 초과 N/M · 0/0 (공식 자료 없음)")
        return

    by_url = {item.url: item for item in evidence}
    selectable = deduplicate([by_url.get(item.url, item) for item in (*displayed, *archive)])
    current = st.selectbox("과거 사례를 비교할 자료", selectable, format_func=lambda item: f"{item.source} · {item.title}",
                           key=f"official_news_selected_{ticker}")
    later = post_news_search(observations, current.public_window[1] if current.public_window else None, checked)
    if later is None:
        st.info("검색 반응 확인 불가 · 공개 시각과 그 이후 시작한 완료 검색 주간이 모두 필요합니다.")
    else:
        week, value, source = later
        st.write(f"공개 이후 완료 검색 주간 {week:%Y-%m-%d} 시작 · 검색 지수 {value:g} · {source}")
    if equity_search and not historical_cases(observations, evidence, current, checked):
        st.info(NO_HISTORICAL_CASES)
    else:
        compare(ticker, observations, evidence, current, checked)
