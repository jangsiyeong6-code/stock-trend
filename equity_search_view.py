"""Search-first Streamlit UI for current US equity data."""

from concurrent.futures import ThreadPoolExecutor
from time import monotonic

import pandas as pd
import streamlit as st

from equity_market import lookup_equity
from equity_search import ListingUnavailable, find_listings
from official_news import Coverage, SEC_SOURCE, deduplicate, lookup_filings
from official_news_view import display_time, news_table, recent_by_source, show_comparison


SEC_WORKERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="equity-sec")
SEC_WAIT_SECONDS = 17


def render():
    state = st.session_state
    with st.container(key="stock_search"):
        with st.form("equity_search_form", border=False):
            entered = st.text_input("종목 코드 또는 회사명", placeholder="종목 코드 또는 회사명",
                                    label_visibility="collapsed", max_chars=150)
            submitted = st.form_submit_button("검색", type="primary", width="stretch")

    candidates = state.get("equity_candidates", [])
    if submitted:
        pending = state.pop("equity_sec_pending", None)
        if pending is not None:
            pending[0].cancel()
        for key in ("equity_result", "equity_error", "equity_choice", "equity_sec_result"):
            state.pop(key, None)
        with st.spinner("미국 거래소 종목 확인 중…"):
            try:
                candidates = find_listings(entered)
                if not candidates:
                    state.equity_error = ("일치하는 종목이 없습니다. "
                                          "미국 거래소 상장 주식의 종목 코드 또는 회사명을 확인하세요.")
            except ListingUnavailable as exc:
                candidates = []
                state.equity_error = str(exc)
            except ValueError as exc:
                candidates = []
                state.equity_error = str(exc)
        state.equity_candidates = candidates

    if not candidates and "equity_error" not in state:
        return

    with st.container(key="stock_search_results"):
        if "equity_error" in state:
            st.error(state.equity_error)
            return

        if len(candidates) > 1:
            with st.form("equity_candidate_form"):
                listing = st.selectbox(
                    "여러 종목이 일치합니다. 조회할 종목을 선택하세요.",
                    candidates, index=None, placeholder="종목 선택", key="equity_choice",
                    format_func=lambda item: f"{item.symbol} · {item.security} · {item.exchange}",
                )
                confirmed = st.form_submit_button("선택한 종목 조회")
            if confirmed and listing is None:
                st.warning("조회할 종목을 선택하세요.")
        else:
            listing, confirmed = candidates[0], submitted

        if confirmed and listing is not None:
            state.equity_sec_pending = (SEC_WORKERS.submit(lookup_filings, listing.symbol),
                                        monotonic() + SEC_WAIT_SECONDS)
            with st.spinner("가격·발행사 뉴스·관련 보도 조회 중…"):
                state.equity_result = (listing, lookup_equity(listing))
        if "equity_result" in state:
            show_equity(*state.equity_result)


def show_equity(listing, result):
    checked, official, coverage, (closes, price_error), articles = result
    st.header(f"{listing.issuer} ({listing.symbol})")
    if listing.current_directory:
        st.caption(f"{listing.exchange} · Nasdaq Trader 상장 목록")
    else:
        st.warning(f"{listing.exchange} · 기존 등록 종목 · 현재 거래소 목록 확인 실패")

    st.subheader("최근 주가")
    if price_error:
        st.warning(f"Yahoo Finance 가격 조회 실패 ({price_error})")
    elif closes.empty:
        st.info("조회 범위에 표시 가능한 정규장 30분 종가가 없습니다.")
    else:
        latest = closes.index[-1]
        st.metric("최근 완료 30분봉 종가 (USD)", f"${closes.iloc[-1]:,.4f}".rstrip("0").rstrip("."))
        st.caption(f"가격 기준 {latest:%Y-%m-%d %H:%M %Z (%z)} · 봉 종료 시각 · Yahoo Finance · 제공 지연 가능")
        chart = closes.copy()
        chart.index = chart.index.tz_localize(None).rename("봉 종료 (미 동부)")
        st.line_chart(chart, x_label="봉 종료 (미 동부)", y_label="종가 (USD)")

    st.subheader("요약")
    if official:
        item = next((item for item in official if item.published is not None), official[0])
        st.text(f"발행사 발표 · {item.source} — {item.title} ({display_time(item.published)})")
    else:
        st.text("이번 조회에서 확인한 발행사 발표가 없습니다.")
    if articles:
        newest = articles[0]
        st.text(f"관련 보도 · {newest.source} — {newest.title} ({display_time(newest.published)})")
    st.caption("해석 범위 · 기사 제목에는 매체의 의견이나 전망이 포함될 수 있습니다. "
               "자료와 주가를 함께 표시하며 가격 변동의 원인은 확인되지 않았습니다.")

    st.subheader("발행사 공식 뉴스")
    if official:
        st.dataframe(pd.DataFrame([
            {"제목": item.title, "발행사": item.source, "공개 시각 (UTC)": display_time(item.published),
             "발행사 링크": item.url}
            for item in recent_by_source(official)
        ]), hide_index=True, column_config={"발행사 링크": st.column_config.LinkColumn()})

    st.subheader("관련 보도")
    if articles:
        st.dataframe(pd.DataFrame([
            {"제목": item.title, "발행 매체": item.source, "제공 경로": item.provider,
             "공개 시각 (UTC)": display_time(item.published), "제공된 기사 링크": item.url}
            for item in articles[:12]
        ]), hide_index=True, column_config={"제공된 기사 링크": st.column_config.LinkColumn()})
    else:
        st.info("이번 조회에서 표시할 관련 보도가 없습니다.")
    st.caption("최근 14일 및 공개 시각 미확인 보도 · 최대 12건")
    st.caption(f"뉴스 조회 완료 시각 {display_time(checked)}")
    for source in coverage:
        show_source_status(source)

    if resolve_sec():
        filings, status = st.session_state.equity_sec_result
        if filings:
            st.subheader("SEC 공시")
            news_table(recent_by_source(filings))
        show_source_status(status)
        evidence = deduplicate([*official, *filings])
        show_comparison(listing.symbol, checked, evidence, recent_by_source(evidence), equity_search=True)
    else:
        poll_sec()


def show_source_status(source):
    message = f"{source.source} · {source.status} · {source.detail}"
    if source.status in {"실패", "일부 확인"}:
        st.warning(message)
    else:
        st.caption(message)


def resolve_sec():
    state = st.session_state
    if "equity_sec_result" in state:
        return True
    future, deadline = state.equity_sec_pending
    if future.done():
        state.equity_sec_result = future.result()
    elif monotonic() >= deadline:
        future.cancel()
        state.equity_sec_result = ([], Coverage(SEC_SOURCE, None, "실패", "조회 제한 시간 초과"))
    else:
        return False
    state.pop("equity_sec_pending")
    return True


@st.fragment(run_every=0.5)
def poll_sec():
    if resolve_sec():
        st.rerun()
    st.caption("SEC EDGAR · 조회 중")
