"""Search-first Streamlit UI for current US equity data."""

import pandas as pd
import streamlit as st

from equity_market import lookup_equity
from equity_search import ListingUnavailable, find_listings
from official_news_view import display_time, show_result


def render():
    state = st.session_state
    with st.container(key="stock_search"):
        with st.form("equity_search_form", border=False):
            entered = st.text_input("종목 코드 또는 회사명", placeholder="종목 코드 또는 회사명",
                                    label_visibility="collapsed", max_chars=150)
            submitted = st.form_submit_button("검색", type="primary", width="stretch")

    candidates = state.get("equity_candidates", [])
    if submitted:
        for key in ("equity_result", "equity_error", "equity_choice"):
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
            with st.spinner("가격·공식 자료·관련 보도 조회 중…"):
                state.equity_result = (listing, lookup_equity(listing))
        if "equity_result" in state:
            show_equity(*state.equity_result)


def show_equity(listing, result):
    checked, official, coverage, (closes, price_error), articles, skipped, news_error = result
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
        dated = [item for item in official if item.published is not None]
        item = max(dated, key=lambda item: item.published) if dated else official[0]
        st.text(f"확인한 공식 자료 · {item.source} — {item.title} ({display_time(item.published)})")
    else:
        st.text("이번 조회에서 확인한 공식 자료가 없습니다.")
    if articles:
        newest = articles[0]
        st.text(f"관련 보도 · {len(articles)}건 확인 · 첫 항목 {newest.source} ({display_time(newest.published)})")
    st.caption("해석 범위 · 기사 제목에는 매체의 의견이나 전망이 포함될 수 있습니다. "
               "자료와 주가를 함께 표시하며 가격 변동의 원인은 확인되지 않았습니다.")

    st.subheader("관련 보도")
    if news_error:
        st.warning(f"Yahoo Finance 관련 보도 조회 실패 ({news_error})")
    elif articles:
        st.dataframe(pd.DataFrame([
            {"제목": item.title, "출처": item.source, "공개 시각 (UTC)": display_time(item.published),
             "기사 링크": item.url, "링크 유형": "Yahoo 게재본" if item.syndicated else "제공된 원문 주소"}
            for item in articles[:12]
        ]), hide_index=True, column_config={"기사 링크": st.column_config.LinkColumn()})
    else:
        st.info("이번 조회에서 표시할 관련 보도가 없습니다.")
    st.caption("Yahoo Finance 종목 피드에서 검색 시 조회 · 최근 14일 및 공개 시각 미확인 항목 · 최대 12건")
    if skipped:
        st.caption(f"필수 항목 누락으로 제외한 피드 항목 {skipped}건")

    show_result(listing.symbol, checked, official, coverage, equity_search=True)
