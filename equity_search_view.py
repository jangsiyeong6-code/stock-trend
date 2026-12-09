"""Search-first Streamlit UI for current US equity data."""

from concurrent.futures import ThreadPoolExecutor
import re
from time import monotonic
from urllib.parse import quote

import altair as alt
import pandas as pd
import streamlit as st

from equity_brief import search_briefs, situation_summary
import equity_history
from equity_market import lookup_equity
from equity_search import ListingUnavailable, find_listings, google_links
from official_news import Coverage, SEC_SOURCE, deduplicate, lookup_filings
from official_news_view import display_time, news_table, recent_by_source, show_comparison


SEC_WORKERS = ThreadPoolExecutor(max_workers=2, thread_name_prefix="equity-sec")
SEC_WAIT_SECONDS = 17
CHART_RANGES = {"1개월": 1, "3개월": 3, "6개월": 6, "1년": 12}
DEFAULT_CHART_RANGE = "3개월"


def slice_range(bars, label=DEFAULT_CHART_RANGE):
    """Bars from `label` calendar months before the last session through the last session."""
    months = CHART_RANGES.get(label, CHART_RANGES[DEFAULT_CHART_RANGE])
    if bars.empty:
        return bars
    return bars.loc[bars.index > bars.index[-1] - pd.DateOffset(months=months)]


@st.fragment
def show_chart(bars):
    # A fragment reruns alone, so changing the range redraws only the chart.
    label = st.segmented_control("차트 기간", list(CHART_RANGES), default=DEFAULT_CHART_RANGE,
                                 key="equity_chart_range", label_visibility="collapsed")
    st.altair_chart(daily_chart(slice_range(bars, label or DEFAULT_CHART_RANGE)), width="stretch")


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
    checked, official, coverage, (bars, price_error), articles, history = result
    st.header(f"{listing.issuer} ({listing.symbol})")
    if listing.etf:
        st.caption(f"ETF · {listing.exchange} · Nasdaq Trader 상장 목록" if listing.current_directory
                   else "미국 상장 ETF")
    elif listing.current_directory:
        st.caption(f"{listing.exchange} · Nasdaq Trader 상장 목록")
    else:
        st.warning(f"{listing.exchange} · 기존 등록 종목 · 현재 거래소 목록 확인 실패")

    st.subheader("최근 주가")
    if price_error:
        st.warning(f"Yahoo Finance 가격 조회 실패 ({price_error})")
    elif bars.empty:
        st.info("조회 범위에 표시 가능한 정규장 일봉 종가가 없습니다.")
    else:
        latest = bars.index[-1]
        st.metric("최근 완료 일봉 종가 (USD)", f"${bars['Close'].iloc[-1]:,.4f}".rstrip("0").rstrip("."))
        st.caption(f"가격 기준 {latest:%Y-%m-%d %H:%M %Z (%z)} · 정규장 마감 · Yahoo Finance · 제공 지연 가능")
        show_chart(bars)

    current, brief = search_briefs(official, articles, checked)
    st.subheader("현재 뉴스")
    show_brief(current, "최근 7일간 조회한 자료에서 공개일과 사건 내용을 확인할 수 있는 뉴스가 없습니다.")

    st.subheader("상황 요약")
    news_url, finance_url = google_links(listing)
    news_col, finance_col, _ = st.columns([2, 2, 5])
    news_col.link_button("구글에서 이 종목 뉴스 보기", news_url)
    finance_col.link_button("구글 파이낸스 시세 보기", finance_url)
    if price_error or bars.empty:
        show_brief(brief, "최근 14일간 조회한 자료에 추가로 요약할 회사 발표나 관련 보도가 없습니다.")
    else:
        for heading, text in situation_summary(slice_range(bars, "1개월"), current, brief, history if "error" not in history else None):
            st.markdown(f"**{heading}** · {escape_markdown(text)}")
        if brief:
            st.markdown("**뉴스 근거**")
            show_brief(brief, "")
        st.caption("규칙 기반 요약입니다. 조회한 가격·거래량·뉴스 제목과 과거 통계에서만 만들며 AI 모델을 쓰지 않습니다.")
    show_history(history)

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
        if not listing.etf:  # the stock-news comparison relies on stock-specific cases
            show_comparison(listing.symbol, checked, evidence, recent_by_source(evidence), equity_search=True)
    else:
        poll_sec()


def escape_markdown(text):
    return re.sub(r"([\\\[\]_*<>`$~])", r"\\\1", text)


def show_history(history):
    st.subheader("분류와 과거 유사 사례")
    if "error" in history:
        st.info(f"과거 유사 사례를 계산하지 못했습니다 ({history['error']}).")
        return
    profile = history["profile"]
    etf = history.get("etf", False)
    vs_spy = history.get("vs_spy", True)
    cap = f"시가총액 ${profile.market_cap / 1e9:,.1f}B" if profile.market_cap else "시가총액 확인 불가"
    if etf:
        st.markdown("**ETF** · 시가총액 규모·업종 분류는 ETF에 적용하지 않습니다.")
        st.caption("과거 유사 사례는 이 ETF 자신의 과거 주간만 사용합니다(다른 ETF·개별 종목은 섞지 않음).")
    else:
        st.markdown(f"**{profile.size or '규모 미분류'}주** · {profile.sector or '업종 미확인'} · "
                    f"{profile.index + ' · ' if profile.index else ''}"
                    f"{profile.industry or '세부 업종 미확인'} · {cap}")
        st.caption("규모 기준(미국 시가총액): 소형 $2B 미만, 중형 $2B~$10B, 대형 $10B 이상. "
                   "비교 종목의 규모·업종은 현재 시점 값이라 과거 사례 당시와 다를 수 있습니다.")
    move = history["current_move"]
    st.write(f"현재 상황: 최근 완료 주({history['current_week']:%Y-%m-%d} 시작 · 일~토 기준) 종가 "
             f"{move * 100:+.1f}% · 거래량은 직전 4주 평균의 {history['volume_ratio']:.1f}배")
    cases, odds = history["cases"], history["probability"]
    if not cases or odds is None:
        st.info(f"같은 방향으로 비슷한 크기(±{equity_history.MIN_MOVE * 100:.0f}% 이상, 현재 변동의 "
                f"{equity_history.SIZE_RATIO[0]}~{equity_history.SIZE_RATIO[1]}배)의 과거 사례가 없어 확률을 계산하지 않습니다.")
        return

    st.subheader("상승 확률 / 하락 확률")
    if not vs_spy:
        st.caption("SPY 자체이므로 SPY 대비 초과수익은 의미가 없어, 사례 다음 주의 단순 상승/하락 비율로 계산했습니다.")
    elif etf:
        st.caption("상승·하락은 다음 주 수익률이 SPY보다 높았는지(SPY 대비)를 뜻합니다.")
    up, down = st.columns(2)
    up.metric("상승 확률", f"{odds['up'] * 100:.0f}%")
    down.metric("하락 확률", f"{odds['down'] * 100:.0f}%")
    st.write(f"표본 {odds['n']}건 (같은 종목 {odds['n_same']}건)" if not etf else f"표본 {odds['n']}건 (이 ETF 자신의 과거 사례)")
    if odds["low_confidence"]:
        st.warning(f"표본이 {equity_history.LOW_CONFIDENCE_N}건 미만이라 신뢰도가 낮습니다.")
    odds_e = history.get("probability_earnings")
    event = (history.get("earnings") or {}).get("current_week_event")
    if event and odds_e:
        st.write(f"이번 주에 실적 발표({event['report_date']})가 있어, 실적 주 사례만 따로 보면: 상승 {odds_e['up'] * 100:.0f}% / "
                 f"하락 {odds_e['down'] * 100:.0f}% (표본 {odds_e['n']}건)")
        if odds_e["low_confidence"]:
            st.caption("실적 주 사례는 표본이 적어 신뢰도가 낮습니다.")
    elif event:
        st.write(f"이번 주에 실적 발표({event['report_date']})가 있지만, 같은 조건의 실적 주 과거 사례가 없습니다.")
    weights = ", ".join(f"{label} ×{weight:g}" for label, weight in (
        [equity_history.TIERS[1]] if etf else equity_history.TIERS.values()))
    basis = ("유사 사례 다음 주 수익률이 0보다 컸던 비율" if not vs_spy
             else "유사 사례 다음 주 수익률이 SPY보다 높았던 비율")
    st.caption(f"산출 방식: {basis}(가중 평균, {weights}). 사례 당시 이미 "
               "마감된 주간 데이터만 씁니다. 과거 통계적 기준율이며 예측이나 투자 권유가 아닙니다.")

    st.markdown("**과거 유사 사례** (같은 종목 우선, 그다음 최신순 · 최대 15건)")
    st.dataframe(pd.DataFrame([
        {"구분": equity_history.TIERS[c["tier"]][0], "종목": c["symbol"], "주 시작일": f"{c['week']:%Y-%m-%d}",
         "당시 상황": f"그 주 {c['move'] * 100:+.1f}% (SPY {c['spy_move'] * 100:+.1f}%)"
                    + (f" · 거래량 {c['volume_ratio']:.1f}배" if c["volume_ratio"] == c["volume_ratio"] else ""),
         "실적": ("실적: " + equity_history.earnings_label(c["earnings"])) if c.get("earnings") else "",
         "이후 1주": f"{c['next_ret'] * 100:+.1f}%" + (f" (SPY 대비 {c['next_excess'] * 100:+.1f}%p)" if vs_spy else ""),
         "이후 1개월": f"{c['month_ret'] * 100:+.1f}%" + (f" (SPY 대비 {c['month_excess'] * 100:+.1f}%p)" if vs_spy else "")
                    if c["month_ret"] == c["month_ret"] else "아직 진행 중"}
        for c in cases[:15]
    ]), hide_index=True)


def show_brief(items, empty_message):
    if not items:
        st.info(empty_message)
    for item in items:
        source = re.sub(r"([\\\[\]_*<>`])", r"\\\1", item.source)
        event = re.sub(r"([\\\[\]_*<>`])", r"\\\1", item.text)
        url = quote(item.url, safe=":/?#@!$&'+,;=%-._~[]")
        st.markdown(f"- **{item.kind}** · {event} · {item.day} (미 동부) · [{source}]({url})")


def daily_chart(bars):
    chart = bars.assign(Session=bars.index.strftime("%Y-%m-%d"))
    sessions = chart["Session"].tolist()
    tick_count = min(4, len(sessions))
    ticks = [sessions[round(i * (len(sessions) - 1) / max(1, tick_count - 1))]
             for i in range(tick_count)]
    complete = chart[["Open", "High", "Low"]].notna().all(axis=1)
    price_columns = ["Open", "High", "Low", "Close"]
    visible = chart[price_columns].where(complete, axis=0).assign(Close=chart["Close"])
    bottom, top = visible.min().min(), visible.max().max()
    padding = max((top - bottom) * 0.08, top * 0.002)
    has_volume = "Volume" in chart and chart["Volume"].notna().any()
    # Leave room under the candles for the volume bars.
    floor = bottom - padding - ((top - bottom) * 0.3 if has_volume else 0)
    price_scale = alt.Scale(domain=[max(0, floor), top + padding], nice=False)
    tooltips = [
        alt.Tooltip("Session:O", title="거래일 (미 동부)"),
        *[alt.Tooltip(f"{field}:Q", title=label, format=",.4~f")
          for field, label in zip(price_columns, ("시가", "고가", "저가", "종가"))],
    ]
    if has_volume:
        tooltips.append(alt.Tooltip("Volume:Q", title="거래량 (주)", format=",.0f"))
    # Ordinal session positions keep trading days contiguous across nights,
    # weekends and holidays.
    base = alt.Chart(chart).encode(
        x=alt.X("Session:O", sort=sessions, scale=alt.Scale(domain=sessions, padding=0.25),
                axis=alt.Axis(values=ticks, labelAngle=0, labelExpr="slice(datum.label, 5)",
                              labelFlush=True, title="거래일 (미 동부)", grid=False)),
        tooltip=tooltips,
    )
    complete_bar = "isValid(datum.Open) && isValid(datum.High) && isValid(datum.Low)"
    color = (alt.when(f"!({complete_bar})").then(alt.value("#8893a1"))
             .when(alt.datum.Close >= alt.datum.Open).then(alt.value("#d04a56"))
             .otherwise(alt.value("#3974c3")))
    observed = base.encode(color=color)
    full = observed.transform_filter(complete_bar)
    wick = full.mark_rule(strokeWidth=1).encode(
        y=alt.Y("Low:Q", title="USD", scale=price_scale, axis=alt.Axis(tickCount=5, format=",.4~f")),
        y2="High:Q",
    )
    body = full.mark_bar(width=alt.RelativeBandSize(band=0.76), minBandSize=1).encode(
        y=alt.Y("Open:Q", scale=price_scale, axis=None), y2="Close:Q",
    )
    close = observed.transform_filter(f"!({complete_bar}) || datum.Close === datum.Open").mark_tick(
        thickness=2, size=6,
    ).encode(y=alt.Y("Close:Q", scale=price_scale, axis=None))
    hover = base.mark_rect(fill="transparent").encode(y=alt.value(0), y2=alt.value("height"))
    layers = [wick, body, close]
    if has_volume:
        # Volume sits in the bottom fifth on its own unlabelled scale. A single
        # layered view fits the container width, unlike a stacked concat chart.
        volume = observed.mark_bar(width=alt.RelativeBandSize(band=0.76), opacity=0.32).encode(
            y=alt.Y("Volume:Q", scale=alt.Scale(domain=[0, max(chart["Volume"].max(), 1) * 5], nice=False), axis=None),
        )
        layers.insert(0, volume)
    chart = alt.layer(*layers, hover).properties(height=220)
    if has_volume:
        chart = chart.resolve_scale(y="independent")
    return chart.configure_view(stroke=None).configure_axis(labelFontSize=11, gridOpacity=0.23)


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
