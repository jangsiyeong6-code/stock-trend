"""Search-first Streamlit UI for current US equity data."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import html
import re
from time import monotonic
from urllib.parse import quote

import altair as alt
import pandas as pd
import streamlit as st

from equity_brief import BriefItem, search_briefs, situation_summary
import equity_history
import drop_model
from equity_market import lookup_equity
from equity_search import ListingUnavailable, company_key, find_listings, google_links
from official_news import EASTERN, fetch as news_fetch, Coverage, SEC_SOURCE, deduplicate, lookup_filings
from official_news_view import news_table, recent_by_source, show_comparison
from md_text import no_strike
from failure_risk_view import show_failure_risk
from financials_view import show_financials
from price_ranges_view import show_price_ranges
import ui_style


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
            st.error(no_strike(state.equity_error))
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


MAIN_CASES = 5
MAX_CASES = 15
MAIN_NEWS = 5


def show_equity(listing, result):
    checked, official, coverage, (bars, price_error), articles, history = result
    stats = None if "error" in history else history
    show_header(listing, bars, price_error, stats)

    if price_error:
        st.warning(no_strike(f"Yahoo Finance 가격 조회 실패 ({price_error})"))
    elif bars.empty:
        st.info("조회 범위에 표시 가능한 정규장 일봉 종가가 없습니다.")
    else:
        with st.container(border=True, key="eq_chart"):
            show_chart(bars)

    current, brief = search_briefs(official, articles, checked)
    news = main_news(current, brief, official, articles, checked)
    with st.container(border=True, key="eq_summary"):
        st.subheader("상황 요약")
        news_url, finance_url = google_links(listing)
        with st.container(horizontal=True, gap="small"):
            st.link_button("구글에서 이 종목 뉴스 보기", news_url, icon=":material/newspaper:")
            st.link_button("구글 파이낸스 시세 보기", finance_url, icon=":material/show_chart:")
        if not (price_error or bars.empty):
            sections = situation_summary(slice_range(bars, "1개월"), current, brief, stats)
            st.markdown(summary_html(sections, len(news)), unsafe_allow_html=True)

    show_history(history, symbol=listing.symbol, etf=listing.etf, bars=None if price_error else bars,
                 security=listing.security)

    with st.container(border=True, key="eq_news"):
        st.subheader("뉴스")
        show_news(news, "최근 14일간 조회한 자료에 표시할 회사 발표나 관련 보도가 없습니다.")

    show_details(listing, checked, official, coverage, articles, bars, price_error, history)
    show_financials(listing.symbol, listing.security, etf=listing.etf)         # 재무제표 카드: 맨 끝(앞 표들의 순서를 바꾸지 않으려고)


def show_header(listing, bars, price_error, stats):
    badges = [listing.exchange]
    if listing.etf:
        badges.append("ETF")
    elif stats is not None:
        profile = stats["profile"]
        badges.append(f"{profile.size}주" if profile.size else "규모 미분류")
        if profile.sector:
            badges.append(profile.sector)
    chips = "".join(f'<span class="eq-badge">{html_text(b)}</span>' for b in badges)
    if not listing.current_directory and not listing.etf:
        chips += '<span class="eq-badge warn">현재 거래소 목록 확인 실패 · 기존 등록 종목</span>'
    price = ""
    if not price_error and not bars.empty:
        close = bars["Close"].iloc[-1]
        change = ""
        if len(bars) >= 2 and bars["Close"].iloc[-2] > 0:
            diff = close - bars["Close"].iloc[-2]
            rate = diff / bars["Close"].iloc[-2]
            tone, arrow = ("up", "▲") if diff > 0 else ("down", "▼") if diff < 0 else ("", "")
            change = (f'<div class="chg {tone}">{arrow} {html_text(price_text(abs(diff)))} '
                      f'({rate * 100:+.2f}%)</div>')
        price = (f'<div class="eq-price"><div class="close">{html_text(price_text(close))}</div>{change}</div>')
    st.markdown(
        f'<div class="eq-head"><div><p class="name">{html_text(listing.issuer)}'
        f'<span class="sym">{html_text(listing.symbol)}</span></p>'
        f'<div class="eq-badges">{chips}</div></div>{price}</div>',
        unsafe_allow_html=True,
    )


def price_text(value):
    return f"${value:,.4f}".rstrip("0").rstrip(".") if value < 1 else f"${value:,.2f}"


def html_text(text):
    # `$` and `~` are escaped too so prices are never read as inline math nor ranges as strikethrough.
    return html.escape(str(text)).replace("$", "&#36;").replace("~", "&#126;")


def summary_html(sections, news_count):
    rows = []
    for heading, text in sections:
        if heading == "뉴스" and news_count:
            # The headlines themselves are listed once, in the 뉴스 card below.
            text = f"최근 14일 회사 발표·보도 {news_count}건이 있습니다. 제목과 링크는 아래 뉴스에 있습니다."
        rows.append(f'<div class="k">{html_text(heading)}</div><div class="v">{html_text(text)}</div>')
    return f'<div class="eq-sum">{"".join(rows)}</div>'


def main_news(current, brief, official, articles, checked, limit=MAIN_NEWS):
    """Korean briefs first, then other recent headlines, each story once."""
    items = [*current, *[item for item in brief if item not in current]]
    seen_urls = {item.url for item in items}
    seen_titles = set()
    for item in (*official, *articles):
        if item.url in seen_urls:
            seen_titles.add(company_key(item.title))
    dated = sorted(
        ((item.published, issuer, item) for issuer, rows in ((True, official), (False, articles)) for item in rows
         if item.published and checked - timedelta(days=14) <= item.published <= checked),
        key=lambda row: row[0], reverse=True)
    for published, issuer, item in dated:
        key = company_key(item.title)
        if item.url in seen_urls or key in seen_titles:
            continue
        seen_urls.add(item.url)
        seen_titles.add(key)
        items.append(BriefItem("회사 발표" if issuer else "보도", item.title, item.source, item.url,
                               published.astimezone(EASTERN).date().isoformat()))
    return items[:limit]


def yahoo_symbol(symbol):
    return symbol.replace(".", "-")


@st.cache_data(ttl=1800, show_spinner=False)
def live_prices(symbol):
    # Yahoo는 클래스 주식을 BRK-B 로 적는다. 받은 뒤 원래 코드(BRK.B)로 이름을 되돌려 모델이 찾게 한다.
    yahoo = yahoo_symbol(symbol)
    prices = drop_model.fetch_prices([yahoo, "SPY", "^VIX"])
    if yahoo in prices and yahoo != symbol:
        prices[symbol] = prices.pop(yahoo)
    if not prices:
        raise drop_model.Unavailable("가격 자료를 받지 못했습니다")   # 예외는 캐시되지 않는다
    return prices


@st.cache_data(ttl=21600, show_spinner=False)
def live_credit():
    credit = drop_model.fetch_credit()
    if credit is None:
        raise drop_model.Unavailable("신용 스프레드를 받지 못했습니다")
    return credit


@st.cache_data(show_spinner=False)
def stored_model():
    return drop_model.load_model()


@st.cache_data(show_spinner=False)
def stored_scorecard():
    return drop_model.load_scorecard()


@st.cache_data(show_spinner=False)
def core_symbols():
    """S&P 1500 종목(프로필에 지수 표시가 있는 종목). 그 밖의 작은 종목은 확률 오차가 더 크다는 안내를 붙인다."""
    return {s for s, p in equity_history.load_profiles().items() if p.index}


@st.cache_data(show_spinner=False)
def large_symbols():
    """지수 표시는 없어도 시가총액이 큰 종목(예: 해외 상장 대형주). 이런 종목에 '작은 종목' 안내를 붙이지 않는다."""
    return {s for s, p in equity_history.load_profiles().items() if p.size == "대형"}


def drop_result(symbol):
    """(결과 dict, None) 또는 (None, 이유). 신용 스프레드만 못 받으면 그 입력 없이 계산한다."""
    try:
        model = stored_model()
    except (OSError, ValueError):
        return None, "모델 파일을 읽지 못했습니다"
    try:
        prices = live_prices(symbol)
    except Exception:  # noqa: BLE001
        return None, "가격 자료를 받지 못했습니다"
    try:
        credit = live_credit()
    except Exception:  # noqa: BLE001
        credit = None
    try:
        return drop_model.compute_live(symbol, model, prices, credit), None
    except drop_model.Unavailable as exc:
        return None, str(exc)


def drop_cards_html(result):
    """목표별 카드: 하락 확률(6개월은 구간) + 전체 평균."""
    cards = []
    for h in drop_model.HORIZONS:
        info = result["probabilities"][h]
        number = (drop_model.range_text(info["p"], info["range_half"]) if h in drop_model.RANGE_ONLY
                  else drop_model.percent(info["p"]))
        sub = f"전체 평균 {drop_model.percent(info['average'])} · {drop_model.comparison_text(info['p'], info['average'])}"
        cards.append(f'<div class="eq-drop"><div class="lbl">{drop_model.LABELS[h]} 떨어질 확률</div>'
                     f'<div class="num">{number}</div><div class="sub">{html_text(sub)}</div></div>')
    return '<div class="eq-drops">' + "".join(cards) + "</div>"


def show_drop_probability(symbol):
    with st.container(border=True, key="eq_odds"):
        st.subheader("크게 떨어질 확률")
        result, reason = drop_result(symbol)
        if result is None:
            st.info(no_strike(f"지금 계산할 수 없어요 ({reason}). 잠시 뒤 다시 검색해 주세요."))
            return
        st.markdown(drop_cards_html(result), unsafe_allow_html=True)
        st.markdown(drop_model.move_line(result["usual_move"], result["week_move"]))
        st.markdown(drop_model.ACCURACY_LINE + " " + drop_model.RANGE_NOTE)
        if symbol not in core_symbols() and symbol not in large_symbols():
            st.markdown(drop_model.SMALL_NOTE)
        if not result["credit_used"]:
            st.markdown("신용 스프레드 자료를 받지 못해 그 입력을 뺀 모델로 계산했습니다.")
        show_drop_record()


def show_drop_record():
    try:
        card = stored_scorecard()
    except (OSError, ValueError):
        return
    with st.expander("과거 기록: 앱이 20%라고 했을 때 실제로 몇 %가 떨어졌나"):
        st.markdown(f"{card['start']}부터 {card['targets']['1']['끝']}까지 전체 종목의 예측과 실제 결과입니다. "
                    "예측 평균과 실제 비율이 비슷할수록 믿을 만합니다.")
        for h in drop_model.HORIZONS:
            t = card["targets"][str(h)]
            st.markdown(f"**{drop_model.LABELS[h]} 떨어질 확률** (예측 {t['건수']:,}건)")
            st.dataframe(drop_model.record_table(t), hide_index=True)


def show_history(history, symbol=None, etf=False, bars=None, security=""):
    if etf:
        with st.container(border=True, key="eq_odds"):
            st.subheader("크게 떨어질 확률")
            st.info("이 확률은 개별 종목으로 맞춘 모델이라 ETF에는 계산하지 않습니다.")
    elif symbol:
        show_drop_probability(symbol)
        show_failure_risk(symbol, security)
        show_price_ranges(symbol, bars)
    if "error" in history:
        return
    cases, odds = history["cases"], history["probability"]
    vs_spy = history.get("vs_spy", True)
    if cases and odds is not None:
        with st.container(border=True, key="eq_cases"):
            st.subheader("과거 유사 사례")
            shown = cases[:MAX_CASES]
            # A month that has not finished yet is the only empty cell.
            st.dataframe(cases_table(shown[:MAIN_CASES], vs_spy), hide_index=True, placeholder="진행 중",
                         column_config=CASE_COLUMNS)
            if len(shown) > MAIN_CASES:
                with st.expander(f"더 보기 ({len(shown) - MAIN_CASES}건)"):
                    st.dataframe(cases_table(shown[MAIN_CASES:], vs_spy), hide_index=True, placeholder="진행 중",
                                 column_config=CASE_COLUMNS)




CASE_COLUMNS = {"종목": st.column_config.TextColumn(width="small"), "구분": st.column_config.TextColumn(width="small")}


def cases_table(cases, vs_spy):
    unit = "%p" if vs_spy else "%"
    after_week, after_month = f"이후 1주 ({unit})", f"이후 1개월 ({unit})"
    frame = pd.DataFrame([
        {"주 시작일": f"{c['week']:%Y-%m-%d}", "종목": c["symbol"], "그 주 (%)": c["move"] * 100,
         after_week: (c["next_excess"] if vs_spy else c["next_ret"]) * 100,
         after_month: ((c["month_excess"] if vs_spy else c["month_ret"]) * 100
                       if c["month_ret"] == c["month_ret"] else float("nan")),
         "구분": equity_history.TIERS[c["tier"]][0],
         "실적": equity_history.earnings_label(c["earnings"]) if c.get("earnings") else ""}
        for c in cases
    ])
    if not frame["실적"].any():
        frame = frame.drop(columns="실적")
    numbers = ["그 주 (%)", after_week, after_month]
    return (frame.style
            .format("{:+.1f}", subset=numbers, na_rep="진행 중")
            .map(signed_color, subset=numbers))


def signed_color(value):
    if value != value or value == 0:
        return ""
    return f"color: {ui_style.UP if value > 0 else ui_style.DOWN}"


def show_details(listing, checked, official, coverage, articles, bars, price_error, history):
    st.subheader("자세한 자료")
    if official:
        with st.expander(f"발행사 공식 뉴스 ({len(recent_by_source(official))}건)"):
            st.dataframe(pd.DataFrame([
                {"제목": item.title, "발행사": item.source, "공개 시각 (UTC)": short_time(item.published),
                 "발행사 링크": item.url}
                for item in recent_by_source(official)
            ]), hide_index=True, column_config={"발행사 링크": st.column_config.LinkColumn(display_text="열기")})
    with st.expander(f"관련 보도 ({min(len(articles), 12)}건)"):
        if articles:
            st.dataframe(pd.DataFrame([
                {"제목": item.title, "발행 매체": item.source, "제공 경로": item.provider,
                 "공개 시각 (UTC)": short_time(item.published), "제공된 기사 링크": item.url}
                for item in articles[:12]
            ]), hide_index=True, column_config={"제공된 기사 링크": st.column_config.LinkColumn(display_text="열기")})
        else:
            st.info("이번 조회에서 표시할 관련 보도가 없습니다.")

    sec_ready = resolve_sec()
    evidence = official
    if sec_ready:
        filings, sec_status = st.session_state.equity_sec_result
        if filings:
            with st.expander(f"SEC 공시 ({len(recent_by_source(filings))}건)"):
                news_table(recent_by_source(filings))
        evidence = deduplicate([*official, *filings])
        if not listing.etf:  # the stock-news comparison relies on stock-specific cases
            show_comparison(listing.symbol, checked, evidence, recent_by_source(evidence), equity_search=True,
                            archive_box=st.expander("과거 공식 자료 조회"),
                            compare_box=st.expander("같은 이유의 과거 사례 비교 · 검색량 자료"))

    if "error" not in history:
        with st.expander("분류 방식"):
            show_method(history)

    statuses = [*coverage, *([sec_status] if sec_ready else [])]
    failed = sum(source.status in {"실패", "일부 확인"} for source in statuses)
    if failed:
        with st.expander(f"데이터 출처·조회 상태 · 확인 필요 {failed}건"):
            for source in statuses:
                show_source_status(source)
    if not sec_ready:
        poll_sec()


def show_method(history):
    profile = history["profile"]
    if history.get("etf", False):
        st.markdown("**ETF** · 시가총액 규모·업종 분류는 ETF에 적용하지 않습니다.")
    else:
        cap = f"시가총액 ${profile.market_cap / 1e9:,.1f}B" if profile.market_cap else "시가총액 확인 불가"
        st.markdown(escape_markdown(
            f"{profile.size or '규모 미분류'}주 · {profile.sector or '업종 미확인'} · "
            f"{profile.index + ' · ' if profile.index else ''}{profile.industry or '세부 업종 미확인'} · {cap}"))


def short_time(value):
    return pd.Timestamp(value).tz_convert("UTC").strftime("%Y-%m-%d %H:%M") if value is not None else "미확인"


def escape_markdown(text):
    return re.sub(r"([\\\[\]_*<>`$~])", r"\\\1", text)


def show_news(items, empty_message):
    if not items:
        st.info(empty_message)
        return
    lines = []
    for item in items:
        source = escape_markdown(item.source)
        event = escape_markdown(item.text)
        url = quote(item.url, safe=":/?#@!$&'+,;=%-._~[]")
        lines.append(f"- {event}  \n  :gray[{item.kind} · {item.day} ·] [{source}]({url})")
    st.markdown("\n".join(lines))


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
        st.warning(no_strike(message))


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
