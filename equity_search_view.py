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
import news_explain
import prediction_eval
import prediction_scorecard as scorecard
import signal_split
from equity_market import lookup_equity
from equity_search import ListingUnavailable, company_key, find_listings, google_links
from official_news import EASTERN, fetch as news_fetch, Coverage, SEC_SOURCE, deduplicate, lookup_filings
from official_news_view import news_table, recent_by_source, show_comparison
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


MAIN_CASES = 5
MAX_CASES = 15
MAIN_NEWS = 5


def show_equity(listing, result):
    checked, official, coverage, (bars, price_error), articles, history = result
    stats = None if "error" in history else history
    show_header(listing, bars, price_error, stats)

    if price_error:
        st.warning(f"Yahoo Finance 가격 조회 실패 ({price_error})")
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

    show_history(history, explanation_for(listing, checked, official, articles, history), symbol=listing.symbol)

    with st.container(border=True, key="eq_news"):
        st.subheader("뉴스")
        show_news(news, "최근 14일간 조회한 자료에 표시할 회사 발표나 관련 보도가 없습니다.")

    show_details(listing, checked, official, coverage, articles, bars, price_error, history)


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
    # `$` is escaped too so a pair of prices is never read as inline math.
    return html.escape(str(text)).replace("$", "&#36;")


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


@st.cache_data(ttl=1800, show_spinner=False)
def google_news(issuer, symbol):
    return news_explain.google_headlines(issuer, symbol, datetime.now(timezone.utc), news_fetch)


def explanation_for(listing, checked, official, articles, history):
    """Rule-based news explanation, memoised per search; it is built again once the SEC filings arrive."""
    if listing.etf or "error" in history:
        return None
    state = st.session_state
    if "equity_sec_pending" in state or "equity_sec_result" in state:
        resolve_sec()   # pick up a finished SEC lookup now instead of one rerun later
    filings = state.equity_sec_result[0] if "equity_sec_result" in state else None
    key = (listing.symbol, checked, filings is not None)
    cached = state.get("equity_explain")
    if cached and cached[0] == key:
        return cached[1]
    try:
        keep = news_explain.mentions(listing.issuer, listing.symbol)
        events = news_explain.current_events(history, official, articles, filings or [], checked, keep=keep)
        # One cached Google News RSS request, only when nothing else gave a classified headline and SEC has answered.
        extra = google_news(listing.issuer, listing.symbol) if not events and filings is not None else ()
        try:
            signals = signal_split.analyze(history)       # stored files only; already used by the signal block below
        except Exception:
            signals = None
        result = news_explain.explain(listing.symbol, history, official, articles, filings or [], checked, extra=extra,
                                      issuer=listing.issuer, signals=signals)
    except Exception:
        result = None   # optional extra; never break the search result
    state.equity_explain = (key, result)
    return result


def explanation_html(ex):
    def cell(lines):
        return "<br>".join(html_text(x) for x in lines)
    rows = [("이번 주 뉴스", cell(ex.news_lines)), ("과거 비슷한 일", cell(ex.past_lines[:1])), ("지금과의 관계", cell(ex.relation))]
    return ('<div class="eq-why">' + "".join(f'<div class="k">{k}</div><div class="v">{v}</div>' for k, v in rows)
            + "</div>")


def case_table(rows):
    st.dataframe(pd.DataFrame(rows, columns=news_explain.TABLE_COLUMNS), hide_index=True,
                 column_config={"종목": st.column_config.TextColumn(width="small"),
                                "무슨 일": st.column_config.TextColumn(width="large")})


def show_explanation(ex):
    st.markdown(explanation_html(ex), unsafe_allow_html=True)
    with st.expander("뉴스·과거 사례 자세히"):
        if ex.events:
            st.markdown("**이번 주 뉴스**")
            for event in ex.events:
                link = f" · [링크]({quote(event.url, safe=':/?#@!$&' + chr(39) + '+,;=%-._~[]')})" if event.url else ""
                original = f" · 영어 원제목: {event.title}" + (f" ({event.source})" if event.source else "") if event.title else ""
                st.markdown(escape_markdown(f"- {event.text}{original}") + link)
        if len(ex.past_lines) > 1 or ex.table:
            st.markdown("**과거 비슷한 일**")
            for line in ex.past_lines:
                st.markdown(escape_markdown(f"- {line}"))
            if ex.table:
                case_table(ex.table)
        if ex.cause_table:
            st.markdown("**확률에 쓰인 비슷한 움직임 중 원인이 분류된 사례**")
            case_table(ex.cause_table)


def show_history(history, explanation=None, symbol=None):
    if "error" in history:
        with st.container(border=True, key="eq_odds"):
            st.subheader("상승 확률 / 하락 확률")
            st.warning(f"과거 유사 사례를 계산하지 못했습니다 ({history['error']}).")
        return
    etf = history.get("etf", False)
    vs_spy = history.get("vs_spy", True)
    cases, odds = history["cases"], history["probability"]
    with st.container(border=True, key="eq_odds"):
        st.subheader("상승 확률 / 하락 확률")
        if not cases or odds is None:
            st.info(f"같은 방향으로 비슷한 크기(±{equity_history.MIN_MOVE * 100:.0f}% 이상, 현재 변동의 "
                    f"{equity_history.SIZE_RATIO[0]}~{equity_history.SIZE_RATIO[1]}배)의 과거 사례가 없어 확률을 계산하지 않습니다.")
            if explanation is not None:
                show_explanation(explanation)
        else:
            st.markdown(
                '<div class="eq-odds">'
                f'<div class="eq-odd up"><div class="lbl">다음 주 상승 확률</div><div class="num">{odds["up"] * 100:.0f}%</div></div>'
                f'<div class="eq-odd down"><div class="lbl">다음 주 하락 확률</div><div class="num">{odds["down"] * 100:.0f}%</div></div>'
                '</div>', unsafe_allow_html=True)
            sample = (f"표본 {odds['n']:,}건 (이 ETF 자신의 과거 사례)" if etf
                      else f"표본 {odds['n']:,}건 (같은 종목 {odds['n_same']:,}건)")
            if odds["low_confidence"]:
                sample += f" · :orange[표본 {equity_history.LOW_CONFIDENCE_N}건 미만, 신뢰도 낮음]"
            st.markdown(sample)
            odds_e = history.get("probability_earnings")
            event = (history.get("earnings") or {}).get("current_week_event")
            if event and odds_e:
                note = " · 표본 적음" if odds_e["low_confidence"] else ""
                st.markdown(f"실적 주 사례만 ({event['report_date']} 실적 발표): 상승 {odds_e['up'] * 100:.0f}% / "
                            f"하락 {odds_e['down'] * 100:.0f}% (표본 {odds_e['n']}건{note})")
            if explanation is not None:
                show_explanation(explanation)
            show_signals(history)

    if symbol and cases and odds is not None:
        show_scorecard(symbol)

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


@st.cache_data(show_spinner=False)
def ticker_predictions(symbol):
    # Local price files only (no network); cached per ticker so reruns stay fast.
    return prediction_eval.predictions(symbol)


def show_scorecard(symbol):
    with st.container(border=True, key="eq_scorecard"):
        st.subheader("과거 예측 성적")
        try:
            preds = ticker_predictions(symbol)
        except Exception:
            preds = None
        sc = scorecard.ticker_scorecard(preds) if preds is not None and len(preds) else {"n": 0, "enough": False}
        if not sc["enough"]:
            st.markdown(scorecard.too_few_text(sc["n"]))
            return
        left, right = st.columns(2)
        left.metric("공식 적중률", f"{sc['formula_rate'] * 100:.0f}%", f"{sc['formula_hits']}/{sc['n']}주", delta_color="off")
        right.metric(f"기준(항상 '{sc['base_pick']}') 적중률", f"{sc['base_rate'] * 100:.0f}%",
                     f"{sc['base_hits']}/{sc['n']}주", delta_color="off")
        st.markdown("최근 2년, 다음 주에 SPY보다 오를지 내릴지 방향을 맞힌 비율입니다. " + scorecard.summary_text(sc))
        with st.expander("최근 예측과 실제 결과"):
            st.dataframe(scorecard.recent_table(preds), hide_index=True)


SIGNAL_MAIN = (("search", "급증"), ("news", "긍정"), ("news", "부정"))


def signal_line(kind, group, stat):
    label = (signal_split.SEARCH_LABELS if kind == "search" else signal_split.NEWS_LABELS)[group]
    if stat is None:
        return f"{label}: 해당 사례 없음"
    note = " · 참고용" if stat["low_confidence"] else ""
    return f"{label}: 상승 {stat['up'] * 100:.0f}% ({stat['n']}건{note})"


def show_signals(history):
    try:
        signals = signal_split.analyze(history)
    except Exception:
        return  # stored files are optional extras; never break the search result
    if signals is None:
        return
    now = signals["current"]
    lines = [(k, g) for k, g in SIGNAL_MAIN]
    for kind, group in (("search", now["search"]), ("news", now["news"])):
        if (kind, group) not in lines and signals[kind].get(group) is not None:
            lines.append((kind, group))
    rows = "".join(
        f'<div class="eq-sig-row{" on" if now[k] == g else ""}">{html.escape(signal_line(k, g, signals[k][g]))}</div>'
        for k, g in lines)
    st.markdown(f'<div class="eq-sig"><div class="eq-sig-title">검색량·뉴스로 나눠 본 과거 사례</div>{rows}</div>',
                unsafe_allow_html=True)
    with st.expander("검색량·뉴스 구분별 전체 보기"):
        table = []
        for kind, title, groups in (("search", "검색량", signal_split.SEARCH_GROUPS),
                                    ("news", "뉴스 성격", signal_split.NEWS_GROUPS)):
            for group in groups:
                stat = signals[kind][group]
                table.append({"구분": title, "그룹": group, "상승 비율": f"{stat['up'] * 100:.0f}%" if stat else "-",
                              "사례 수": stat["n"] if stat else 0,
                              "비고": " · ".join(x for x in ("참고용" if stat and stat["low_confidence"] else "",
                                                         "이번 주 해당" if now[kind] == group else "") if x)})
        st.dataframe(pd.DataFrame(table), hide_index=True)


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
        with st.expander("분류·확률 산출 방식"):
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
        source = re.sub(r"([\\\[\]_*<>`$])", r"\\\1", item.source)
        event = re.sub(r"([\\\[\]_*<>`$])", r"\\\1", item.text)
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
        st.warning(message)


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
