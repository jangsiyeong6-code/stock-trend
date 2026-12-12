"""Shared CSS for the app. Theme colours and the font live in .streamlit/config.toml.

The rules here only add what the theme cannot: card spacing and the
price/odds blocks of the search result. Colours derive from `currentColor` so the same
rules read in the light and dark themes.
"""

import streamlit as st

# Korean market convention: red for up, blue for down. Mid tones that read on both themes.
UP = "#e0505c"
DOWN = "#4683d6"

FONT_CSS = "https://cdn.jsdelivr.net/gh/orioncactus/pretendard@v1.3.9/dist/web/static/pretendard-dynamic-subset.css"

BASE_CSS = f"""
<style>
@import url("{FONT_CSS}");
:root {{ --up: {UP}; --down: {DOWN}; --muted-border: color-mix(in srgb, currentColor 14%, transparent); }}
[data-testid="stExpander"] details {{ border-color: var(--muted-border); }}
[data-testid="stExpander"] summary p {{ font-size: 0.92rem; }}
.up {{ color: var(--up); }}
.down {{ color: var(--down); }}
</style>
"""

SEARCH_CSS = """
<style>
[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 920px; padding-top: 3rem; padding-bottom: 4rem; }
[data-testid="stLayoutWrapper"]:has(> .st-key-stock_search) { max-width: min(100%, 34rem); margin-inline: auto; }
[data-testid="stMain"]:not(:has(.st-key-stock_search_results)) .st-key-stock_search {
    padding-top: max(0px, calc(50dvh - 12rem));
}
.st-key-stock_search_results { gap: 1.1rem; margin-top: 0.75rem; }
.st-key-stock_search_results [data-testid="stVerticalBlock"] { gap: 0.75rem; }
.st-key-stock_search_results h3 { padding: 0 0 0.25rem; }
/* Break Korean text between words, not inside them. */
.st-key-stock_search_results :is(p, li, .eq-sum) { word-break: keep-all; overflow-wrap: anywhere; }
/* Markdown containers pull the next element up by 1rem; custom HTML blocks need that space back. */
[data-testid="stMarkdownContainer"]:has(> :is(.eq-head, .eq-sum, .eq-odds, .eq-drops, .eq-sig, .eq-why)) { margin-bottom: 0; }

/* Header: name and badges on the left, latest close on the right; stacks on phones. */
.eq-head { display: flex; flex-wrap: wrap; align-items: flex-end; justify-content: space-between;
           gap: 0.75rem 1.5rem; padding: 0.25rem 0 0.25rem; }
.eq-head .name { font-size: 1.6rem; font-weight: 700; line-height: 1.25; margin: 0; overflow-wrap: anywhere; }
.eq-head .name .sym { font-weight: 600; opacity: 0.55; margin-left: 0.35rem; font-size: 1.15rem; }
.eq-badges { display: flex; flex-wrap: wrap; gap: 0.35rem; margin-top: 0.45rem; }
.eq-badge { font-size: 0.75rem; padding: 0.12rem 0.55rem; border-radius: 999px;
            border: 1px solid var(--muted-border); white-space: nowrap; }
.eq-badge.warn { border-color: #d9a13a; color: #d9a13a; }
.eq-price { text-align: right; }
.eq-price .close { font-size: 1.9rem; font-weight: 700; line-height: 1.1; font-variant-numeric: tabular-nums; }
.eq-price .chg { font-size: 0.95rem; font-weight: 600; font-variant-numeric: tabular-nums; }

/* 상황 요약: label column + text, one line per topic. */
.eq-sum { display: grid; grid-template-columns: 5.5rem 1fr; gap: 0.45rem 0.9rem; font-size: 0.93rem; line-height: 1.55; }
.eq-sum .k { font-weight: 600; opacity: 0.7; }

/* 상승/하락 확률 */
.eq-odds { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; }
.eq-odd { border: 1px solid var(--muted-border); border-radius: 0.6rem; padding: 0.7rem 1rem; }
.eq-odd .lbl { font-size: 0.82rem; opacity: 0.7; }
.eq-odd .num { font-size: 2.2rem; font-weight: 700; line-height: 1.15; font-variant-numeric: tabular-nums; }
.eq-odd.up .num { color: var(--up); }
.eq-odd.down .num { color: var(--down); }
/* 크게 떨어질 확률: 2x2 카드. 설명 글은 흐리게 하지 않는다. */
.eq-drops { display: grid; grid-template-columns: 1fr 1fr; gap: 0.75rem; }
.eq-drop { border: 1px solid var(--muted-border); border-radius: 0.6rem; padding: 0.7rem 1rem; }
.eq-drop .lbl { font-size: 0.9rem; font-weight: 600; }
.eq-drop .num { font-size: 2.2rem; font-weight: 700; line-height: 1.2; font-variant-numeric: tabular-nums; color: var(--down); }
.eq-drop .sub { font-size: 0.9rem; }
/* 검색량·뉴스로 나눈 사례: compact lines under the odds; the line matching this week is highlighted. */
.eq-sig { margin-top: 0.6rem; font-size: 0.88rem; line-height: 1.5; }
.eq-sig-title { font-weight: 600; opacity: 0.7; font-size: 0.82rem; margin-bottom: 0.15rem; }
.eq-sig-row { padding: 0.1rem 0 0.1rem 0.6rem; border-left: 2px solid transparent; font-variant-numeric: tabular-nums; }
.eq-sig-row.on { border-left-color: var(--up); font-weight: 600; background: color-mix(in srgb, currentColor 6%, transparent); }

/* 뉴스·과거 비슷한 일·지금과의 관계: label column + text under the odds. */
.eq-why { margin-top: 0.7rem; display: grid; grid-template-columns: 6.2rem 1fr; gap: 0.35rem 0.8rem; font-size: 0.88rem;
          line-height: 1.5; border-top: 1px solid var(--muted-border); padding-top: 0.6rem; }
.eq-why .k { font-weight: 600; opacity: 0.7; font-size: 0.82rem; }
.eq-why .tag { font-size: 0.72rem; padding: 0.05rem 0.4rem; border-radius: 999px; border: 1px solid #d9a13a; color: #d9a13a;
               margin-left: 0.35rem; white-space: nowrap; }

@media (max-width: 640px) {
    .eq-why { grid-template-columns: 1fr; gap: 0.05rem; }
    .eq-why .v { margin-bottom: 0.4rem; }
    [data-testid="stMainBlockContainer"] { padding-top: 2.5rem; padding-inline: 1rem; }
    .eq-head { align-items: flex-start; }
    .eq-price { text-align: left; }
    .eq-sum { grid-template-columns: 1fr; gap: 0.1rem; }
    .eq-sum .v { margin-bottom: 0.45rem; }
    .eq-odd .num { font-size: 1.8rem; }
    .eq-drops { grid-template-columns: 1fr; }
    .eq-drop .num { font-size: 1.8rem; }
}
</style>
"""


def apply_base():
    st.html(BASE_CSS)


def apply_search():
    st.html(SEARCH_CSS)
