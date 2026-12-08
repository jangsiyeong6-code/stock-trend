"""Streamlit entry point for stock search and the archived analysis pages."""

import streamlit as st

import official_news_view


def home():
    st.html("""
        <style>
        [data-testid="stApp"], [data-testid="stHeader"] {
            background: #000;
        }
        [data-testid="stHeader"] {
            visibility: hidden;
        }
        [data-testid="stLayoutWrapper"]:has(> .st-key-stock_search) {
            max-width: min(100%, 32.5rem);
            margin-inline: auto;
        }
        [data-testid="stMain"]:not(:has(.st-key-stock_search_results)) .st-key-stock_search {
            padding-top: max(0px, calc(50dvh - 12rem));
        }
        </style>
        """)
    official_news_view.render(home=True)


st.set_page_config(page_title="종목 검색", layout="wide")
search = st.Page(home, title="종목 검색", default=True)
data_pages = [
    st.Page("pages/1_전체_대시보드.py", title="전체 대시보드"),
    st.Page("pages/2_그래프.py", title="그래프"),
    st.Page("pages/3_과거_사례.py", title="과거 사례"),
    st.Page("pages/4_추가_표본.py", title="추가 표본"),
    st.Page("pages/5_v3_v4_표본.py", title="v3·v4 표본"),
    st.Page("pages/6_검색_관심_급증.py", title="검색 관심 급증"),
    st.Page("pages/7_뉴스_글_투자심리.py", title="뉴스·글 투자심리"),
    st.Page("pages/8_갱신_데이터.py", title="갱신 데이터"),
]
page = st.navigation([search, *data_pages], position="hidden")
with st.popover("자료 보기", key=f"data_menu_{page.url_path}"):
    if page != search:
        st.page_link(search)
    for entry in data_pages:
        st.page_link(entry)
page.run()
