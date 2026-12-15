"""Streamlit entry point for stock search and the archived analysis pages."""

import streamlit as st

import equity_search_view
import ui_style


def home():
    ui_style.apply_search()
    equity_search_view.render()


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
    st.Page("pages/9_예측_성적.py", title="예측 성적"),
]
ui_style.apply_base()
page = st.navigation([search, *data_pages], position="hidden")
if page != search:
    with st.popover("자료 보기", key=f"data_menu_{page.url_path}"):
        st.page_link(search)
        for entry in data_pages:
            st.page_link(entry)
page.run()
