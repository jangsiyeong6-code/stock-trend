"""뉴스로 분류된 검색량 급증 사례의 다음 주 성과를 비교한다."""
from datetime import date

import pandas as pd
import streamlit as st

from analysis import DATA_DIR, TICKERS, analyze, load_prices

WEEK = '급증한 주(일요일 시작)'
KEY = ['종목', WEEK]


@st.cache_data(ttl=3600, show_spinner=False)
def historical_returns(start, tickers):
    prices = load_prices(start)
    frames = []
    for ticker in tickers:
        weeks = analyze(ticker, prices)
        events = weeks.loc[weeks['spike'], ['stock_ret', 'spy_ret', 'excess']].copy()
        frames.append(events.rename_axis(WEEK).reset_index().assign(종목=ticker))
    return pd.concat(frames, ignore_index=True)


st.title('같은 이유로 검색량이 급증했던 주')
st.write('급증 이유를 고르면 당시 종목의 다음 주 수익률을 같은 기간의 SPY와 비교합니다.')
news = pd.read_csv(DATA_DIR / 'news_classification.csv', encoding='utf-8-sig')
news[WEEK] = pd.to_datetime(news[WEEK], errors='raise')
news = news.dropna(subset=KEY + ['분류']).drop_duplicates()
if news.duplicated(KEY).any():
    st.error('같은 종목과 주에 뉴스 분류가 여러 개 있습니다. 자료를 확인해 주세요.')
    st.stop()
tickers = tuple(t for t in TICKERS if t in set(news['종목']))
news = news[news['종목'].isin(tickers)]
if news.empty:
    st.info('분류된 급증 사례가 없습니다.')
    st.stop()
reason = st.selectbox('급증 이유', sorted(news['분류'].unique()))
name = st.selectbox('종목 범위', ['전체 종목', *tickers])
cutoff = st.date_input('비교 기준일', value=date.today(), max_value=date.today())
selected = news.loc[news['분류'].eq(reason)].copy()
if name != '전체 종목':
    selected = selected[selected['종목'].eq(name)]
# 일요일 기준 14일이 지나면 다음 주가 끝나 있다.
selected = selected[selected[WEEK] + pd.Timedelta(days=14) <= pd.Timestamp(cutoff)]
if selected.empty:
    st.info('이 조건에서 다음 주까지 끝난 과거 사례가 없습니다.')
    st.stop()
try:
    start = (news[WEEK].min() - pd.Timedelta(weeks=10)).date().isoformat()
    with st.spinner('과거 주가를 확인하고 있습니다.'):
        returns = historical_returns(start, tickers)
except Exception as exc:
    st.error(f'주가 또는 검색량 자료를 읽지 못했습니다. {exc}')
    st.stop()
matched = selected.merge(returns, on=KEY, how='left', validate='one_to_one')
cases = matched.dropna(subset=['stock_ret', 'spy_ret', 'excess']).copy()
n = len(cases)
st.caption(f'분류 자료 {len(selected)}건 중 급증 기준과 가격 자료가 모두 확인된 {n}건을 집계했습니다. 한 종목의 한 주를 한 사례로 셉니다.')
if not n:
    st.info('비교에 사용할 수 있는 수익률이 없습니다.')
    st.stop()
hits = int((cases['excess'] > 0).sum())
st.subheader(f'과거 {n}건 중 다음 주에 SPY를 웃돈 사례는 {hits}건 ({hits/n:.0%})')
if n < 20:
    st.warning('표본 부족 · 20건 미만이므로 참고만 하세요.')
st.caption('수익률은 다음 주 첫 거래일 시가부터 마지막 거래일 종가까지 계산합니다. 종목이 하락해도 SPY보다 덜 하락하면 초과 성과로 집계합니다. 과거 관측 비율은 미래 상승 확률을 뜻하지 않습니다.')
for col, label in [('stock_ret', '종목 수익률(%)'), ('spy_ret', 'SPY 수익률(%)'), ('excess', '차이(%p)')]:
    cases[label] = (cases[col] * 100).round(2)
cases = cases.sort_values(WEEK, ascending=False)
cases[WEEK] = cases[WEEK].dt.date
st.dataframe(cases[KEY + ['분류', '뉴스 성격', '확신도', '종목 수익률(%)', 'SPY 수익률(%)', '차이(%p)', '그 주의 뉴스 요약']], hide_index=True)
st.caption('뉴스 분류는 사후 정리된 자료입니다. 같은 주에 여러 종목이 함께 움직일 수 있으며, 각 사례가 독립적인 관측이라고 가정하지 않습니다.')
