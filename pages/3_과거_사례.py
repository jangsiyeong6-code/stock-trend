"""뉴스로 분류된 검색량 급증 사례의 다음 주 성과를 비교한다."""
from datetime import date

import pandas as pd
import streamlit as st

from analysis import DATA_DIR, TICKERS, analyze, final_sessions, load_news_returns, load_prices, load_returns_snapshot_date

WEEK = '급증한 주(일요일 시작)'
KEY = ['종목', WEEK]


@st.cache_data(ttl=3600, show_spinner=False)
def historical_returns(start, tickers):
    prices = load_prices(start, tickers=tickers)
    frames = []
    for ticker in tickers:
        weeks = analyze(ticker, prices)
        events = weeks.loc[weeks['spike'], ['start_session', 'end_session', 'stock_ret', 'spy_ret', 'excess', 'beat_spy']].copy()
        frames.append(events.rename_axis(WEEK).reset_index().assign(종목=ticker))
    return pd.concat(frames, ignore_index=True), pd.Timestamp.now(tz="UTC")


st.title('같은 이유로 검색량이 급증했던 주')
st.write('급증 이유를 고르면 당시 종목의 다음 주 수익률을 같은 기간의 SPY와 비교합니다.')
sample = st.selectbox('표본', ['기존 30종목', 'v3·v4 추가 표본'])
extra = sample == 'v3·v4 추가 표본'
if extra:
    news = load_news_returns().rename(columns={'다음주_초과수익률': 'excess', '뉴스 성격/요약': '그 주의 뉴스 요약'})
    sessions = final_sessions(news[WEEK].min(), news[WEEK].max() + pd.Timedelta(days=13))
    dates = sessions.index.to_series().set_axis(sessions.index.to_period('W-SAT').start_time)
    news['start_session'] = news[WEEK].map(dates)
    news['end_session'] = (news[WEEK] + pd.Timedelta(weeks=1)).map(dates)
    news['beat_spy'] = news['excess'].gt(0).astype('boolean').where(news['excess'].notna())
    tickers = sorted(news['종목'].unique())
    st.caption(f'보관된 v3·v4 뉴스 분류와 사전 계산 수익률입니다. 주가 조회 기준일(UTC) {load_returns_snapshot_date()}.')
else:
    news = pd.read_csv(DATA_DIR / 'news_classification.csv', encoding='utf-8-sig')
    news[WEEK] = pd.to_datetime(news[WEEK], errors='raise')
    tickers = tuple(t for t in TICKERS if t in set(news['종목']))
    st.caption('보관된 뉴스 분류와 검색량을 사용합니다. 뉴스 분류일은 기록에 없으며 각 행에 원문 게시 정보가 있습니다.')
news = news[news['종목'].isin(tickers)].dropna(subset=KEY + ['분류']).drop_duplicates()
if news.duplicated(KEY).any():
    st.error('같은 종목과 주에 뉴스 분류가 여러 개 있습니다. 자료를 확인해 주세요.')
    st.stop()
if news.empty:
    st.info('분류된 급증 사례가 없습니다.')
    st.stop()
reason = st.selectbox('급증 이유', sorted(news['분류'].unique()))
name = st.selectbox('종목 범위', ['전체 종목', *tickers])
cutoff = st.date_input('비교 기준일', value=date.today(), max_value=date.today())
selected = news.loc[news['분류'].eq(reason)].copy()
if name != '전체 종목':
    selected = selected[selected['종목'].eq(name)]
if not extra:
    try:
        start = (news[WEEK].min() - pd.Timedelta(weeks=10)).date().isoformat()
        with st.spinner('과거 주가를 확인하고 있습니다.'):
            returns, price_checked = historical_returns(start, tickers)
    except Exception as exc:
        st.error(f'주가 또는 검색량 자료를 읽지 못했습니다. {exc}')
        st.stop()
    st.caption(f"Yahoo Finance 수정 종가 조회 시각(UTC) {price_checked:%Y-%m-%d %H:%M}")
    selected = selected.merge(returns, on=KEY, how='left', validate='one_to_one')
matched = selected[selected['end_session'] < pd.Timestamp(cutoff)]
cases = matched.dropna(subset=['beat_spy']).copy()
n = len(cases)
st.caption(f'{cutoff:%Y-%m-%d} 전에 종료 거래일이 있는 분류 사례 {len(matched)}건 중 가격 자료가 확인된 {n}건을 집계했습니다. 한 종목의 한 주를 한 사례로 셉니다.')
if not n:
    st.info('비교에 사용할 수 있는 수익률이 없습니다.')
    st.stop()
hits = int(cases['beat_spy'].sum())
st.subheader(f'과거 {n}건 중 다음 주에 SPY를 웃돈 사례는 {hits}건 ({hits/n:.0%})')
if n < 20:
    st.warning('표본 부족 · 20건 미만이므로 참고만 하세요.')
st.caption('수익률은 급증한 주 마지막 거래일 종가부터 다음 주 마지막 거래일 종가까지 계산합니다. 종목이 하락해도 SPY보다 덜 하락하면 초과 성과로 집계합니다.')
display_returns = [('excess', '차이(%p)')]
if not extra:
    display_returns = [('stock_ret', '종목 수익률(%)'), ('spy_ret', 'SPY 수익률(%)'), *display_returns]
for col, label in display_returns:
    cases[label] = (cases[col] * 100).round(2)
cases = cases.sort_values(WEEK, ascending=False)
for column in [WEEK, 'start_session', 'end_session']:
    cases[column] = cases[column].dt.date
cases = cases.rename(columns={'start_session': '비교 시작일', 'end_session': '비교 종료일'})
st.dataframe(cases[KEY + ['분류', '확신도', '비교 시작일', '비교 종료일'] +
                   [label for _, label in display_returns] + ['그 주의 뉴스 요약']], hide_index=True)
st.caption('뉴스 분류는 사후 정리된 자료입니다. 같은 주에 여러 종목이 함께 움직일 수 있으며, 각 사례가 독립적인 관측이라고 가정하지 않습니다.')
