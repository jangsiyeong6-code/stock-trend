"""
검색량 급증 분석 로직.

급증 기준:
  - 이번 주 검색량 >= 직전 N주 평균 x 배수  (기본: 8주, 2배)
  - 직전 N주 평균이 최소값(기본 5) 미만이면 급증에서 제외
  - 급증이 여러 주 연속이면 첫 주만 센다
수익률 기준:
  - 급증한 주의 "다음 주" 첫 거래일 시가에 사서, 그 주 마지막 거래일 종가에 판다
  - 초과 수익률 = 종목 수익률 - SPY 수익률
급증 전 흐름 (급증한 주 "앞의 주" 기준, 급증한 주 자체는 포함하지 않음):
  - 직전 1주 수익률: 앞 주 마지막 종가 / 그보다 1주 전 마지막 종가 - 1
  - 직전 4주 수익률: 앞 주 마지막 종가 / 그보다 4주 전 마지막 종가 - 1
  - 직전 1주 거래량 변화율: 앞 주 하루 평균 거래량 / 그 앞 4주 하루 평균 거래량 - 1
"""

from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).parent / "data"
TICKERS = ["AMD", "NVDA", "TSLA"] + ["AAPL","MSFT","AMZN","GOOGL","ADBE","CRM","ORCL","IBM","INTC","QCOM","TXN","AVGO","AMAT","LRCX","KLAC","MU","NFLX","DIS","JPM","BAC","V","MA","WMT","COST","HD","CAT","XOM"]
MARKET = "SPY"

# 직전 4주 수익률로 나누는 그룹
TREND_DOWN = "하락 후 관심 증가"
TREND_FLAT = "가격 변화 작음"
TREND_UP = "상승 후 관심 증가"
TREND_GROUPS = [TREND_DOWN, TREND_FLAT, TREND_UP]
TREND_THRESHOLD = 0.08  # 기본 ±8% (화면 슬라이더로 바꿀 수 있음)


def load_trends(ticker):
    """data/<ticker>.csv 를 읽어서 '주 시작일(일요일) -> 검색량' 표로 만든다."""
    # 맨 위 2줄(카테고리 줄, 빈 줄)은 설명이라 건너뛴다.
    if (DATA_DIR / f"{ticker}.csv").exists():
        df = pd.read_csv(DATA_DIR / f"{ticker}.csv", skiprows=2, encoding="utf-8-sig")
    else:
        df = pd.read_csv(DATA_DIR.parent / "ata" / "weekly_us_stock_search.csv", encoding="utf-8-sig")[ ["week", ticker] ]
    df.columns = ["week", "search"]
    df["week"] = pd.to_datetime(df["week"])
    # 구글 트렌드는 아주 작은 값을 "<1" 로 적는다 -> 0으로 바꾼다.
    df["search"] = pd.to_numeric(df["search"].astype(str).replace("<1", "0"))

    # 아직 끝나지 않은 주(토요일이 오늘 이후)는 값이 불완전하므로 뺀다.
    today = pd.Timestamp.today().normalize()
    df = df[df["week"] + pd.Timedelta(days=6) < today]
    return df.set_index("week")["search"]


def load_prices(start):
    """3종목 + SPY 의 일별 시가/종가/거래량을 야후 파이낸스에서 받아온다 (배당·분할 반영)."""
    tickers = TICKERS + [MARKET]
    # threads=False: 한 종목씩 차례로 받는다 (동시에 받으면 가끔 "database is locked" 오류가 난다)
    prices = yf.download(tickers, start=start, auto_adjust=True, progress=False, threads=False)
    prices = prices[["Open", "Close", "Volume"]]

    missing = [t for t in tickers if prices["Close"][t].dropna().empty]
    if missing:
        raise RuntimeError(f"주가를 받지 못한 종목: {missing}. 잠시 후 다시 실행해 보세요.")
    return prices


def weekly_stats(prices, ticker):
    """주(일~토)별 요약: 첫 시가, 마지막 종가, 거래량 합계, 거래일 수. 인덱스 = 주 시작일(일요일)."""
    daily = pd.DataFrame({
        "open": prices["Open"][ticker],
        "close": prices["Close"][ticker],
        "volume": prices["Volume"][ticker],
    }).dropna()
    week_start = daily.index.to_period("W-SAT").start_time
    return daily.groupby(week_start).agg(
        open=("open", "first"),
        close=("close", "last"),
        volume=("volume", "sum"),
        days=("close", "count"),
    )


def trend_group(ret_4w, threshold=TREND_THRESHOLD):
    """직전 4주 수익률 -> 그룹 이름. threshold=0.08 이면 -8% 미만 / ±8% / +8% 초과."""
    if pd.isna(ret_4w):
        return None
    if ret_4w < -threshold:
        return TREND_DOWN
    if ret_4w > threshold:
        return TREND_UP
    return TREND_FLAT


def analyze(ticker, prices, window=8, multiplier=2.0, min_baseline=5,
            trend_threshold=TREND_THRESHOLD):
    """종목 하나에 대해 주별 표를 만든다. 급증 여부 + 급증 전 흐름 + 다음 주 수익률 포함."""
    search = load_trends(ticker)
    df = pd.DataFrame({"search": search})
    weeks = df.index

    # ---- 급증 판정 ----
    # 직전 N주 평균 (이번 주는 포함하지 않으려고 shift(1))
    df["baseline"] = df["search"].shift(1).rolling(window).mean()
    above = (
        (df["search"] >= df["baseline"] * multiplier)
        & (df["baseline"] >= min_baseline)  # 평소 검색량이 너무 낮으면 제외
        & (df["baseline"] > 0)
    )
    # 연속 급증이면 첫 주만 True
    df["spike"] = above & ~above.shift(1, fill_value=False)
    # 급증이 이어지는 2주차 이후 (평범한 주 비교에서도 뺀다)
    df["spike_continued"] = above & ~df["spike"]

    stock = weekly_stats(prices, ticker)
    spy = weekly_stats(prices, MARKET)

    def at(table, column, weeks_offset):
        """각 주 기준으로 weeks_offset 주 떨어진 주의 값을 가져온다 (예: -1 = 앞의 주)."""
        target = weeks + pd.Timedelta(weeks=weeks_offset)
        return table[column].reindex(target).to_numpy()

    # ---- 급증 전 흐름 (급증한 주 '앞의 주' 기준) ----
    close_prev = at(stock, "close", -1)
    df["prev_1w_ret"] = close_prev / at(stock, "close", -2) - 1
    df["prev_4w_ret"] = close_prev / at(stock, "close", -5) - 1

    prev_avg_volume = at(stock, "volume", -1) / at(stock, "days", -1)
    vol_4w = sum(at(stock, "volume", -k) for k in range(2, 6))
    days_4w = sum(at(stock, "days", -k) for k in range(2, 6))
    df["prev_1w_vol_change"] = prev_avg_volume / (vol_4w / days_4w) - 1

    df["trend_group"] = df["prev_4w_ret"].map(lambda r: trend_group(r, trend_threshold))

    # ---- 다음 주 수익률: 첫 거래일 시가 -> 마지막 거래일 종가 ----
    df["stock_ret"] = at(stock, "close", 1) / at(stock, "open", 1) - 1
    df["spy_ret"] = at(spy, "close", 1) / at(spy, "open", 1) - 1
    df["excess"] = df["stock_ret"] - df["spy_ret"]

    # 다음 주가 아직 다 끝나지 않았으면 수익률을 비운다.
    today = pd.Timestamp.today().normalize()
    unfinished = weeks + pd.Timedelta(days=13) >= today
    df.loc[unfinished, ["stock_ret", "spy_ret", "excess"]] = np.nan
    return df


def summarize(df):
    """급증한 주 vs 평범한 주 의 다음 주 성과를 요약한다."""
    usable = df.dropna(subset=["excess", "baseline"])
    groups = {
        "급증한 주": usable[usable["spike"]],
        "평범한 주": usable[~usable["spike"] & ~usable["spike_continued"]],
    }
    rows = []
    for name, g in groups.items():
        rows.append({
            "구분": name,
            "횟수": len(g),
            "평균 초과수익률(%)": g["excess"].mean() * 100,
            "SPY보다 더 오른 비율(%)": (g["excess"] > 0).mean() * 100 if len(g) else np.nan,
        })
    return pd.DataFrame(rows)


def summarize_by_trend(results):
    """급증한 주를 '급증 전 4주 흐름' 그룹으로 나눠 종목별 + 3종목 합산으로 요약한다.

    results: {종목: analyze() 결과}
    """
    spikes = {
        t: df[df["spike"]].dropna(subset=["excess", "trend_group"])
        for t, df in results.items()
    }
    spikes["3종목 합산"] = pd.concat(spikes.values())

    rows = []
    for name, s in spikes.items():
        for group in TREND_GROUPS:
            g = s[s["trend_group"] == group]
            rows.append({
                "종목": name,
                "급증 전 4주 흐름": group,
                "횟수": len(g),
                "다음 주 평균 초과수익률(%)": g["excess"].mean() * 100 if len(g) else np.nan,
            })
    return pd.DataFrame(rows)
