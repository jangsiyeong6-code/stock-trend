"""
검색량 급증 분석 로직.

급증 기준:
  - 이번 주 검색량 >= 직전 N주 평균 x 배수  (기본: 8주, 2배)
  - 직전 N주 평균이 최소값(기본 5) 미만이면 급증에서 제외
  - 급증이 여러 주 연속이면 첫 주만 센다
수익률 기준:
  - 급증한 주 마지막 거래일 종가부터 다음 주 마지막 거래일 종가까지 비교한다
  - 초과 수익률 = 종목 수익률 - SPY 수익률
급증 전 흐름 (급증한 주 "앞의 주" 기준, 급증한 주 자체는 포함하지 않음):
  - 직전 1주 수익률: 앞 주 마지막 종가 / 그보다 1주 전 마지막 종가 - 1
  - 직전 4주 수익률: 앞 주 마지막 종가 / 그보다 4주 전 마지막 종가 - 1
  - 직전 1주 거래량 변화율: 앞 주 하루 평균 거래량 / 그 앞 4주 하루 평균 거래량 - 1
"""

from functools import lru_cache
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd
import yfinance as yf

DATA_DIR = Path(__file__).parent / "data"
ORIGINAL_TICKERS = ["AMD", "NVDA", "TSLA"]
# 새 27종목: data/weekly_us_stock_search.csv 에 한 열씩 들어 있다 (출처는 data/DATA_LOG.md)
NEW_TICKERS = [
    "AAPL", "MSFT", "AMZN", "GOOGL", "ADBE", "CRM", "ORCL", "IBM", "INTC",
    "QCOM", "TXN", "AVGO", "AMAT", "LRCX", "KLAC", "MU", "NFLX", "DIS",
    "JPM", "BAC", "V", "MA", "WMT", "COST", "HD", "CAT", "XOM",
]
TICKERS = ORIGINAL_TICKERS + NEW_TICKERS
WIDE_TRENDS_FILE = DATA_DIR / "weekly_us_stock_search.csv"
ALL_TICKERS_LABEL = "전체 종목 합산"
MARKET = "SPY"
ARCHIVED_TRENDS_NOTE = "보관 검색량 · 기존 30종목은 2026-11-22 시작 주까지 기록되어 있습니다. 전체 다운로드일은 기록에 없습니다."
ARCHIVED_EXTRA_NOTE = (
    "보관 검색량 · v3는 2026-12-07에 다운로드했습니다. v4의 정확한 다운로드일은 기록에 없습니다. "
    "두 표본 모두 2026-11-29 시작 주까지 완료된 자료를 사용합니다."
)
ARCHIVED_EXTRA_LAST_WEEK = pd.Timestamp("2026-11-29")

# 직전 4주 수익률로 나누는 그룹
TREND_DOWN = "하락 후 관심 증가"
TREND_FLAT = "가격 변화 작음"
TREND_UP = "상승 후 관심 증가"
TREND_GROUPS = [TREND_DOWN, TREND_FLAT, TREND_UP]
TREND_THRESHOLD = 0.08  # 기본 ±8% (화면 슬라이더로 바꿀 수 있음)


def load_trends(ticker):
    """검색량을 읽어서 '주 시작일(일요일) -> 검색량' 표로 만든다.

    data/<ticker>.csv 가 있으면 그 파일을, 없으면 data/weekly_us_stock_search.csv 의
    <ticker> 열을 읽는다.
    """
    own_file = DATA_DIR / f"{ticker}.csv"
    if own_file.exists():
        # 맨 위 2줄(카테고리 줄, 빈 줄)은 설명이라 건너뛴다.
        df = pd.read_csv(own_file, skiprows=2, encoding="utf-8-sig")
        df.columns = ["week", "search"]
    else:
        wide = pd.read_csv(WIDE_TRENDS_FILE, encoding="utf-8-sig")
        if ticker not in wide.columns:
            raise KeyError(f"{ticker} 검색량이 {own_file.name} 에도 {WIDE_TRENDS_FILE.name} 에도 없습니다.")
        df = wide[["week", ticker]].rename(columns={ticker: "search"})
    df["week"] = pd.to_datetime(df["week"])
    # 구글 트렌드는 아주 작은 값을 "<1" 로 적는다 -> 0으로 바꾼다.
    df["search"] = pd.to_numeric(df["search"].astype(str).replace("<1", "0"))

    # 아직 끝나지 않은 주(토요일이 오늘 이후)는 값이 불완전하므로 뺀다.
    today = pd.Timestamp.today().normalize()
    df = df[df["week"] + pd.Timedelta(days=6) < today]
    return df.set_index("week")["search"]


def load_prices(start, tickers=None, end=None):
    """Download adjusted daily prices and keep missing tickers as empty columns."""
    symbols = list(dict.fromkeys([*(TICKERS if tickers is None else tickers), MARKET]))
    prices = yf.download(
        symbols, start=start, end=end, auto_adjust=True, progress=False, threads=False,
        multi_level_index=True,
    )
    columns = pd.MultiIndex.from_product([["Open", "Close", "Volume"], symbols])
    return prices.reindex(columns=columns)


PRICE_CACHE_DIR = Path(__file__).parent / ".cache" / "prices"
PRICE_CACHE_TTL = 12 * 3600


def load_prices_cached(start, tickers=None, end=None, *, ttl=PRICE_CACHE_TTL, loader=None, now=None):
    """자료 페이지용: load_prices 결과를 디스크에 12시간 저장해 앱을 다시 켜도 첫 화면이 느리지 않게 한다.
    새로 받기에 실패하면(인터넷 끊김 등) 오래된 저장본이라도 보여 준다. 연구·장부 계산은 이 함수를 쓰지 않는다."""
    import hashlib
    import pickle
    import time
    loader = loader or load_prices
    symbols = list(dict.fromkeys([*(TICKERS if tickers is None else tickers), MARKET]))
    key = hashlib.sha1(repr((symbols, str(start), str(end))).encode()).hexdigest()[:16]
    path = PRICE_CACHE_DIR / f"{key}.pkl"
    clock = now if now is not None else time.time()
    stale = None
    if path.exists():
        try:
            stale = pickle.loads(path.read_bytes())
            if clock - path.stat().st_mtime < ttl:
                return stale
        except Exception:  # noqa: BLE001  깨진 저장본은 무시하고 새로 받는다
            stale = None
    try:
        fresh = loader(start, tickers, end)
        if fresh is None or fresh.empty:
            raise ValueError("empty price download")
    except Exception:
        if stale is not None:
            return stale
        raise
    try:
        PRICE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(fresh))
    except OSError:
        pass
    return fresh


CALENDAR_SPAN = (pd.Timestamp("2005-01-03"), pd.Timestamp("2035-12-31"))


@lru_cache(maxsize=1)
def _closes():
    """Scheduled NYSE closes over a wide span, built once (building an exchange calendar costs ~0.3s)."""
    return xcals.get_calendar("XNYS", start=CALENDAR_SPAN[0], end=CALENDAR_SPAN[1]).schedule["close"]


@lru_cache(maxsize=256)
def final_sessions(start, end):
    """Return the final scheduled NYSE close for each Sunday-start week."""
    if CALENDAR_SPAN[0] <= pd.Timestamp(start) and pd.Timestamp(end) <= CALENDAR_SPAN[1]:
        closes = _closes().loc[start:end]
    else:
        closes = xcals.get_calendar("XNYS", start=start, end=end).schedule.loc[start:end, "close"]
    return closes.groupby(closes.index.to_period("W-SAT").start_time).tail(1)


def next_week_performance(weeks, prices, ticker, *, as_of=None):
    """Compare adjusted closes on the same two scheduled sessions for both symbols."""
    weeks = pd.DatetimeIndex(weeks)
    if weeks.empty:
        return pd.DataFrame(index=weeks, columns=[
            "start_session", "end_session", "stock_ret", "spy_ret", "excess", "beat_spy", "unavailable_reason",
        ])
    next_weeks = weeks + pd.Timedelta(weeks=1)
    sessions = final_sessions(weeks.min(), next_weeks.max() + pd.Timedelta(days=6))
    session_by_week = sessions.set_axis(sessions.index.to_period("W-SAT").start_time)
    dates_by_week = sessions.index.to_series().set_axis(session_by_week.index)
    start_dates = dates_by_week.reindex(weeks)
    end_dates = dates_by_week.reindex(next_weeks).set_axis(weeks)
    as_of = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    finished = session_by_week.reindex(next_weeks).set_axis(weeks).le(as_of)

    closes = prices["Close"].reindex(columns=list(dict.fromkeys([ticker, MARKET])))
    closes = closes.set_axis(pd.DatetimeIndex(closes.index).tz_localize(None))
    closes = closes.where(np.isfinite(closes) & closes.gt(0))
    start = closes.reindex(start_dates).set_axis(weeks)
    end = closes.reindex(end_dates).set_axis(weeks)
    returns = (end / start - 1).where(finished, axis=0)
    result = pd.DataFrame({
        "start_session": start_dates,
        "end_session": end_dates,
        "stock_ret": returns[ticker],
        "spy_ret": returns[MARKET],
    }, index=weeks)
    result["excess"] = result["stock_ret"] - result["spy_ret"]
    result["beat_spy"] = result["excess"].gt(0).astype("boolean").where(result["excess"].notna())
    reason = pd.Series("", index=weeks, dtype="string")
    reason.loc[finished & returns[ticker].isna()] = "종목 종가 없음"
    reason.loc[finished & returns[MARKET].isna()] = "SPY 종가 없음"
    reason.loc[finished & returns[ticker].isna() & returns[MARKET].isna()] = "종목·SPY 종가 없음"
    reason.loc[~finished] = "다음 주가 아직 안 끝남"
    result["unavailable_reason"] = reason
    return result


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


def detect_spikes(search, window=8, multiplier=2.0, min_baseline=5):
    """검색량만으로 급증을 찾는다 (주가는 쓰지 않는다).

    반환 열: search, baseline(직전 N주 평균), spike(급증 첫 주), spike_continued(연속 급증 2주차 이후)
    """
    df = pd.DataFrame({"search": search})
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
    return df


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
    df = detect_spikes(load_trends(ticker), window, multiplier, min_baseline)
    weeks = df.index

    stock = weekly_stats(prices, ticker)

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

    return df.join(next_week_performance(weeks, prices, ticker))


def summarize(df):
    """급증한 주 vs 평범한 주 의 다음 주 성과를 요약한다."""
    usable = df.dropna(subset=["baseline"])
    groups = {
        "급증한 주": usable[usable["spike"]],
        "평범한 주": usable[~usable["spike"] & ~usable["spike_continued"]],
    }
    rows = []
    for name, g in groups.items():
        comparable = g["beat_spy"].count()
        rows.append({
            "구분": name,
            "횟수": len(g),
            "비교 가능 건수": comparable,
            "평균 초과수익률(%)": g["excess"].mean() * 100,
            "SPY보다 더 오른 비율(%)": g["beat_spy"].mean() * 100 if comparable else np.nan,
        })
    return pd.DataFrame(rows)


def summarize_by_trend(results):
    """급증한 주를 '급증 전 4주 흐름' 그룹으로 나눠 종목별 + 전체 종목 합산으로 요약한다.

    results: {종목: analyze() 결과}
    """
    spikes = {
        t: df[df["spike"]].dropna(subset=["excess", "trend_group"])
        for t, df in results.items()
    }
    spikes[ALL_TICKERS_LABEL] = pd.concat(spikes.values())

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


# ---- 급증 이유(뉴스 분류)별 ----
# 분류는 결과를 보기 전에 확정한 것이므로 여기서 절대 고치지 않는다.
NEWS_FILE = DATA_DIR / "news_classification.csv"
EARNINGS = "실적·매출 전망"
REASON_GROUPS = [EARNINGS, "루머·테마", "계약·투자 확대", "소송·규제·사고", "신제품·기술 발표"]
GROUP_EARNINGS = "실적 주"
GROUP_OTHER = "그 외"
# 분류 파일은 이 기본 급증 기준에서 찾은 급증에 맞춰 만들었다 (슬라이더와 상관없이 고정)
DEFAULT_SPIKE_SETTINGS = dict(window=8, multiplier=2.0, min_baseline=5)
SMALL_SAMPLE = 20  # 이보다 적으면 "참고만" 표시
MIN_COUNT_FOR_MEAN = 3  # 이보다 적으면 평균 대신 "건수 부족"


def load_news_classification():
    """data/news_classification.csv -> 종목, week(일요일 시작, 날짜), 분류."""
    news = pd.read_csv(NEWS_FILE, encoding="utf-8-sig")
    news = news.rename(columns={"급증한 주(일요일 시작)": "week"})
    news["week"] = pd.to_datetime(news["week"])
    return news


def merge_spikes_with_news(results, news):
    """급증 표(종목 + 급증한 주)와 분류 표를 합친다.

    results: {종목: analyze() 결과}
    반환: (합쳐진 표, 급증 표에만 있는 행, 분류 표에만 있는 행)
    """
    spikes = pd.concat(
        [df[df["spike"]].assign(종목=t) for t, df in results.items()]
    ).rename_axis("week").reset_index()[["종목", "week", "excess"]]

    merged = spikes.merge(news, on=["종목", "week"], how="outer", indicator=True)
    only_spikes = merged[merged["_merge"] == "left_only"][["종목", "week"]]
    only_news = merged[merged["_merge"] == "right_only"][["종목", "week", "분류"]]
    both = merged[merged["_merge"] == "both"].drop(columns="_merge")
    both["그룹"] = np.where(both["분류"] == EARNINGS, GROUP_EARNINGS, GROUP_OTHER)
    return both, only_spikes, only_news


def summarize_earnings_vs_other(merged):
    """실적 주 vs 그 외: 건수, 다음 주 초과수익률 평균/중앙값, SPY보다 높았던 비율."""
    usable = merged.dropna(subset=["excess"])
    rows = []
    for name in [GROUP_EARNINGS, GROUP_OTHER]:
        g = usable[usable["그룹"] == name]["excess"]
        rows.append({
            "그룹": name,
            "건수": len(g),
            "평균 초과수익률(%)": g.mean() * 100 if len(g) else np.nan,
            "중앙값 초과수익률(%)": g.median() * 100 if len(g) else np.nan,
            "SPY보다 높았던 비율(%)": (g > 0).mean() * 100 if len(g) else np.nan,
            "참고": "표본이 적어 참고만 하세요" if len(g) < SMALL_SAMPLE else "",
        })
    return pd.DataFrame(rows)


def summarize_by_reason(merged):
    """분류 다섯 개별 건수와 평균. 건수가 3건 미만이면 평균 대신 '건수 부족'."""
    usable = merged.dropna(subset=["excess"])
    rows = []
    for reason in REASON_GROUPS:
        g = usable[usable["분류"] == reason]["excess"]
        mean = f"{g.mean() * 100:.2f}" if len(g) >= MIN_COUNT_FOR_MEAN else "건수 부족"
        rows.append({"분류": reason, "건수": len(g), "평균 초과수익률(%)": mean})
    return pd.DataFrame(rows)


# ---- v3·v4 추가 표본 (화면 연결용, 주가를 새로 받지 않는다) ----
EXTRA_VERSIONS = ["v3", "v4"]
EXTRA_GROUPS = ["대형", "중형", "소형"]
NEWS_RETURNS_FILE = DATA_DIR / "news_returns_v3_v4.csv"
RETURNS_SUMMARY_FILE = Path(__file__).parent / "docs" / "RETURNS_SUMMARY.md"
UNVERIFIED_NOTE = "'미확인'은 '뉴스 없음'이 아니라, 검색했지만 그 주 날짜에 맞는 뉴스를 못 찾았다는 뜻입니다."


def load_extra_tickers():
    """v3·v4 종목표: 종목, 그룹, 차수. 기존 종목(TICKERS)과 겹치는 종목(v4 TXN)은 뺀다."""
    frames = [
        pd.read_csv(DATA_DIR / f"ticker_groups_{v}.csv", index_col=0, encoding="utf-8-sig")
        .rename_axis("종목").reset_index().assign(차수=v)
        for v in EXTRA_VERSIONS
    ]
    table = pd.concat(frames, ignore_index=True)
    table = table[~table["종목"].isin(TICKERS)].drop_duplicates("종목")
    return table[["종목", "그룹", "차수"]].reset_index(drop=True)


def load_extra_trends(ticker, version):
    """v3/v4 검색량 파일에서 한 종목의 주간 검색량. 아직 끝나지 않은 주는 load_trends 처럼 뺀다."""
    wide = pd.read_csv(DATA_DIR / f"weekly_us_stock_search_{version}.csv", index_col=0, encoding="utf-8-sig")
    s = wide[ticker].rename("search")
    s.index = pd.to_datetime(s.index).rename("week")
    today = pd.Timestamp.today().normalize()
    return s[(s.index <= ARCHIVED_EXTRA_LAST_WEEK) & (s.index + pd.Timedelta(days=6) < today)]


def load_news_returns():
    """급증 주 + 뉴스 분류 + 실적주여부 + 다음 주 초과수익률 (종가→종가 기준, returns_v3_v4.py 결과)."""
    df = pd.read_csv(NEWS_RETURNS_FILE, encoding="utf-8-sig")
    df["급증한 주(일요일 시작)"] = pd.to_datetime(df["급증한 주(일요일 시작)"])
    return df


def load_returns_snapshot_date():
    """Return the UTC observation date recorded with the v3/v4 return tables."""
    prefix = "- 주가 조회 기준일 (UTC): "
    lines = RETURNS_SUMMARY_FILE.read_text(encoding="utf-8").splitlines()
    return next((line.removeprefix(prefix) for line in lines if line.startswith(prefix)), "기록 없음")


def load_summary_table(letter):
    """docs/RETURNS_SUMMARY.md 에서 '## <letter>.' 절의 첫 번째 마크다운 표를 DataFrame 으로 읽는다."""
    lines = RETURNS_SUMMARY_FILE.read_text(encoding="utf-8").splitlines()
    start = next(i for i, l in enumerate(lines) if l.startswith(f"## {letter}."))
    rows = []
    for line in lines[start + 1:]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
        elif rows:
            break  # 표가 끝남
    header, body = rows[0], [r for r in rows[2:]]  # rows[1] 은 |---| 줄
    return pd.DataFrame(body, columns=header)
