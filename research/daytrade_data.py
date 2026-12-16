"""단타 시험용 무료 자료 내려받기 (API 키·계정 없음, 공개 시세만). 받은 자료는 research/cache/daytrade/ (git 제외)에 저장.

  - 미국 일봉: yfinance (SPY 1993~, QQQ 1999~, IWM 2000~, 대형주 바구니)
  - 미국 분중 봉: yfinance 1시간봉 (최대 약 730일), 15분봉 (최대 약 60일)
  - 코인: 바이낸스 공개 시세 (data-api.binance.vision) 1시간·15분봉, 펀딩비 (fapi.binance.com 공개)
이미 받은 파일은 다시 받지 않는다 (--refresh 로 강제).

    python research/daytrade_data.py [daily] [intraday] [crypto] [--refresh]
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parent / "cache" / "daytrade"
UA = {"User-Agent": "research-backtest/1.0"}
SPOT_API = "https://data-api.binance.vision/api/v3/klines"
FUND_API = "https://fapi.binance.com/fapi/v1/fundingRate"

ETFS = ["SPY", "QQQ", "IWM"]
# 살아남은 큰 회사 위주 (오늘 기준으로 고른 목록 → 생존편향 있음, 문서에 명시)
LARGE_CAPS = ["AAPL", "MSFT", "AMZN", "GOOGL", "META", "NVDA", "TSLA", "JPM", "JNJ", "XOM", "PG", "V", "HD", "KO", "PEP",
              "WMT", "BAC", "CVX", "MRK", "ABBV", "COST", "MCD", "CSCO", "ORCL", "INTC", "AMD", "ADBE", "CRM", "NKE",
              "DIS", "T", "VZ", "PFE", "UNH", "TXN", "QCOM", "HON", "IBM", "CAT", "GS"]
INTRADAY_US = ["SPY", "QQQ", "AAPL", "MSFT", "NVDA", "TSLA"]
CRYPTO_1H = {"BTCUSDT": "2017-08-17", "ETHUSDT": "2017-08-17", "BNBUSDT": "2017-11-07", "XRPUSDT": "2018-05-04",
             "SOLUSDT": "2020-08-11"}
CRYPTO_15M = {"BTCUSDT": "2022-01-01", "ETHUSDT": "2022-01-01"}
FUNDING = ["BTCUSDT", "ETHUSDT"]


def _read(path):
    return pd.read_csv(path, index_col=0, parse_dates=True)


def _tidy(df, ticker=None):
    """yfinance 결과를 open/high/low/close/volume 열로 정리."""
    if isinstance(df.columns, pd.MultiIndex):
        df = df.xs(ticker, axis=1, level=1) if ticker in df.columns.get_level_values(1) else df.droplevel(1, axis=1)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["open", "close"])
    return df[~df.index.duplicated()].sort_index()


def daily(ticker, refresh=False):
    """수정주가 일봉 (배당 반영, 시가·고가·저가·종가 모두 같은 비율로 조정)."""
    import yfinance as yf
    p = CACHE / f"d_{ticker}.csv"
    if p.exists() and not refresh:
        return _read(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    df = _tidy(yf.download(ticker, period="max", interval="1d", auto_adjust=True, progress=False), ticker)
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df.to_csv(p)
    return df


def intraday(ticker, interval, refresh=False):
    """미국 분중 봉, 뉴욕 시간, 정규장(09:30~16:00)만."""
    import yfinance as yf
    p = CACHE / f"i{interval}_{ticker}.csv"
    if p.exists() and not refresh:
        df = pd.read_csv(p, index_col=0)
    else:
        CACHE.mkdir(parents=True, exist_ok=True)
        period = "730d" if interval == "1h" else "60d"
        df = _tidy(yf.download(ticker, period=period, interval=interval, auto_adjust=True, progress=False), ticker)
        df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York").tz_localize(None)
        df.to_csv(p)
    df.index = pd.to_datetime(df.index)
    t = df.index.hour * 60 + df.index.minute
    return df[(t >= 9 * 60 + 30) & (t < 16 * 60)]


def _http(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001  (네트워크 오류는 잠깐 쉬고 다시)
            time.sleep(2 ** k)
            if k == tries - 1:
                raise
    return None


def crypto(symbol, interval, start, refresh=False):
    """바이낸스 현물 봉 (UTC). open/high/low/close/volume, 인덱스는 봉 시작 시각."""
    p = CACHE / f"c{interval}_{symbol}.csv"
    if p.exists() and not refresh:
        return _read(p)
    CACHE.mkdir(parents=True, exist_ok=True)
    step = {"1h": 3_600_000, "15m": 900_000}[interval]
    t, end, rows = int(pd.Timestamp(start, tz="UTC").timestamp() * 1000), int(time.time() * 1000), []
    while t < end:
        d = _http(f"{SPOT_API}?symbol={symbol}&interval={interval}&startTime={t}&limit=1000")
        if not d:
            break
        rows += d
        nt = d[-1][0] + step
        if nt <= t or len(d) < 1000:
            break
        t = nt
        time.sleep(0.05)
    df = pd.DataFrame(rows).iloc[:, :6].astype(float)
    df.columns = ["t", "open", "high", "low", "close", "volume"]
    df.index = pd.to_datetime(df.pop("t"), unit="ms")
    df = df[~df.index.duplicated()]
    df.to_csv(p)
    return df


def funding(symbol, refresh=False):
    """바이낸스 USD-M 무기한 선물 펀딩비 (8시간마다, UTC)."""
    p = CACHE / f"f_{symbol}.csv"
    if p.exists() and not refresh:
        return _read(p)["rate"]
    CACHE.mkdir(parents=True, exist_ok=True)
    t, rows = 1_567_000_000_000, []
    while True:
        d = _http(f"{FUND_API}?symbol={symbol}&startTime={t}&limit=1000")
        if not d:
            break
        rows += d
        nt = d[-1]["fundingTime"] + 1
        if len(d) < 1000 or nt <= t:
            break
        t = nt
        time.sleep(0.1)
    s = pd.Series([float(r["fundingRate"]) for r in rows], index=pd.to_datetime([r["fundingTime"] for r in rows], unit="ms"),
                  name="rate")
    s.index = s.index.round("h")
    s = s[~s.index.duplicated()]
    s.to_frame().to_csv(p)
    return s


def download_all(parts, refresh=False):
    if "daily" in parts:
        for t in ETFS + LARGE_CAPS:
            print("daily", t, len(daily(t, refresh)), flush=True)
    if "intraday" in parts:
        for t in INTRADAY_US:
            for iv in ("1h", "15m"):
                print(iv, t, len(intraday(t, iv, refresh)), flush=True)
    if "crypto" in parts:
        for s, st in CRYPTO_1H.items():
            print("1h", s, len(crypto(s, "1h", st, refresh)), flush=True)
        for s, st in CRYPTO_15M.items():
            print("15m", s, len(crypto(s, "15m", st, refresh)), flush=True)
        for s in FUNDING:
            print("funding", s, len(funding(s, refresh)), flush=True)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    download_all(set(args) or {"daily", "intraday", "crypto"}, "--refresh" in sys.argv)
