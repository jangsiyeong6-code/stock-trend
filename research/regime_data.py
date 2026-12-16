"""장세 전환 시험용 무료 자료 내려받기 (API 키·계정 없음, 공개 시세만). 받은 자료는 research/cache/regime/ (git 제외).

  - 미국 ETF·대형주 일봉: yfinance (수정 시가·고가·저가·종가)
  - 코인: 바이낸스 공개 시세(data-api.binance.vision) 일봉·4시간봉·1시간봉
이미 받은 파일은 다시 받지 않는다.

    python research/regime_data.py [etf] [crypto]
"""
import json
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parent / "cache" / "regime"
UA = {"User-Agent": "research-backtest/1.0"}
SPOT_API = "https://data-api.binance.vision/api/v3/klines"

CORE_ETFS = ["SPY", "QQQ", "IWM", "DIA"]
SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLU"]
INTL_ETFS = ["EFA", "EEM", "EWJ"]
US_ETFS = CORE_ETFS + SECTOR_ETFS + INTL_ETFS
OTHER_ETFS = ["TLT", "IEF", "GLD"]           # 비교용 포트폴리오(SPY40/TLT20/GLD20/IEF20)에만 쓴다
# 오늘 기준으로 고른 큰 회사들 → 생존 편향이 있다 (문서에 명시)
STOCKS = ["AAPL", "MSFT", "JPM", "XOM", "JNJ"]
CRYPTO_DAILY = ["BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT"]
CRYPTO_INTRADAY = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
START_MS = 1_500_000_000_000                 # 2017-07
INTERVAL_MS = {"1d": 86_400_000, "4h": 14_400_000, "1h": 3_600_000}


def _http_json(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001  (네트워크 오류는 잠깐 쉬고 다시)
            time.sleep(min(30, 2 ** k))
            if k == tries - 1:
                raise
    return None


def fetch_klines(symbol, interval):
    step, rows, t = INTERVAL_MS[interval], [], START_MS
    end = int(time.time() * 1000)
    while t < end:
        d = _http_json(f"{SPOT_API}?symbol={symbol}&interval={interval}&startTime={t}&limit=1000")
        if not d:
            break
        rows += d
        nt = d[-1][0] + step
        if nt <= t or len(d) < 1000:
            break
        t = nt
        time.sleep(0.05)
    df = pd.DataFrame(rows).iloc[:, [0, 1, 2, 3, 4, 5]]
    df.columns = ["t", "open", "high", "low", "close", "volume"]
    df["date"] = pd.to_datetime(df["t"], unit="ms")
    df = df.drop(columns="t").drop_duplicates("date").set_index("date").astype(float)
    return df.iloc[:-1]                                    # 아직 끝나지 않은 마지막 봉은 뺀다


def get_crypto(symbol, interval):
    p = CACHE / f"{symbol}_{interval}.csv"
    if not p.exists():
        p.parent.mkdir(parents=True, exist_ok=True)
        fetch_klines(symbol, interval).to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


def get_etf(ticker):
    p = CACHE / f"{ticker}_1d.csv"
    if not p.exists():
        import yfinance as yf
        p.parent.mkdir(parents=True, exist_ok=True)
        d = yf.download(ticker, start="1993-01-01", auto_adjust=True, progress=False)
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
        d.columns = ["open", "high", "low", "close", "volume"]
        d.index.name = "date"
        d.to_csv(p)
    return pd.read_csv(p, index_col=0, parse_dates=True)


def main(args):
    all_ = not args
    if all_ or "etf" in args:
        for t in US_ETFS + OTHER_ETFS + STOCKS:
            d = get_etf(t)
            print(t, d.index[0].date(), d.index[-1].date(), len(d), flush=True)
    if all_ or "crypto" in args:
        for s in CRYPTO_DAILY:
            d = get_crypto(s, "1d")
            print(s, "1d", d.index[0], len(d), flush=True)
        for s in CRYPTO_INTRADAY:
            for iv in ("4h", "1h"):
                d = get_crypto(s, iv)
                print(s, iv, d.index[0], len(d), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
