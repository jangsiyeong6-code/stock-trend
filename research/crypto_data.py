"""코인 과거 시험용 무료 자료 내려받기 (API 키·계정 없음, 공개 시세만).

  - Bitstamp 공개 일봉: BTC/USD 2013~ (바이낸스 상장 전 구간)
  - 바이낸스 공개 시세(data-api.binance.vision): 현물 USDT 마켓 일봉, 상장폐지된 코인 포함 (목록은 data.binance.vision 의 파일 목록)
  - 바이낸스 USD-M 무기한 선물 일봉과 실제 펀딩비 (2019-09~)
받은 자료는 research/cache/crypto/ (git 제외) 에 심볼별 CSV 로 저장한다. 이미 있으면 다시 받지 않는다 (중단 후 이어받기).

    python research/crypto_data.py [bitstamp] [spot] [fut] [funding]     # 인자 없으면 전부
"""
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache" / "crypto"
LOG = CACHE / "download.log"
SPOT_API = "https://data-api.binance.vision/api/v3/klines"
FUT_API = "https://fapi.binance.com/fapi/v1/klines"
FUND_API = "https://fapi.binance.com/fapi/v1/fundingRate"
S3 = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
DAY_MS = 86_400_000
SPOT_START_MS = 1_500_000_000_000          # 2017-07 (바이낸스 상장 전)
FUT_START_MS = 1_567_000_000_000           # 2019-08
UA = {"User-Agent": "research-backtest/1.0"}

# 시총 순위에서 빼는 것: 스테이블코인, 금·법정화폐 토큰, 감싼(wrapped) 토큰. 레버리지 토큰(BTCUP 등)은 아래 함수가 따로 뺀다.
EXCLUDE_BASES = {
    "USDC", "TUSD", "BUSD", "USDP", "DAI", "FDUSD", "AEUR", "USDS", "USD1", "PAX", "USDSB", "UST", "USTC", "XUSD", "SUSD",
    "BFUSD", "RLUSD", "EURI", "EUR", "GBP", "AUD", "TRY", "BRL", "RUB", "UAH", "NGN", "ZAR", "PLN", "RON", "ARS", "JPY", "MXN",
    "CZK", "COP", "IDRT", "BIDR", "VAI", "PAXG", "XAUT", "WBTC", "WBETH", "BETH", "WBNB", "STETH", "WSTETH", "USDT",
}
LEVER_SUFFIX = ("UP", "DOWN", "BULL", "BEAR")


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def http_json(url, tries=6):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001  (네트워크 오류는 잠깐 쉬고 다시)
            code = getattr(e, "code", None)
            time.sleep(min(60, 2 ** k) * (5 if code in (418, 429) else 1))
            if k == tries - 1:
                raise
    return None


def list_symbols(market):
    """data.binance.vision 의 폴더 목록에서 심볼을 모은다 (상장폐지 포함). market: 'spot' | 'um'."""
    path = {"spot": "data/spot/monthly/klines/", "um": "data/futures/um/monthly/klines/"}[market]
    cache = CACHE / f"symbols_{market}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    out, marker = [], ""
    while True:
        url = f"{S3}?delimiter=/&prefix={path}&max-keys=1000" + (f"&marker={urllib.parse.quote(marker)}" if marker else "")
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
            x = r.read().decode()
        out += re.findall(r"<Prefix>" + re.escape(path) + r"([^/]+)/</Prefix>", x)
        m = re.search(r"<NextMarker>([^<]+)</NextMarker>", x)
        if "<IsTruncated>true" in x and m:
            marker = m.group(1)
        else:
            break
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(sorted(set(out))))
    return sorted(set(out))


def usdt_symbols(market):
    """USDT 마켓 심볼 중 스테이블·법정화폐·감싼 토큰·레버리지 토큰을 뺀 것."""
    allsym = list_symbols(market)
    bases = {s[:-4] for s in allsym if s.endswith("USDT")}
    keep = []
    for s in allsym:
        if not s.endswith("USDT") or "_" in s:
            continue
        b = s[:-4]
        if b in EXCLUDE_BASES or not b.isascii() or not re.fullmatch(r"[A-Z0-9]+", b):
            continue
        if any(b.endswith(sf) and b[: -len(sf)] in bases for sf in LEVER_SUFFIX):
            continue
        keep.append(s)
    return keep


def fetch_klines(api, symbol, start_ms, limit):
    rows, t = [], start_ms
    end = int(time.time() * 1000)
    while t < end:
        d = http_json(f"{api}?symbol={symbol}&interval=1d&startTime={t}&limit={limit}")
        if not d:
            break
        rows += d
        nt = d[-1][0] + DAY_MS
        if nt <= t or len(d) < limit:
            break
        t = nt
        time.sleep(0.1)
    if not rows:
        return None
    df = pd.DataFrame(rows).iloc[:, [0, 1, 2, 3, 4, 5, 7]]
    df.columns = ["t", "open", "high", "low", "close", "volume", "quote_volume"]
    df["date"] = pd.to_datetime(df["t"], unit="ms").dt.normalize()
    df = df.drop(columns="t").drop_duplicates("date").set_index("date").astype(float)
    return df[df.index < pd.Timestamp.now("UTC").tz_localize(None).normalize()]        # 끝나지 않은 오늘 봉은 뺀다


def get_one(kind, symbol):
    path = CACHE / kind / f"{symbol}.csv"
    if path.exists():
        return
    api, start, lim = (SPOT_API, SPOT_START_MS, 1000) if kind == "spot" else (FUT_API, FUT_START_MS, 1500)
    try:
        df = fetch_klines(api, symbol, start, lim)
    except Exception as e:  # noqa: BLE001
        log(f"{kind} {symbol} 실패: {e}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    (df if df is not None else pd.DataFrame(columns=["open", "high", "low", "close", "volume", "quote_volume"])).to_csv(path)


def get_many(kind, symbols, workers=4):
    todo = [s for s in symbols if not (CACHE / kind / f"{s}.csv").exists()]
    log(f"{kind}: {len(symbols)}개 중 {len(todo)}개 받는다")
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(lambda s: get_one(kind, s), todo):
            done += 1
            if done % 25 == 0:
                log(f"{kind}: {done}/{len(todo)}")
    log(f"{kind}: 끝")


def get_bitstamp():
    path = CACHE / "bitstamp_btcusd.csv"
    if path.exists():
        return
    rows, t = [], 1_356_998_400
    while True:
        d = http_json(f"https://www.bitstamp.net/api/v2/ohlc/btcusd/?step=86400&limit=1000&start={t}")["data"]["ohlc"]
        if not d:
            break
        rows += d
        nt = int(d[-1]["timestamp"]) + 86400
        if nt <= t or len(d) < 1000:
            break
        t = nt
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["timestamp"].astype(int), unit="s").dt.normalize()
    df = df.drop(columns="timestamp").drop_duplicates("date").set_index("date").astype(float)
    df = df[df.index < pd.Timestamp.now("UTC").tz_localize(None).normalize()]
    df["quote_volume"] = df["volume"] * df["close"]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)
    log(f"bitstamp BTC/USD {df.index[0].date()}~{df.index[-1].date()} {len(df)}행")


def get_funding_one(symbol):
    path = CACHE / "funding" / f"{symbol}.csv"
    if path.exists():
        return
    rows, t = [], FUT_START_MS
    try:
        while True:
            d = http_json(f"{FUND_API}?symbol={symbol}&startTime={t}&limit=1000")
            if not d:
                break
            rows += d
            nt = d[-1]["fundingTime"] + 1
            if len(d) < 1000 or nt <= t:
                break
            t = nt
            time.sleep(0.15)
    except Exception as e:  # noqa: BLE001
        log(f"funding {symbol} 실패: {e}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({"time": [r["fundingTime"] for r in rows], "rate": [float(r["fundingRate"]) for r in rows]})
    df.to_csv(path, index=False)


def daily_funding(symbol):
    """하루(UTC) 동안의 펀딩비 합 (롱이 내는 비율; 숏은 받는다). 없으면 None."""
    p = CACHE / "funding" / f"{symbol}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p)
    if df.empty:
        return None
    df["date"] = pd.to_datetime(df["time"], unit="ms").dt.normalize()             # 00:00·08:00·16:00 정산 3번을 그 UTC 날짜에 (일봉 종가에 잡은 포지션이 00:00 정산부터 낸다)
    return df.groupby("date")["rate"].sum()


def read_klines(kind, symbol):
    p = CACHE / kind / f"{symbol}.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, index_col=0, parse_dates=True)
    return df if len(df) else None


def funding_symbols(top_n=30, min_days=60):
    """선물 일봉에서 어느 날이든 거래대금 상위 top_n 안에 든 적 있는 심볼 (펀딩비는 이것만 받는다)."""
    q = {}
    for s in usdt_symbols("um"):
        df = read_klines("fut", s)
        if df is not None:
            q[s] = df["quote_volume"].rolling(90, min_periods=min_days).mean()
    qv = pd.DataFrame(q)
    rank = qv.rank(axis=1, ascending=False)
    return sorted(rank.columns[(rank <= top_n).any()])


def main(args):
    CACHE.mkdir(parents=True, exist_ok=True)
    all_ = not args
    if all_ or "bitstamp" in args:
        get_bitstamp()
    if all_ or "spot" in args:
        get_many("spot", usdt_symbols("spot"))
    if all_ or "fut" in args:
        get_many("fut", usdt_symbols("um"))
    if all_ or "funding" in args:
        syms = funding_symbols()
        todo = [s for s in syms if not (CACHE / "funding" / f"{s}.csv").exists()]
        log(f"funding: {len(syms)}개 중 {len(todo)}개 받는다")
        with ThreadPoolExecutor(3) as ex:
            list(ex.map(get_funding_one, todo))
        log("funding: 끝")


if __name__ == "__main__":
    main(sys.argv[1:])
