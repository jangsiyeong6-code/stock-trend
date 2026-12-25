"""코인: 바이낸스 현물 USDT 일봉(상장폐지 코인 포함) · USD-M 선물 일봉 · 펀딩비 · 비트스탬프 BTC 일봉(2013-) · BTC/ETH 1시간봉.
research/crypto_data.py 의 수집 함수를 그대로 쓰되 원본 CSV 캐시만 창고(_raw/crypto)로 돌린다."""
import importlib.util
import time

import pandas as pd

from .. import config
from ..config import log, root
from ..store import write_dataset, write_parquet

HOURLY = ["BTCUSDT", "ETHUSDT"]


def crypto_module():
    spec = importlib.util.spec_from_file_location("research_crypto_data", config.REPO / "research" / "crypto_data.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.CACHE = root() / "_raw" / "crypto"
    m.LOG = m.CACHE / "download.log"
    return m


def klines_to_frame(df, symbol, market):
    out = df.reset_index().rename(columns={"index": "date"})
    out.insert(0, "market", market)
    out.insert(0, "symbol", symbol)
    out["date"] = pd.to_datetime(out["date"]).dt.date
    return out[["symbol", "market", "date", "open", "high", "low", "close", "volume", "quote_volume"]]


def hourly(cm, symbol, since_ms=1_502_942_400_000):
    """BTC/ETH 1시간봉 (2017-08 부터). 끝나지 않은 마지막 봉은 뺀다."""
    rows, t, end = [], since_ms, int(time.time() * 1000) // 3_600_000 * 3_600_000
    while t < end:
        d = cm.http_json(f"{cm.SPOT_API}?symbol={symbol}&interval=1h&startTime={t}&limit=1000")
        if not d:
            break
        rows += [r for r in d if r[0] < end]
        nt = d[-1][0] + 3_600_000
        if nt <= t or len(d) < 1000:
            break
        t = nt
        time.sleep(0.1)
    df = pd.DataFrame(rows).iloc[:, [0, 1, 2, 3, 4, 5, 7]]
    df.columns = ["ts", "open", "high", "low", "close", "volume", "quote_volume"]
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    df[["open", "high", "low", "close", "volume", "quote_volume"]] = df[["open", "high", "low", "close", "volume", "quote_volume"]].astype(float)
    df.insert(0, "symbol", symbol)
    return df.drop_duplicates("ts")


def run(**_):
    cm = crypto_module()
    cm.main(["bitstamp", "spot", "fut", "funding"])
    frames = []
    for kind, market in (("spot", "binance_spot"), ("fut", "binance_um_futures")):
        d = cm.CACHE / kind
        for f in sorted(d.glob("*.csv")):
            df = cm.read_klines(kind, f.stem)
            if df is not None:
                frames.append(klines_to_frame(df, f.stem, market))
    bs = cm.CACHE / "bitstamp_btcusd.csv"
    if bs.exists():
        frames.append(klines_to_frame(pd.read_csv(bs, index_col=0, parse_dates=True), "BTCUSD", "bitstamp"))
    allk = pd.concat(frames, ignore_index=True)
    write_dataset("crypto_daily", allk, sort=["market", "symbol", "date"])
    fr = []
    for f in sorted((cm.CACHE / "funding").glob("*.csv")):
        x = pd.read_csv(f)
        if len(x):
            x["time"] = pd.to_datetime(x["time"], unit="ms")
            x.insert(0, "symbol", f.stem)
            fr.append(x)
    if fr:
        write_dataset("crypto_funding", pd.concat(fr, ignore_index=True), sort=["symbol", "time"])
    hp = []
    for s in HOURLY:
        hp.append(hourly(cm, s))
    write_dataset("crypto_hourly", pd.concat(hp, ignore_index=True), sort=["symbol", "ts"])
    log(f"crypto_daily {len(allk):,}행, 심볼 {allk['symbol'].nunique()}개")
    return {"status": "ok"}


def incremental(days=10, deadline=None):
    """주간 갱신: 이미 있는 심볼의 최근 days 일만 다시 받아 incr_ 파일로 추가한다 (읽을 때 최신 파일이 이긴다)."""
    import duckdb
    cm = crypto_module()
    d = root() / "crypto_daily"
    if not list(d.rglob("*.parquet")):
        return {"status": "skipped", "detail": "crypto_daily 가 아직 없음 (collect crypto 먼저)"}
    syms = duckdb.connect().execute(f"select distinct symbol, market from read_parquet('{d.as_posix()}/**/*.parquet', union_by_name=true)").fetchall()
    start_ms = int((time.time() - days * 86400) * 1000)
    frames = []
    for sym, market in syms:
        if deadline and time.monotonic() > deadline:
            break
        if market == "bitstamp":
            continue
        api = cm.SPOT_API if market == "binance_spot" else cm.FUT_API
        try:
            df = cm.fetch_klines(api, sym, start_ms, 1000 if market == "binance_spot" else 1500)
        except Exception:  # noqa: BLE001
            continue
        if df is not None and len(df):
            frames.append(klines_to_frame(df, sym, market))
    if frames:
        write_parquet(pd.concat(frames, ignore_index=True), d / f"incr_{time.strftime('%Y%m%d')}.parquet", sort=["market", "symbol", "date"])
    h = []
    for s in HOURLY:
        try:
            h.append(hourly(cm, s, since_ms=start_ms))
        except Exception:  # noqa: BLE001
            pass
    if h:
        write_parquet(pd.concat(h, ignore_index=True), root() / "crypto_hourly" / f"incr_{time.strftime('%Y%m%d')}.parquet", sort=["symbol", "ts"])
    return {"status": "ok", "detail": f"{len(frames)}개 심볼"}
