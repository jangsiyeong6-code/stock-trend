"""yfinance 일봉 수집기 (미국 전 종목 · ETF/지수 · 한국). 한 번에 여러 종목씩 받아 묶음 파일로 저장하고, 진행 상황을 _state 에 적어 이어받기를 지원한다.

표 열: ticker, date, open, high, low, close, adj_close, volume, dividends, splits
못 받은 종목(자료 없음)은 상태 파일에 'no_data' 로 남겨 카탈로그의 '알려진 빈틈'에 적는다.
"""
import logging
import time

import pandas as pd

from .. import config
from ..config import log, dataset_dir, check_room, StopStep
from ..store import write_parquet

COLS = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume", "dividends", "splits"]
RENAME = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Adj Close": "adj_close", "Volume": "volume",
          "Dividends": "dividends", "Stock Splits": "splits"}


def tidy(raw, tickers):
    """yf.download(group_by='ticker') 결과 -> (긴 표, 자료 없는 종목 목록). 순수 함수 (시험 대상)."""
    frames, missing = [], []
    multi = isinstance(raw.columns, pd.MultiIndex)
    for tk in tickers:
        try:
            x = raw[tk] if multi else raw
        except KeyError:
            missing.append(tk)
            continue
        x = x.dropna(how="all", subset=[c for c in ("Open", "High", "Low", "Close", "Adj Close") if c in x.columns])
        if x.empty:
            missing.append(tk)
            continue
        x = x.rename(columns=RENAME)
        for c in COLS[2:]:
            if c not in x.columns:
                x[c] = float("nan")
        x = x[COLS[2:]].copy()
        idx = pd.DatetimeIndex(x.index)
        if idx.tz is not None:
            idx = idx.tz_localize(None)
        x.insert(0, "date", idx.normalize().date)
        x.insert(0, "ticker", tk)
        frames.append(x)
    if not frames:
        return pd.DataFrame(columns=COLS), missing
    df = pd.concat(frames, ignore_index=True)
    for c in COLS[2:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["dividends"] = df["dividends"].fillna(0.0)
    df["splits"] = df["splits"].fillna(0.0)
    from data_quality import clean_adj_close            # 말이 안 되는 수정종가는 비운다 (docs/DATA_QUALITY.md)
    df, _ = clean_adj_close(df)
    return df[COLS], missing


class _Catch(logging.Handler):
    """yfinance 가 로그로만 알리는 '요청 한도 초과(429)'를 잡는다 (자료 없음과 구별하려고)."""

    def __init__(self):
        super().__init__()
        self.limited = False

    def emit(self, record):
        m = record.getMessage()
        if "Rate" in m or "Too Many" in m or "429" in m:
            self.limited = True


def download_batch(tickers, start=None, retries=3, sleep=time.sleep):
    """-> (표, 자료 없는 종목, 요청 한도에 걸렸는지). 한도에 걸린 배치의 '없음'은 진짜 없음이 아니므로 호출한 쪽이 다시 시도한다."""
    import yfinance as yf
    kw = dict(start=start) if start else dict(period="max")
    h = _Catch()
    lg = logging.getLogger("yfinance")
    lg.addHandler(h)
    try:
        for k in range(retries):
            try:
                raw = yf.download(list(tickers), interval="1d", auto_adjust=False, actions=True, group_by="ticker",
                                  threads=6, progress=False, **kw)
                df, missing = tidy(raw, list(tickers))
                return df, missing, h.limited
            except Exception as e:  # noqa: BLE001  (네트워크·차단은 잠깐 쉬고 다시)
                log(f"yfinance 오류 {type(e).__name__} (재시도 {k + 1})")
                sleep(20 * (k + 1))
        return pd.DataFrame(columns=COLS), list(tickers), True
    finally:
        lg.removeHandler(h)


def collect(dataset, tickers, batch=60, pause=3.0, start=None, tag="", deadline=None, retry_missing=False):
    """tickers 중 아직 안 받은 것을 batch 개씩 받아 <dataset>/b_<번호>.parquet 로 저장. 이어받기 가능.
    start 를 주면 그 날짜부터만 받아 incr_<날짜>_<번호>.parquet 로 추가한다 (주간 갱신).
    야후가 요청 한도(429)를 걸면 그 묶음의 '자료 없음'은 없음으로 치지 않고, 쉬었다가 같은 종목을 다시 받는다."""
    st = config.load_state(f"{dataset}{tag}")
    done = set(st.get("done", []))
    no_data = set(st.get("no_data", []))
    if st.get("v", 1) < 2:                                     # 요청 한도 구별 이전에 '없음'으로 처리된 것은 다시 받는다
        done -= no_data
        no_data = set()
        st["v"] = 2
    if retry_missing:                                          # '자료 없음'으로 적힌 종목을 한 번 더 시도 (일시적 오류였을 수 있음)
        done -= no_data
        no_data = set()
    out = dataset_dir(dataset)
    n0 = st.get("batches", 0)
    prefix = "b" if not start else f"incr_{time.strftime('%Y%m%d')}"
    universe = list(dict.fromkeys(tickers))
    log(f"{dataset}: 대상 {len(universe)}개, 남은 {len([t for t in universe if t not in done])}개")
    fails = 0
    while True:
        todo = [t for t in universe if t not in done]
        if not todo:
            break
        if deadline and time.monotonic() > deadline:
            log(f"{dataset}: 시간 제한으로 멈춤 (남은 것은 다음에 이어서)")
            break
        check_room(expected_bytes=40 * 1024 * 1024)
        chunk = todo[:batch]
        df, missing, limited = download_batch(chunk, start=start)
        got = set(df["ticker"]) if len(df) else set()
        if limited:
            fails += 1
            missing = []                                       # 한도에 걸린 '없음'은 없음이 아니다
            wait = min(900, 90 * fails)
        else:
            fails, wait = 0, 0
        n0 += 1
        if len(df):
            write_parquet(df, out / f"{prefix}_{n0:05d}.parquet", sort=["ticker", "date"])
        no_data |= set(missing)
        done |= got | set(missing)
        st.update(done=sorted(done), no_data=sorted(no_data), batches=n0, rows=st.get("rows", 0) + len(df), v=2)
        config.save_state(f"{dataset}{tag}", st)
        log(f"{dataset}: {len(done)}/{len(universe)} 완료 (이번 묶음 {len(df):,}행, 자료 없음 누적 {len(no_data)}개)"
            + (f" — 야후 요청 한도(429), {wait}초 쉼" if limited else ""))
        time.sleep(wait or pause)
        if fails >= 8:
            log(f"{dataset}: 요청 한도가 계속돼 이번에는 멈춤 (이어받기 가능)")
            break
    return st
