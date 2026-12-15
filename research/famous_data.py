"""유명 알고리즘 시험용 자료 내려받기·캐시 (무료 자료만: yfinance, FRED, SEC). 중간에 끊겨도 다시 돌리면 이어서 받는다.

    python research/famous_data.py [prices] [tbill] [dividends] [sec] [all]

캐시는 research/cache/ (git 제외). SEC User-Agent 는 환경변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽고 출력하지 않는다.
"""
import io
import pickle
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import data_sources as ds  # noqa: E402

CACHE = HERE / "cache"
START = "1996-01-01"

# 시험에 쓰는 자산: 이름 -> (진짜 티커, 상장 전을 메우는 대용 티커 목록(앞이 우선), 설명)
# 대용: 장기 역사가 있는 뮤추얼펀드·지수. 진짜 ETF 수익률이 시작되는 날부터는 ETF 만 쓴다 (이어 붙일 때 하루 수익률만 연결).
ASSETS = {
    "SPY": ("SPY", [], "미국 대형주"),
    "QQQ": ("QQQ", [], "나스닥100"),
    "IWM": ("IWM", [], "미국 소형주"),
    "IWN": ("IWN", ["IWM"], "미국 소형 가치주 (상장 전엔 소형주 IWM)"),
    "EFA": ("EFA", ["VGTSX"], "선진국(미국 제외) 주식; 상장 전은 뱅가드 전세계(미국 제외) 펀드"),
    "VGK": ("VGK", ["EFA", "VGTSX"], "유럽 주식"),
    "EWJ": ("EWJ", [], "일본 주식"),
    "EEM": ("EEM", ["VEIEX"], "신흥국 주식; 상장 전은 뱅가드 신흥국 펀드"),
    "VNQ": ("VNQ", ["VGSIX"], "미국 리츠; 상장 전은 뱅가드 리츠 펀드"),
    "AGG": ("AGG", ["VBMFX"], "미국 종합채권; 상장 전은 뱅가드 종합채권 펀드"),
    "TLT": ("TLT", ["VUSTX"], "미국 장기국채; 상장 전은 뱅가드 장기국채 펀드"),
    "IEF": ("IEF", ["VFITX"], "미국 중기국채; 상장 전은 뱅가드 중기국채 펀드"),
    "SHY": ("SHY", ["VFISX"], "미국 단기국채; 상장 전은 뱅가드 단기국채 펀드"),
    "LQD": ("LQD", ["VWESX"], "투자등급 회사채; 상장 전은 뱅가드 장기 투자등급 펀드"),
    "HYG": ("HYG", ["VWEHX"], "하이일드 회사채; 상장 전은 뱅가드 하이일드 펀드"),
    "GLD": ("GLD", ["GC=F"], "금; 상장 전은 금 선물(2000-08 부터)"),
    "DBC": ("DBC", ["^SPGSCI"], "원자재; 상장 전은 S&P GSCI 지수(가격지수라 수익을 낮게 잡음)"),
}
RAW = sorted({t for v in ASSETS.values() for t in [v[0], *v[1]]} | {"^VIX", "^GSPC"})
DOW30 = ["AAPL", "AMGN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS", "GS", "HD", "HON", "IBM", "JNJ", "JPM", "KO",
         "MCD", "MMM", "MRK", "MSFT", "NKE", "NVDA", "PG", "SHW", "TRV", "UNH", "V", "VZ", "WMT", "AMZN"]   # 2024년 말 기준 다우 30 (현재 구성원 = 생존 편향)


def _read(path):
    if path.exists():
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


def build_prices():
    """RAW 티커 일별 수정종가 + SPY 시가·고가·저가·종가. 이미 받은 티커는 건너뛴다."""
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "famous_prices.pkl"
    have = _read(path) or {"close": pd.DataFrame(), "spy_ohlc": None}
    todo = [t for t in RAW if t not in have["close"].columns]
    if todo:
        d = yf.download(todo, start=START, auto_adjust=True, progress=False, threads=True)
        close = d["Close"].dropna(how="all", axis=1)
        have["close"] = have["close"].join(close, how="outer") if len(have["close"]) else close
    if have["spy_ohlc"] is None:
        have["spy_ohlc"] = yf.download("SPY", start=START, auto_adjust=True, progress=False)[["Open", "High", "Low", "Close"]].droplevel(1, axis=1)
    with open(path, "wb") as f:
        pickle.dump(have, f)
    return have


def build_tbill():
    """FRED DTB3 (3개월 국채 수익률, %) 일별 — 현금 수익률용."""
    CACHE.mkdir(exist_ok=True)
    d = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3", na_values=["."])
    d.columns = ["date", "rate"]
    d["date"] = pd.to_datetime(d["date"])
    d.dropna().to_csv(CACHE / "dtb3.csv", index=False)


def build_dividends(tickers=DOW30):
    """다우 종목의 배당 이력 (yfinance). 닭의 해 같은 '배당률 높은 종목' 전략용."""
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    path = CACHE / "dow_dividends.pkl"
    have = _read(path) or {}
    raw = CACHE / "dow_raw_close.pkl"
    if not raw.exists():                               # 배당 반영 전 종가(분할만 반영) — 배당률 = 배당 / 이 가격
        with open(raw, "wb") as f:
            pickle.dump(yf.download(list(tickers), start=START, auto_adjust=False, progress=False)["Close"], f)
    for t in tickers:
        if t in have:
            continue
        s = yf.Ticker(t).dividends
        have[t] = s.tz_localize(None) if getattr(s.index, "tz", None) is not None else s
    with open(path, "wb") as f:
        pickle.dump(have, f)


# ---------------------------------------------------------------- SEC 재무제표 (연간 10-K 만)

FS_TAGS2 = set(ds.FS_TAGS) | {"CashAndCashEquivalentsAtCarryingValue", "PropertyPlantAndEquipmentNet", "LongTermDebtCurrent",
                              "DebtCurrent", "CommonStockSharesOutstanding", "PaymentsOfDividends"}
FS_FIRST, FS_LAST = (2011, 1), (2026, 4)


def reduce_fs_annual(blob, tags=FS_TAGS2):
    """SEC 분기 자료 zip -> 10-K 만, 필요한 항목만 (당기·전년 같은 시점). ds.reduce_fs_zip 과 같되 10-K 와 SIC 업종코드를 남긴다."""
    z = zipfile.ZipFile(io.BytesIO(blob))
    sub = pd.read_csv(z.open("sub.txt"), sep="\t", usecols=["adsh", "cik", "form", "period", "fy", "fp", "filed", "sic"], dtype=str)
    sub = sub[sub["form"] == "10-K"].copy()
    sub["period"] = pd.to_datetime(sub["period"], format="%Y%m%d", errors="coerce")
    sub["filed"] = pd.to_datetime(sub["filed"], format="%Y%m%d", errors="coerce")
    parts = []
    for chunk in pd.read_csv(z.open("num.txt"), sep="\t", chunksize=800_000, dtype=str,
                             usecols=lambda c: c in ("adsh", "tag", "ddate", "qtrs", "segments", "coreg", "value")):
        chunk = chunk[chunk["tag"].isin(tags) & chunk["adsh"].isin(sub["adsh"])]
        if "segments" in chunk:
            chunk = chunk[chunk["segments"].isna()]
        chunk = chunk[chunk["coreg"].isna()]
        parts.append(chunk[["adsh", "tag", "ddate", "qtrs", "value"]])
    if not parts:
        return pd.DataFrame()
    num = pd.concat(parts)
    num["ddate"] = pd.to_datetime(num["ddate"], format="%Y%m%d", errors="coerce")
    num["qtrs"], num["value"] = num["qtrs"].astype(float), num["value"].astype(float)
    m = num.merge(sub, on="adsh")
    gap = (m["period"] - m["ddate"]).dt.days
    cover = m["tag"] == "EntityCommonStockSharesOutstanding"
    keep = cover | (gap.abs() <= 10) | ((gap - 365).abs() <= 12)
    m = m[keep].copy()
    m["prior"] = ((gap - 365).abs() <= 12) & ~cover.reindex(m.index, fill_value=False)
    return m[["cik", "sic", "fp", "period", "filed", "tag", "qtrs", "prior", "value"]]


def build_sec(log=print):
    """SEC 재무제표 일괄 자료를 분기마다 받아 줄여 저장한다 (cache/fam_fs_{y}q{q}.csv.gz). 있으면 건너뛴다."""
    CACHE.mkdir(exist_ok=True)
    h = ds.sec_headers()
    y, q = FS_FIRST
    while (y, q) <= FS_LAST:
        out = CACHE / f"fam_fs_{y}q{q}.csv.gz"
        if not out.exists():
            blob = ds.download(ds.FS_URL.format(y=y, q=q), h)
            if blob is None:
                log(f"fs {y}q{q}: 없음/막힘")
            else:
                reduce_fs_annual(blob).to_csv(out, index=False)
                log(f"fs {y}q{q}: ok")
                time.sleep(0.3)
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)
    if not (CACHE / "tickers.csv").exists():
        ds.build_tickers()


def load_sec():
    """저장된 SEC 표를 하나로 (없으면 빈 표)."""
    files = sorted(CACHE.glob("fam_fs_*.csv.gz"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f, parse_dates=["period", "filed"], dtype={"cik": str, "sic": str}) for f in files], ignore_index=True)
    return df.drop_duplicates()


if __name__ == "__main__":
    what = set(sys.argv[1:]) or {"all"}
    if what & {"prices", "all"}:
        build_prices()
    if what & {"tbill", "all"}:
        build_tbill()
    if what & {"dividends", "all"}:
        build_dividends()
    if what & {"sec", "all"}:
        build_sec(lambda s: print(time.strftime("%H:%M:%S ") + s, flush=True))
