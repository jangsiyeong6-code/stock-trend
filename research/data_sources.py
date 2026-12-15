"""3차 실험용 무료 자료 내려받기·가공 (SEC 재무제표/내부자 거래 일괄 자료, FINRA 공매도 잔고, 거시지표).

원자료(zip)는 research/cache/ (git 제외)에 받아 작은 표로 줄인 뒤 지운다. 줄인 표만 캐시에 남는다.
SEC 에 보내는 User-Agent 는 환경변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽고, 출력·저장하지 않는다.

    python research/data_sources.py [fs] [insider] [short] [macro] [tickers]
"""

import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).resolve().parent / "cache"
FS_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets/{y}q{q}.zip"
INS_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
FINRA_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"
FIRST, LAST = (2016, 4), (2026, 4)

FS_TAGS = {
    "Assets", "StockholdersEquity", "NetIncomeLoss", "GrossProfit", "CostOfRevenue", "CostOfGoodsAndServicesSold",
    "Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet",
    "NetCashProvidedByUsedInOperatingActivities", "AssetsCurrent", "LiabilitiesCurrent", "LongTermDebtNoncurrent",
    "LongTermDebt", "EarningsPerShareDiluted", "EarningsPerShareBasic", "EntityCommonStockSharesOutstanding",
    "WeightedAverageNumberOfDilutedSharesOutstanding", "OperatingIncomeLoss",
}


def sec_headers():
    ua = os.environ.get("STOCK_TREND_SEC_USER_AGENT")
    if not ua:
        raise RuntimeError("환경변수 STOCK_TREND_SEC_USER_AGENT 가 필요합니다 (값은 출력하지 않습니다).")
    return {"User-Agent": ua}


def download(url, headers, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
        except Exception:
            time.sleep(3 * (i + 1))
    return None


def quarters():
    y, q = FIRST
    while (y, q) <= LAST:
        yield y, q
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)


def _date(col):
    return pd.to_datetime(col.astype("Int64").astype(str), format="%Y%m%d", errors="coerce")


def reduce_fs_zip(blob):
    """SEC 재무제표 자료 한 분기 -> 작은 long 표 (그 공시의 당기·전년 같은 시점 값만)."""
    z = zipfile.ZipFile(io.BytesIO(blob))
    sub = pd.read_csv(z.open("sub.txt"), sep="\t", usecols=["adsh", "cik", "form", "period", "fy", "fp", "filed"],
                      dtype=str)
    sub = sub[sub["form"].isin(["10-K", "10-Q"])].copy()
    sub["period"], sub["filed"] = pd.to_datetime(sub["period"], format="%Y%m%d", errors="coerce"), \
        pd.to_datetime(sub["filed"], format="%Y%m%d", errors="coerce")
    parts = []
    for chunk in pd.read_csv(z.open("num.txt"), sep="\t", chunksize=800_000, dtype=str,
                             usecols=lambda c: c in ("adsh", "tag", "version", "ddate", "qtrs", "uom", "segments", "coreg", "value")):
        chunk = chunk[chunk["tag"].isin(FS_TAGS) & chunk["adsh"].isin(sub["adsh"])]
        if "segments" in chunk:
            chunk = chunk[chunk["segments"].isna()]
        chunk = chunk[chunk["coreg"].isna()]
        parts.append(chunk[["adsh", "tag", "ddate", "qtrs", "value"]])
    num = pd.concat(parts)
    num["ddate"], num["qtrs"], num["value"] = _date(num["ddate"].astype(float)), num["qtrs"].astype(float), num["value"].astype(float)
    m = num.merge(sub, on="adsh")
    gap = (m["period"] - m["ddate"]).dt.days
    cover = m["tag"] == "EntityCommonStockSharesOutstanding"
    keep = cover | (gap.abs() <= 10) | ((gap - 365).abs() <= 12)      # 당기 시점 / 전년 같은 시점 (표지 주식 수는 따로)
    m = m[keep].copy()
    m["prior"] = ((gap - 365).abs() <= 12) & ~cover.reindex(m.index, fill_value=False)
    return m[["cik", "form", "fp", "period", "filed", "tag", "qtrs", "prior", "value"]]


def build_fs():
    CACHE.mkdir(exist_ok=True)
    h = sec_headers()
    for y, q in quarters():
        out = CACHE / f"fs_{y}q{q}.csv.gz"
        if out.exists():
            continue
        blob = download(FS_URL.format(y=y, q=q), h)
        if blob is None:
            print(f"fs {y}q{q}: 없음/막힘", flush=True)
            continue
        reduce_fs_zip(blob).to_csv(out, index=False)
        print(f"fs {y}q{q}: ok", flush=True)
        time.sleep(0.3)


def reduce_insider_zip(blob):
    z = zipfile.ZipFile(io.BytesIO(blob))
    read = lambda n, cols: pd.read_csv(z.open(n), sep="\t", dtype=str, usecols=lambda c: c in cols, quoting=3)
    sub = read("SUBMISSION.tsv", {"ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERTRADINGSYMBOL"})
    sub = sub[sub["DOCUMENT_TYPE"] == "4"]
    tr = read("NONDERIV_TRANS.tsv", {"ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"})
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
    ow = read("REPORTINGOWNER.tsv", {"ACCESSION_NUMBER", "RPTOWNERCIK"}).drop_duplicates("ACCESSION_NUMBER")
    d = tr.merge(sub, on="ACCESSION_NUMBER").merge(ow, on="ACCESSION_NUMBER", how="left")
    d["value"] = d["TRANS_SHARES"].astype(float) * d["TRANS_PRICEPERSHARE"].astype(float)
    d["filed"] = pd.to_datetime(d["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
    d["sign"] = np.where(d["TRANS_CODE"] == "P", 1.0, -1.0)
    return d.rename(columns={"ISSUERTRADINGSYMBOL": "ticker", "RPTOWNERCIK": "owner"})[
        ["ticker", "filed", "owner", "sign", "value"]].dropna()


def build_insider():
    CACHE.mkdir(exist_ok=True)
    h = sec_headers()
    for y, q in quarters():
        out = CACHE / f"ins_{y}q{q}.csv.gz"
        if out.exists():
            continue
        blob = download(INS_URL.format(y=y, q=q), h)
        if blob is None:
            print(f"insider {y}q{q}: 없음/막힘", flush=True)
            continue
        reduce_insider_zip(blob).to_csv(out, index=False)
        print(f"insider {y}q{q}: ok", flush=True)
        time.sleep(0.3)


def _short_for_anchor(anchor):
    h = {"User-Agent": "Mozilla/5.0 research"}
    for back in range(0, 5):
        day = anchor - pd.Timedelta(days=back)
        if day.weekday() >= 5:
            continue
        blob = download(FINRA_URL.format(d=day.strftime("%Y%m%d")), h, tries=1)
        if blob:
            try:
                return pd.read_csv(io.BytesIO(blob), sep="|", quoting=3, on_bad_lines="skip",
                                   usecols=["symbolCode", "currentShortPositionQuantity", "previousShortPositionQuantity",
                                            "daysToCoverQuantity", "settlementDate"])
            except Exception:
                return None                                   # 형식이 다른 파일은 건너뛴다
    return None


def build_short():
    """FINRA 격주 공매도 잔고 (2018~). 정산일이 주말·휴일이면 앞당겨지므로 15일/말일 앞뒤 며칠을 시도. 병렬로 받는다."""
    from concurrent.futures import ThreadPoolExecutor
    CACHE.mkdir(exist_ok=True)
    out = CACHE / "short_interest.csv.gz"
    if out.exists():
        return
    anchors = []
    for month in pd.period_range("2017-01", "2026-11", freq="M"):
        anchors += [month.start_time + pd.Timedelta(days=14), month.end_time.normalize()]
    with ThreadPoolExecutor(8) as ex:
        frames = [f for f in ex.map(_short_for_anchor, anchors) if f is not None]
    print("short files:", len(frames), flush=True)
    pd.concat(frames).drop_duplicates().to_csv(out, index=False)


def build_tickers():
    CACHE.mkdir(exist_ok=True)
    blob = download("https://www.sec.gov/files/company_tickers.json", sec_headers())
    d = pd.DataFrame(json.loads(blob).values())
    d[["ticker", "cik_str"]].rename(columns={"cik_str": "cik"}).to_csv(CACHE / "tickers.csv", index=False)


def build_macro():
    """주간(금요일 종가) 거시지표. VIX·10년·3개월 금리·달러지수·유가(yfinance), 신용 스프레드(FRED BAA10Y CSV), 긴 SPY(^GSPC)."""
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    syms = {"^VIX": "vix", "^TNX": "tnx", "^IRX": "irx", "DX-Y.NYB": "dxy", "CL=F": "oil", "^GSPC": "spx"}
    px = yf.download(list(syms), start="2000-01-01", auto_adjust=True, progress=False)["Close"].rename(columns=syms)
    # 하이일드(BAMLH0A0HYM2)는 FRED 공개 CSV에 최근 3년치만 있어, 전체 기간이 있는 Baa-10년국채 스프레드(BAA10Y)를 쓴다
    fred = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=BAA10Y", na_values=["."])
    fred.columns = ["date", "credit"]
    fred["date"] = pd.to_datetime(fred["date"])
    px = px.join(fred.set_index("date")["credit"], how="outer").ffill()
    px.index.name = "date"
    px.to_csv(CACHE / "macro_daily.csv")


def build_daily(chunk=60):
    """일별 시가·고가·저가·종가·거래량(yfinance, 수정주가) + SPY + VIX. 6차 연구용. cache/daily.pkl (필드 -> 날짜 x 종목)."""
    import pickle
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    w = pd.read_csv(CACHE.parent.parent / "data" / "weekly_prices.csv.gz", usecols=["symbol"], dtype={"symbol": str})
    syms = sorted(set(w["symbol"])) + ["SPY", "^VIX"]
    parts = {k: [] for k in ("Open", "High", "Low", "Close", "Volume")}
    failed = []
    for i in range(0, len(syms), chunk):
        part = syms[i:i + chunk]
        for attempt in range(3):
            try:
                d = yf.download(part, start="2016-10-01", auto_adjust=True, progress=False, group_by="column", threads=True)
                break
            except Exception as exc:  # noqa: BLE001
                print("retry", i, exc)
                d = None
        if d is None or d.empty:
            failed += part
            continue
        for k in parts:
            x = d[k] if isinstance(d.columns, pd.MultiIndex) else d[[k]].rename(columns={k: part[0]})
            parts[k].append(x.astype("float32"))
        print("daily", min(i + chunk, len(syms)), "/", len(syms), flush=True)
    out = {k: pd.concat(v, axis=1) for k, v in parts.items()}
    out["failed"] = failed
    with open(CACHE / "daily.pkl", "wb") as f:
        pickle.dump(out, f)


def build_analyst(workers=6):
    """애널리스트 등급 변경 이력(yfinance Ticker.upgrades_downgrades, 날짜 있음). cache/analyst.csv.gz. 6차 연구용."""
    import yfinance as yf
    from concurrent.futures import ThreadPoolExecutor
    CACHE.mkdir(exist_ok=True)
    w = pd.read_csv(CACHE.parent.parent / "data" / "weekly_prices.csv.gz", usecols=["symbol"], dtype={"symbol": str})
    syms = sorted(set(w["symbol"]))

    def one(sym):
        for _ in range(3):
            try:
                d = yf.Ticker(sym).upgrades_downgrades
                if d is None or d.empty:
                    return None
                d = d.reset_index().rename(columns={"GradeDate": "date"})
                d.insert(0, "ticker", sym)
                return d
            except Exception:  # noqa: BLE001
                import time
                time.sleep(2)
        return None

    with ThreadPoolExecutor(workers) as ex:
        parts = [d for d in ex.map(one, syms) if d is not None]
    pd.concat(parts, ignore_index=True).to_csv(CACHE / "analyst.csv.gz", index=False)
    print("analyst tickers with history:", len(parts), "of", len(syms))


def build_daily_long(chunk=60):
    """1999년부터의 일별 종가(수정주가, yfinance) + SPY + 변동성지수(^VIX, ^VIX9D, ^VIX3M). 7차 연구용. cache/daily_long.pkl.
    주의: 종목은 '지금' S&P 1500 에 있는 것들이라 생존 편향이 있다(그동안 망하거나 빠진 종목이 없음)."""
    import pickle
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    w = pd.read_csv(CACHE.parent.parent / "data" / "weekly_prices.csv.gz", usecols=["symbol"], dtype={"symbol": str})
    old_close, failed_before = None, []
    path = CACHE / "daily_long.pkl"
    if path.exists():                                     # 이미 받은 종목은 다시 받지 않는다 (종목 범위를 넓힐 때 새 종목만 추가)
        with open(path, "rb") as f:
            saved = pickle.load(f)
        old_close, failed_before = saved["Close"], saved.get("failed", [])
    have = set(old_close.columns) if old_close is not None else set()
    syms = [s for s in sorted(set(w["symbol"])) if s not in have and s not in failed_before]
    syms += [s for s in ("SPY", "^VIX", "^VIX9D", "^VIX3M") if s not in have]
    parts, failed = [], []
    for i in range(0, len(syms), chunk):
        part = syms[i:i + chunk]
        d = None
        for _ in range(3):
            try:
                d = yf.download([p.replace(".", "-") for p in part], start="1999-01-01", auto_adjust=True, progress=False, group_by="column", threads=True)
                break
            except Exception as exc:  # noqa: BLE001
                print("retry", i, exc)
        if d is None or d.empty:
            failed += part
            continue
        x = d["Close"] if isinstance(d.columns, pd.MultiIndex) else d[["Close"]].rename(columns={"Close": part[0].replace(".", "-")})
        x = x.rename(columns={p.replace(".", "-"): p for p in part})
        parts.append(x.astype("float32"))
        print("daily_long", min(i + chunk, len(syms)), "/", len(syms), flush=True)
    close = pd.concat(([old_close] if old_close is not None else []) + parts, axis=1).sort_index()
    close = close.loc[:, ~close.columns.duplicated()]
    with open(path, "wb") as f:
        pickle.dump({"Close": close, "failed": sorted(set(failed_before + failed))}, f)


SECTOR_ETFS = ["XLK", "XLF", "XLE", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC"]


def build_etf():
    """업종 ETF 11개 + IWM(소형주) + SPY 일별 종가(yfinance 수정주가, 1999~). 8차 연구용. cache/etf_long.pkl."""
    import pickle
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    d = yf.download(SECTOR_ETFS + ["IWM", "SPY"], start="1999-01-01", auto_adjust=True, progress=False, group_by="column")["Close"]
    with open(CACHE / "etf_long.pkl", "wb") as f:
        pickle.dump(d.sort_index().astype("float64"), f)
    print(d.notna().idxmax().to_dict())


def build_index_etf():
    """지수·업종 ETF(QQQ DIA IWM MDY IJH XLK XLF XLE XLV XLY XLP XLI XLB XLU) + SPY + ^VIX, ^VXN, ^VXD 일별 종가(yfinance 수정주가, 1999~).
    지수 확장 과거 시험(research/backtest_algo_indexes.py)용. cache/index_etf_long.pkl."""
    import pickle
    import yfinance as yf
    CACHE.mkdir(exist_ok=True)
    syms = "QQQ DIA IWM MDY IJH XLK XLF XLE XLV XLY XLP XLI XLB XLU SPY ^VIX ^VXN ^VXD".split()
    d = yf.download(syms, start="1999-01-01", auto_adjust=True, progress=False, group_by="column")["Close"]
    with open(CACHE / "index_etf_long.pkl", "wb") as f:
        pickle.dump(d.sort_index().astype("float64"), f)
    print(d.notna().idxmax().to_dict())


if __name__ == "__main__":
    steps = sys.argv[1:] or ["tickers", "macro", "fs", "insider", "short"]
    for s in steps:
        {"fs": build_fs, "insider": build_insider, "short": build_short, "macro": build_macro, "tickers": build_tickers, "daily": build_daily, "analyst": build_analyst, "daily_long": build_daily_long, "etf": build_etf, "index_etf": build_index_etf}[s]()
