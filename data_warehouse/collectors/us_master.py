"""미국 증권 마스터: 현재 상장 전체(나스닥·NYSE·NYSE American·Cboe 등) + 알려진 상장폐지 종목.

출처(모두 무료): nasdaqtrader 종목 목록(nasdaqlisted/otherlisted), SEC company_tickers_exchange.json(티커-CIK-거래소),
SEC submissions(업종 SIC, 옛 이름·티커; sec_companies 표), 저장소의 data/delisted_events.csv (상장폐지일·사유).
  us_master          : ticker, yahoo_ticker, name, cik, exchange, is_etf, sic, sic_desc, status(listed/delisted), delist_date, delist_reason, first_price, last_price, source
  us_ticker_history  : cik, ticker, exchange, first_seen, last_seen, source   (스냅샷을 쌓아 가는 표: 매주 갱신하면 이력이 늘어난다)
"""
import io
import json
from datetime import date

import pandas as pd

from .. import config
from ..config import log, REPO
from ..store import write_dataset

NASDAQ = "https://www.nasdaqtrader.com/dynamic/SymDir/nasdaqlisted.txt"
OTHER = "https://www.nasdaqtrader.com/dynamic/SymDir/otherlisted.txt"
SEC_TICKERS = "https://www.sec.gov/files/company_tickers_exchange.json"
EXCH = {"A": "NYSE American", "N": "NYSE", "P": "NYSE Arca", "Z": "Cboe BZX", "V": "IEX"}


def yahoo(sym):
    return str(sym).strip().replace(".", "-").replace("/", "-")


def parse_nasdaq_files(nas_text, oth_text):
    """nasdaqtrader 두 파일 -> DataFrame(ticker, name, exchange, is_etf). 테스트 종목·특수 기호 종목은 뺀다. 순수 함수."""
    rows = []
    n = pd.read_csv(io.StringIO(nas_text), sep="|", dtype=str).dropna(subset=["Symbol"])
    n = n[~n["Symbol"].str.startswith("File Creation")]
    for _, r in n.iterrows():
        if r.get("Test Issue") == "Y":
            continue
        rows.append((r["Symbol"], r["Security Name"], "NASDAQ", r.get("ETF") == "Y"))
    o = pd.read_csv(io.StringIO(oth_text), sep="|", dtype=str).dropna(subset=["ACT Symbol"])
    o = o[~o["ACT Symbol"].str.startswith("File Creation")]
    for _, r in o.iterrows():
        if r.get("Test Issue") == "Y":
            continue
        rows.append((r["ACT Symbol"], r["Security Name"], EXCH.get(r["Exchange"], r["Exchange"]), r.get("ETF") == "Y"))
    df = pd.DataFrame(rows, columns=["ticker", "name", "exchange", "is_etf"])
    df = df[~df["ticker"].str.contains(r"[\$\^\s]", regex=True)]
    return df.drop_duplicates("ticker").reset_index(drop=True)


def fetch_listed():
    nas = config.http_get(NASDAQ).decode("utf-8", "replace")
    oth = config.http_get(OTHER).decode("utf-8", "replace")
    return parse_nasdaq_files(nas, oth)


def fetch_sec_tickers():
    d = json.loads(config.sec_get(SEC_TICKERS))
    return pd.DataFrame(d["data"], columns=d["fields"]).rename(columns={"exchange": "sec_exchange"})


def delisted_table():
    p = REPO / "data" / "delisted_events.csv"
    if not p.exists():
        return pd.DataFrame(columns=["cik", "ticker", "name", "sic", "sic_desc", "delist_date", "reason"])
    d = pd.read_csv(p)
    d = d.rename(columns={"reason": "delist_reason"})
    d = d[["cik", "ticker", "name", "sic", "sic_desc", "delist_date", "delist_reason"]].dropna(subset=["ticker"])
    d["ticker"] = d["ticker"].astype(str).str.strip()
    d = d[d["ticker"].str.fullmatch(r"[A-Za-z0-9.\-]{1,10}(@[0-9]{1,10})?")]                 # '(NYSE:FBC)' 같은 지저분한 값은 뺀다
    d["sic"] = pd.to_numeric(d["sic"], errors="coerce").astype("Int64").astype("string")
    return d


def build_master(listed, sec, delisted, companies=None, today=None):
    """세 출처를 합쳐 마스터 표를 만든다. 순수 함수 (시험 대상)."""
    today = today or date.today()
    m = listed.merge(sec[["ticker", "cik", "sec_exchange"]].rename(columns={"ticker": "_t"}), left_on="ticker", right_on="_t", how="left").drop(columns="_t")
    m["status"] = "listed"
    m["source"] = "nasdaqtrader"
    extra = sec[~sec["ticker"].isin(m["ticker"])].copy()           # SEC 에는 있고 목록 파일엔 없는 것 (OTC 등)
    if len(extra):
        extra = extra.assign(exchange=extra["sec_exchange"], is_etf=False, status="listed", source="sec")
        m = pd.concat([m, extra[["ticker", "name", "exchange", "is_etf", "cik", "sec_exchange", "status", "source"]]], ignore_index=True)
    d = delisted[~delisted["ticker"].isin(m["ticker"])].copy()
    d = d.assign(exchange=None, is_etf=False, status="delisted", source="delisted_events")
    m = pd.concat([m, d[["ticker", "name", "exchange", "is_etf", "cik", "status", "source", "sic", "sic_desc", "delist_date", "delist_reason"]]], ignore_index=True)
    dd = delisted.drop_duplicates("ticker").set_index("ticker")
    for c in ("delist_date", "delist_reason"):
        if c not in m:
            m[c] = None
        m[c] = m[c].where(m[c].notna(), m["ticker"].map(dd[c]))
    listed_now = m["status"] == "listed"                                  # 상장 중인 종목에는 폐지일을 두지 않는다 (같은 코드를 다른 회사가 쓰거나 거래소만 옮긴 경우)
    m.loc[listed_now, ["delist_date", "delist_reason"]] = None
    m["yahoo_ticker"] = m["ticker"].map(yahoo)
    m["cik"] = pd.to_numeric(m["cik"], errors="coerce").astype("Int64")
    if companies is not None and len(companies):
        c = companies.drop_duplicates("cik").set_index("cik")
        for col in ("sic", "sic_desc"):
            fill = m["cik"].map(c[col]) if col in c else None
            m[col] = (m[col] if col in m else pd.Series(index=m.index, dtype=object)).where(lambda s: s.notna(), fill)
    for col in ("sic", "sic_desc", "first_price", "last_price"):
        if col not in m:
            m[col] = None
    m["sic"] = m["sic"].astype("string")
    out = ["ticker", "yahoo_ticker", "name", "cik", "exchange", "is_etf", "sic", "sic_desc", "status", "delist_date", "delist_reason", "first_price", "last_price", "source"]
    return m[out].sort_values("ticker").reset_index(drop=True)


def merge_history(old, snap, today):
    """티커 이력: 스냅샷에 보이면 last_seen 을 오늘로, 처음 보이면 first_seen 도 오늘로. 순수 함수."""
    snap = snap.dropna(subset=["cik", "ticker"]).drop_duplicates(["cik", "ticker"]).copy()
    snap["last_seen"] = today
    snap["first_seen"] = today
    if old is None or old.empty:
        snap["cik"] = snap["cik"].astype("int64")
        return snap[["cik", "ticker", "exchange", "first_seen", "last_seen", "source"]]
    allr = pd.concat([old, snap[old.columns]], ignore_index=True)
    g = allr.groupby(["cik", "ticker"], as_index=False).agg(exchange=("exchange", "last"), first_seen=("first_seen", "min"),
                                                          last_seen=("last_seen", "max"), source=("source", "last"))
    return g


def run(price_range=None):
    """price_range: {ticker: (first_date, last_date)} 를 주면 마스터에 첫·마지막 가격일을 채운다."""
    from .. import store
    today = date.today()
    listed = fetch_listed()
    sec = fetch_sec_tickers()
    comp = None
    cdir = config.root() / "sec_companies"
    if cdir.exists() and list(cdir.glob("*.parquet")):
        comp = pd.concat([pd.read_parquet(f, columns=["cik", "sic", "sic_desc"]) for f in sorted(cdir.glob("*.parquet"))])
    m = build_master(listed, sec, delisted_table(), comp, today)
    if price_range:
        m["first_price"] = m["yahoo_ticker"].map(lambda t: price_range.get(t, (None, None))[0])
        m["last_price"] = m["yahoo_ticker"].map(lambda t: price_range.get(t, (None, None))[1])
    m["delist_date"] = pd.to_datetime(m["delist_date"], errors="coerce").dt.date
    write_dataset("us_master", m)
    snap = sec.rename(columns={"sec_exchange": "exchange"})[["cik", "ticker", "exchange"]].assign(source="sec_company_tickers")
    hp = config.root() / "us_ticker_history" / "data.parquet"
    old = pd.read_parquet(hp) if hp.exists() else None
    h = merge_history(old, snap, today)
    dl = delisted_table()
    if len(dl):                                                    # 저장소가 아는 폐지 종목의 마지막 확인일
        extra = dl.rename(columns={"delist_date": "last_seen"})[["cik", "ticker", "last_seen"]].assign(exchange=None, first_seen=None, source="delisted_events")
        h = pd.concat([h, extra[h.columns]], ignore_index=True).drop_duplicates(["cik", "ticker"], keep="first")
    for c in ("first_seen", "last_seen"):
        h[c] = pd.to_datetime(h[c], errors="coerce").dt.date
    h["cik"] = pd.to_numeric(h["cik"], errors="coerce").astype("Int64")
    write_dataset("us_ticker_history", h)
    log(f"us_master {len(m):,}개 (상장 {int((m.status == 'listed').sum()):,}, 폐지 {int((m.status == 'delisted').sum()):,}), 티커 이력 {len(h):,}행")
    return m
