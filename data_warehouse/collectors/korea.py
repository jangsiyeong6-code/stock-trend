"""한국 상장 종목·지수 일봉. 종목 목록은 FinanceDataReader(KRX 공개 목록, 상장폐지 포함), 시세는 yfinance(.KS/.KQ). 둘 다 안 되면 건너뛴다.
  kr_master       : code, name, market, status, listing_date, delist_date, delist_reason, yahoo_ticker
  kr_prices_daily : 미국 일봉과 같은 열 (ticker 는 야후 형식, 예 005930.KS)
"""
import pandas as pd

from .. import config
from ..config import log
from ..store import write_dataset
from . import yf_daily

SUFFIX = {"KOSPI": ".KS", "KOSDAQ": ".KQ", "KOSDAQ GLOBAL": ".KQ", "KONEX": ".KN"}
INDEXES = ["^KS11", "^KQ11", "^KS200", "KRW=X"]


def master_from_listing(listing, delisting=None):
    """FinanceDataReader 상장·폐지 목록 -> 마스터 표 (순수 함수, 시험 대상)."""
    a = listing.rename(columns={"Code": "code", "Name": "name", "Market": "market"})[["code", "name", "market"]].copy()
    a["status"] = "listed"
    a["listing_date"] = None
    a["delist_date"] = None
    a["delist_reason"] = None
    if delisting is not None and len(delisting):
        d = delisting.rename(columns={"Symbol": "code", "Name": "name", "Market": "market", "ListingDate": "listing_date",
                                      "DelistingDate": "delist_date", "Reason": "delist_reason"})
        d = d[["code", "name", "market", "listing_date", "delist_date", "delist_reason"]].copy()
        d["status"] = "delisted"
        d = d[~d["code"].isin(a["code"])]
        a = pd.concat([a, d], ignore_index=True)
    a["code"] = a["code"].astype(str).str.strip()
    a["yahoo_ticker"] = a.apply(lambda r: r["code"] + SUFFIX.get(str(r["market"]).upper(), ".KS"), axis=1)
    for c in ("listing_date", "delist_date"):
        a[c] = pd.to_datetime(a[c], errors="coerce").dt.date
    return a.drop_duplicates("code").reset_index(drop=True)


def run(deadline=None, incremental_days=None):
    try:
        import FinanceDataReader as fdr
        listing = fdr.StockListing("KRX")
        try:
            dl = fdr.StockListing("KRX-DELISTING")
        except Exception as e:  # noqa: BLE001
            log(f"한국 상장폐지 목록 못 받음 ({type(e).__name__})")
            dl = None
    except ImportError:
        log("FinanceDataReader 가 없어 한국 종목 목록을 건너뜀 (pip install finance-datareader)")
        return {"status": "skipped", "detail": "FinanceDataReader 없음"}
    except Exception as e:  # noqa: BLE001
        log(f"한국 종목 목록 막힘/실패: {type(e).__name__}")
        return {"status": "skipped", "detail": f"KRX 목록 실패 {type(e).__name__}"}
    m = master_from_listing(listing, dl)
    write_dataset("kr_master", m)
    log(f"kr_master {len(m):,}개 (폐지 {int((m.status == 'delisted').sum())})")
    order = m.sort_values(["status", "yahoo_ticker"], ascending=[True, True])          # 상장(listed) 먼저, 폐지(delisted)는 뒤에 (야후에 거의 없어 요청 한도를 잘 건드린다)
    tick = INDEXES + list(order["yahoo_ticker"])
    if incremental_days:
        start = (pd.Timestamp.today() - pd.Timedelta(days=incremental_days)).strftime("%Y-%m-%d")
        yf_daily.collect("kr_prices_daily", tick, batch=40, pause=5.0, deadline=deadline, start=start, tag=f"_incr_{pd.Timestamp.today():%Y%m%d}")
    else:
        yf_daily.collect("kr_prices_daily", tick, batch=40, pause=5.0, deadline=deadline)
    return {"status": "ok"}
