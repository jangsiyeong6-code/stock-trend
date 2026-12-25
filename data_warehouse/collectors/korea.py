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
    order = m.sort_values(["status", "yahoo_ticker"], ascending=[False, True])          # 상장(listed) 먼저, 폐지(delisted)는 뒤에 (야후에 거의 없어 요청 한도를 잘 건드린다)
    tick = INDEXES + list(order["yahoo_ticker"])
    if incremental_days:
        from ..jobs import weekly_prices
        weekly_prices("kr_prices_daily", INDEXES + list(m[m["status"] == "listed"]["yahoo_ticker"]), incremental_days, deadline)
    else:
        yf_daily.collect("kr_prices_daily", tick, batch=40, pause=5.0, deadline=deadline)
    return {"status": "ok"}


# ---------------------------------------------------------------- 네이버(FinanceDataReader) 보충: 상장폐지·야후에 없는 종목
NAVER_COLS = ["ticker", "date", "open", "high", "low", "close", "volume", "change", "source"]


def naver_frame(df, ticker):
    """FinanceDataReader(네이버) 일봉 -> 창고 열. 순수 함수. 가격은 분할 등을 반영한 수정 가격."""
    if df is None or df.empty:
        return pd.DataFrame(columns=NAVER_COLS)
    x = df.rename(columns=str.lower).reset_index()
    x = x.rename(columns={x.columns[0]: "date"})
    x["date"] = pd.to_datetime(x["date"]).dt.date
    for c in ("open", "high", "low", "close", "volume", "change"):
        if c not in x:
            x[c] = float("nan")
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x.insert(0, "ticker", ticker)
    x["source"] = "naver"
    return x[NAVER_COLS].drop_duplicates("date")


def naver_history(fdr, code, windows=((1990, 2004), (2005, 2014), (2015, 2030))):
    """네이버는 한 번에 3000행까지만 주므로 기간을 나눠 받아 합친다."""
    parts = []
    for a, b in windows:
        try:
            r = fdr.DataReader(code, f"{a}-01-01", f"{b}-12-31")
        except Exception:  # noqa: BLE001
            r = None
        if r is not None and len(r):
            parts.append(r)
    return pd.concat(parts) if parts else None


def naver_fill(deadline=None, batch=100, sleep=0.25):
    """상장폐지 한국 종목(6자리 코드)과 야후에 없던 한국 종목의 일봉을 네이버에서 받아 kr_delisted_prices_daily 에 저장. 이어받기 가능."""
    import time as _t
    try:
        import FinanceDataReader as fdr
    except ImportError:
        return {"status": "skipped", "detail": "FinanceDataReader 없음"}
    from ..config import dataset_dir, check_room
    from ..store import write_parquet
    m = pd.read_parquet(config.root() / "kr_master" / "data.parquet")
    yst = config.load_state("kr_prices_daily")
    have_yahoo = set(yst.get("done", [])) - set(yst.get("no_data", []))
    todo = m[m["code"].str.fullmatch(r"\d{6}") & ~m["yahoo_ticker"].isin(have_yahoo)]
    st = config.load_state("kr_naver")
    done, empty = set(st.get("done", [])), set(st.get("empty", []))
    todo = todo[~todo["code"].isin(done)]
    out = dataset_dir("kr_delisted_prices_daily")
    n = st.get("batches", 0)
    log(f"네이버 보충: 대상 {len(todo)}개 남음 (이미 {len(done)}개)")
    codes = list(todo["code"])
    for i in range(0, len(codes), batch):
        if deadline and _t.monotonic() > deadline:
            break
        check_room(expected_bytes=20 * 1024 * 1024)
        frames = []
        for code in codes[i:i + batch]:
            tk = m.loc[m["code"] == code, "yahoo_ticker"].iloc[0]
            f = naver_frame(naver_history(fdr, code), tk)
            if len(f):
                frames.append(f)
            else:
                empty.add(code)
            done.add(code)
            _t.sleep(sleep)
        n += 1
        if frames:
            write_parquet(pd.concat(frames, ignore_index=True), out / f"b_{n:05d}.parquet", sort=["ticker", "date"])
        st.update(done=sorted(done), empty=sorted(empty), batches=n)
        config.save_state("kr_naver", st)
        log(f"네이버 보충: {len(done)}개 처리, 자료 없음 {len(empty)}개")
    return {"status": "ok"}
