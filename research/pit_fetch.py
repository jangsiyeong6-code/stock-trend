"""시점별 종목 목록(point-in-time universe) 재료 내려받기 — 무료 자료만, 규칙 기반 (AI 호출 없음).

    python research/pit_fetch.py finra      # FINRA 격주 공매도 잔고 파일 전부 (거래소 상장 종목 목록: 2017-12-29 ~)
    python research/pit_fetch.py sec        # SEC frames: 발행주식수(표지)·공개 유통 시가총액 (전 회사) + 티커표
    python research/pit_fetch.py market     # VIX·BAA10Y 신용 스프레드·SPY (큰 하락 모델 입력)
    python research/pit_fetch.py all

원자료는 research/cache/pit/ (git 제외). SEC User-Agent 는 환경 변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽고 출력하지 않는다.
"""
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
CACHE = HERE / "cache" / "pit"
UA_ENV = "STOCK_TREND_SEC_USER_AGENT"
FINRA_UA = "Mozilla/5.0 (research; stock-trend)"
FINRA_SI_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"
SEC_GAP = 0.15
_last = [0.0]


def http_get(url, headers, tries=3, timeout=120, sec=False):
    for i in range(tries):
        if sec:
            w = SEC_GAP - (time.monotonic() - _last[0])
            if w > 0:
                time.sleep(w)
            _last[0] = time.monotonic()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                if i == 0:
                    time.sleep(2)
                    continue
                return None
            time.sleep(4 * (i + 1))
        except Exception:                                    # noqa: BLE001
            time.sleep(4 * (i + 1))
    return None


def sec_headers():
    ua = os.environ.get(UA_ENV, "").strip()
    if not ua:
        raise SystemExit(f"환경 변수 {UA_ENV} 가 없습니다")
    return {"User-Agent": ua}


# ---------------------------------------------------------------- FINRA

def anchor_days(start, end):
    """정산일 후보: 매달 15일과 말일, 주말이면 앞 영업일."""
    out = []
    for m in pd.period_range(start, end, freq="M"):
        for d in (pd.Timestamp(m.year, m.month, 15), m.end_time.normalize()):
            while d.weekday() >= 5:
                d -= pd.Timedelta(days=1)
            out.append(d)
    return sorted(set(out))


def stage_finra():
    d = CACHE / "finra"
    d.mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.today().normalize()
    days = [x for x in anchor_days("2017-12-01", today) if pd.Timestamp("2017-12-29") <= x <= today]

    def one(day):
        f = d / f"shrt{day:%Y%m%d}.csv.gz"
        if f.exists():
            return day, True
        for dd in (day, day - pd.Timedelta(days=1), day - pd.Timedelta(days=2)):         # 휴일이면 하루 앞 파일
            b = http_get(FINRA_SI_URL.format(d=f"{dd:%Y%m%d}"), {"User-Agent": FINRA_UA}, tries=2)
            if b:
                txt = b.decode("utf-8", "replace").replace('"', "")
                df = pd.read_csv(io.StringIO(txt), sep="|", dtype=str)
                df = df[["symbolCode", "issueName", "marketClassCode", "currentShortPositionQuantity", "averageDailyVolumeQuantity", "settlementDate"]]
                df.to_csv(f, index=False, compression="gzip")
                return day, True
        return day, False

    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, days))
    miss = [str(x[0].date()) for x in res if not x[1]]
    print(f"FINRA 파일 {sum(1 for x in res if x[1])}/{len(res)}개, 못 받음: {miss}")


# ---------------------------------------------------------------- SEC frames

def stage_sec():
    h = sec_headers()
    (CACHE / "frames").mkdir(parents=True, exist_ok=True)
    today = pd.Timestamp.today()
    b = http_get("https://www.sec.gov/files/company_tickers.json", h, sec=True)
    if b:
        (CACHE / "company_tickers.json").write_bytes(b)
    jobs = []
    for y in range(2009, today.year + 1):
        for q in range(1, 5):
            if pd.Timestamp(y, 3 * q - 2, 1) > today:
                continue
            jobs.append(("shares", f"https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json", f"sh_{y}q{q}.json", y, q))
            jobs.append(("float", f"https://data.sec.gov/api/xbrl/frames/dei/EntityPublicFloat/USD/CY{y}Q{q}I.json", f"fl_{y}q{q}.json", y, q))
    for kind, url, name, y, q in jobs:
        f = CACHE / "frames" / name
        stale = (today - pd.Timestamp(y, 3 * q, 1)).days < 150
        if f.exists() and not stale:
            continue
        b = http_get(url, h, sec=True)
        if b:
            f.write_bytes(b)
    out = {"shares": [], "float": []}
    for kind, url, name, y, q in jobs:
        f = CACHE / "frames" / name
        if f.exists():
            for r in json.loads(f.read_text(encoding="utf-8")).get("data", []):
                out[kind].append((int(r["cik"]), r.get("entityName", ""), r["end"], r["val"], r.get("accn", "")))
    for kind in out:
        df = pd.DataFrame(out[kind], columns=["cik", "name", "end", "val", "accn"]).drop_duplicates(["cik", "end"], keep="last")
        df.to_csv(CACHE / f"{kind}_all.csv.gz", index=False, compression="gzip")
        print(kind, len(df), "행, 회사", df["cik"].nunique())


# ---------------------------------------------------------------- 시장 입력

def stage_market():
    import yfinance as yf
    sys.path.insert(0, str(ROOT))
    import drop_model as dm
    v = yf.download("^VIX", start="2016-01-01", progress=False, auto_adjust=False)["Close"]
    s = yf.download("SPY", start="2016-01-01", progress=False, auto_adjust=True)["Close"]
    for n, x, col in (("vix", v, "vix"), ("spy", s, "spy")):
        x = x.iloc[:, 0] if hasattr(x, "columns") else x
        x.rename(col).to_frame().to_csv(CACHE / f"{n}.csv")
    cr = dm.fetch_credit(timeout=60)
    if cr is not None:
        cr.rename("credit").to_frame().to_csv(CACHE / "credit.csv")
    print("market ok", cr is not None)


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    a = sys.argv[1:] or ["all"]
    for s in (["finra", "sec", "market"] if "all" in a else a):
        {"finra": stage_finra, "sec": stage_sec, "market": stage_market}.get(s, lambda: None)()
