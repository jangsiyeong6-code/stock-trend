"""새 자료 C: SEC 공시 사건 · 실적/재무(XBRL) · 시장 전체 포지셔닝(VIX 기간구조, 풋/콜, CFTC) 수집기. 규칙 기반 집계만 한다 (AI/LLM 호출 없음, 무료 자료만).

    python collect_filings_earnings.py all             # 아래 전부 (주간 업데이트가 이걸 부른다)
    python collect_filings_earnings.py market          # SEC 가 필요 없는 시장 단계만
    python collect_filings_earnings.py filings facts   # SEC 단계 (STOCK_TREND_SEC_USER_AGENT 필요)

단계      원자료                                                                 결과 (data/)
 filings  SEC 'submissions' 일괄 zip (회사별 전체 공시 목록: 서식 종류·8-K 항목 번호)    filings_events_weekly.csv.gz
 facts    SEC 'companyfacts' 일괄 zip (XBRL: EPS·매출·이익·자산·부채 ...)               fundamentals_quarterly.csv.gz
 market   CBOE VIX9D/VIX/VIX3M/VIX6M, CBOE 풋/콜 비율, CFTC 선물 투자자 포지션(TFF)      market_positioning_weekly.csv.gz

원자료(zip, 합쳐서 약 3GB)는 research/cache/c/ (git 제외)에만 받고 줄인 표만 data/ 에 남긴다. 다시 만들려면 이 명령을 그대로 다시 돌리면 된다
(받은 지 6일이 안 된 zip 은 다시 받지 않는다). 시간은 내려받기 포함 10~20분.
미래 정보 방지: 공시는 '접수일'(filingDate) 기준이고, 재무 값은 그 값이 처음 공시된 접수일(가장 이른 filed)을 공개 시점으로 쓴다(나중에 정정된 값은 쓰지 않는다).
CFTC 는 화요일 기준 자료가 금요일에 공개되므로 공개일(= 기준일 + 3일)로 쓴다. 풋/콜 무료 이력은 2019-10-04 에서 끝난다(그 뒤는 CBOE 가 파일로 주지 않는다).
SEC 에 보내는 User-Agent 는 환경 변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽고 출력·저장하지 않는다 (없으면 SEC 단계는 건너뜀: 종료 코드 3).
"""
import argparse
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

import collect_short_insider_13f as base

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "research" / "cache" / "c"
SUBM_URL = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
FACTS_URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
CIK_URL = base.TICKERS_URL
CBOE_VIX = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{n}_History.csv"
CBOE_PC = "https://cdn.cboe.com/resources/options/volume_and_call_put_ratios/{n}.csv"
CFTC_URL = "https://www.cftc.gov/files/dea/history/fut_fin_txt_{y}.zip"
BROWSER_UA = {"User-Agent": "Mozilla/5.0 (research; stock-trend)"}
FIRST_FILING = pd.Timestamp("2016-01-01")                  # 가격 자료(2016-12~)보다 앞서 1년 + 여유
FIRST_FACT_END = pd.Timestamp("2012-01-01")
CACHE_DAYS = 6

# 8-K 항목 번호 -> 열 이름 (규칙: 접수된 8-K 의 items 문자열에 그 번호가 들어 있으면 1건)
ITEMS = {"4.01": "i401", "4.02": "i402", "5.02": "i502", "3.01": "i301", "1.03": "i103", "2.06": "i206", "2.02": "i202"}
EVENT_COLS = ["nt10k", "nt10q", *ITEMS.values(), "s3", "b424"]

# XBRL 개념 (앞에 있는 것을 우선; 해마다 회사가 바꿔 쓰므로 분기마다 앞에서부터 처음 있는 값). 흐름 = 기간 값(분기로 풀어 쓴다), 시점 = 분기말 값
FLOWS = {"eps": ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted", "EarningsPerShareBasic"],
         "rev": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "RevenueFromContractWithCustomerIncludingAssessedTax",
                 "SalesRevenueNet", "SalesRevenueGoodsNet"],
         "ni": ["NetIncomeLoss", "ProfitLoss"],
         "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
         "opinc": ["OperatingIncomeLoss"],
         "intexp": ["InterestExpense", "InterestExpenseDebt", "InterestAndDebtExpense"],
         "dsh": ["WeightedAverageNumberOfDilutedSharesOutstanding", "WeightedAverageNumberOfSharesOutstandingBasic"]}
STOCKS = {"assets": ["Assets"], "liab": ["Liabilities"], "equity": ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
          "ca": ["AssetsCurrent"], "cl": ["LiabilitiesCurrent"], "ltd": ["LongTermDebtNoncurrent", "LongTermDebt"],
          "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"],
          "re": ["RetainedEarningsAccumulatedDeficit"]}
SPEC_COLS = ["ticker", "end", "avail", *FLOWS, *STOCKS]


# ---------------------------------------------------------------- 순수 함수 (tests/test_collect_filings_earnings.py 에서 시험)

def classify_filing(form, items):
    """서류 한 건 -> 열 이름 목록. 서식 종류와 8-K 항목 번호만 본다(본문은 읽지 않는다)."""
    f = str(form or "").strip().upper()
    out = []
    if f in ("NT 10-K", "NT 10-K/A", "NT 10-KT"):
        out.append("nt10k")
    elif f in ("NT 10-Q", "NT 10-Q/A"):
        out.append("nt10q")
    elif f == "8-K":
        have = {x.strip() for x in str(items or "").split(",")}
        out += [col for it, col in ITEMS.items() if it in have]
    elif f in ("S-3", "S-3ASR", "S-3/A"):
        out.append("s3")
    elif f in ("424B1", "424B3", "424B4", "424B5"):          # 424B2 는 은행의 구조화 채권이 대부분이라 주식 희석 신호가 아니다 -> 뺀다
        out.append("b424")
    return out


def filings_from_json(d, tickers, first=FIRST_FILING):
    """submissions JSON 한 개(전체 또는 추가 파일) -> (ticker, filed, col) 행들."""
    r = d.get("filings", {}).get("recent", d)
    forms, dates = r.get("form", []), r.get("filingDate", [])
    items = r.get("items") or [""] * len(forms)
    rows = []
    for form, dt, it in zip(forms, dates, items):
        if dt < str(first.date()):
            continue
        for c in classify_filing(form, it):
            rows += [(t, dt, c) for t in tickers]
    return rows


def weekly_events(rows):
    """(ticker, filed, col) -> 주(일요일 시작, 접수일 기준)·종목별 건수 표. 건수가 있는 주만 행."""
    if not len(rows):
        return pd.DataFrame(columns=["week", "ticker", *EVENT_COLS])
    d = pd.DataFrame(rows, columns=["ticker", "filed", "col"])
    d["week"] = base.week_start(d["filed"])
    g = d.groupby(["week", "ticker", "col"]).size().unstack("col").fillna(0).astype(int)
    for c in EVENT_COLS:
        if c not in g:
            g[c] = 0
    return g[EVENT_COLS].reset_index().sort_values(["ticker", "week"]).reset_index(drop=True)


def _bucket(start, end):
    n = (pd.Timestamp(end) - pd.Timestamp(start)).days
    return 3 if 80 <= n <= 100 else 6 if 170 <= n <= 200 else 9 if 260 <= n <= 290 else 12 if 350 <= n <= 380 else None


def quarterize(facts, direct_only=False):
    """기간 값(누적 포함) -> 분기 값 {end: (val, avail)}.
    같은 (start, end) 가 여러 번 공시되면 가장 먼저 공시된 값(정정 전). 분기 길이(약 3개월) 값은 그대로,
    아니면 같은 회계연도 시작의 누적값 차이(6개월-3개월, 9-6, 12-9). avail = 두 값 중 늦은 접수일."""
    e = {}
    for f in facts:
        if not f.get("start") or f.get("val") is None:
            continue
        k = (f["start"], f["end"])
        if k not in e or f["filed"] < e[k][1]:
            e[k] = (f["val"], f["filed"])
    by_start = {}
    for (s, en), (v, fl) in e.items():
        b = _bucket(s, en)
        if b:
            by_start.setdefault(s, {})[b] = (en, v, fl)
    out = {}
    for m in by_start.values():
        for b in () if direct_only else (6, 9, 12):
            if b in m and (b - 3) in m:
                en, v, fl = m[b]
                _, pv, pf = m[b - 3]
                out[en] = (v - pv, max(fl, pf))
    for m in by_start.values():                       # 3개월짜리 직접 값이 있으면 그것이 우선
        if 3 in m:
            out[m[3][0]] = (m[3][1], m[3][2])
    return out


def instants(facts):
    """시점 값 -> {end: (val, avail)} (가장 먼저 공시된 값)."""
    out = {}
    for f in facts:
        if f.get("start") or f.get("val") is None:
            continue
        if f["end"] not in out or f["filed"] < out[f["end"]][1]:
            out[f["end"]] = (f["val"], f["filed"])
    return out


def merged(gaap, names, unit, fn):
    """개념 후보를 앞에서부터 보며, 앞 개념에 없는 분기만 뒤 개념으로 채운다."""
    out = {}
    for nme in names:
        facts = gaap.get(nme, {}).get("units", {}).get(unit, [])
        for en, v in fn(facts).items():
            out.setdefault(en, v)
    return out


def company_rows(ticker, d):
    """companyfacts JSON 한 개 -> 분기별 행 (ticker, end, avail, 흐름들, 시점들)."""
    gaap = d.get("facts", {}).get("us-gaap", {})
    cols = {}
    for k, names in FLOWS.items():
        # 가중평균 주식수는 더하고 뺄 수 없으므로 분기 길이로 공시된 값만 쓴다 (4분기는 비어 있다)
        fn = (lambda f: quarterize(f, direct_only=True)) if k == "dsh" else quarterize
        cols[k] = merged(gaap, names, "USD/shares" if k == "eps" else "shares" if k == "dsh" else "USD", fn)
    for k, names in STOCKS.items():
        cols[k] = merged(gaap, names, "USD", instants)
    ends = sorted({en for k in ("eps", "ni") for en in cols[k]})
    rows = []
    for en in ends:
        if en < str(FIRST_FACT_END.date()):
            continue
        r = {"ticker": ticker, "end": en}
        avail = []
        for k, m in cols.items():
            if en in m:
                r[k] = m[en][0]
                avail.append(m[en][1])
        r["avail"] = max(avail)
        rows.append(r)
    return rows


def compact_facts(rows):
    d = pd.DataFrame(rows)
    if d.empty:
        return pd.DataFrame(columns=SPEC_COLS)
    for c in SPEC_COLS:
        if c not in d:
            d[c] = np.nan
    d = d[SPEC_COLS].copy()
    d["end"] = pd.to_datetime(d["end"])
    d["avail"] = pd.to_datetime(d["avail"])
    d["eps"] = d["eps"].round(4)
    for c in ["rev", "ni", "cfo", "opinc", "intexp", "dsh", *STOCKS]:
        d[c] = d[c].round(0)
    return d.sort_values(["ticker", "end"]).drop_duplicates(["ticker", "end"], keep="last").reset_index(drop=True)


def read_cboe_vix(text):
    d = pd.read_csv(io.StringIO(text))
    d.columns = [c.strip().upper() for c in d.columns]
    d["DATE"] = pd.to_datetime(d["DATE"], format="%m/%d/%Y", errors="coerce")
    return d.dropna(subset=["DATE"]).set_index("DATE")["CLOSE"].astype(float).sort_index()


def read_cboe_pc(text):
    """CBOE 풋/콜 CSV: 머리말 몇 줄 뒤 'DATE,...' 줄부터 표. 풋/콜 비율 열을 돌려준다."""
    lines = text.splitlines()
    i = next((k for k, ln in enumerate(lines) if ln.strip().upper().startswith("DATE")), None)
    if i is None:
        return pd.Series(dtype=float)
    d = pd.read_csv(io.StringIO("\n".join(lines[i:])), skipinitialspace=True)
    d.columns = [c.strip().upper() for c in d.columns]
    col = next((c for c in d.columns if c.startswith("P/C")), None)
    if col is None:
        return pd.Series(dtype=float)
    d["DATE"] = pd.to_datetime(d["DATE"], format="%m/%d/%Y", errors="coerce")
    return pd.to_numeric(d.dropna(subset=["DATE"]).set_index("DATE")[col], errors="coerce").dropna().sort_index()


COT_MARKETS = {"es": ("E-MINI S&P 500 -", "E-MINI S&P 500 STOCK INDEX -"),           # 이름이 해마다 조금씩 바뀐다
               "nq": ("NASDAQ MINI -", "NASDAQ-100 STOCK INDEX (MINI) -")}


def parse_cot(text):
    """CFTC TFF 선물 전용 파일 -> 공개일(기준일 + 3일)별, 시장마다 레버리지 펀드·자산운용사의 (순롱 - 순숏) / 미결제약정."""
    d = pd.read_csv(io.StringIO(text), dtype=str)
    d.columns = [c.strip().strip('"') for c in d.columns]
    d["Market_and_Exchange_Names"] = d["Market_and_Exchange_Names"].str.strip().str.upper()
    out = []
    for key, pat in COT_MARKETS.items():
        m = d[d["Market_and_Exchange_Names"].str.startswith(pat)].copy()   # pat 은 이름 시작 문자열들의 튜플
        if m.empty:
            continue
        oi = pd.to_numeric(m["Open_Interest_All"], errors="coerce")

        def num(c, m=m):
            return pd.to_numeric(m[c], errors="coerce")
        r = pd.DataFrame({"asof": pd.to_datetime(m["Report_Date_as_YYYY-MM-DD"]),
                          f"cot_{key}_lev": (num("Lev_Money_Positions_Long_All") - num("Lev_Money_Positions_Short_All")) / oi,
                          f"cot_{key}_am": (num("Asset_Mgr_Positions_Long_All") - num("Asset_Mgr_Positions_Short_All")) / oi})
        out.append(r.groupby("asof").mean())
    if not out:
        return pd.DataFrame()
    o = pd.concat(out, axis=1).sort_index()
    o.index = o.index + pd.Timedelta(days=3)
    return o.rename_axis("avail")


def weekly_last(s, weeks):
    """일별/불규칙 계열 -> 주(일요일 시작)별 '그 주 마지막 값'."""
    w = base.week_start(pd.Series(s.index, index=s.index))
    return s.groupby(w.to_numpy()).last().reindex(weeks)


def market_weekly(vix, pc, cot):
    """vix, pc: {이름: 일별 계열}, cot: parse_cot 결과 -> 주별 표."""
    start = pd.Timestamp("2010-01-03")
    hi = max(s.index.max() for s in vix.values())
    weeks = pd.date_range(start, base.week_start(pd.Series([hi]))[0], freq="7D")
    out = pd.DataFrame(index=weeks)
    for k, s in {**vix, **pc}.items():
        out[k] = weekly_last(s, weeks)
    for c in cot.columns if len(cot) else []:
        out[c] = weekly_last(cot[c].dropna(), weeks)
    out.index.name = "week"
    return out.round(5).reset_index()


# ---------------------------------------------------------------- 내려받기 · 단계

def fresh(path, days=CACHE_DAYS):
    return path.exists() and (time.time() - path.stat().st_mtime) < days * 86400


def sec_download(url, dest, headers):
    """큰 파일을 조각 내어 받는다 (메모리에 다 올리지 않음). 이미 있고 최근이면 건너뜀. 받기 실패해도 예전 파일이 있으면 그것을 쓴다."""
    if fresh(dest):
        return True
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=600) as r, open(tmp, "wb") as f:
            while True:
                b = r.read(1 << 20)
                if not b:
                    break
                f.write(b)
        os.replace(tmp, dest)
        return True
    except Exception as e:                                   # noqa: BLE001
        base.say(f"  내려받기 실패 {dest.name}: {type(e).__name__}")
        return dest.exists()


def cik_map(path):
    """company_tickers.json -> {cik: [저장소 심볼]} (저장소 가격 자료에 있는 종목만)."""
    uni = base.load_universe()
    js = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for v in js.values():
        t = uni.get(base.norm_ticker(v["ticker"]))
        if t:
            out.setdefault(int(v["cik_str"]), set()).add(t)
    return {k: sorted(v) for k, v in out.items()}


def collect_filings():
    hdr = base.sec_headers()
    zpath, cpath = CACHE / "submissions.zip", CACHE / "company_tickers.json"
    if not (sec_download(CIK_URL, cpath, hdr) and sec_download(SUBM_URL, zpath, hdr)):
        return {"status": "failed", "detail": "submissions 내려받기 실패"}
    cm = cik_map(cpath)
    rows = []
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for cik, tickers in cm.items():
            main = f"CIK{cik:010d}.json"
            if main not in names:
                continue
            d = json.loads(z.read(main))
            rows += filings_from_json(d, tickers)
            for f in d.get("filings", {}).get("files", []):
                if f.get("filingTo", "9999") >= str(FIRST_FILING.date()) and f["name"] in names:
                    rows += filings_from_json(json.loads(z.read(f["name"])), tickers)
    ev = weekly_events(rows)
    base._write(ev, DATA / "filings_events_weekly.csv.gz")
    base.say(f"  공시 사건: 종목 {ev['ticker'].nunique()}, 주-종목 행 {len(ev)}, 기간 {ev['week'].min().date()}~{ev['week'].max().date()}")
    return {"status": "ok", "detail": f"{ev['ticker'].nunique()} 종목"}


def collect_facts():
    hdr = base.sec_headers()
    zpath, cpath = CACHE / "companyfacts.zip", CACHE / "company_tickers.json"
    if not (sec_download(CIK_URL, cpath, hdr) and sec_download(FACTS_URL, zpath, hdr)):
        return {"status": "failed", "detail": "companyfacts 내려받기 실패"}
    cm = cik_map(cpath)
    rows = []
    with zipfile.ZipFile(zpath) as z:
        names = set(z.namelist())
        for cik, tickers in cm.items():
            f = f"CIK{cik:010d}.json"
            if f not in names:
                continue
            first = company_rows(tickers[0], json.loads(z.read(f)))
            for t in tickers:
                rows += [{**r, "ticker": t} for r in first]
    df = compact_facts(rows)
    base._write(df, DATA / "fundamentals_quarterly.csv.gz")
    base.say(f"  재무(XBRL): 종목 {df['ticker'].nunique()}, 행 {len(df)}, 분기말 {df['end'].min().date()}~{df['end'].max().date()}")
    return {"status": "ok", "detail": f"{df['ticker'].nunique()} 종목"}


def fetch_bytes(url, tries=3):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=BROWSER_UA), timeout=120) as r:
                return r.read()
        except Exception:                                      # noqa: BLE001
            time.sleep(3 * (i + 1))
    return None


def collect_market():
    today = pd.Timestamp.today().normalize()
    vix, pc, miss = {}, {}, []
    for key, n in (("vix9d", "VIX9D"), ("vix", "VIX"), ("vix3m", "VIX3M"), ("vix6m", "VIX6M")):
        b = fetch_bytes(CBOE_VIX.format(n=n))
        if b:
            vix[key] = read_cboe_vix(b.decode("latin1"))
        else:
            miss.append(n)
    if "vix" not in vix:
        return {"status": "failed", "detail": "VIX 내려받기 실패"}
    for key, n in (("pc_total", "totalpc"), ("pc_equity", "equitypc")):
        b = fetch_bytes(CBOE_PC.format(n=n))
        if b:
            pc[key] = read_cboe_pc(b.decode("latin1"))
    cot = []
    for y in range(2010, today.year + 1):
        b = fetch_bytes(CFTC_URL.format(y=y))
        if b:
            try:
                z = zipfile.ZipFile(io.BytesIO(b))
                cot.append(parse_cot(z.read(z.namelist()[0]).decode("latin1")))
            except Exception:                                  # noqa: BLE001
                pass
    cot = pd.concat([c for c in cot if len(c)]).sort_index() if any(len(c) for c in cot) else pd.DataFrame()
    out = market_weekly(vix, pc, cot)
    base._write(out, DATA / "market_positioning_weekly.csv.gz")
    base.say(f"  시장 포지셔닝: {len(out)} 주, 열 {', '.join(out.columns[1:])}" + (f" (못 받음: {miss})" if miss else ""))
    return {"status": "ok", "detail": f"{len(out)}주" + (f", 못 받음 {miss}" if miss else "")}


STEPS = {"filings": collect_filings, "facts": collect_facts, "market": collect_market}


def run(names):
    res = {}
    for n in names:
        base.say(f"[{n}]")
        try:
            res[n] = STEPS[n]()
        except base.NoUserAgent as e:
            base.say(f"  건너뜀: {e}")
            res[n] = {"status": "skipped", "detail": str(e)}
        except Exception as e:                                  # noqa: BLE001
            base.say(f"  실패: {type(e).__name__}: {e}")
            res[n] = {"status": "failed", "detail": type(e).__name__}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("steps", nargs="*", default=["all"], help="filings facts market all")
    a = ap.parse_args(argv)
    names = list(STEPS) if "all" in a.steps else a.steps
    bad = [n for n in names if n not in STEPS]
    if bad:
        ap.error(f"모르는 단계: {bad}")
    res = run(names)
    if any(r["status"] == "failed" for r in res.values()):
        return 1
    return 3 if any(r["status"] == "skipped" for r in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
