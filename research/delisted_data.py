"""상장폐지 종목 자료 만들기 (SEC EDGAR 무료 자료만, 규칙 기반 — AI 호출 없음).

  1) list     : SEC 분기 색인(full-index form.gz)에서 거래소가 낸 상장폐지 서류(Form 25-NSE)를 모은다 (2017~).
  2) float    : SEC 'frames' 로 회사별 공개 유통 시가총액(EntityPublicFloat, 해마다 중간 결산일 기준) 을 모은다.
                -> 그 시점의 시가총액 3억 달러 규칙(점정 시점)을 대신하는 값. 유통시가총액 >= 3억 달러 이면 '대상'.
  3) enrich   : 대상 회사마다 SEC submissions(업종 코드, 8-K 항목, 폐지 직전 내부자 서식(Form 4)의 종목 코드) 를 받아
                폐지 사유를 규칙으로 가른다: 파산(8-K 1.03) / 인수합병(8-K 2.01 또는 합병 서류) / 상장 요건 미달·자진 폐지·기타.
  4) build    : 위를 합쳐 data/delisted_events.csv (작은 표) 를 만든다.
  5) prices   : 종목 코드로 yfinance 주간 가격을 받아 본다. 가격이 폐지된 회사의 것인지 검증(날짜·폐지일 근처 마지막 값)하고
                검증된 것만 data/delisted_weekly.csv.gz 에 넣는다. 못 받은 비율을 그대로 기록한다.

SEC 요청 헤더(User-Agent) 는 환경변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽고, 출력·저장하지 않는다.
원자료는 research/cache/delisted/ (git 에 올리지 않음). 끊겨도 이어서 돌아간다.

    python research/delisted_data.py all
"""
import argparse
import gzip
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CACHE = HERE / "cache" / "delisted"
DATA = ROOT / "data"
FIRST_YEAR = 2016                     # 색인은 2016 부터 받는다(2017 이후 폐지만 쓰되 2016 말 서류가 들어오는 경우를 위해)
START_DATE = "2017-01-01"             # 이 날짜 이후 폐지만 쓴다 (data/weekly_prices.csv.gz 가 2016-12 부터)
FLOAT_MIN = 300e6                     # 3억 달러 (유통시가총액 기준으로 근사)
SLEEP = 0.2                          # SEC 는 초당 10건까지 허용. 여유를 둔다.

SEC_ARCH = "https://www.sec.gov/Archives/edgar"
SEC_API = "https://data.sec.gov"


def _ua():
    ua = os.environ.get("STOCK_TREND_SEC_USER_AGENT", "").strip()
    if not ua:
        raise SystemExit("환경변수 STOCK_TREND_SEC_USER_AGENT 가 필요합니다 (SEC 요청 헤더; 값은 출력·저장하지 않습니다).")
    return ua


def http_get(url, retries=3, timeout=60):
    """SEC GET. 404 는 None. 그 밖의 실패는 몇 번 다시 시도한다."""
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _ua(), "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            time.sleep(SLEEP)
            return data
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            last = e
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(2 * (k + 1))
    raise RuntimeError(f"SEC 요청 실패: {url.split('?')[0]} ({type(last).__name__})")


def cached(path, url, text=False):
    """캐시 파일이 있으면 읽고, 없으면 받아 저장."""
    path = Path(path)
    if path.exists():
        b = path.read_bytes()
    else:
        b = http_get(url)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b if b is not None else b"")
    if not b:
        return None
    return b.decode("utf-8", "replace") if text else b


# ---------------------------------------------------------------- 1) 상장폐지 서류 목록

IDX_RE = re.compile(r"^(\S+)\s+(.*?)\s+(\d+)\s+(\d{4}-\d{2}-\d{2})\s+(\S+)")


def parse_form_index(text, forms):
    """form.idx 형식 텍스트 -> [(form, company, cik, date, path)] (원하는 서식만)."""
    out = []
    for line in text.splitlines():
        head = line[:12].strip()
        if head in forms:
            m = IDX_RE.match(line)
            if m:
                out.append(m.groups())
    return out


def stage_list():
    rows = []
    today = pd.Timestamp.today()
    for y in range(FIRST_YEAR, today.year + 1):
        for q in range(1, 5):
            if pd.Timestamp(year=y, month=3 * q - 2, day=1) > today:
                continue
            p = CACHE / "index" / f"form_{y}_{q}.gz"
            b = cached(p, f"{SEC_ARCH}/full-index/{y}/QTR{q}/form.gz")
            if not b:
                continue
            text = gzip.decompress(b).decode("latin-1")
            rows += parse_form_index(text, {"25-NSE"})
    df = pd.DataFrame(rows, columns=["form", "company", "cik", "filed", "path"])
    df["cik"] = df["cik"].astype(int)
    df = df[df["filed"] >= START_DATE]
    df = df.sort_values(["cik", "filed"]).drop_duplicates(["cik", "filed"])
    df.to_csv(CACHE / "form25.csv", index=False)
    print(f"25-NSE 서류 {len(df):,}건, 회사 {df['cik'].nunique():,}곳")
    return df


# ---------------------------------------------------------------- 2) 공개 유통 시가총액 (SEC frames)

def stage_float():
    """해마다·분기마다 EntityPublicFloat 값을 모아 (cik, 기준일, 금액) 표로."""
    recs = []
    today = pd.Timestamp.today()
    for y in range(2014, today.year + 1):
        for q in range(1, 5):
            tag = f"CY{y}Q{q}I"
            b = cached(CACHE / "frames" / f"float_{tag}.json", f"{SEC_API}/api/xbrl/frames/dei/EntityPublicFloat/USD/{tag}.json")
            if not b:
                continue
            for d in json.loads(b)["data"]:
                recs.append((d["cik"], d["end"], d["val"], d.get("accn", "")))
    df = pd.DataFrame(recs, columns=["cik", "end", "float", "accn"])
    df = df.drop_duplicates(["cik", "end"], keep="last")
    df.to_csv(CACHE / "float.csv", index=False)
    print(f"유통 시가총액 값 {len(df):,}개, 회사 {df['cik'].nunique():,}곳")
    return df


def float_at(flt, cik, when, max_age_days=800):
    """cik 의 when 이전 가장 최근 유통 시가총액 (없거나 너무 오래되면 None). (금액, 기준일)"""
    g = flt[(flt["cik"] == cik) & (flt["end"] < when)]
    if g.empty:
        return None
    r = g.sort_values("end").iloc[-1]
    if (pd.Timestamp(when) - pd.Timestamp(r["end"])).days > max_age_days:
        return None
    return float(r["float"]), r["end"]


# ---------------------------------------------------------------- 3) 회사별 submissions 로 사유 가르기

def load_submissions(cik):
    t = cached(CACHE / "sub" / f"{cik}.json", f"{SEC_API}/submissions/CIK{cik:010d}.json", text=True)
    return json.loads(t) if t else None


def all_filings(sub):
    """submissions 의 recent 목록(+ 보조 파일은 받지 않는다: 폐지 직전 서류는 recent 에 들어 있다)을 표로."""
    r = sub["filings"]["recent"]
    return pd.DataFrame({k: r[k] for k in ("accessionNumber", "filingDate", "form", "items", "primaryDocument")})


MERGER_FORMS = {"DEFM14A", "S-4", "S-4/A", "SC TO-T", "SC TO-T/A", "SC 14D9", "SC 14D9/A", "425", "S-4EF", "PREM14A"}


def classify(filings, delist_date):
    """폐지일 전후 서류로 사유를 규칙으로 가른다 (우선순위: 파산 > 인수합병 > 상장 요건 미달 > 기타).
    반환 (사유, 근거 문자열)."""
    d = pd.Timestamp(delist_date)
    f = filings.copy()
    f["dt"] = pd.to_datetime(f["filingDate"])
    near = f[(f["dt"] >= d - pd.Timedelta(days=400)) & (f["dt"] <= d + pd.Timedelta(days=60))]
    items8 = near[near["form"].isin(["8-K", "8-K/A"])]["items"].fillna("")
    has = lambda code: items8.str.contains(rf"(?:^|,){re.escape(code)}(?:,|$)").any()  # noqa: E731
    wide = near[(near["dt"] >= d - pd.Timedelta(days=240)) & (near["dt"] <= d + pd.Timedelta(days=10))]
    wide8 = wide[wide["form"].isin(["8-K", "8-K/A"])]["items"].fillna("")
    if wide8.str.contains(r"(?:^|,)1\.03(?:,|$)").any():
        return "파산", "8-K 1.03"
    forms = set(wide["form"])
    merger_form = bool(forms & MERGER_FORMS)
    closing = wide8.str.contains(r"(?:^|,)2\.01(?:,|$)").any()
    if closing or merger_form:
        return "인수합병", "8-K 2.01" if closing else "합병 서류(" + ",".join(sorted(forms & MERGER_FORMS)) + ")"
    if has("3.01"):
        return "상장 요건 미달·자진", "8-K 3.01"
    return "기타(사유 불명)", ""


FORM4_TICKER_RE = re.compile(r"<issuerTradingSymbol>\s*([^<\s]+)\s*</issuerTradingSymbol>", re.I)


def find_ticker(cik, filings, delist_date):
    """폐지 전 마지막 내부자 서식(Form 4/3/5)의 issuerTradingSymbol. 못 찾으면 (None, None)."""
    d = pd.Timestamp(delist_date)
    f = filings.copy()
    f["dt"] = pd.to_datetime(f["filingDate"])
    f = f[f["form"].isin(["4", "4/A", "3", "5"]) & (f["dt"] <= d + pd.Timedelta(days=15)) & (f["dt"] >= d - pd.Timedelta(days=900))]
    for _, r in f.sort_values("dt", ascending=False).head(3).iterrows():
        doc = str(r["primaryDocument"] or "")
        raw = doc.split("/")[-1]
        if not raw.endswith(".xml"):
            continue
        acc = r["accessionNumber"].replace("-", "")
        try:
            txt = cached(CACHE / "form4" / f"{acc}.xml", f"{SEC_ARCH}/data/{cik}/{acc}/{raw}", text=True)
        except RuntimeError:
            continue                                   # 일시 실패는 건너뛴다 (종목 코드 없음으로 기록되고 coverage 에 반영)
        if not txt:
            continue
        m = FORM4_TICKER_RE.search(txt)
        if m:
            return m.group(1).upper(), r["filingDate"]
    return None, None


def last_periodic(filings):
    """마지막 정기보고서(10-K/10-Q/20-F/40-F) 제출일 (없으면 빈 문자열)."""
    p = filings[filings["form"].isin(["10-K", "10-Q", "10-K405", "20-F", "40-F", "10-KT"])]
    return p["filingDate"].max() if len(p) else ""


SKIP_NAME = re.compile(r"\b(?:ETF|ETN|TRUST|FUND|PORTFOLIO|NOTES?|ACQUISITION CORP|ACQUISITION CO|BLANK CHECK)\b", re.I)


def _enrich_one(cik, g, flt_by_cik):
    first = g.sort_values("filed").iloc[0]["filed"]               # 보통주 폐지는 가장 이른 25-NSE 가 대표(우선주·신주인수권은 보통 같은 날 또는 이후)
    try:
        sub = load_submissions(int(cik))
    except RuntimeError:
        return None
    if sub is None:
        return None
    fl = float_at_df(flt_by_cik.get(int(cik)), first)
    filings = all_filings(sub)
    reason, basis = classify(filings, first)
    tick, tick_date = find_ticker(int(cik), filings, first)
    return {"cik": int(cik), "name": sub.get("name", ""), "sic": sub.get("sic", ""), "sic_desc": sub.get("sicDescription", ""),
            "delist_filed": first, "n_25nse": len(g), "float_usd": fl[0] if fl else np.nan, "float_max_3y": float_max_before(flt_by_cik.get(int(cik)), first), "float_date": fl[1] if fl else "",
            "reason": reason, "basis": basis, "ticker": tick or "", "ticker_seen": tick_date or "",
            "current_tickers": ",".join(sub.get("tickers") or []), "current_exchanges": ",".join(str(x) for x in (sub.get("exchanges") or []) if x),
            "last_periodic": last_periodic(filings), "state": sub.get("stateOfIncorporation", ""), "filing_count": len(filings)}


def float_at_df(g, when, max_age_days=800):
    if g is None:
        return None
    g = g[g["end"] < when]
    if g.empty:
        return None
    r = g.iloc[-1]
    if (pd.Timestamp(when) - pd.Timestamp(r["end"])).days > max_age_days:
        return None
    return float(r["float"]), r["end"]


def float_max_before(g, when, days=1100):
    """폐지 전 days 일 안에 보고된 공개 유통 시가총액의 최댓값 (없으면 0). 폐지 직전에는 주가가 무너져 3억 밑이어도 그 전에는 대상이었던 종목을 놓치지 않으려는 것."""
    if g is None:
        return 0.0
    w = pd.Timestamp(when)
    m = g[(g["end"] < when) & (pd.to_datetime(g["end"]) > w - pd.Timedelta(days=days))]
    return float(m["float"].max()) if len(m) else 0.0


def stage_enrich(limit=None, workers=4):
    from concurrent.futures import ThreadPoolExecutor
    f25 = pd.read_csv(CACHE / "form25.csv")
    flt = pd.read_csv(CACHE / "float.csv")
    flt["cik"] = flt["cik"].astype(int)
    flt_by = {c: d.sort_values("end") for c, d in flt.groupby("cik")}
    firsts = f25.groupby("cik")["filed"].min()
    keep = []
    for cik, d in firsts.items():
        fl = float_at_df(flt_by.get(int(cik)), d)
        if (fl and fl[0] >= FLOAT_MIN * 0.5) or float_max_before(flt_by.get(int(cik)), d) >= FLOAT_MIN:   # 느슨한 1차 거름: 폐지 직전 1.5억 이상, 또는 폐지 전 3년 안에 3억 이상이었던 적이 있다
            keep.append(int(cik))
    nm = f25.drop_duplicates("cik").set_index("cik")["company"]
    keep = [c for c in keep if not SKIP_NAME.search(str(nm.get(c, "")))]
    print(f"1차 거름: 폐지 직전 유통 시가총액 1.5억 이상·펀드/SPAC 이름 제외 {len(keep):,}곳")
    if limit:
        keep = keep[:limit]
    groups = {c: f25[f25["cik"] == c] for c in keep}
    out = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(lambda c: _enrich_one(c, groups[c], flt_by), keep)):
            if r:
                out.append(r)
            if (i + 1) % 100 == 0:
                print(f"  ... {i + 1}/{len(keep)}", flush=True)
    df = pd.DataFrame(out)
    df.to_csv(CACHE / "enriched.csv", index=False)
    print(f"회사 {len(df):,}곳 처리")
    return df


# ---------------------------------------------------------------- 4) 표 합치기

def stage_build():
    e = pd.read_csv(CACHE / "enriched.csv", dtype={"sic": str})
    e["delist_date"] = (pd.to_datetime(e["delist_filed"]) + pd.Timedelta(days=10)).dt.strftime("%Y-%m-%d")     # 25-NSE 는 낸 뒤 10일째 효력
    # 거래소 이전(같은 종목이 지금도 거래소에 상장)은 상장폐지가 아니다: 지금 종목 코드와 거래소가 SEC 에 남아 있으면 '아직 상장'
    e["still_listed"] = e["current_tickers"].notna() & e["current_exchanges"].notna() & (e["current_tickers"].astype(str) != "") & (e["current_exchanges"].astype(str) != "")
    e["in_universe"] = e["float_max_3y"] >= FLOAT_MIN               # 폐지 전 3년 안에 한 번이라도 3억 이상 (실제로 어느 주가 대상인지는 재는 쪽에서 주마다 가린다)
    e["spac_or_fund"] = e["sic"].isin(["6770", "6798"]) | e["name"].str.contains(SKIP_NAME.pattern, case=False, regex=True, na=False)
    sys.path.insert(0, str(ROOT))
    import data_quality
    e, _ = data_quality.apply_reuse_keys(e, "ticker", "cik")           # 같은 코드를 이어 쓴 다른 회사와 섞이지 않게 '코드@cik' 이름표 (docs/DATA_QUALITY.md)
    e.to_csv(DATA / "delisted_events.csv", index=False, encoding="utf-8")
    return e


# ---------------------------------------------------------------- 5) 가격 (yfinance, 검증된 것만)

PRICE_OUT = DATA / "delisted_weekly.csv.gz"
PRICE_AUDIT = DATA / "delisted_price_audit.csv"


def week_start(idx):
    return pd.DatetimeIndex(idx).tz_localize(None).to_period("W-SAT").start_time


def fetch_weekly(symbol):
    """yfinance 주간(조정) 종가 Series (주 시작 일요일 인덱스). 없으면 None."""
    import warnings

    import yfinance as yf
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            d = yf.download(symbol, start="2016-11-01", interval="1wk", auto_adjust=True, progress=False, threads=False)
        except Exception:  # noqa: BLE001
            return None
    if d is None or d.empty:
        return None
    c = d["Close"]
    c = c.iloc[:, 0] if isinstance(c, pd.DataFrame) else c
    c = c.dropna()
    c = c[c > 0]
    if c.empty:
        return None
    c.index = week_start(c.index)
    return c[~c.index.duplicated(keep="last")]


def validate_series(s, delist_date, listed_weeks=13, max_gap_weeks=8, max_after_days=60):
    """폐지된 그 회사의 가격인지 검사한다. 통과하면 (True, 이유). 같은 코드를 다른 회사가 쓰는 경우를 걸러낸다:
    - 폐지일 listed_weeks 주 전부터 자료가 있어야 한다 (코드 재사용 회사는 폐지 뒤에 시작한다).
    - 폐지일 주변(앞 26주~뒤 8주)에 max_gap_weeks 주 넘는 빈틈이 없어야 한다.
    - 자료가 폐지일 max_after_days 일보다 더 뒤까지 계속되면 탈락: 같은 코드를 새 회사가 쓰거나(재사용), 회사 구조만 바뀌어
      (지주회사 재편·이름 변경) 같은 코드로 계속 거래되는 경우다. 실제 폐지 종목은 마지막 거래일이 폐지일 안팎에서 끝난다 (OTC 로 이어지는 회사는 같은 코드와 구분이 안 돼 이번 검증에서는 제외 = 보수적).
    자료의 끝이 폐지일보다 한참 앞이면(폐지 직전 폭락이 빠진 자료) 통과는 시키되 감사표(last)에 남겨 범위를 따로 센다."""
    d = pd.Timestamp(delist_date)
    if s is None or s.empty:
        return False, "자료 없음"
    if s.index.min() > d - pd.Timedelta(weeks=listed_weeks):
        return False, "폐지 전 자료 없음(코드 재사용 의심)"
    if s.index.max() > d + pd.Timedelta(days=max_after_days):
        return False, "폐지 뒤에도 계속(코드 재사용·회사 구조 변경 의심)"
    win = s[(s.index >= d - pd.Timedelta(weeks=26)) & (s.index <= d + pd.Timedelta(weeks=8))]
    if len(win) < 3:
        return False, "폐지 근처 자료 부족"
    gaps = win.index.to_series().diff().dt.days.dropna() / 7
    if len(gaps) and gaps.max() > max_gap_weeks:
        return False, "폐지 근처 빈틈"
    return True, "통과"


def stage_prices(limit=None):
    ev = pd.read_csv(DATA / "delisted_events.csv", dtype={"sic": str})
    todo = ev[ev["in_universe"] & (~ev["still_listed"] | (ev["reason"] == "파산")) & ~ev["spac_or_fund"] & ev["ticker"].notna() & (ev["ticker"].astype(str) != "")]
    if limit:
        todo = todo.head(limit)
    audit, rows = [], []
    for i, r in enumerate(todo.itertuples()):
        base = str(r.ticker).upper()
        # 후보: 그 코드 그대로, 그리고 파산 뒤 거래소 밖에서 붙는 Q 꼬리(5글자 이하일 때)
        cands = [base] + ([base + "Q"] if len(base) <= 4 else []) + ([base.replace("-", ".")] if "-" in base else [])
        got = None
        why = "자료 없음"
        for c in cands:
            s = fetch_weekly(c)
            ok, why = validate_series(s, r.delist_date)
            if ok:
                got = (c, s)
                break
        if got:
            c, s = got
            keep = s[s.index <= pd.Timestamp(r.delist_date) + pd.Timedelta(weeks=52)]
            rows.append(pd.DataFrame({"cik": r.cik, "symbol": c, "week": keep.index, "close": keep.to_numpy()}))
            audit.append({"cik": r.cik, "ticker": base, "used": c, "ok": True, "why": "통과", "first": s.index.min().date(), "last": s.index.max().date()})
        else:
            audit.append({"cik": r.cik, "ticker": base, "used": "", "ok": False, "why": why, "first": "", "last": ""})
        if (i + 1) % 50 == 0:
            print(f"  ... {i + 1}/{len(todo)}  통과 {sum(a['ok'] for a in audit)}")
    pd.DataFrame(audit).to_csv(PRICE_AUDIT, index=False)
    if rows:
        out = pd.concat(rows)
        out["close"] = out["close"].round(4)
        sys.path.insert(0, str(ROOT))
        import data_quality
        out, fixed = data_quality.clean_bad_ticks(out.reset_index(drop=True), order="week")   # 한 주짜리 잘못된 가격 고침 (docs/DATA_QUALITY.md)
        print(f"한 주짜리 잘못된 가격 {fixed}줄 고침")
        out.to_csv(PRICE_OUT, index=False, compression="gzip")
    print(f"가격 검증 통과 {sum(a['ok'] for a in audit)} / {len(audit)}")


def stage_reaudit():
    """이미 받은 감사표(data/delisted_price_audit.csv)에 최신 검증 규칙(max_after_days)을 다시 적용해 통과 표시와 가격 파일을 고친다 (다시 내려받지 않는다)."""
    a = pd.read_csv(PRICE_AUDIT)
    ev = pd.read_csv(DATA / "delisted_events.csv", dtype={"sic": str}).set_index("cik")
    for i, r in a.iterrows():
        if not r["ok"]:
            continue
        d = pd.Timestamp(ev.loc[r["cik"], "delist_date"])
        if pd.Timestamp(r["last"]) > d + pd.Timedelta(days=60):
            a.loc[i, ["ok", "why"]] = [False, "폐지 뒤에도 계속(코드 재사용·회사 구조 변경 의심)"]
    a.to_csv(PRICE_AUDIT, index=False)
    p = pd.read_csv(PRICE_OUT, parse_dates=["week"])
    keep = set(a[a["ok"]]["cik"])
    p[p["cik"].isin(keep)].to_csv(PRICE_OUT, index=False, compression="gzip")
    print(f"재검증 후 통과 {len(keep)} / {len(a)}")


# ---------------------------------------------------------------- 6) 내부자 거래 가격 (실패 종목의 폐지 직전 가격 흐름을 SEC 만으로 어림)

INSIDER_OUT = DATA / "delisted_insider_px.csv.gz"


def parse_form4_prices(xml_text):
    """Form 4 XML -> [(거래일, 주당 가격, 거래 코드, 증권 이름)] (일반 주식 거래 중 가격이 0 보다 큰 것만)."""
    import xml.etree.ElementTree as ET
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []
    out = []
    for t in root.iter("nonDerivativeTransaction"):
        title = (t.findtext("securityTitle/value") or "").lower()
        if any(k in title for k in ("preferred", "note", "warrant", "option", "unit")):
            continue
        d = t.findtext("transactionDate/value")
        px = t.findtext("transactionAmounts/transactionPricePerShare/value")
        code = t.findtext("transactionCoding/transactionCode") or ""
        try:
            v = float(px)
        except (TypeError, ValueError):
            continue
        if d and v > 0:
            out.append((d[:10], v, code, title))
    return out


def _insider_one(cik, delist_date, max_files=14):
    sub = load_submissions(int(cik))
    if sub is None:
        return []
    f = all_filings(sub)
    f["dt"] = pd.to_datetime(f["filingDate"])
    d = pd.Timestamp(delist_date)
    f = f[f["form"].isin(["4", "4/A"]) & (f["dt"] >= d - pd.Timedelta(weeks=70)) & (f["dt"] <= d + pd.Timedelta(days=10))].sort_values("dt")
    f = f.drop_duplicates("accessionNumber")
    if len(f) > max_files:
        f = f.iloc[np.linspace(0, len(f) - 1, max_files).round().astype(int)]
    rows = []
    for _, r in f.iterrows():
        raw = str(r["primaryDocument"] or "").split("/")[-1]
        if not raw.endswith(".xml"):
            continue
        acc = r["accessionNumber"].replace("-", "")
        try:
            txt = cached(CACHE / "form4" / f"{acc}.xml", f"{SEC_ARCH}/data/{cik}/{acc}/{raw}", text=True)
        except RuntimeError:
            continue
        for dt, px, code, title in parse_form4_prices(txt or ""):
            rows.append((int(cik), dt, px, code))
    return rows


def stage_insider(workers=8):
    from concurrent.futures import ThreadPoolExecutor
    ev = pd.read_csv(DATA / "delisted_events.csv", dtype={"sic": str})
    ev = ev[ev["in_universe"] & (~ev["still_listed"] | (ev["reason"] == "파산")) & ~ev["spac_or_fund"] & ev["reason"].isin(["파산", "상장 요건 미달·자진", "기타(사유 불명)"])]
    print(f"내부자 거래 가격: 실패 종목 {len(ev)}곳")
    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(lambda t: _insider_one(t[0], t[1]), list(zip(ev["cik"], ev["delist_date"])))):
            rows += r
            if (i + 1) % 25 == 0:
                print(f"  ... {i + 1}/{len(ev)}", flush=True)
    df = pd.DataFrame(rows, columns=["cik", "date", "price", "code"]).drop_duplicates()
    df.to_csv(INSIDER_OUT, index=False, compression="gzip")
    print(f"가격 점 {len(df):,}개, 회사 {df['cik'].nunique()}곳")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["list", "float", "enrich", "build", "prices", "reaudit", "insider", "all"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.stage in ("list", "all"):
        stage_list()
    if a.stage in ("float", "all"):
        stage_float()
    if a.stage in ("enrich", "all"):
        stage_enrich(a.limit)
    if a.stage in ("build", "all"):
        stage_build()
    if a.stage in ("prices", "all"):
        stage_prices(a.limit)
    if a.stage == "insider":
        stage_insider()
    if a.stage == "reaudit":
        stage_reaudit()


if __name__ == "__main__":
    sys.exit(main())
