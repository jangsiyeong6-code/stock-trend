"""새 자료 B: 공매도(FINRA) · 내부자 거래(SEC Form 4) · 기관 보유(SEC 13F) 수집기. 규칙 기반 집계만 한다 (AI/LLM 호출 없음, 무료 자료만).

    python collect_short_insider_13f.py all            # 아래 전부 (주간 업데이트가 이걸 부른다)
    python collect_short_insider_13f.py short shvol    # FINRA 만 (SEC User-Agent 불필요)
    python collect_short_insider_13f.py shares insider f13 [--remap]

단계                 원자료                                                     결과 (data/)
 short    FINRA 격주 공매도 잔고 (2018~; 무료 이력은 여기서 시작)                short_interest_YYYY.csv.gz (해마다 한 파일)
 shvol    FINRA 일별 Reg SHO 공매도 거래량(CNMSshvol)                           short_volume_weekly_YYYY.csv.gz
 shares   SEC XBRL frames 의 표지 발행주식수 (공시 시점)                          shares_outstanding.csv.gz
 insider  SEC 내부자 거래 분기 일괄 자료(Form 4 공개시장 매수 P·매도 S)            insider_weekly.csv.gz
 f13      SEC 13F 분기 일괄 자료 + OpenFIGI(CUSIP->티커)                         inst13f_quarterly.csv.gz, cusip_ticker.csv

원자료(zip·일별 파일)는 research/cache/b/ (git 제외)에만 받고, 줄인 표만 data/ 에 남긴다. 다시 만들려면 이 명령을 그대로 다시 돌리면 된다(이미 받은 것은 건너뜀).
미래 정보 방지: 모든 표에 '공개 가능 시점'을 따로 둔다 — 공매도 잔고는 정산일 + 영업일 8일(FINRA 공표 주기보다 보수적), 내부자 거래는 공시 접수일,
13F 는 분기말 + 45일 이내에 접수된 것만 세고 분기말 + 46일부터 쓸 수 있다고 본다, 발행주식수는 표지 날짜 + 14일.
SEC 에 보내는 User-Agent 는 환경 변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽고 출력·저장하지 않는다 (없으면 SEC 단계는 건너뜀). SEC 요청은 초당 10건 미만으로 제한한다.
"""
import argparse
import io
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CACHE = ROOT / "research" / "cache" / "b"
UA_ENV = "STOCK_TREND_SEC_USER_AGENT"
FINRA_UA = "Mozilla/5.0 (research; stock-trend)"          # FINRA 는 일반 브라우저형 문자열이면 된다 (개인 정보 없음)

FINRA_SI_URL = "https://cdn.finra.org/equity/otcmarket/biweekly/shrt{d}.csv"
FINRA_VOL_URL = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d}.txt"
INS_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/{y}q{q}_form345.zip"
F13_PAGE = "https://www.sec.gov/data-research/sec-markets-data/form-13f-data-sets"
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/dei/EntityCommonStockSharesOutstanding/shares/CY{y}Q{q}I.json"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FIGI_URL = "https://api.openfigi.com/v3/mapping"

SI_START = pd.Timestamp("2017-10-01")                      # 이보다 앞은 무료 파일이 없다 (실제 시작은 수집 결과 참고)
SHVOL_START = pd.Timestamp("2018-08-01")
INS_FIRST = (2006, 1)
SHARES_FIRST = (2009, 1)
F13_FIRST_PERIOD = pd.Timestamp("2013-06-30")
SI_LAG_BDAYS = 8                                           # 정산일 + 영업일 8일 = 공개 가능 시점 (FINRA 는 보통 7영업일)
SHARES_LAG_DAYS = 14
F13_LAG_DAYS = 46
CLUSTER_MIN, CLUSTER_DAYS = 3, 30
SEC_MIN_GAP = 0.15                                         # 초당 10건 제한보다 넉넉히 (약 6.7건/초 이하)

_sec_lock = threading.Lock()
_sec_last = [0.0]


class NoUserAgent(Exception):
    """STOCK_TREND_SEC_USER_AGENT 가 비어 있음."""


# ---------------------------------------------------------------- 공통 도구 (순수 함수는 tests/test_collect_short_insider_13f.py 에서 시험)

def norm_ticker(s):
    return str(s).strip().upper().replace(".", "-").replace("/", "-").replace(" ", "")      # FINRA 일별 공매도 파일은 클래스 주식을 BRK/B 로 적는다


def finra_keys(universe):
    """FINRA 는 종목 코드의 점·하이픈을 뺀 글자로 적는다 (BRK.B -> BRKB, BF.A -> BFA, GEF.B -> GEFB). 저장소 종목 {정규화 코드: 심볼} 에
    '점·하이픈을 뺀 코드'를 더한다. 다른 종목의 코드와 겹치는 것은 더하지 않는다 (원래 코드가 이긴다)."""
    out, seen = dict(universe), {}
    for k, sym in universe.items():
        if "-" in k:
            seen.setdefault(k.replace("-", ""), []).append(sym)
    for flat, syms in seen.items():
        if flat not in universe and len(syms) == 1:
            out[flat] = syms[0]
    return out


def load_universe():
    """{정규화한 티커: 저장소의 심볼}. 저장소의 가격 자료에 있는 종목만 쓴다."""
    syms = pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol"], dtype={"symbol": str})["symbol"].unique()
    return {norm_ticker(s): s for s in syms}


def week_start(ts):
    """일요일 시작 주 (저장소의 다른 표와 같은 주 정의)."""
    return pd.to_datetime(ts).dt.to_period("W-SAT").dt.start_time


def avail_si(settle):
    """정산일 -> 공개 가능 시점(영업일 8일 뒤)."""
    s = pd.to_datetime(pd.Series(settle))
    d = np.busday_offset(s.to_numpy().astype("datetime64[D]"), SI_LAG_BDAYS, roll="forward")
    return pd.Series(pd.to_datetime(d), index=s.index)


def si_anchor_dates(start, end):
    """FINRA 정산일은 매달 15일과 말일(주말·휴일이면 앞 영업일). 15일·말일 후보를 돌려준다."""
    out = []
    for m in pd.period_range(start.to_period("M"), end.to_period("M"), freq="M"):
        out += [m.start_time + pd.Timedelta(days=14), m.end_time.normalize()]
    return [d for d in out if start <= d <= end]


def read_pipe(text):
    """FINRA 파이프 구분 파일. 2026-09 부터 모든 칸이 따옴표로 감싸져 나온다 -> 따옴표를 벗겨 두 형식을 같게 읽는다."""
    d = pd.read_csv(io.StringIO(text), sep="|", quoting=3, on_bad_lines="skip", dtype=str)
    d.columns = [str(c).strip().strip('"') for c in d.columns]
    for col in d.columns:
        d[col] = d[col].str.strip().str.strip('"')
    return d


def parse_finra_si(text, universe):
    """FINRA 공매도 잔고 CSV -> (ticker, settle, short, prev_short, adv, dtc). 우리 종목만."""
    d = read_pipe(text)
    need = {"symbolCode", "currentShortPositionQuantity", "previousShortPositionQuantity", "averageDailyVolumeQuantity",
            "daysToCoverQuantity", "settlementDate"}
    if not need <= set(d.columns):
        return None
    d["ticker"] = d["symbolCode"].map(norm_ticker).map(finra_keys(universe))
    d = d.dropna(subset=["ticker"])
    out = pd.DataFrame({"ticker": d["ticker"], "settle": pd.to_datetime(d["settlementDate"], errors="coerce"),
                        "short": pd.to_numeric(d["currentShortPositionQuantity"], errors="coerce"),
                        "prev_short": pd.to_numeric(d["previousShortPositionQuantity"], errors="coerce"),
                        "adv": pd.to_numeric(d["averageDailyVolumeQuantity"], errors="coerce"),
                        "dtc": pd.to_numeric(d["daysToCoverQuantity"], errors="coerce")})
    return out.dropna(subset=["settle", "short"]).drop_duplicates(["ticker", "settle"], keep="last")


def parse_shvol(text, universe):
    """CNMSshvol 일별 파일 -> (date, ticker, short_vol, total_vol). 우리 종목만."""
    d = read_pipe(text)
    if not {"Date", "Symbol", "ShortVolume", "TotalVolume"} <= set(d.columns):
        return None
    d["ticker"] = d["Symbol"].map(norm_ticker).map(finra_keys(universe))
    d = d.dropna(subset=["ticker"])
    out = pd.DataFrame({"date": pd.to_datetime(d["Date"], format="%Y%m%d", errors="coerce"), "ticker": d["ticker"],
                        "short_vol": pd.to_numeric(d["ShortVolume"], errors="coerce"),
                        "total_vol": pd.to_numeric(d["TotalVolume"], errors="coerce")})
    return out.dropna().groupby(["date", "ticker"], as_index=False)[["short_vol", "total_vol"]].sum()


def weekly_shvol(daily):
    """일별 -> 주별 합계 (일요일 시작 주). 공매도 비율 = short_vol / total_vol 은 쓰는 쪽에서 계산."""
    d = daily.copy()
    d["week"] = week_start(d["date"])
    g = d.groupby(["week", "ticker"], as_index=False).agg(short_vol=("short_vol", "sum"), total_vol=("total_vol", "sum"),
                                                          days=("date", "nunique"))
    return g.sort_values(["ticker", "week"]).reset_index(drop=True)


def add_si_ratios(si, shares, max_age_days=550):
    """공매도 잔고 표에 비율을 붙인다: shares_out = 그 시점(avail)에 공개돼 있던 가장 최근 발행주식수(1.5년 넘게 묵은 값은 버림),
    si_pct = 공매도 잔고 / 발행주식수 x 100, dtc_calc = 공매도 잔고 / 평균 일 거래량 (FINRA 의 days-to-cover 와 같은 정의)."""
    d = si.sort_values("avail").copy()
    d["avail"] = pd.to_datetime(d["avail"]).astype("datetime64[ns]")
    if shares is not None and len(shares):
        sh = shares[["ticker", "avail", "shares"]].rename(columns={"avail": "sh_avail", "shares": "shares_out"}).sort_values("sh_avail")
        sh["sh_avail"] = pd.to_datetime(sh["sh_avail"]).astype("datetime64[ns]")
        d = pd.merge_asof(d, sh, left_on="avail", right_on="sh_avail", by="ticker", tolerance=pd.Timedelta(days=max_age_days)).drop(columns="sh_avail")
    else:
        d["shares_out"] = np.nan
    d["si_pct"] = (d["short"] / d["shares_out"] * 100).round(4)
    d["dtc_calc"] = (d["short"] / d["adv"].replace(0, np.nan)).round(3)
    return d.sort_values(["ticker", "settle"]).reset_index(drop=True)


def compact_shvol(w):
    """저장용으로 줄인다: short_ratio(소수 4자리) · total_k(거래량, 천 주) · days(그 주 파일 수). 합계는 total_k x 1000 x short_ratio 로 되돌릴 수 있다."""
    out = pd.DataFrame({"week": w["week"], "ticker": w["ticker"],
                        "short_ratio": (w["short_vol"] / w["total_vol"].replace(0, np.nan)).round(4),
                        "total_k": (w["total_vol"] / 1000).round().astype("int64"), "days": w["days"]})
    return out.dropna(subset=["short_ratio"]).reset_index(drop=True)


def reduce_insider(sub, own, tr, universe):
    """SEC 내부자 일괄 자료의 세 표 -> (accession, ticker, filed, sign, value, owners). Form 4 의 공개시장 매수 P(+1)·매도 S(-1).
    임원·이사·10% 대주주만(관계 문자열에 Officer/Director/TenPercentOwner). value = 주식수 x 단가, 같은 서류의 같은 방향은 합친다."""
    sub = sub[sub["DOCUMENT_TYPE"] == "4"].copy()
    sub["ticker"] = sub["ISSUERTRADINGSYMBOL"].map(lambda s: universe.get(norm_ticker(s)) if isinstance(s, str) else None)
    sub = sub.dropna(subset=["ticker"])
    sub["filed"] = pd.to_datetime(sub["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
    tr = tr[tr["TRANS_CODE"].isin(["P", "S"])].copy()
    tr["value"] = pd.to_numeric(tr["TRANS_SHARES"], errors="coerce") * pd.to_numeric(tr["TRANS_PRICEPERSHARE"], errors="coerce")
    tr["sign"] = np.where(tr["TRANS_CODE"] == "P", 1, -1)
    tr = tr.dropna(subset=["value"])
    tr = tr[tr["value"] > 0]
    t = tr.groupby(["ACCESSION_NUMBER", "sign"], as_index=False)["value"].sum()
    own = own[own["RPTOWNER_RELATIONSHIP"].fillna("").str.contains("Officer|Director|TenPercentOwner")]
    owners = own.groupby("ACCESSION_NUMBER")["RPTOWNERCIK"].agg(lambda s: ";".join(sorted(set(s))))
    d = t.merge(sub[["ACCESSION_NUMBER", "ticker", "filed"]], on="ACCESSION_NUMBER").merge(
        owners.rename("owners"), left_on="ACCESSION_NUMBER", right_index=True)
    d = d.dropna(subset=["filed"]).rename(columns={"ACCESSION_NUMBER": "accession"})
    return d[["accession", "ticker", "filed", "sign", "value", "owners"]].reset_index(drop=True)


def insider_weekly(tx):
    """서류별 표 -> 주(공시 접수일 기준)·종목별 요약.
    nb/ns = 그 주 서로 다른 매수/매도 내부자 수, buy_value/sell_value/net_value = 달러, nb30 = 그 주 끝에서 거슬러 30일간 서로 다른 매수자 수,
    cluster = nb30 >= 3 (군집 매수). 활동이 있는 주와 그 뒤 4주만 행을 만든다(없는 주는 0)."""
    if tx.empty:
        return pd.DataFrame(columns=["week", "ticker", "nb", "ns", "buy_value", "sell_value", "net_value", "nb30", "cluster"])
    t = tx.copy()
    t["week"] = week_start(t["filed"])
    t["owner"] = t["owners"].str.split(";")
    ex = t.explode("owner")
    cnt = ex.groupby(["week", "ticker", "sign"])["owner"].nunique().unstack("sign").fillna(0)
    cnt = cnt.rename(columns={1: "nb", -1: "ns"})
    for c in ("nb", "ns"):
        if c not in cnt:
            cnt[c] = 0
    val = t.groupby(["week", "ticker", "sign"])["value"].sum().unstack("sign").fillna(0)
    val = val.rename(columns={1: "buy_value", -1: "sell_value"})
    for c in ("buy_value", "sell_value"):
        if c not in val:
            val[c] = 0.0
    out = cnt[["nb", "ns"]].join(val[["buy_value", "sell_value"]]).reset_index()
    out["net_value"] = out["buy_value"] - out["sell_value"]
    # 30일 창의 서로 다른 매수자: 매수 이벤트(날짜, 내부자)가 있는 종목만 계산
    buys = ex[ex["sign"] > 0][["ticker", "filed", "owner"]].drop_duplicates()
    extra, nb30 = [], {}
    for tk, g in buys.groupby("ticker"):
        ws = sorted(set(week_start(g["filed"])))
        want = sorted({w + pd.Timedelta(days=7 * k) for w in ws for k in range(5)})
        for w in want:
            end = w + pd.Timedelta(days=6)
            m = g[(g["filed"] <= end) & (g["filed"] > end - pd.Timedelta(days=CLUSTER_DAYS))]
            n = m["owner"].nunique()
            if n:
                nb30[(w, tk)] = n
    keys = set(map(tuple, out[["week", "ticker"]].to_numpy().tolist()))
    for (w, tk), n in nb30.items():
        if (w, tk) not in keys:
            extra.append((w, tk, 0, 0, 0.0, 0.0, 0.0))
    if extra:
        out = pd.concat([out, pd.DataFrame(extra, columns=["week", "ticker", "nb", "ns", "buy_value", "sell_value", "net_value"])],
                        ignore_index=True)
    out["nb30"] = [nb30.get((w, tk), 0) for w, tk in zip(out["week"], out["ticker"])]
    out["cluster"] = (out["nb30"] >= CLUSTER_MIN).astype(int)
    return out.sort_values(["ticker", "week"]).reset_index(drop=True)


def f13_period_agg(infotable, subm, cusips):
    """한 분기 일괄 자료 -> (period, cusip, holders, shares). 13F-HR(정정 제외)만, 분기말 + 45일 안에 접수된 것만(미래 정보 방지).
    주식(SH)·옵션 아님만 센다. 같은 기관이 같은 CUSIP 를 여러 줄 적으면 합친다."""
    s = subm[subm["SUBMISSIONTYPE"] == "13F-HR"].copy()
    s["period"] = pd.to_datetime(s["PERIODOFREPORT"], format="%d-%b-%Y", errors="coerce")
    s["filed"] = pd.to_datetime(s["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
    s = s[(s["filed"] - s["period"]).dt.days <= F13_LAG_DAYS - 1][["ACCESSION_NUMBER", "CIK", "period"]]
    t = infotable[infotable["CUSIP"].isin(cusips) & (infotable["SSHPRNAMTTYPE"] == "SH") & infotable["PUTCALL"].isna()].copy()
    t["shares"] = pd.to_numeric(t["SSHPRNAMT"], errors="coerce")
    m = t.merge(s, on="ACCESSION_NUMBER")
    per = m.groupby(["period", "CIK", "CUSIP"], as_index=False)["shares"].sum()
    out = per.groupby(["period", "CUSIP"], as_index=False).agg(holders=("CIK", "nunique"), shares=("shares", "sum"))
    return out.rename(columns={"CUSIP": "cusip"})


def f13_filers(subm):
    """분기별 13F-HR 제출 기관 수(제때 접수된 것만) = 보유 비율의 분모로도 쓴다."""
    s = subm[subm["SUBMISSIONTYPE"] == "13F-HR"].copy()
    s["period"] = pd.to_datetime(s["PERIODOFREPORT"], format="%d-%b-%Y", errors="coerce")
    s["filed"] = pd.to_datetime(s["FILING_DATE"], format="%d-%b-%Y", errors="coerce")
    s = s[(s["filed"] - s["period"]).dt.days <= F13_LAG_DAYS - 1]
    return s.groupby("period")["CIK"].nunique().rename("filers").reset_index()


def f13_quarterly(parts, cusip_ticker, filers):
    """(period, cusip, holders, shares) 들 -> 종목·분기별. 한 종목에 CUSIP 가 둘 이상이면 보유 기관 수는 큰 쪽(중복 집계 방지), 주식수는 합.
    avail = 분기말 + 46일. holders_chg = 지난 분기 대비 변화."""
    d = pd.concat(parts, ignore_index=True)
    d["ticker"] = d["cusip"].map(cusip_ticker)
    d = d.dropna(subset=["ticker"])
    d = d.groupby(["ticker", "period"], as_index=False).agg(holders=("holders", "max"), shares=("shares", "sum"))
    d = d.merge(filers, on="period", how="left")
    d["avail"] = d["period"] + pd.Timedelta(days=F13_LAG_DAYS)
    d = d.sort_values(["ticker", "period"])
    prev = d.groupby("ticker")["holders"].shift(1)
    gap = d.groupby("ticker")["period"].diff().dt.days
    d["holders_chg"] = np.where(gap.between(80, 100), d["holders"] - prev, np.nan)
    return d.reset_index(drop=True)


def parse_figi(resp, cusips):
    """OpenFIGI 응답 -> {cusip: ticker}. 미국 종합 상장(exchCode US)의 보통주를 우선한다."""
    out = {}
    for c, item in zip(cusips, resp):
        rows = [r for r in item.get("data", []) if r.get("marketSector") == "Equity" and r.get("ticker")]
        pref = [r for r in rows if r.get("exchCode") == "US" and r.get("securityType") in ("Common Stock", "ADR", "REIT", "Depositary Receipt")]
        pick = (pref or [r for r in rows if r.get("exchCode") == "US"] or [])
        if pick:
            out[c] = pick[0]["ticker"]
    return out


def shares_table(frames, cik_ticker, universe):
    """XBRL frames 응답들 -> (ticker, cover_date, avail, shares). avail = 표지 날짜 + 14일."""
    rows = []
    for fr in frames:
        for r in fr:
            tk = cik_ticker.get(int(r["cik"]))
            if tk and norm_ticker(tk) in universe and r.get("val"):
                rows.append((universe[norm_ticker(tk)], r["end"], r["val"]))
    d = pd.DataFrame(rows, columns=["ticker", "cover_date", "shares"])
    d["cover_date"] = pd.to_datetime(d["cover_date"])
    d["avail"] = d["cover_date"] + pd.Timedelta(days=SHARES_LAG_DAYS)
    return d.drop_duplicates(["ticker", "cover_date"], keep="last").sort_values(["ticker", "cover_date"]).reset_index(drop=True)


# ---------------------------------------------------------------- 내려받기

def sec_headers():
    ua = os.environ.get(UA_ENV, "").strip()
    if not ua:
        raise NoUserAgent(f"환경 변수 {UA_ENV} 가 없어 SEC 단계를 건너뜁니다")
    return {"User-Agent": ua}


def http_get(url, headers, tries=3, sec=False, timeout=180, retry_missing=False):
    """바이트를 돌려준다. 404/403 은 None(없음). 그 밖의 오류는 몇 번 다시 시도한 뒤 None. SEC 는 요청 사이를 0.15초 이상 둔다."""
    for i in range(tries):
        if sec:
            with _sec_lock:
                wait = SEC_MIN_GAP - (time.monotonic() - _sec_last[0])
                if wait > 0:
                    time.sleep(wait)
                _sec_last[0] = time.monotonic()
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                if retry_missing and i == 0:                 # FINRA CDN 은 몰릴 때 잠깐 403 을 준다: 한 번 더 확인한 뒤에야 '없음'
                    time.sleep(2.0)
                    continue
                return None
            time.sleep(5 * (i + 1))
        except Exception:                                    # noqa: BLE001
            time.sleep(5 * (i + 1))
    return None


def say(msg):
    print(msg, flush=True)


def to_gz_bytes(df):
    """gzip 헤더에 시각이 들어가지 않게(mtime=0) 만든다 -> 같은 내용이면 같은 바이트 -> git 에 바뀐 파일로 잡히지 않는다."""
    import gzip
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0, compresslevel=9) as g:
        g.write(df.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8"))
    return buf.getvalue()


def _write(df, path):
    """같은 내용이면 다시 쓰지 않는다. .gz 는 결정적 gzip."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = to_gz_bytes(df) if path.suffix == ".gz" else df.to_csv(index=False, date_format="%Y-%m-%d").encode("utf-8")
    if path.exists() and path.read_bytes() == data:
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_yearly(df, stem, datecol):
    """해마다 파일 하나(data/<stem>_YYYY.csv.gz). 지난 해 파일은 바뀌지 않으므로 매주 git 에 새로 쌓이는 것은 올해 파일뿐이다."""
    for y, g in df.groupby(df[datecol].dt.year):
        _write(g.reset_index(drop=True), DATA / f"{stem}_{int(y)}.csv.gz")


def read_yearly(stem, **kw):
    files = sorted(DATA.glob(f"{stem}_[0-9][0-9][0-9][0-9].csv.gz"))
    return pd.concat([pd.read_csv(f, **kw) for f in files], ignore_index=True) if files else pd.DataFrame()


# ---------------------------------------------------------------- 단계: FINRA

def collect_short(today=None):
    from concurrent.futures import ThreadPoolExecutor
    uni, today = load_universe(), pd.Timestamp(today or pd.Timestamp.today().normalize())
    raw = CACHE / "si_v2"                                # v2: 점·하이픈 뺀 FINRA 코드(BRKB 등)도 받는다. 예전 si 캐시는 그 종목이 빠져 있어 쓰지 않는다
    raw.mkdir(parents=True, exist_ok=True)
    anchors = si_anchor_dates(SI_START, today)

    def one(anchor):
        cached = raw / f"si_{anchor:%Y%m%d}.csv.gz"
        if cached.exists():
            return pd.read_csv(cached, parse_dates=["settle"])
        if (raw / f"none_{anchor:%Y%m%d}").exists():
            return None
        for back in range(0, 5):                              # 휴일이면 앞 영업일이 정산일
            day = anchor - pd.Timedelta(days=back)
            if day.weekday() >= 5:
                continue
            blob = http_get(FINRA_SI_URL.format(d=day.strftime("%Y%m%d")), {"User-Agent": FINRA_UA}, tries=2, retry_missing=True)
            if blob:
                df = parse_finra_si(blob.decode("utf-8", "replace"), uni)
                if df is not None and len(df):
                    _write(df, cached)
                    return df
        if (today - anchor).days > 400:                       # 오래된 날짜만 '원래 없음'으로 기억 (최근 것은 다음에 다시 시도)
            (raw / f"none_{anchor:%Y%m%d}").write_text("")
        return None

    with ThreadPoolExecutor(4) as ex:
        frames = [f for f in ex.map(one, anchors) if f is not None]
    if not frames:
        return {"status": "failed", "detail": "FINRA 공매도 잔고 파일을 하나도 못 받음"}
    d = pd.concat(frames, ignore_index=True).drop_duplicates(["ticker", "settle"], keep="last")
    d["avail"] = avail_si(d["settle"]).to_numpy()
    d = add_si_ratios(d, read_shares())
    write_yearly(d[["ticker", "settle", "avail", "short", "prev_short", "adv", "dtc", "dtc_calc", "shares_out", "si_pct"]], "short_interest", "settle")
    say(f"short: {len(d):,}행, 종목 {d['ticker'].nunique()}, 발행주식수 붙은 비율 {d['si_pct'].notna().mean():.0%}, 정산일 {d['settle'].min():%Y-%m-%d} ~ {d['settle'].max():%Y-%m-%d}")
    return {"status": "ok", "rows": len(d)}


def collect_shvol(today=None):
    from concurrent.futures import ThreadPoolExecutor
    uni, today = load_universe(), pd.Timestamp(today or pd.Timestamp.today().normalize())
    raw = CACHE / "shvol_v3"                             # v3: BRK/B 처럼 / 로 적힌 클래스 주식 코드도 받는다
    raw.mkdir(parents=True, exist_ok=True)
    days = [d for d in pd.bdate_range(SHVOL_START, today)]

    def one(day):
        cached = raw / f"sv_{day:%Y%m%d}.csv.gz"
        if cached.exists():
            return pd.read_csv(cached, parse_dates=["date"])
        if (raw / f"none_{day:%Y%m%d}").exists():
            return None
        blob = http_get(FINRA_VOL_URL.format(d=day.strftime("%Y%m%d")), {"User-Agent": FINRA_UA}, tries=2, timeout=90, retry_missing=True)
        df = parse_shvol(blob.decode("utf-8", "replace"), uni) if blob else None
        if df is not None and len(df):
            _write(df, cached)
            return df
        if (today - day).days > 10:                           # 휴장일 등은 다시 시도하지 않는다
            (raw / f"none_{day:%Y%m%d}").write_text("")
        return None

    with ThreadPoolExecutor(6) as ex:
        frames = [f for f in ex.map(one, days) if f is not None]
    if not frames:
        return {"status": "failed", "detail": "FINRA 일별 공매도 거래량 파일을 하나도 못 받음"}
    w = compact_shvol(weekly_shvol(pd.concat(frames, ignore_index=True)))
    write_yearly(w, "short_volume_weekly", "week")
    say(f"shvol: {len(w):,}행, 종목 {w['ticker'].nunique()}, 주 {w['week'].min():%Y-%m-%d} ~ {w['week'].max():%Y-%m-%d}, 일 파일 {len(frames)}")
    return {"status": "ok", "rows": len(w)}


# ---------------------------------------------------------------- 단계: SEC

def quarter_list(first, today):
    y, q = first
    cur = (today.year, (today.month - 1) // 3 + 1)
    while (y, q) <= cur:
        yield y, q
        y, q = (y, q + 1) if q < 4 else (y + 1, 1)


def read_shares():
    """발행주식수 표 두 개를 합친다: shares_outstanding.csv.gz (SEC frames) + shares_outstanding_extra.csv.gz (companyfacts 의 표지·재무제표 값, frames 에 없는 종목·날짜).
    같은 (종목, 표지 날짜) 는 frames 값이 이긴다. 둘 다 없으면 None."""
    parts = []
    for name in ("shares_outstanding.csv.gz", "shares_outstanding_extra.csv.gz"):
        f = DATA / name
        if f.exists():
            parts.append(pd.read_csv(f, parse_dates=["cover_date", "avail"]))
    if not parts:
        return None
    return pd.concat(parts, ignore_index=True).drop_duplicates(["ticker", "cover_date"], keep="first").sort_values(["ticker", "cover_date"]).reset_index(drop=True)


def collect_shares(today=None):
    h = sec_headers()
    uni, today = load_universe(), pd.Timestamp(today or pd.Timestamp.today().normalize())
    raw = CACHE / "shares"
    raw.mkdir(parents=True, exist_ok=True)
    tj = raw / "company_tickers.json"
    blob = http_get(TICKERS_URL, h, sec=True)
    if blob:
        tj.write_bytes(blob)
    if not tj.exists():
        return {"status": "failed", "detail": "SEC 티커 표를 못 받음"}
    cik_ticker = {int(v["cik_str"]): v["ticker"] for v in json.loads(tj.read_text(encoding="utf-8")).values()}
    frames = []
    for y, q in quarter_list(SHARES_FIRST, today):
        f = raw / f"frame_{y}q{q}.json"
        stale = (today - pd.Timestamp(y, 3 * q, 1)).days < 150      # 최근 분기는 매번 다시 받는다 (뒤늦게 공시가 채워짐)
        if not f.exists() or stale:
            b = http_get(FRAMES_URL.format(y=y, q=q), h, sec=True)
            if b:
                f.write_bytes(b)
        if f.exists():
            frames.append(json.loads(f.read_text(encoding="utf-8")).get("data", []))
    d = shares_table(frames, cik_ticker, uni)
    if d.empty:
        return {"status": "failed", "detail": "발행주식수를 하나도 못 받음"}
    _write(d, DATA / "shares_outstanding.csv.gz")
    say(f"shares: {len(d):,}행, 종목 {d['ticker'].nunique()}, {d['cover_date'].min():%Y-%m-%d} ~ {d['cover_date'].max():%Y-%m-%d}")
    return {"status": "ok", "rows": len(d)}


def collect_insider(today=None):
    h = sec_headers()
    uni, today = load_universe(), pd.Timestamp(today or pd.Timestamp.today().normalize())
    raw = CACHE / "ins"
    raw.mkdir(parents=True, exist_ok=True)
    parts = []
    for y, q in quarter_list(INS_FIRST, today):
        f = raw / f"ins_{y}q{q}.csv.gz"
        done = (today - (pd.Timestamp(y, 3 * q, 1) + pd.offsets.MonthEnd(0))).days > 45          # 끝난 지 오래된 분기는 다시 받지 않는다
        if not f.exists() or (not done and time.time() - f.stat().st_mtime > 6 * 86400):
            blob = http_get(INS_URL.format(y=y, q=q), h, sec=True)
            if blob:
                z = zipfile.ZipFile(io.BytesIO(blob))
                rd = lambda n: pd.read_csv(z.open(n), sep="\t", dtype=str, quoting=3)          # noqa: E731
                _write(reduce_insider(rd("SUBMISSION.tsv"), rd("REPORTINGOWNER.tsv"), rd("NONDERIV_TRANS.tsv"), uni), f)
                say(f"insider {y}q{q}: ok")
            elif not f.exists():
                say(f"insider {y}q{q}: 없음(아직 안 나왔거나 막힘)")
        if f.exists():
            parts.append(pd.read_csv(f, parse_dates=["filed"], dtype={"accession": str, "owners": str}))
    if not parts:
        return {"status": "failed", "detail": "내부자 거래 자료를 하나도 못 받음"}
    w = insider_weekly(pd.concat(parts, ignore_index=True).drop_duplicates())
    _write(w, DATA / "insider_weekly.csv.gz")
    say(f"insider: {len(w):,}행, 종목 {w['ticker'].nunique()}, 주 {w['week'].min():%Y-%m-%d} ~ {w['week'].max():%Y-%m-%d}")
    return {"status": "ok", "rows": len(w)}


def f13_links(h):
    page = http_get(F13_PAGE, h, sec=True)
    if not page:
        return []
    links = ["https://www.sec.gov" + x for x in set(re.findall(r'href="([^"]*form13f\.zip)"', page.decode("utf-8", "replace")))]
    return sorted(links, key=lambda u: (_f13_end(u), u), reverse=True)              # 최근 구간이 앞


def f13_label(url):
    return url.rsplit("/", 1)[1].replace("_form13f.zip", "")


def build_cusip_map(zip_blobs, uni, h):
    """INFOTABLE 에서 보유액이 큰 CUSIP 후보를 모아 OpenFIGI 로 티커를 찾고, 우리 종목에 있는 것만 data/cusip_ticker.csv 에 남긴다."""
    tops = []
    for blob in zip_blobs:
        z = zipfile.ZipFile(io.BytesIO(blob))
        acc = []
        for ch in pd.read_csv(z.open("INFOTABLE.tsv"), sep="\t", dtype=str, quoting=3, chunksize=1_000_000,
                              usecols=["CUSIP", "VALUE", "PUTCALL", "SSHPRNAMTTYPE"]):
            ch = ch[ch["PUTCALL"].isna() & (ch["SSHPRNAMTTYPE"] == "SH")]
            ch["v"] = pd.to_numeric(ch["VALUE"], errors="coerce")
            acc.append(ch.groupby("CUSIP")["v"].sum())
        tops.append(pd.concat(acc).groupby(level=0).sum().nlargest(6500 if not tops else 3500))
    cand = sorted(set().union(*[set(t.index) for t in tops]))
    cand = [c for c in cand if isinstance(c, str) and len(c) == 9]
    cm = DATA / "cusip_ticker.csv"
    known = pd.read_csv(cm, dtype=str) if cm.exists() else pd.DataFrame(columns=["cusip", "ticker"])
    tried_f = CACHE / "figi_tried.txt"
    tried = set(tried_f.read_text().split()) if tried_f.exists() else set()
    todo = [c for c in cand if c not in tried]
    say(f"cusip: 후보 {len(cand)}, 새로 조회 {len(todo)}")
    found = {}
    for i in range(0, len(todo), 10):
        batch = todo[i:i + 10]
        body = json.dumps([{"idType": "ID_CUSIP", "idValue": c} for c in batch]).encode()
        for _ in range(4):
            try:
                req = urllib.request.Request(FIGI_URL, data=body, headers={"Content-Type": "application/json", "User-Agent": FINRA_UA})
                with urllib.request.urlopen(req, timeout=60) as r:
                    found.update(parse_figi(json.loads(r.read()), batch))
                break
            except urllib.error.HTTPError as e:
                time.sleep(30 if e.code == 429 else 5)
            except Exception:                                # noqa: BLE001
                time.sleep(5)
        else:
            continue                                         # 이 묶음은 다음에 다시
        tried.update(batch)
        time.sleep(2.6)                                      # 키 없는 OpenFIGI: 분당 25회
        if (i // 10) % 50 == 49:
            tried_f.write_text("\n".join(sorted(tried)))
    tried_f.write_text("\n".join(sorted(tried)))
    new = pd.DataFrame([(c, uni[norm_ticker(t)]) for c, t in found.items() if norm_ticker(t) in uni], columns=["cusip", "ticker"])
    out = pd.concat([known, new]).drop_duplicates("cusip", keep="last").sort_values("cusip")
    _write(out, cm)
    say(f"cusip 표: {len(out)}개 -> 종목 {out['ticker'].nunique()}")
    return out


def collect_f13(today=None, remap=False):
    h = sec_headers()
    uni, today = load_universe(), pd.Timestamp(today or pd.Timestamp.today().normalize())
    raw = CACHE / "f13"
    raw.mkdir(parents=True, exist_ok=True)
    links = f13_links(h)
    if not links:
        return {"status": "failed", "detail": "13F 일괄 자료 목록을 못 받음"}
    links = [u for u in links if _f13_end(u) >= F13_FIRST_PERIOD]

    cm = DATA / "cusip_ticker.csv"
    if remap or not cm.exists():
        blobs = []
        for u in (links[:1] + [x for x in links if "2019" in x][:1] + [x for x in links if "2016" in x][:1]):     # 최근 + 2019 + 2016 (CUSIP 이 바뀐 종목 보완)
            b = http_get(u, h, sec=True, timeout=600)
            if b:
                blobs.append(b)
        if not blobs:
            return {"status": "failed", "detail": "13F 자료를 못 받음"}
        build_cusip_map(blobs, uni, h)
        del blobs
    cmap = pd.read_csv(cm, dtype=str)
    cusips, cusip_ticker = set(cmap["cusip"]), dict(zip(cmap["cusip"], cmap["ticker"]))

    parts, fil = [], []
    for u in links:
        label = f13_label(u)
        f = raw / f"f13_{label}.csv.gz"
        ff = raw / f"filers_{label}.csv.gz"
        recent = (today - _f13_end(u)).days < 120 and (not f.exists() or time.time() - f.stat().st_mtime > 20 * 86400)   # 최근 구간은 20일에 한 번만 다시 받는다
        if not f.exists() or recent or remap:
            b = http_get(u, h, sec=True, timeout=900)
            if not b:
                say(f"f13 {label}: 못 받음")
                continue
            z = zipfile.ZipFile(io.BytesIO(b))
            names = {n.upper().rsplit("/", 1)[-1]: n for n in z.namelist()}
            if "SUBMISSION.TSV" not in names or "INFOTABLE.TSV" not in names:
                say(f"f13 {label}: 표 이름이 달라 건너뜀 ({sorted(names)[:6]})")
                continue
            subm = pd.read_csv(z.open(names["SUBMISSION.TSV"]), sep="	", dtype=str, quoting=3)
            aggs = []
            for ch in pd.read_csv(z.open(names["INFOTABLE.TSV"]), sep="\t", dtype=str, quoting=3, chunksize=1_000_000,
                                  usecols=["ACCESSION_NUMBER", "CUSIP", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"]):
                ch = ch[ch["CUSIP"].isin(cusips)]
                if len(ch):
                    aggs.append(ch)
            info = pd.concat(aggs, ignore_index=True) if aggs else pd.DataFrame(columns=["ACCESSION_NUMBER", "CUSIP", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"])
            # 같은 기관의 (분기, CUSIP) 합친 뒤 세야 하므로 조각이 아니라 전체를 한 번에 집계한다
            _write(f13_period_agg(info, subm, cusips), f)
            _write(f13_filers(subm), ff)
            del b, z, info
            say(f"f13 {label}: ok")
        if f.exists():
            parts.append(pd.read_csv(f, parse_dates=["period"], dtype={"cusip": str}))
            fil.append(pd.read_csv(ff, parse_dates=["period"]))
    if not parts:
        return {"status": "failed", "detail": "13F 자료를 하나도 못 처리함"}
    # 같은 (분기, CUSIP) 이 두 파일에 걸치면 합친다 (한 기관은 한 파일에만 있으므로 중복 아님)
    cat = pd.concat(parts, ignore_index=True).groupby(["period", "cusip"], as_index=False).agg(holders=("holders", "sum"), shares=("shares", "sum"))
    filers = pd.concat(fil).groupby("period", as_index=False)["filers"].sum()
    q = f13_quarterly([cat], cusip_ticker, filers)
    q = q[q["period"] >= F13_FIRST_PERIOD]
    _write(q, DATA / "inst13f_quarterly.csv.gz")
    say(f"f13: {len(q):,}행, 종목 {q['ticker'].nunique()}, 분기 {q['period'].min():%Y-%m-%d} ~ {q['period'].max():%Y-%m-%d}")
    return {"status": "ok", "rows": len(q)}


def _f13_end(url):
    """일괄 자료 이름 -> 구간 끝 날짜 (2023q4 형식 또는 01dec2025-28feb2026 형식)."""
    lab = f13_label(url)
    m = re.match(r"(\d{4})q(\d)$", lab)
    if m:
        return pd.Timestamp(int(m.group(1)), 3 * int(m.group(2)), 1) + pd.offsets.MonthEnd(0)
    return pd.to_datetime(lab.split("-")[-1], format="%d%b%Y", errors="coerce")


# ---------------------------------------------------------------- 실행

STEPS = {"short": collect_short, "shvol": collect_shvol, "shares": collect_shares, "insider": collect_insider, "f13": collect_f13}
SEC_STEPS = {"shares", "insider", "f13"}


def run(names, remap=False, today=None):
    """단계별로 격리해서 돈다: {단계: {status, ...}}. SEC User-Agent 가 없으면 SEC 단계는 skipped."""
    res = {}
    for n in names:
        try:
            if n in SEC_STEPS and not os.environ.get(UA_ENV, "").strip():
                res[n] = {"status": "skipped", "detail": f"환경 변수 {UA_ENV} 없음 (SEC 단계 건너뜀)"}
            elif n == "f13":
                res[n] = collect_f13(today, remap=remap)
            else:
                res[n] = STEPS[n](today)
        except NoUserAgent as exc:
            res[n] = {"status": "skipped", "detail": str(exc)}
        except Exception as exc:                             # noqa: BLE001 - 한 단계 실패가 다른 단계를 막지 않는다
            res[n] = {"status": "failed", "detail": f"{type(exc).__name__}: {str(exc)[:200]}"}
        say(f"[{n}] {res[n]['status']}" + (f" - {res[n]['detail']}" if res[n].get("detail") else ""))
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("steps", nargs="*", default=["all"], help="short shvol shares insider f13 all")
    ap.add_argument("--remap", action="store_true", help="CUSIP->티커 표와 13F 분기 파일을 처음부터 다시 만든다")
    a = ap.parse_args(argv)
    names = list(STEPS) if "all" in a.steps else a.steps
    bad = [n for n in names if n not in STEPS]
    if bad:
        ap.error(f"모르는 단계: {bad}")
    res = run(names, remap=a.remap)
    if any(r["status"] == "failed" for r in res.values()):
        return 1
    return 3 if any(r["status"] == "skipped" for r in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
