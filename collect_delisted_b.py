"""상장폐지 종목의 공매도 · 내부자 거래 · 13F · 발행주식수 (collect_short_insider_13f.py 의 짝). 규칙 기반 집계만, 무료 자료만, AI/LLM 없음.

대상: data/delisted_events.csv 중 '시가총액 3억 달러 이상 이력, 거래소 이전·펀드·SPAC 제외, 폐지된(또는 파산한)' 1,228건 (research/delisted_measure.py 와 같은 규칙).
종목 코드는 다시 쓰이므로 코드만으로 붙이지 않는다:
  * 내부자 거래: 회사 CIK 로 붙인다 (Form 4 의 발행사 CIK).        * 발행주식수: CIK 로 붙인다 (SEC frames).
  * 13F: 13F 는 CUSIP + 발행사 이름만 있다 -> 폐지 사건 회사 이름(정규화)과 같은 이름의 CUSIP 만, 그리고 지금 살아 있는 종목의 CUSIP 은 뺀다.
  * FINRA 공매도: 코드(+파산 후 붙는 Q)로 찾되, 폐지일 3년 전 ~ 폐지일 + 10일 안의 행만, 같은 코드를 쓰는 다른 폐지 회사나 지금 종목과 기간이 겹치면 버린다.
결과(data/, 같은 이름 앞에 delisted_): 모든 행에 cik, ticker, delist_date, outcome(merger/failure) 이 붙는다. 사건별 요약은 delisted_coverage.csv.
원자료는 research/cache/b/ (git 제외). 다시 만들기:  python collect_delisted_b.py all   (SEC 단계는 STOCK_TREND_SEC_USER_AGENT 필요)
"""
import argparse
import io
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import collect_short_insider_13f as c

ROOT = Path(__file__).resolve().parent
DATA, CACHE = c.DATA, c.CACHE
BEFORE_DAYS, AFTER_DAYS = 1100, 10
FAIL = {"파산", "상장 요건 미달·자진", "기타(사유 불명)"}
NAME_DROP = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "PLC", "LLC", "LP", "THE", "NEW", "DEL", "COM", "HOLDINGS", "HLDGS",
             "HLDG", "HOLDING", "GROUP", "GRP", "INTL", "INTERNATIONAL", "CL", "CLASS", "A", "B", "SHS", "ORD", "NV", "SA", "AG", "DE", "MD", "NEW"}


# ---------------------------------------------------------------- 순수 함수 (tests/test_collect_delisted_b.py)

def load_events():
    ev = pd.read_csv(DATA / "delisted_events.csv", dtype={"sic": str})
    ev = ev[ev["in_universe"] & (~ev["still_listed"] | (ev["reason"] == "파산")) & ~ev["spac_or_fund"]].copy()
    ev["delist_date"] = pd.to_datetime(ev["delist_date"])
    ev["outcome"] = np.where(ev["reason"].isin(FAIL), "failure", "merger")
    ev["tk"] = ev["ticker"].map(lambda s: c.norm_ticker(s) if isinstance(s, str) and s.strip() else None)
    ev["win_start"] = ev["delist_date"] - pd.Timedelta(days=BEFORE_DAYS)
    ev["win_end"] = ev["delist_date"] + pd.Timedelta(days=AFTER_DAYS)
    return ev.reset_index(drop=True)


def norm_name(s):
    """13F 발행사 이름과 SEC 회사 이름을 같은 모양으로: 대문자, 기호 제거, 흔한 꼬리말(INC·CORP·HOLDINGS …) 제거."""
    toks = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper().replace("&", " AND ")).split()
    toks = [t for t in toks if t not in NAME_DROP]
    return " ".join(toks)


def finra_universe(events):
    """FINRA 파일에서 뽑을 심볼: {정규화 심볼: 폐지 티커}. 파산 뒤 붙는 Q 형(예: ACETQ)도 같은 종목."""
    m = {}
    for t in events["tk"].dropna().unique():
        m[t] = t
        m.setdefault(t + "Q", t)
    return m


def assign_ticker_rows(rows, events, date_col, survivors_first_date):
    """코드로 찾은 행 -> 사건(cik)에 붙인다. 같은 코드를 쓴 다른 폐지 사건과 기간이 겹치거나(모호), 지금 살아 있는 종목의 가격 이력과 겹치면 버린다.
    survivors_first_date: {티커: 지금 종목의 첫 가격 날짜} (이 날짜 이후 그 코드는 지금 종목과 겹칠 수 있다)."""
    if rows.empty:
        return rows.assign(cik=pd.Series(dtype="int64"))
    ev = events.dropna(subset=["tk"])[["cik", "tk", "win_start", "win_end"]]
    m = rows.merge(ev, left_on="ticker", right_on="tk")
    m = m[(m[date_col] >= m["win_start"]) & (m[date_col] <= m["win_end"])]
    m["n_hit"] = m.groupby(["ticker", date_col])["cik"].transform("nunique")
    m = m[m["n_hit"] == 1]
    first = pd.to_datetime(m["ticker"].map(survivors_first_date))
    m = m[first.isna() | (m[date_col] < first)]
    return m.drop(columns=["tk", "win_start", "win_end", "n_hit"]).reset_index(drop=True)


def reduce_insider_cik(sub, own, tr, ciks):
    """collect_short_insider_13f.reduce_insider 와 같은 규칙인데 종목 코드 대신 발행사 CIK 로 고른다. ticker 칸에는 CIK 문자열을 넣는다."""
    sub = sub[sub["DOCUMENT_TYPE"] == "4"].copy()
    sub["cikn"] = pd.to_numeric(sub["ISSUERCIK"], errors="coerce")
    sub = sub[sub["cikn"].isin(ciks)]
    sub["ticker"] = sub["cikn"].astype("int64").astype(str)
    return c.reduce_insider(sub.drop(columns=["ISSUERTRADINGSYMBOL"]).assign(ISSUERTRADINGSYMBOL=sub["ticker"]), own, tr, {t: t for t in sub["ticker"].unique()})


def match_13f_names(names_by_cusip, events, survivor_cusips):
    """{cusip: 13F 이름} -> {cusip: cik}. 정규화한 이름이 사건 회사 이름과 같고, 그 이름의 사건이 하나뿐이며, 지금 종목의 CUSIP 이 아닐 때만."""
    by = events.assign(nn=events["name"].map(norm_name)).groupby("nn")["cik"].agg(list)
    out = {}
    for cus, nm in names_by_cusip.items():
        if cus in survivor_cusips:
            continue
        ciks = by.get(norm_name(nm))
        if ciks is not None and len(ciks) == 1 and norm_name(nm):
            out[cus] = ciks[0]
    return out


def tag(df, events):
    e = events.set_index("cik")[["ticker", "delist_date", "outcome"]].rename(columns={"ticker": "ev_ticker"})
    d = df.merge(e, left_on="cik", right_index=True, how="left")
    d["ticker"] = d["ev_ticker"].where(d["ev_ticker"].notna(), d.get("ticker"))
    d["delisted"] = 1
    return d.drop(columns=["ev_ticker"])


# ---------------------------------------------------------------- 단계

def survivors_first():
    w = pd.read_csv(DATA / "weekly_prices.csv.gz", usecols=["symbol", "session"], dtype={"symbol": str}, parse_dates=["session"])
    return w.groupby("symbol")["session"].min().rename(lambda s: c.norm_ticker(s)).to_dict()


def _fetch_frames(days_or_anchors, fetch_one):
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(5) as ex:
        return [f for f in ex.map(fetch_one, days_or_anchors) if f is not None]


def step_short(ev, today):
    uni = finra_universe(ev)
    raw = CACHE / "sid"
    raw.mkdir(parents=True, exist_ok=True)

    def one(anchor):
        cached = raw / f"si_{anchor:%Y%m%d}.csv.gz"
        if cached.exists():
            return pd.read_csv(cached, parse_dates=["settle"])
        for back in range(0, 5):
            day = anchor - pd.Timedelta(days=back)
            if day.weekday() >= 5:
                continue
            blob = c.http_get(c.FINRA_SI_URL.format(d=day.strftime("%Y%m%d")), {"User-Agent": c.FINRA_UA}, tries=2, retry_missing=True)
            if blob:
                df = c.parse_finra_si(blob.decode("utf-8", "replace"), uni)
                if df is not None:
                    c._write(df, cached)
                    return df
        return None

    fr = _fetch_frames(c.si_anchor_dates(c.SI_START, today), one)
    d = pd.concat(fr, ignore_index=True).drop_duplicates(["ticker", "settle"])
    d = assign_ticker_rows(d, ev, "settle", survivors_first())
    d["avail"] = c.avail_si(d["settle"]).to_numpy()
    sh = _read("delisted_shares_outstanding", ["avail"])
    d["ticker"] = d["cik"].astype(str)                                   # add_si_ratios 는 'ticker' 로 붙이므로 CIK 문자열을 빌려 쓴다
    d = c.add_si_ratios(d, sh.assign(ticker=sh["cik"].astype(str)) if sh is not None else None)
    d = tag(d, ev)
    _write_out(d, "delisted_short_interest", "settle")
    return d


def step_shvol(ev, today):
    uni = finra_universe(ev)
    raw = CACHE / "svd"
    raw.mkdir(parents=True, exist_ok=True)

    def one(day):
        cached = raw / f"sv_{day:%Y%m%d}.csv.gz"
        if cached.exists():
            return pd.read_csv(cached, parse_dates=["date"])
        blob = c.http_get(c.FINRA_VOL_URL.format(d=day.strftime("%Y%m%d")), {"User-Agent": c.FINRA_UA}, tries=2, timeout=90, retry_missing=True)
        df = c.parse_shvol(blob.decode("utf-8", "replace"), uni) if blob else None
        if df is not None:
            c._write(df, cached)
            return df
        return None

    fr = _fetch_frames(list(pd.bdate_range(c.SHVOL_START, today)), one)
    d = pd.concat(fr, ignore_index=True)
    d = assign_ticker_rows(d, ev, "date", survivors_first())
    w = c.weekly_shvol(d.drop(columns=["cik"]).assign(ticker=d["cik"].astype(str)))
    w = c.compact_shvol(w).assign(cik=lambda x: x["ticker"].astype("int64")).drop(columns="ticker")
    w = tag(w, ev)
    _write_out(w, "delisted_short_volume_weekly", "week")
    return w


def step_shares(ev):
    import json
    rows = []
    for f in sorted((CACHE / "shares").glob("frame_*.json")):
        for r in json.loads(f.read_text(encoding="utf-8")).get("data", []):
            if int(r["cik"]) in set(ev["cik"]) and r.get("val"):
                rows.append((int(r["cik"]), r["end"], r["val"]))
    d = pd.DataFrame(rows, columns=["cik", "cover_date", "shares"])
    d["cover_date"] = pd.to_datetime(d["cover_date"])
    d["avail"] = d["cover_date"] + pd.Timedelta(days=c.SHARES_LAG_DAYS)
    d = d.drop_duplicates(["cik", "cover_date"], keep="last").sort_values(["cik", "cover_date"])
    e = ev.set_index("cik")
    d = d[d["cover_date"] <= d["cik"].map(e["win_end"])]
    d = tag(d, ev)
    _write_out(d, "delisted_shares_outstanding", "cover_date")
    return d


def step_insider(ev, today):
    h = c.sec_headers()
    raw = CACHE / "insd"
    raw.mkdir(parents=True, exist_ok=True)
    ciks = set(ev["cik"])
    parts = []
    for y, q in c.quarter_list((2016, 1), today):
        f = raw / f"ins_{y}q{q}.csv.gz"
        if not f.exists():
            blob = c.http_get(c.INS_URL.format(y=y, q=q), h, sec=True)
            if not blob:
                continue
            z = zipfile.ZipFile(io.BytesIO(blob))
            rd = lambda n: pd.read_csv(z.open(n), sep="\t", dtype=str, quoting=3)          # noqa: E731
            c._write(reduce_insider_cik(rd("SUBMISSION.tsv"), rd("REPORTINGOWNER.tsv"), rd("NONDERIV_TRANS.tsv"), ciks), f)
            c.say(f"insider {y}q{q}: ok")
        parts.append(pd.read_csv(f, parse_dates=["filed"], dtype={"accession": str, "owners": str, "ticker": str}))
    tx = pd.concat(parts, ignore_index=True).drop_duplicates()
    w = c.insider_weekly(tx)
    w["cik"] = w["ticker"].astype("int64")
    w = w.drop(columns="ticker")
    e = ev.set_index("cik")
    w = w[(w["week"] >= w["cik"].map(e["win_start"])) & (w["week"] <= w["cik"].map(e["win_end"]))]
    w = tag(w, ev)
    _write_out(w, "delisted_insider_weekly", "week")
    return w


def step_f13(ev, today):
    h = c.sec_headers()
    raw = CACHE / "f13d"
    raw.mkdir(parents=True, exist_ok=True)
    nset = set(ev["name"].map(norm_name)) - {""}
    surv = set(pd.read_csv(DATA / "cusip_ticker.csv", dtype=str)["cusip"])
    links = [u for u in c.f13_links(h) if c._f13_end(u) >= pd.Timestamp("2016-10-01")]
    parts, fil = [], []
    for u in links:
        label = c.f13_label(u)
        f, ff = raw / f"f13_{label}.csv.gz", raw / f"filers_{label}.csv.gz"
        if not f.exists():
            b = c.http_get(u, h, sec=True, timeout=900)
            if not b:
                continue
            z = zipfile.ZipFile(io.BytesIO(b))
            names = {n.upper().rsplit("/", 1)[-1]: n for n in z.namelist()}
            if "SUBMISSION.TSV" not in names or "INFOTABLE.TSV" not in names:
                continue
            subm = pd.read_csv(z.open(names["SUBMISSION.TSV"]), sep="\t", dtype=str, quoting=3)
            keep = []
            for ch in pd.read_csv(z.open(names["INFOTABLE.TSV"]), sep="\t", dtype=str, quoting=3, chunksize=1_000_000,
                                  usecols=["ACCESSION_NUMBER", "NAMEOFISSUER", "CUSIP", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"]):
                un = ch["NAMEOFISSUER"].dropna().unique()
                good = {n for n in un if norm_name(n) in nset}
                ch = ch[ch["NAMEOFISSUER"].isin(good) & ~ch["CUSIP"].isin(surv)]
                if len(ch):
                    keep.append(ch)
            info = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame(columns=["ACCESSION_NUMBER", "NAMEOFISSUER", "CUSIP", "SSHPRNAMT", "SSHPRNAMTTYPE", "PUTCALL"])
            agg = c.f13_period_agg(info, subm, set(info["CUSIP"]))
            nm = info.drop_duplicates("CUSIP").set_index("CUSIP")["NAMEOFISSUER"]
            agg["name13f"] = agg["cusip"].map(nm)
            c._write(agg, f)
            c._write(c.f13_filers(subm), ff)
            c.say(f"f13d {label}: ok")
            del b, z, info
        if f.exists():
            parts.append(pd.read_csv(f, parse_dates=["period"], dtype={"cusip": str}))
            fil.append(pd.read_csv(ff, parse_dates=["period"]))
    cat = pd.concat(parts, ignore_index=True)
    nm = cat.dropna(subset=["name13f"]).drop_duplicates("cusip").set_index("cusip")["name13f"].to_dict()
    cmap = match_13f_names(nm, ev, surv)
    cat = cat[cat["cusip"].isin(cmap)].copy()
    cat["cik"] = cat["cusip"].map(cmap).astype("int64")
    q = cat.groupby(["cik", "period", "cusip"], as_index=False).agg(holders=("holders", "sum"), shares=("shares", "sum"))
    q = q.groupby(["cik", "period"], as_index=False).agg(holders=("holders", "max"), shares=("shares", "sum"))
    filers = pd.concat(fil).groupby("period", as_index=False)["filers"].sum()
    q = q.merge(filers, on="period", how="left")
    q["avail"] = q["period"] + pd.Timedelta(days=c.F13_LAG_DAYS)
    q = q.sort_values(["cik", "period"])
    gap = q.groupby("cik")["period"].diff().dt.days
    q["holders_chg"] = np.where(gap.between(80, 100), q["holders"] - q.groupby("cik")["holders"].shift(1), np.nan)
    e = ev.set_index("cik")
    q = q[(q["period"] >= q["cik"].map(e["win_start"])) & (q["period"] <= q["cik"].map(e["delist_date"]))]
    q = tag(q, ev)
    _write_out(q, "delisted_inst13f_quarterly", "period")
    return q


def _write_out(df, name, datecol):
    first = ["cik", "ticker", "delisted", "delist_date", "outcome"]
    df = df[first + [x for x in df.columns if x not in first]].sort_values(["cik", datecol]).reset_index(drop=True)
    c._write(df, DATA / f"{name}.csv.gz")
    c.say(f"{name}: {len(df):,}행, 사건 {df['cik'].nunique()}")


def _read(name, parse):
    p = DATA / f"{name}.csv.gz"
    return pd.read_csv(p, parse_dates=parse) if p.exists() else None


def coverage(ev):
    out = ev[["cik", "ticker", "name", "sic", "delist_date", "reason", "outcome", "float_usd", "float_max_3y"]].copy()
    for key, stem, col in (("short_interest", "delisted_short_interest", "settle"), ("short_volume", "delisted_short_volume_weekly", "week"),
                           ("insider", "delisted_insider_weekly", "week"), ("f13", "delisted_inst13f_quarterly", "period"),
                           ("shares", "delisted_shares_outstanding", "cover_date")):
        d = _read(stem, [col])
        n = d.groupby("cik").size() if d is not None else pd.Series(dtype=int)
        out[f"rows_{key}"] = out["cik"].map(n).fillna(0).astype(int)
    c._write(out, DATA / "delisted_coverage.csv")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="*", default=["all"], help="shares short shvol insider f13 all")
    a = ap.parse_args(argv)
    today = pd.Timestamp.today().normalize()
    ev = load_events()
    names = ["shares", "short", "shvol", "insider", "f13"] if "all" in a.steps else a.steps
    for n in names:
        {"shares": lambda: step_shares(ev), "short": lambda: step_short(ev, today), "shvol": lambda: step_shvol(ev, today),
         "insider": lambda: step_insider(ev, today), "f13": lambda: step_f13(ev, today)}[n]()
    cov = coverage(ev)
    c.say("사건 수 %d, 자료가 있는 사건: " % len(cov) + ", ".join(f"{k[5:]} {int((cov[k] > 0).sum())}" for k in cov.columns if k.startswith("rows_")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
