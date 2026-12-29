"""SEC 재무제표(XBRL)를 창고(C:\\stock-data, STOCK_DATA_DIR)의 `financials`·`financials_facts` 로 모으고, 사이트용 작은 요약을 data/ 에 쓴다.
무료 공개 자료만 쓰고 규칙 기반(AI 호출 없음)이다. 계산은 financials.py(순수 함수), 이 파일은 읽기·쓰기·주간 갱신이다.

    python collect_financials.py build            # 창고 sec_facts(SEC companyfacts 일괄 파일) 전체에서 처음부터 만든다 (이어하기 가능, 인터넷 요청 없음)
    python collect_financials.py weekly           # 지난 며칠 새로 공시한 회사만 SEC API 로 다시 받아 갱신 + 요약 다시 쓰기 (User-Agent 환경 변수 필요)
    python collect_financials.py weekly --dry-run # 어떤 회사를 받을지만 보여 준다 (아무것도 바꾸지 않음)
    python collect_financials.py summary          # 창고 -> data/financials_summary.csv.gz, data/financials_status.csv.gz 만 다시 쓴다
    python collect_financials.py coverage         # 항목별 채워진 비율(문서용)

SEC User-Agent 는 환경 변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽고 출력·저장하지 않는다. 요청은 초당 4건 이하(SEC 한도 10건)로 느리게 보낸다.
종료 코드: 0 성공, 3 User-Agent·창고가 없어 건너뜀.
"""
import argparse
import gzip
import io
import json
import re
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

import financials as F
from data_warehouse import config
from data_warehouse.collectors import sec_bulk
from data_warehouse.store import write_parquet

REPO = Path(__file__).resolve().parent
DATA = REPO / "data"
STATE = "financials"
DS_WIDE, DS_LONG = "financials", "financials_facts"
CHUNK = 600
REQUEST_GAP = 0.25                  # 초 (초당 4건 이하)
INDEX_LOOKBACK_DAYS = 4             # 지난번 처리일보다 이만큼 앞부터 다시 본다 (companyfacts 반영 지연 대비)
SUMMARY_FILE = DATA / "financials_summary.csv.gz"
STATUS_FILE = DATA / "financials_status.csv.gz"
EXIT_SKIP = 3


# ---------------------------------------------------------------- 대상 회사
def _read_csv_col(name, col):
    p = DATA / name
    return set(pd.read_csv(p, usecols=[col])[col].dropna().astype("int64")) if p.exists() else set()


def master():
    return pd.read_parquet(config.root() / "us_master" / "data.parquet")


def universe_ciks():
    """재무를 모을 회사: 현재 상장(ETF 제외) + 상장폐지 + 티커 재사용 목록 + 시점 정확 종목 목록에 있는 회사 + 티커가 있는 SEC 등록 회사."""
    m = master()
    ciks = set(m.loc[~m["is_etf"].fillna(False).astype(bool) & m["cik"].notna(), "cik"].astype("int64"))
    ciks |= _read_csv_col("delisted_events.csv", "cik")
    ciks |= _read_csv_col("ticker_reuse.csv", "cik")
    for ds in ("pit_universe_spans", "pit_listings_finra"):
        p = config.root() / ds / "data.parquet"
        if p.exists():
            d = pd.read_parquet(p)
            if "cik" in d:
                ciks |= set(d["cik"].dropna().astype("int64"))
    d = config.root() / "sec_companies"
    if d.exists():
        sc = pd.concat([pd.read_parquet(f, columns=["cik", "tickers"]) for f in sorted(d.glob("*.parquet"))])
        ciks |= set(sc.loc[sc["tickers"].fillna("") != "", "cik"].astype("int64"))
    return sorted(ciks)


def cik_ticker_map():
    """회사 -> 가격 표의 티커(야후 형식). 같은 회사에 티커가 여럿이면 상장 중인 것, 가격 기간이 긴 것을 우선."""
    m = master()
    m = m[m["cik"].notna() & ~m["is_etf"].fillna(False).astype(bool)].copy()
    m["span"] = (pd.to_datetime(m["last_price"], errors="coerce") - pd.to_datetime(m["first_price"], errors="coerce")).dt.days.fillna(-1)
    m["listed"] = (m["status"] == "listed").astype(int)
    m = m.sort_values(["cik", "listed", "span"], ascending=[True, False, False]).drop_duplicates("cik")
    return dict(zip(m["cik"].astype("int64"), m["yahoo_ticker"]))


# ---------------------------------------------------------------- 가격 (공시일 종가)
def make_price_fn(con=None, max_stale_days=7):
    """wide -> (cik, filed, price). 공시일 이전 가장 가까운 거래일 종가(원래 값 close). 7일 넘게 오래된 가격은 쓰지 않는다."""
    roots = [config.root() / "us_prices_daily", config.root() / "us_delisted_prices_daily"]
    globs = [r.as_posix() + "/**/*.parquet" for r in roots if r.exists() and list(r.rglob("*.parquet"))]
    tmap = cik_ticker_map()
    if not globs:
        return lambda w: None
    c = con or duckdb.connect()

    def fn(w):
        t = w[["cik", "filed"]].drop_duplicates().copy()
        t["ticker"] = t["cik"].map(tmap)
        t = t[t["ticker"].notna()]
        if t.empty:
            return None
        t["filed"] = pd.to_datetime(t["filed"]).dt.date
        c.register("fin_t", t)
        src = ", ".join(f"'{g}'" for g in globs)
        df = c.execute(f"""select t.cik, t.filed, p.close as price, p.date as pdate
            from fin_t t asof left join (select ticker, date, close from read_parquet([{src}]) where ticker in (select ticker from fin_t) and close > 0) p
            on t.ticker = p.ticker and t.filed >= p.date""").df()
        c.unregister("fin_t")
        df["filed"] = pd.to_datetime(df["filed"])
        age = (df["filed"] - pd.to_datetime(df["pdate"])).dt.days
        df.loc[~(age <= max_stale_days), "price"] = np.nan
        return df[["cik", "filed", "price"]]
    return fn


# ---------------------------------------------------------------- 만들기
def fetch_facts(con, ciks):
    tl = ",".join(f"'{t}'" for t in F.TAG_FILTER)
    con.register("fin_c", pd.DataFrame({"cik": np.asarray(ciks, dtype="int32")}))
    g = (config.root() / "sec_facts").as_posix() + "/*.parquet"
    df = con.execute(f"""select cik, taxonomy, tag, unit, period_start, period_end, value, accn, fy, fp, form, filed
        from read_parquet('{g}') where cik in (select cik from fin_c) and taxonomy in ('us-gaap','ifrs-full') and tag in ({tl})""").df()
    con.unregister("fin_c")
    return df


def _wide_to_store(w):
    w = w.copy()
    for c in ("period_end", "filed"):
        w[c] = pd.to_datetime(w[c]).dt.date
    w["cik"] = w["cik"].astype("int32")
    w["fy"] = pd.to_numeric(w["fy"], errors="coerce").astype("Int32")
    return w


def _long_to_store(lg):
    lg = lg.copy()
    for c in ("period_start", "period_end", "filed"):
        lg[c] = pd.to_datetime(lg[c]).dt.date
    lg["cik"] = lg["cik"].astype("int32")
    lg["fy"] = pd.to_numeric(lg["fy"], errors="coerce").astype("Int32")
    lg["period_start"] = lg["period_start"].where(lg["ptype"] != "I", None)
    return lg


def build_chunk(con, ciks, price_fn):
    facts = fetch_facts(con, ciks)
    long, wide = F.build(facts, price_fn)
    return long, wide


def build(chunk=CHUNK, limit_chunks=None):
    """창고 sec_facts -> financials, financials_facts (이어하기: 끝낸 묶음은 건너뜀). 끝나면 요약도 쓴다."""
    ciks = universe_ciks()
    st = config.load_state(STATE)
    if st.get("universe") != len(ciks) and st.get("done_chunks"):
        st = {}                                                # 대상이 바뀌었으면 처음부터
    price_fn = make_price_fn()
    con = duckdb.connect()
    n = -(-len(ciks) // chunk)
    t0 = time.monotonic()
    for i in range(0, len(ciks), chunk):
        idx = i // chunk
        w_path = config.dataset_dir(DS_WIDE) / f"fin_{idx:04d}.parquet"
        l_path = config.dataset_dir(DS_LONG) / f"facts_{idx:04d}.parquet"
        if w_path.exists() and l_path.exists() and idx < st.get("done_chunks", 0):
            continue
        if limit_chunks is not None and idx >= limit_chunks:
            break
        config.check_room(expected_bytes=200 * 1024 * 1024)
        part = ciks[i:i + chunk]
        long, wide = build_chunk(con, part, price_fn)
        write_parquet(_long_to_store(long), l_path, sort=["cik", "field", "period_end", "filed"])
        write_parquet(_wide_to_store(wide), w_path, sort=["cik", "ptype", "period_end", "filed"])
        st.update(done_chunks=idx + 1, universe=len(ciks), total_chunks=n, chunk=chunk)
        config.save_state(STATE, st)
        config.log(f"financials 묶음 {idx + 1}/{n}: 회사 {len(part)}개, 재무 {len(wide):,}줄, 사실 {len(long):,}줄 ({time.monotonic() - t0:.0f}초)")
    st["complete"] = st.get("done_chunks", 0) >= n
    config.save_state(STATE, st)
    return st


# ---------------------------------------------------------------- 일부 회사만 바꿔 끼우기 (주간)
def _file_ranges(ds):
    d = config.root() / ds
    files = sorted(d.glob("*.parquet"))
    out = []
    for f in files:
        r = duckdb.connect().execute(f"select min(cik), max(cik) from read_parquet('{f.as_posix()}')").fetchone()
        out.append((f, r[0], r[1]))
    return out


def replace_ciks(ds, new_df, ciks, prefix):
    """데이터셋의 해당 회사 줄을 지우고 new_df 로 바꾼다. 회사는 자기 CIK 범위의 파일에 들어간다(범위 밖이면 가장 가까운 파일)."""
    ranges = _file_ranges(ds)
    ciks = set(int(c) for c in ciks)
    if not ranges:
        write_parquet(new_df, config.dataset_dir(ds) / f"{prefix}_0000.parquet")
        return
    def target(c):
        for f, lo, hi in ranges:
            if lo <= c <= hi:
                return f
        return min(ranges, key=lambda r: min(abs(c - r[1]), abs(c - r[2])))[0]
    by_file = {}
    for c in ciks:
        by_file.setdefault(target(c), set()).add(c)
    for f, cs in by_file.items():
        old = pd.read_parquet(f)
        keep = old[~old["cik"].isin(cs)]
        add = new_df[new_df["cik"].isin(cs)]
        sort = ["cik", "field", "period_end", "filed"] if "field" in new_df else ["cik", "ptype", "period_end", "filed"]
        merged = pd.concat([keep, add], ignore_index=True) if len(add) else keep
        write_parquet(merged, f, sort=sort)


def rebuild_ciks(ciks, facts):
    """주어진 회사의 facts(sec_facts 모양) -> 창고에 바꿔 끼운다. 반환: 새 재무 줄 수."""
    long, wide = F.build(facts, make_price_fn())
    ciks = [int(c) for c in ciks]
    replace_ciks(DS_LONG, _long_to_store(long) if len(long) else _empty_like(DS_LONG), ciks, "facts")
    replace_ciks(DS_WIDE, _wide_to_store(wide) if len(wide) else _empty_like(DS_WIDE), ciks, "fin")
    return len(wide)


def _empty_like(ds):
    f = sorted((config.root() / ds).glob("*.parquet"))[0]
    return pd.read_parquet(f).iloc[0:0]


# ---------------------------------------------------------------- 주간: 새 공시 회사 찾기
INDEX_URL = "https://www.sec.gov/Archives/edgar/daily-index/{y}/QTR{q}/form.{d}.idx"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
_IDX = re.compile(r"^(?P<form>\S+(?: \S+)*?)\s{2,}(?P<name>.+?)\s+(?P<cik>\d+)\s+(?P<date>\d{8})\s+(?P<file>\S+)\s*$")


def parse_index(text):
    """EDGAR 일별 색인(form.YYYYMMDD.idx) -> [(form, cik, yyyymmdd)]. 순수 함수 (시험 대상)."""
    out = []
    for line in text.splitlines():
        m = _IDX.match(line)
        if m and m.group("form") in F.PERIODIC_FORMS:
            out.append((m.group("form"), int(m.group("cik")), m.group("date")))
    return out


def index_url(day):
    return INDEX_URL.format(y=day.year, q=(day.month - 1) // 3 + 1, d=f"{day:%Y%m%d}")


def days_to_scan(last, today, lookback=INDEX_LOOKBACK_DAYS):
    """지난번 처리일(없으면 7일 전) - lookback 일부터 오늘까지의 평일 목록."""
    start = (last - timedelta(days=lookback)) if last else today - timedelta(days=7)
    days = [start + timedelta(days=i) for i in range((today - start).days + 1)]
    return [d for d in days if d.weekday() < 5]


def sec_fetch(url):
    return config.http_get(url, sec=True, sleep=REQUEST_GAP, tries=4)


def find_new_filers(days, universe, fetch=sec_fetch):
    """days 의 일별 색인을 받아 정기보고서를 낸 대상 회사 목록(CIK 정렬) 반환."""
    found = set()
    for d in days:
        raw = fetch(index_url(d))
        if raw is None:
            continue
        for form, cik, _ in parse_index(raw.decode("latin-1")):
            if cik in universe:
                found.add(cik)
    return sorted(found)


def weekly(minutes=40, dry_run=False, today=None, fetch=sec_fetch, max_ciks=4000):
    """새 공시 회사의 companyfacts 를 받아 financials 를 바꿔 끼우고 요약을 다시 쓴다."""
    config.need_sec_ua()
    if not (config.root() / DS_WIDE).exists() or not list((config.root() / DS_WIDE).glob("*.parquet")):
        return {"status": "skipped", "detail": "financials 가 아직 없음 (python collect_financials.py build 를 한 번)"}
    today = today or date.today()
    st = config.load_state(STATE)
    last = date.fromisoformat(st["last_index_date"]) if st.get("last_index_date") else None
    universe = set(universe_ciks())
    pending = [c for c in st.get("pending", []) if c in universe]
    days = days_to_scan(last, today)
    config.log(f"financials 주간: 색인 {len(days)}일 확인 (마지막 처리 {last})")
    new = find_new_filers(days, universe, fetch)
    todo = sorted(set(pending) | set(new))[:max_ciks]
    left = sorted((set(pending) | set(new)) - set(todo))
    if dry_run:
        config.log(f"dry-run: 새로 받을 회사 {len(todo)}곳 (예: {todo[:5]})")
        return {"status": "ok", "detail": f"dry-run: {len(todo)}곳", "ciks": len(todo)}
    end = time.monotonic() + minutes * 60
    docs, failed, no_xbrl = [], [], 0
    for c in todo:
        if time.monotonic() > end:
            failed.append(c)
            continue
        try:
            raw = fetch(FACTS_URL.format(cik=c))
        except RuntimeError:
            failed.append(c)
            continue
        if raw is None:
            no_xbrl += 1
            continue
        docs.append(sec_bulk.facts_rows(json.loads(raw)))
    rows = 0
    if docs:
        facts = pd.concat(docs, ignore_index=True)
        got = sorted(set(int(c) for c in facts["cik"]))
        rows = rebuild_ciks(got, facts)
        write_summary()
    st.update(last_index_date=today.isoformat(), pending=sorted(set(failed) | set(left)), last_run=datetime.now().isoformat(timespec="seconds"))
    config.save_state(STATE, st)
    config.log(f"financials 주간: 회사 {len(docs)}곳 갱신, 재무 {rows:,}줄, XBRL 없음 {no_xbrl}곳, 다음에 이어서 {len(st['pending'])}곳")
    return {"status": "ok", "detail": f"회사 {len(docs)}곳 갱신, 남은 {len(st['pending'])}곳", "ciks": len(docs)}


# ---------------------------------------------------------------- 사이트용 요약
def load_wide(columns=None):
    g = (config.root() / DS_WIDE).as_posix() + "/*.parquet"
    return duckdb.connect().execute(f"select {', '.join(columns) if columns else '*'} from read_parquet('{g}')").df()


def status_table(m, wide_summary_all):
    """현재 상장 종목(ETF 제외)마다 재무 자료 상태. status: ok / foreign / annual_only / stale / no_xbrl / no_cik."""
    l = m[(m["status"] == "listed") & ~m["is_etf"].fillna(False).astype(bool)].copy()
    l["cik"] = l["cik"].astype("Int64")
    last = wide_summary_all.groupby("cik").agg(last_period=("period_end", "max"), last_filed=("filed", "max"), last_form=("form", "last"),
                                              has_q=("ptype", lambda s: (s == "Q").any()), taxonomy=("taxonomy", "last"), currency=("currency", "last"))
    last = last.reset_index()
    last["cik"] = last["cik"].astype("Int64")
    s = l.merge(last, on="cik", how="left")
    cutoff = pd.Timestamp.today() - pd.Timedelta(days=800)
    def status(r):
        if pd.isna(r["cik"]):
            return "no_cik"
        if pd.isna(r["last_period"]):
            return "no_xbrl"
        if pd.Timestamp(r["last_period"]) < cutoff:
            return "stale"
        if r["taxonomy"] == "ifrs-full" or str(r["last_form"]).startswith(("20-F", "40-F")):
            return "foreign"
        return "ok" if r["has_q"] else "annual_only"
    s["status"] = s.apply(status, axis=1)
    out = s[["yahoo_ticker", "cik", "status", "last_period", "last_filed", "last_form"]].rename(columns={"yahoo_ticker": "ticker"})
    out["last_period"] = pd.to_datetime(out["last_period"]).dt.strftime("%Y-%m-%d")
    out["last_filed"] = pd.to_datetime(out["last_filed"]).dt.strftime("%Y-%m-%d")
    out = out.sort_values(["ticker", "cik"], na_position="last").drop_duplicates("ticker")        # 같은 티커의 점 표기·줄표 표기 중 회사 번호가 있는 줄만
    return out.reset_index(drop=True)


def write_csv_gz(df, path):
    """같은 내용이면 같은 바이트가 되도록(mtime=0) 압축해 쓴다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    df.to_csv(buf, index=False, lineterminator="\n")
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=9) as gz:
        gz.write(buf.getvalue().encode("utf-8"))
    tmp.replace(path)


def write_summary():
    """창고 financials -> data/financials_summary.csv.gz (대상 회사만, 최근 연간 5개 + 분기 8개), data/financials_status.csv.gz."""
    w = load_wide()
    m = master()
    listed = set(m.loc[(m["status"] == "listed") & ~m["is_etf"].fillna(False).astype(bool) & m["cik"].notna(), "cik"].astype("int64"))
    st = status_table(m, F.latest_versions(w))
    summ = F.summary_rows(w[w["cik"].isin(listed)])
    write_csv_gz(summ, SUMMARY_FILE)
    write_csv_gz(st, STATUS_FILE)
    config.log(f"요약 {len(summ):,}줄(회사 {summ['cik'].nunique():,}곳) -> {SUMMARY_FILE.name} {SUMMARY_FILE.stat().st_size / 1e6:.2f}MB, 상태 {len(st):,}종목")
    return summ, st


# ---------------------------------------------------------------- 채워진 비율
def coverage():
    w = load_wide()
    m = master()
    listed = set(m.loc[(m["status"] == "listed") & ~m["is_etf"].fillna(False).astype(bool) & m["cik"].notna(), "cik"].astype("int64"))
    lv = F.latest_versions(w)
    out = {}
    for name, d in (("전체", lv), ("현재 상장", lv[lv["cik"].isin(listed)]), ("외국(IFRS)", lv[lv["taxonomy"] == "ifrs-full"])):
        res = {}
        for ptype in ("Y", "Q"):
            x = d[d["ptype"] == ptype]
            res[ptype] = {f: round(float(x[f].notna().mean()) * 100, 1) for f in F.WIDE_FIELDS + ["gross_margin", "rev_yoy", "debt_to_equity", "current_ratio", "roe", "pe", "ps"]} if len(x) else {}
            res[ptype]["n"] = int(len(x))
        out[name] = res
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "weekly", "summary", "coverage"])
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--minutes", type=int, default=40)
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        if a.cmd == "build":
            r = build()
            write_summary()
        elif a.cmd == "weekly":
            r = weekly(a.minutes, a.dry_run)
            if r.get("status") == "skipped":
                print(r["detail"])
                return EXIT_SKIP
        elif a.cmd == "summary":
            write_summary()
            r = {}
        else:
            print(json.dumps(coverage(), ensure_ascii=False, indent=1))
            return 0
    except config.MissingUA as e:
        print(config.scrub(str(e)))
        return EXIT_SKIP
    except config.StopStep as e:
        print(f"멈춤: {e}")
        return 0
    print(json.dumps(r, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
