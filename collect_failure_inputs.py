"""폐지된 회사(data/delisted_events.csv)의 SEC 공시 사건 · 재무(XBRL)를 모은다 (실패 위험 연구용, 규칙 기반, AI 없음).

collect_filings_earnings.py 와 같은 함수·같은 정의를 쓰되, 종목 코드가 아니라 회사 고유번호(CIK)로 찾는다
(폐지 회사의 코드는 나중에 다른 회사가 이어 쓰기 때문).
    python collect_failure_inputs.py          # SEC User-Agent 환경 변수(STOCK_TREND_SEC_USER_AGENT) 필요. 값은 출력·저장하지 않는다.
    python collect_failure_inputs.py px       # 실패 회사의 Form 4 거래 가격을 폐지 3년 전부터 고르게(최대 40건) 모은다 (가격 대용, 요청 약 7천 건, 20~40분)
결과 (data/):  delisted_filings_events_weekly.csv.gz (열 cik + 주별 공시 건수),  delisted_fundamentals_quarterly.csv.gz (열 cik + 분기 재무),
              delisted_form4_px_full.csv.gz (열 cik, date, price, code: 폐지 3년 전 ~ 폐지일, 시간에 고르게 뽑은 Form 4 거래 가격)
원자료 zip 은 research/cache/c/ (git 제외) 를 collect_filings_earnings.py 와 같이 쓴다 (6일 안에 받은 것은 다시 받지 않는다).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

import collect_delisted_b as cd
import collect_filings_earnings as cf
import collect_short_insider_13f as base

DATA = cf.DATA


def delisted_ciks():
    return sorted(int(c) for c in cd.load_events()["cik"].unique())


def run():
    hdr = base.sec_headers()
    ciks = delisted_ciks()
    subm, facts = cf.CACHE / "submissions.zip", cf.CACHE / "companyfacts.zip"
    if not (cf.sec_download(cf.SUBM_URL, subm, hdr) and cf.sec_download(cf.FACTS_URL, facts, hdr)):
        base.say("내려받기 실패")
        return 1
    rows = []
    with zipfile.ZipFile(subm) as z:
        names = set(z.namelist())
        for cik in ciks:
            main = f"CIK{cik:010d}.json"
            if main not in names:
                continue
            d = json.loads(z.read(main))
            rows += cf.filings_from_json(d, [cik])
            for f in d.get("filings", {}).get("files", []):
                if f.get("filingTo", "9999") >= str(cf.FIRST_FILING.date()) and f["name"] in names:
                    rows += cf.filings_from_json(json.loads(z.read(f["name"])), [cik])
    ev = cf.weekly_events(rows).rename(columns={"ticker": "cik"})
    base._write(ev, DATA / "delisted_filings_events_weekly.csv.gz")
    base.say(f"공시 사건: 회사 {ev['cik'].nunique()} / {len(ciks)}, 행 {len(ev)}")
    frows = []
    with zipfile.ZipFile(facts) as z:
        names = set(z.namelist())
        for cik in ciks:
            f = f"CIK{cik:010d}.json"
            if f in names:
                frows += cf.company_rows(cik, json.loads(z.read(f)))
    fd = cf.compact_facts(frows).rename(columns={"ticker": "cik"})
    base._write(fd, DATA / "delisted_fundamentals_quarterly.csv.gz")
    base.say(f"재무: 회사 {fd['cik'].nunique()} / {len(ciks)}, 행 {len(fd)}")
    return 0


MAX_FORM4 = 40
FAIL_REASONS = {"파산", "상장 요건 미달·자진", "기타(사유 불명)"}


def pick_uniform(items, k):
    """시간 순 목록에서 앞뒤 끝을 포함해 고르게 k 개 (k 보다 적으면 전부)."""
    if len(items) <= k:
        return list(items)
    idx = np.linspace(0, len(items) - 1, k).round().astype(int)
    return [items[i] for i in sorted(set(idx))]


def form4_list(z, names, cik, start, end):
    """submissions zip 에서 Form 4 (정정 포함) 접수 목록: [(접수일, 접수번호, 문서 이름)] 시간 순, start~end."""
    main = f"CIK{cik:010d}.json"
    if main not in names:
        return []
    d = json.loads(z.read(main))
    parts = [d.get("filings", {}).get("recent", {})]
    for f in d.get("filings", {}).get("files", []):
        if f.get("filingTo", "9999") >= str(start.date()) and f["name"] in names:
            parts.append(json.loads(z.read(f["name"])))
    out = {}
    for r in parts:
        for form, dt, acc, doc in zip(r.get("form", []), r.get("filingDate", []), r.get("accessionNumber", []), r.get("primaryDocument", [])):
            if form in ("4", "4/A") and str(start.date()) <= dt <= str(end.date()):
                raw = str(doc or "").split("/")[-1]
                if raw.endswith(".xml"):
                    out[acc] = (dt, acc, raw)
    return sorted(out.values())


def collect_form4_px(workers=4):
    sys.path.insert(0, str(cf.ROOT / "research"))
    import delisted_data as dd
    hdr = base.sec_headers()                                     # 환경 변수가 없으면 여기서 멈춘다 (값은 쓰지 않는다)
    ev = cd.load_events()
    ev = ev[ev["reason"].isin(FAIL_REASONS)]
    subm = cf.CACHE / "submissions.zip"
    if not cf.sec_download(cf.SUBM_URL, subm, hdr):
        return 1
    jobs = []
    with zipfile.ZipFile(subm) as z:
        names = set(z.namelist())
        for _, e in ev.iterrows():
            lst = form4_list(z, names, int(e["cik"]), e["delist_date"] - pd.Timedelta(days=cd.BEFORE_DAYS), e["delist_date"] + pd.Timedelta(days=10))
            jobs += [(int(e["cik"]), dt, acc, raw) for dt, acc, raw in pick_uniform(lst, MAX_FORM4)]
    base.say(f"Form 4 내려받기 {len(jobs)}건 (회사 {ev['cik'].nunique()}곳)")

    def one(j):
        cik, dt, acc, raw = j
        a = acc.replace("-", "")
        try:
            txt = dd.cached(dd.CACHE / "form4" / f"{a}.xml", f"{dd.SEC_ARCH}/data/{cik}/{a}/{raw}", text=True)
        except RuntimeError:
            return []
        return [(cik, d, p, c) for d, p, c, _ in dd.parse_form4_prices(txt or "")]

    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for i, r in enumerate(ex.map(one, jobs)):
            rows += r
            if (i + 1) % 500 == 0:
                base.say(f"  ... {i + 1}/{len(jobs)}")
    df = pd.DataFrame(rows, columns=["cik", "date", "price", "code"]).drop_duplicates().sort_values(["cik", "date"])
    base._write(df, DATA / "delisted_form4_px_full.csv.gz")
    base.say(f"가격 점 {len(df)}개, 회사 {df['cik'].nunique()}곳")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(collect_form4_px() if sys.argv[1:] == ["px"] else run())
    except base.NoUserAgent as e:
        base.say(str(e))
        sys.exit(3)
