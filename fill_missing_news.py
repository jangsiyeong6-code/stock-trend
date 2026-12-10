"""'미확인' 급증 주의 원인 뉴스를 SEC EDGAR · GDELT · 실적 이력에서 찾아 채운다 (분석 보조 스크립트, 앱 기능 아님).

실행 (재개 가능; 응답은 data/_cache_fill_news/ 에 캐시되고 git에는 올리지 않는다):
    python fill_missing_news.py collect     # 515개 (종목, 주)마다 증거를 모아 data/news_fill_evidence.jsonl 에 쓴다
    python fill_missing_news.py build       # 증거 -> 분류 CSV, 감성 CSV 갱신 (fill_labels.py 규칙 사용)

창(window): 급증 주 일요일 4일 전 ~ 토요일 (주 안 또는 직전 며칠).
출처: ① data/earnings_results.csv (실적일) ② SEC EDGAR submissions (8-K 항목, 424B/S-1 공모, 13D) 와 8-K 첨부 보도자료 첫머리
      ③ GDELT DOC 2.0 (그 주 헤드라인, 회사명이 제목에 있는 것만).
예의: SEC 초당 약 5건 이하, GDELT 5초에 1건, 모든 응답 캐시.
"""

import hashlib
import json
import re
import sys
import time
from datetime import timedelta
from pathlib import Path
from threading import Lock
from urllib.parse import quote
from urllib.request import Request, urlopen

import pandas as pd
from bs4 import BeautifulSoup

ROOT = Path(__file__).parent
DATA = ROOT / "data"
CACHE = DATA / "_cache_fill_news"
CLASS_FILE = DATA / "news_classification_v3_v4.csv"
EVIDENCE = DATA / "news_fill_evidence.jsonl"
GDELT_FILE = DATA / "news_fill_gdelt.jsonl"
GNEWS_FILE = DATA / "news_fill_gnews.jsonl"
WEEK_COL = "급증한 주(일요일 시작)"


def _user_agent():
    """SEC 요청 헤더. 환경 변수 STOCK_TREND_SEC_USER_AGENT 가 있으면 그것을 쓰고(값은 출력·저장하지 않는다), 없으면 일반 값."""
    import os
    import subprocess
    ua = os.environ.get("STOCK_TREND_SEC_USER_AGENT", "").strip()
    if not ua and os.name == "nt":      # Windows 사용자 환경 변수는 이미 떠 있던 프로세스에는 안 들어온다
        try:
            ua = subprocess.run(["powershell", "-NoProfile", "-Command",
                                 "[Environment]::GetEnvironmentVariable('STOCK_TREND_SEC_USER_AGENT','User')"],
                                capture_output=True, text=True, timeout=20).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            ua = ""
    return ua or "StockTrendResearch/1.0 (academic research script; contact: research-bot@example.com)"


UA = _user_agent()
GNEWS_GAP = 3.0
SEC_GAP = 0.2     # 초당 5건 (SEC 한도 10건의 절반)
GDELT_GAP = 12.0
LOOKBACK_DAYS = 4

_lock = Lock()
_last = {"sec": 0.0, "gdelt": 0.0, "gnews": 0.0}


def fetch(url, kind="sec", binary=False, retries=4):
    """캐시된 GET. 캐시에 있으면 네트워크를 쓰지 않는다. 실패는 None."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".bin")
    miss = CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".miss")
    if f.exists():
        raw = f.read_bytes()
        return raw if binary else raw.decode("utf-8", "replace")
    if miss.exists():
        return None
    gap = {"gdelt": GDELT_GAP, "gnews": GNEWS_GAP}.get(kind, SEC_GAP)
    for i in range(retries):
        with _lock:
            wait = _last[kind] + gap - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last[kind] = time.monotonic()
        try:
            req = Request(url, headers={"User-Agent": UA, "Accept-Encoding": "identity"})
            with urlopen(req, timeout=40) as r:
                raw = r.read()
            f.write_bytes(raw)
            return raw if binary else raw.decode("utf-8", "replace")
        except Exception as e:  # noqa: BLE001
            code = getattr(e, "code", None)
            if code in (404, 403):
                miss.write_text(str(code))
                return None
            if code == 429:         # 요청 제한: Retry-After 가 있으면 그만큼, 없으면 1분부터 두 배씩 쉰다
                try:
                    wait = int(e.headers.get("Retry-After", ""))
                except (AttributeError, TypeError, ValueError):
                    wait = 60 * 2 ** i
                time.sleep(min(max(wait, 30), 900))
            else:
                time.sleep(30 * (i + 1) if kind == "gdelt" else 2 * (i + 1))
    return None


# ---------------------------------------------------------------- SEC
def sec_map():
    raw = fetch("https://www.sec.gov/files/company_tickers.json")
    out = {}
    for v in json.loads(raw).values():
        out[v["ticker"].upper()] = (int(v["cik_str"]), v["title"])
    return out


def sec_filings(cik):
    """한 회사의 제출 목록(최근 + 오래된 페이지)을 DataFrame으로."""
    raw = fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    if not raw:
        return pd.DataFrame()
    js = json.loads(raw)
    parts = [pd.DataFrame(js["filings"]["recent"])]
    for fl in js["filings"].get("files", []):
        if fl.get("filingTo", "9999") >= "2021-12-01":
            r = fetch(f"https://data.sec.gov/submissions/{fl['name']}")
            if r:
                parts.append(pd.DataFrame(json.loads(r)))
    df = pd.concat(parts, ignore_index=True)
    df["filingDate"] = pd.to_datetime(df["filingDate"])
    return df


def doc_url(cik, acc, doc):
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"


def html_text(raw, limit=3000):
    soup = BeautifulSoup(raw, "html.parser")
    for t in soup(["script", "style"]):
        t.decompose()
    txt = soup.get_text("\n")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in txt.split("\n")]
    return "\n".join(ln for ln in lines if ln)[:limit]


JUNK = re.compile(r"^(exhibit|ex-?\d|for immediate release|press release|news release|contact|investor|media|source:|"
                  r"united states|securities and exchange|washington|form 8-k|\(|nyse|nasdaq|\d{1,2}/\d{1,2}/|"
                  r"[A-Z][a-z]+ \d{1,2}, \d{4}$|cautionary|forward-looking|this press release)", re.I)


def headline(text):
    """보도자료 본문 앞부분에서 제목 후보를 고른다."""
    for ln in text.split("\n"):
        if len(ln.split()) >= 5 and not JUNK.match(ln) and len(ln) < 400:
            return ln
    return ""


def exhibit_head(cik, acc):
    """8-K 제출의 EX-99 첨부(없으면 본문) 앞부분 제목. 실패하면 ''."""
    idx = fetch(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/index.json")
    if not idx:
        return "", ""
    try:
        names = [i["name"] for i in json.loads(idx)["directory"]["item"]]
    except (ValueError, KeyError):
        return "", ""
    ex = [n for n in names if re.search(r"ex-?99", n, re.I) and re.search(r"\.html?$", n, re.I)]
    if not ex:
        return "", ""
    raw = fetch(doc_url(cik, acc, ex[0]))
    return (headline(html_text(raw)), doc_url(cik, acc, ex[0])) if raw else ("", "")


def doc_head(cik, acc, doc, n=1500):
    raw = fetch(doc_url(cik, acc, doc))
    return html_text(raw, n) if raw else ""


OFFER_FORMS = re.compile(r"^(424B[1-5]|S-1|S-1MEF|F-1)$")
D13_FORMS = re.compile(r"^(SC 13D|SC 13D/A|SCHEDULE 13D|SCHEDULE 13D/A)$")
GOOD_ITEMS = {"1.01", "1.02", "1.03", "1.05", "2.01", "2.02", "2.05", "2.06", "3.01", "3.02", "4.01", "4.02",
              "5.01", "5.02", "7.01", "8.01"}


def edgar_evidence(cik, fl, start, end):
    """창 안의 의미 있는 제출."""
    w = fl[(fl["filingDate"] >= start) & (fl["filingDate"] <= end)]
    out = []
    for r in w.itertuples():
        form = r.form
        items = [i for i in str(getattr(r, "items", "") or "").split(",") if i]
        ev = {"src": "SEC EDGAR", "form": form, "date": str(r.filingDate.date()), "items": items,
              "acc": r.accessionNumber, "doc": r.primaryDocument}
        ev["url"] = doc_url(cik, r.accessionNumber, r.primaryDocument)
        if form == "8-K":
            keep = [i for i in items if i in GOOD_ITEMS]
            if not keep:
                continue
            ev["head"], eurl = exhibit_head(cik, r.accessionNumber)
            if eurl:
                ev["url"] = eurl
            if not ev["head"] or set(keep) & {"5.02", "1.01", "2.01", "3.02", "1.02"}:
                ev["body"] = doc_head(cik, r.accessionNumber, r.primaryDocument, 2500)
            out.append(ev)
        elif OFFER_FORMS.match(form):
            ev["body"] = doc_head(cik, r.accessionNumber, r.primaryDocument, 2500)
            out.append(ev)
        elif D13_FORMS.match(form):
            ev["body"] = doc_head(cik, r.accessionNumber, r.primaryDocument, 2500)
            out.append(ev)
    return out


# ---------------------------------------------------------------- GDELT
NAME_STOP = re.compile(r"\b(inc|corp|corporation|co|company|holdings?|group|ltd|plc|llc|lp|the|class [a-c]|/[a-z]{2}/?|"
                       r"incorporated|limited|n\.?v\.?|s\.?a\.?|common stock)\b\.?,?", re.I)


def short_name(title):
    t = re.sub(r"[/\\].*$", "", title.strip())
    t = NAME_STOP.sub(" ", t)
    t = re.sub(r"[.,]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return " ".join(w.capitalize() if w.isupper() and len(w) > 4 else w for w in t.split())


def gdelt_evidence(name, start, end):
    if len(name) < 3:
        return []
    q = quote(f'"{name}" sourcelang:english')
    url = ("https://api.gdeltproject.org/api/v2/doc/doc?query=" + q + "&mode=artlist&format=json&maxrecords=40&sort=hybridrel"
           f"&startdatetime={start:%Y%m%d}000000&enddatetime={end:%Y%m%d}235959")
    raw = fetch(url, kind="gdelt")
    if not raw:
        return None
    try:
        arts = json.loads(raw).get("articles", [])
    except ValueError:
        (CACHE / (hashlib.sha1(url.encode()).hexdigest() + ".bin")).unlink(missing_ok=True)
        return None
    key = name.lower()
    out, seen = [], set()
    for a in arts:
        t = (a.get("title") or "").strip()
        if key not in t.lower() or t.lower() in seen:
            continue
        seen.add(t.lower())
        out.append({"src": "GDELT", "date": a["seendate"][:4] + "-" + a["seendate"][4:6] + "-" + a["seendate"][6:8],
                    "head": t, "url": a["url"], "domain": a.get("domain", "")})
    return out[:6]


def gnews_evidence(name, start, end):
    """Google News RSS(날짜 범위 검색) 제목. 회사명이 제목에 있는 것만. 실패는 None."""
    from email.utils import parsedate_to_datetime
    from xml.etree import ElementTree as ET
    q = quote(f'"{name}" after:{start:%Y-%m-%d} before:{(end + timedelta(days=1)):%Y-%m-%d}')
    raw = fetch(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en", kind="gnews")
    if raw is None:
        return None
    try:
        items = ET.fromstring(raw).findall(".//item")
    except ET.ParseError:
        return None
    out, seen = [], set()
    for it in items:
        t = (it.findtext("title") or "").strip()
        src = it.findtext("source") or ""
        if src and t.endswith(" - " + src):
            t = t[: -len(src) - 3]
        if name.lower() not in t.lower() or t.lower() in seen:
            continue
        seen.add(t.lower())
        d = parsedate_to_datetime(it.findtext("pubDate")).date() if it.findtext("pubDate") else None
        if d is not None and not (start.date() <= d <= end.date()):
            continue
        out.append({"src": "Google News", "date": str(d), "head": t, "url": it.findtext("link"), "domain": src})
    return out[:6]


# ---------------------------------------------------------------- 수집
def targets():
    d = pd.read_csv(CLASS_FILE, encoding="utf-8-sig")
    u = d[d["분류"] == "미확인"][["종목", WEEK_COL]]
    return [(r[0], r[1]) for r in u.itertuples(index=False)]


def done_keys():
    if not EVIDENCE.exists():
        return set()
    return {(j["종목"], j["주"]) for j in map(json.loads, EVIDENCE.read_text(encoding="utf-8").splitlines() if EVIDENCE.exists() else [])}


def earnings_in(er, sym, start, end):
    e = er[(er["symbol"] == sym) & (er["report_date"] >= start) & (er["report_date"] <= end)]
    return [{"src": "실적 이력", "date": str(r.report_date.date()), "timing": r.timing, "eps_estimate": r.eps_estimate,
             "eps_actual": r.eps_actual, "surprise_pct": r.surprise_pct, "gap_pct": r.gap_pct, "close_pct": r.close_pct,
             "reaction_date": r.reaction_date} for r in e.itertuples()]


def collect(limit=None):
    """SEC/실적 증거 수집 (창 안의 8-K 항목, 공모, 13D, 실적일)."""
    er = pd.read_csv(DATA / "earnings_results.csv")
    er["report_date"] = pd.to_datetime(er["report_date"])
    smap = sec_map()
    done = done_keys()
    todo = [t for t in targets() if t not in done]
    if limit:
        todo = todo[:limit]
    fl_cache = {}
    print(f"{len(todo)}개 남음 (이미 {len(done)}개)", flush=True)
    for i, (sym, wk) in enumerate(todo, 1):
        wk_d = pd.Timestamp(wk)
        start, end = wk_d - timedelta(days=LOOKBACK_DAYS), wk_d + timedelta(days=6)
        rec = {"종목": sym, "주": wk, "창": [str(start.date()), str(end.date())], "증거": []}
        rec["증거"] += earnings_in(er, sym, start, end)
        cik_name = smap.get(sym.upper().replace(".", "-")) or smap.get(sym.upper())
        if cik_name:
            cik, title = cik_name
            if cik not in fl_cache:
                fl_cache[cik] = sec_filings(cik)
            fl = fl_cache[cik]
            if len(fl):
                rec["증거"] += edgar_evidence(cik, fl, start, end)
            rec["회사"] = title
        else:
            rec["회사"] = ""
            rec["sec_없음"] = True
        with open(EVIDENCE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        if i % 10 == 0:
            print(f"{i}/{len(todo)} {sym} {wk} 증거 {len(rec['증거'])}건", flush=True)


def collect_gnews(limit=None, reverse=False):
    ev = [json.loads(x) for x in EVIDENCE.read_text(encoding="utf-8").splitlines()]
    done = set()
    if GNEWS_FILE.exists():
        done = {(j["종목"], j["주"]) for j in map(json.loads, GNEWS_FILE.read_text(encoding="utf-8").splitlines())}
    todo = [e for e in ev if (e["종목"], e["주"]) not in done and e["회사"]]
    if reverse:      # 두 프로세스가 양 끝에서 동시에 진행할 때 (겹치면 같은 줄이 두 번 써질 뿐 무해)
        todo = todo[::-1]
    if limit:
        todo = todo[:limit]
    print(f"Google News {len(todo)}개 남음", flush=True)
    for i, e in enumerate(todo, 1):
        start, end = pd.Timestamp(e["창"][0]), pd.Timestamp(e["창"][1])
        name = short_name(e["회사"])
        res = gnews_evidence(name, start, end)
        if res is None:
            time.sleep(60)
            res = gnews_evidence(name, start, end)
        if res is None:
            print("Google News 실패, 중단 (나중에 다시 실행)", flush=True)
            return
        with open(GNEWS_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"종목": e["종목"], "주": e["주"], "name": name, "증거": res}, ensure_ascii=False) + "\n")
        if i % 10 == 0:
            print(f"{i}/{len(todo)}", flush=True)


def collect_gdelt(limit=None):
    """SEC 수집이 끝난 뒤 별도로 돈다 (GDELT는 느리고 429를 자주 낸다). 429로 실패한 건은 기록하지 않고 다음 실행에서 다시 한다."""
    ev = [json.loads(x) for x in EVIDENCE.read_text(encoding="utf-8").splitlines()]
    done = set()
    if GDELT_FILE.exists():
        done = {(j["종목"], j["주"]) for j in map(json.loads, GDELT_FILE.read_text(encoding="utf-8").splitlines())}
    todo = [e for e in ev if (e["종목"], e["주"]) not in done and e["회사"]]
    if limit:
        todo = todo[:limit]
    print(f"GDELT {len(todo)}개 남음", flush=True)
    for i, e in enumerate(todo, 1):
        start, end = pd.Timestamp(e["창"][0]), pd.Timestamp(e["창"][1])
        name = short_name(e["회사"])
        res = gdelt_evidence(name, start, end)
        for _ in range(6):          # 429면 길게 쉬고 같은 건을 다시 시도
            if res is not None:
                break
            time.sleep(180)
            res = gdelt_evidence(name, start, end)
        if res is None:
            print("GDELT 계속 실패, 중단 (나중에 다시 실행)", flush=True)
            return
        with open(GDELT_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps({"종목": e["종목"], "주": e["주"], "name": name, "증거": res}, ensure_ascii=False) + "\n")
        if i % 10 == 0:
            print(f"{i}/{len(todo)}", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "collect"
    if cmd == "collect":
        collect(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == "gnews":
        collect_gnews(int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else None, reverse="rev" in sys.argv)
    elif cmd == "gdelt":
        collect_gdelt(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    else:
        raise SystemExit("usage: fill_missing_news.py collect|gdelt [N]")
