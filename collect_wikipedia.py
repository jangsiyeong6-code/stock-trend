"""위키백과 조회수(주간) 수집기 — 구글 트렌드가 막혀서 쓰는 '관심도' 대체 신호. 규칙 기반, AI/LLM 호출 없음, 무료 공개 API 만 쓴다.

1) 종목 -> 영어 위키백과 문서 연결 (위키데이터: P414 증권거래소 + 한정어 P249 티커, 문서 제목은 enwiki 사이트링크, CIK=P5531 은 참고용으로만 기록)
       python collect_wikipedia.py map            -> data/wikipedia_map.csv  (연결된 종목만; 연결 품질 열 포함)
2) 문서별 일별 조회수(위키미디어 REST, agent=user, 2015-07~) -> 주간(일요일 시작, 저장소의 다른 주간 자료와 같은 주 기준) 합계
       python collect_wikipedia.py fetch          -> data/wikipedia_pageviews_weekly.csv.gz  (주 x 종목)
       python collect_wikipedia.py update         -> 종목마다 받은 마지막 주 뒤만 이어 붙인다 (주간 업데이트용, 40분 시간 상자: 한 번에 다 못 하면 뒤처진 종목부터)
3) python collect_wikipedia.py spikes             -> data/wikipedia_spikes.csv  (검색량 급증과 같은 규칙: analysis.detect_spikes)

예의: 요청 사이 간격 제한(6초; 위키미디어는 분당 10건 안팎만 받아 준다 -> 처음 전체 받기는 2~3시간), 429/5xx 는 지수 백오프 재시도, 문서별 응답을 data/_cache_wiki/ 에 저장(재개 가능, git 제외),
User-Agent 는 일반 설명형(개인 이메일 없음).
"""
import argparse
import gzip
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MAP_FILE = DATA / "wikipedia_map.csv"
WEEKLY_FILE = DATA / "wikipedia_pageviews_weekly.csv.gz"
SPIKES_FILE = DATA / "wikipedia_spikes.csv"
CACHE_DIR = DATA / "_cache_wiki"                       # git 제외 (.gitignore)
UNIVERSE = DATA / "universe_300m.csv"

UA = "stock-trend-research/1.0 (github.com/jangsiyeong6-code/stock-trend)"
WDQS = "https://query.wikidata.org/sparql"
PV_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/en.wikipedia/all-access/user/"
          "{title}/daily/{start}/{end}")
START = "20150701"                                    # 위키미디어 일별 조회수가 있는 가장 이른 날
MIN_INTERVAL = 6.0                                    # 초: 요청 사이 최소 간격. 위키미디어는 사실상 분당 10건 안팎만 받아 준다 (그보다 빠르면 429 와 30~50초 대기가 붙어 오히려 느려진다)
UPDATE_BUDGET = 40 * 60                               # 초: 주간 이어 받기 한 번의 시간 상자
RETRIES = 6

# 위키데이터 증권거래소 항목 (라벨로 분류하므로 목록에 없는 거래소 항목은 그냥 '기타'로 남는다)
EXCHANGE_QIDS = ("Q13677", "Q82059", "Q4503426", "Q1329130", "Q2400440", "Q1054094", "Q4776803")
SPARQL = """SELECT ?item ?ticker ?exLabel ?title ?end ?cik ?itemLabel WHERE {
 ?item p:P414 ?st. ?st ps:P414 ?ex; pq:P249 ?ticker.
 OPTIONAL{?st pq:P582 ?end}
 OPTIONAL{?item wdt:P5531 ?cik}
 VALUES ?ex { %s }
 ?art schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title.
 SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}""" % " ".join("wd:" + q for q in EXCHANGE_QIDS)

STATS = {"retries": 0}
_lock = threading.Lock()
_last = [0.0]


class FetchError(Exception):
    pass


# ---------------------------------------------------------------- 네트워크 (테스트에서 바꿔 끼울 수 있다)
def http_get(url, accept="application/json", timeout=120, sleep=time.sleep, opener=urllib.request.urlopen):
    """GET -> (status, bytes). 간격 제한 + 429/5xx 지수 백오프. 404 는 (404, b'') 로 돌려준다."""
    delay = 2.0
    for attempt in range(RETRIES):
        with _lock:
            wait = MIN_INTERVAL - (time.monotonic() - _last[0])
            if wait > 0:
                sleep(wait)
            _last[0] = time.monotonic()
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
        try:
            with opener(req, timeout=timeout) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return 404, b""
            if e.code in (429, 500, 502, 503, 504):
                ra = e.headers.get("Retry-After") if e.headers else None
                STATS["retries"] += 1
                sleep(min(float(ra), 120) if ra and ra.isdigit() else min(delay, 90))
                delay *= 2
                continue
            raise FetchError(f"HTTP {e.code}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            sleep(min(delay, 90))
            delay *= 2
    raise FetchError("재시도 한도 초과")


# ---------------------------------------------------------------- 1) 종목 -> 문서 연결
def _norm_name(s):
    s = re.sub(r"[^a-z0-9 ]", " ", str(s).lower())
    stop = {"inc", "corp", "corporation", "co", "company", "ltd", "limited", "plc", "holdings", "holding", "group", "the", "common",
            "stock", "class", "a", "b", "ordinary", "shares", "adr", "ads", "american", "depositary", "llc", "lp", "sa", "nv", "ag", "de"}
    return {t for t in s.split() if t not in stop and len(t) > 1}


def name_score(a, b):
    """두 이름의 단어 겹침 (0~1; 작은 쪽 기준). 회사명 접미사(Inc, Corp 등)는 뺀다."""
    x, y = _norm_name(a), _norm_name(b)
    if not x or not y:
        return 0.0
    return len(x & y) / min(len(x), len(y))


def exchange_class(label):
    s = str(label).lower()
    if "nasdaq" in s:
        return "NASDAQ"
    if "american" in s or "amex" in s:
        return "NYSE American"
    if "new york" in s or s.startswith("nyse"):
        return "NYSE"
    return "기타"


def parse_bindings(bindings):
    rows = []
    for b in bindings:
        g = lambda k: b.get(k, {}).get("value")
        rows.append({"qid": (g("item") or "").rsplit("/", 1)[-1], "ticker": g("ticker"), "exchange": exchange_class(g("exLabel")),
                     "title": g("title"), "ended": bool(g("end")), "cik": g("cik"), "wd_name": g("itemLabel")})
    return pd.DataFrame(rows)


def fetch_wikidata(get=http_get):
    url = WDQS + "?format=json&query=" + urllib.parse.quote(SPARQL)
    status, body = get(url, accept="application/sparql-results+json", timeout=180)
    if status != 200:
        raise FetchError(f"위키데이터 응답 {status}")
    return parse_bindings(json.loads(body)["results"]["bindings"])


def match_universe(universe, wd):
    """universe(symbol, name, exchange) x 위키데이터 후보 -> 종목당 문서 하나.
    규칙(순서대로): 티커 일치 + 거래소 일치 + 상장 중 > 티커 일치 + 상장 중(거래소 다름) > 티커 일치(상장 종료 표기). 후보가 여럿이면 회사명 겹침이 큰 쪽.
    품질: ok(이름 겹침 >= 0.34) / weak(겹침이 낮음 -> 분석에서 뺀다) 로 표시한다."""
    wd = wd.copy()
    wd["tk"] = wd["ticker"].str.upper().str.replace("-", ".", regex=False)
    by = {k: g for k, g in wd.groupby("tk")}
    out = []
    for r in universe.itertuples(index=False):
        sym = str(r.symbol).upper().replace("-", ".")
        cand = by.get(sym)
        if cand is None:
            continue
        ex = exchange_class(r.exchange)
        tiers = [cand[(cand["exchange"] == ex) & ~cand["ended"]], cand[~cand["ended"]], cand]
        pick, tier = None, None
        for i, t in enumerate(tiers):
            if len(t):
                pick, tier = t, i
                break
        pick = pick.assign(score=[name_score(r.name, n) for n in pick["wd_name"].fillna("") + " " + pick["title"].fillna("")])
        best = pick.sort_values(["score"], ascending=False).iloc[0]
        out.append({"symbol": r.symbol, "title": best["title"], "qid": best["qid"], "wd_name": best["wd_name"], "cik": best["cik"],
                    "wd_exchange": best["exchange"], "candidates": int(len(pick)), "tier": int(tier), "name_score": round(float(best["score"]), 2),
                    "quality": "ok" if best["score"] >= 0.34 else "weak"})
    return pd.DataFrame(out)


def build_map(get=http_get, universe_path=UNIVERSE):
    uni = pd.read_csv(universe_path, encoding="utf-8-sig")
    wd = fetch_wikidata(get)
    m = match_universe(uni, wd)
    # 같은 문서에 두 종목(A/B 주)이 붙을 수 있다: 둘 다 둔다 (조회수는 같다)
    m.to_csv(MAP_FILE, index=False, encoding="utf-8-sig")
    return {"universe": int(len(uni)), "matched": int(len(m)), "ok": int((m["quality"] == "ok").sum()), "weak": int((m["quality"] == "weak").sum())}


# ---------------------------------------------------------------- 1b) 연결 넓히기 (map-extra)
SPARQL_TICKER_ANY = """SELECT ?item ?ticker ?exLabel ?title ?end ?itemLabel WHERE {
 ?item p:P414 ?st. ?st pq:P249 ?ticker.
 OPTIONAL{?st ps:P414 ?ex} OPTIONAL{?st pq:P582 ?end}
 ?art schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title.
 SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}"""
SPARQL_TICKER_MAIN = """SELECT ?item ?ticker ?title ?itemLabel WHERE {
 ?item wdt:P249 ?ticker. ?art schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title.
 SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}"""
SPARQL_CIK = """SELECT ?item ?cik ?title ?itemLabel WHERE {
 ?item wdt:P5531 ?cik. ?art schema:about ?item; schema:isPartOf <https://en.wikipedia.org/>; schema:name ?title.
 SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}"""
WIKI_API = "https://en.wikipedia.org/w/api.php"
DELISTED = DATA / "delisted_coverage.csv"
SEARCH_MIN_SCORE = 0.6                                  # 문서 제목과 회사명의 단어 겹침 (검색으로 찾은 것은 더 엄격하게)
NAME_NOISE = re.compile(r"\b(common stock|common shares?|ordinary shares?|class [a-z]|american depositary (shares|receipts)|ads|adr|"
                        r"units?|warrants?|preferred|depositary|shares?|new)\b", re.I)


def _wd_frame(bindings, kind):
    rows = []
    for b in bindings:
        g = lambda k: b.get(k, {}).get("value")
        rows.append({"qid": (g("item") or "").rsplit("/", 1)[-1], "ticker": g("ticker"), "exchange": exchange_class(g("exLabel") or ""),
                     "title": g("title"), "ended": bool(g("end")), "cik": g("cik"), "wd_name": g("itemLabel")})
    return pd.DataFrame(rows, columns=["qid", "ticker", "exchange", "title", "ended", "cik", "wd_name"])


def fetch_wikidata_extra(get=http_get):
    """(티커 후보 = 거래소 무관 + 본문 P249, CIK 후보) 두 표."""
    out = []
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for i, q in enumerate((SPARQL_TICKER_ANY, SPARQL_TICKER_MAIN, SPARQL_CIK)):
        cp = CACHE_DIR / f"wikidata_extra_{i}.json"
        if cp.exists() and time.time() - cp.stat().st_mtime < 86400:      # 하루 안에 받은 것은 다시 받지 않는다
            status, body = 200, cp.read_bytes()
        else:
            status, body = get(WDQS + "?format=json&query=" + urllib.parse.quote(q), accept="application/sparql-results+json", timeout=300)
            if status != 200:
                raise FetchError(f"위키데이터 응답 {status}")
            cp.write_bytes(body)
        out.append(_wd_frame(json.loads(body)["results"]["bindings"], q[:20]))
    tick = pd.concat(out[:2]).drop_duplicates(["qid", "ticker"])
    return tick, out[2].drop_duplicates("qid")


def clean_company_name(n):
    n = NAME_NOISE.sub(" ", str(n))
    n = re.sub(r"[,.]", " ", n)
    return re.sub(r"\s+", " ", n).strip()


def ticker_in_wikitext(sym, text):
    """문서 머리말(상자 포함)에 '거래소: 티커' 꼴로 이 티커가 나오는지. {{NASDAQ|AAOI}}, Nasdaq: AAOI, NYSE: AAT 등."""
    ex = r"(?:nasdaq|nyse(?: american| arca| mkt)?|amex|otcqx|otcqb|otc(?: markets)?|tsx|lse|asx|cboe)"
    sym_re = re.escape(sym)
    pats = [rf"\{{\{{\s*{ex}\s*\|\s*{sym_re}\s*[|}}]", rf"{ex}\W{{0,6}}\s*{sym_re}(?![A-Za-z0-9])", rf"\|\s*(?:traded_as|ticker)[^\n]*?(?<![A-Za-z0-9]){sym_re}(?![A-Za-z0-9])"]
    return any(re.search(p, text, re.I) for p in pats)


def search_candidates(name, get=http_get, limit=4):
    """위키백과 검색 -> [(제목, 머리말 위키텍스트)] (검색 순서). 한 번의 요청으로 머리말까지 받는다."""
    url = (WIKI_API + "?action=query&format=json&generator=search&gsrlimit=%d&gsrnamespace=0&gsrsearch=%s"
           "&prop=revisions&rvprop=content&rvslots=main&rvsection=0" % (limit, urllib.parse.quote(name)))
    status, body = get(url)
    if status != 200:
        return []
    pages = json.loads(body).get("query", {}).get("pages", {})
    out = []
    for pg in sorted(pages.values(), key=lambda x: x.get("index", 99)):
        rev = (pg.get("revisions") or [{}])[0]
        out.append((pg["title"], rev.get("slots", {}).get("main", {}).get("*", "") or rev.get("*", "")))
    return out


def match_by_search(sym, name, get=http_get):
    """회사명 검색 결과 중 제목이 회사명과 비슷하고(>= SEARCH_MIN_SCORE) 머리말에 이 티커가 있는 것 -> 연결(ok).
    티커는 못 찾았지만 제목이 회사명과 거의 같으면(1.0) weak (분석에서 뺀다)."""
    clean = clean_company_name(name)
    if len(clean) < 3:
        return None
    best = None
    for title, text in search_candidates(clean, get):
        sc = name_score(clean, title)
        if sc < SEARCH_MIN_SCORE or re.search(r"\(disambiguation\)|^List of", title):
            continue
        if text.lstrip().lower().startswith("#redirect"):
            continue
        has = ticker_in_wikitext(sym, text)
        cand = {"symbol": sym, "title": title, "qid": "", "wd_name": "", "cik": "", "wd_exchange": "", "candidates": 1, "tier": 4,
                "name_score": round(sc, 2), "quality": "ok" if has else "weak"}
        if has:
            return cand
        if _norm_name(clean) == _norm_name(title) and best is None:
            best = cand
    return best


def build_map_extra(get_wd=http_get, get_api=http_get, universe_path=UNIVERSE, log=print, sec_tickers=None, search=True):
    """이미 연결된 종목은 그대로 두고, 못 찾은 종목(현재 유니버스 + 상장폐지 목록)을 단계적으로 더 찾아 map 파일에 덧붙인다.
    단계: (3-a) 위키데이터 티커(거래소 무관) -> (3-b) CIK (SEC 티커표로 현재 종목, 상장폐지 목록은 CIK 직접) -> (4) 위키백과 검색 + 머리말 티커 확인.
    tier 열: 0~2 기존(거래소 일치 순), 1/2 거래소 무관은 같은 표기, 3 = CIK, 4 = 검색."""
    base = pd.read_csv(MAP_FILE, encoding="utf-8-sig") if MAP_FILE.exists() else pd.DataFrame()
    have = set(base["symbol"]) if len(base) else set()
    uni = pd.read_csv(universe_path, encoding="utf-8-sig")[["symbol", "name", "exchange"]]
    dl = pd.read_csv(DELISTED, encoding="utf-8-sig")[["ticker", "name", "cik"]].rename(columns={"ticker": "symbol"}) if DELISTED.exists() else pd.DataFrame(columns=["symbol", "name", "cik"])
    dl = dl[~dl["symbol"].isin(set(uni["symbol"]))].drop_duplicates("symbol")
    dl["exchange"] = ""
    todo = pd.concat([uni.assign(cik=pd.NA), dl[["symbol", "name", "exchange", "cik"]]], ignore_index=True)
    todo = todo[~todo["symbol"].isin(have) & todo["symbol"].notna()].drop_duplicates("symbol")
    log(f"못 찾은 종목 {len(todo)} (현재 {int(todo['symbol'].isin(set(uni['symbol'])).sum())}, 상장폐지 {int(todo['symbol'].isin(set(dl['symbol'])).sum())})")
    tick, cikt = fetch_wikidata_extra(get_wd)
    new = []
    m3 = match_universe(todo[["symbol", "name", "exchange"]], tick)
    if len(m3):
        new.append(m3)
    got = set(m3["symbol"]) if len(m3) else set()
    # CIK
    cikmap = {}
    for r in todo.itertuples(index=False):
        if pd.notna(r.cik):
            cikmap[r.symbol] = str(int(float(r.cik)))
    if sec_tickers is not None:
        for sym, c in sec_tickers.items():
            if sym in set(todo["symbol"]) and sym not in cikmap:
                cikmap[sym] = str(int(c))
    ck = cikt.dropna(subset=["cik"])
    ck = ck[ck["cik"].astype(str).str.fullmatch(r"\d+")]                  # 위키데이터의 '값 모름' 자리표시(genid)는 뺀다
    cw_by = {str(int(c)): g for c, g in ck.groupby("cik")} if len(ck) else {}
    rows = []
    for r in todo.itertuples(index=False):
        if r.symbol in got or r.symbol not in cikmap or cikmap[r.symbol] not in cw_by:
            continue
        g = cw_by[cikmap[r.symbol]]
        g = g.assign(score=[name_score(r.name, a + " " + b) for a, b in zip(g["wd_name"].fillna(""), g["title"].fillna(""))]).sort_values("score", ascending=False)
        b = g.iloc[0]
        rows.append({"symbol": r.symbol, "title": b["title"], "qid": b["qid"], "wd_name": b["wd_name"], "cik": b["cik"], "wd_exchange": "",
                     "candidates": int(len(g)), "tier": 3, "name_score": round(float(b["score"]), 2), "quality": "ok" if b["score"] >= 0.34 else "weak"})
    if rows:
        new.append(pd.DataFrame(rows))
        got |= {r["symbol"] for r in rows}
    log(f"위키데이터(티커·CIK)로 {len(got)}개 더 찾음")
    if search:
        left = todo[~todo["symbol"].isin(got)]
        rows, n = [], 0
        for r in left.itertuples(index=False):
            n += 1
            try:
                c = match_by_search(r.symbol, r.name, get_api)
            except FetchError:
                c = None
            if c:
                rows.append(c)
            if n % 100 == 0:
                log(f"  검색 {n}/{len(left)} (찾음 {len(rows)})")
        if rows:
            new.append(pd.DataFrame(rows))
    add = pd.concat(new, ignore_index=True) if new else pd.DataFrame()
    if len(add):
        add = add.drop_duplicates("symbol")
        out = pd.concat([base, add], ignore_index=True)[list(base.columns) if len(base) else list(add.columns)]
        out.to_csv(MAP_FILE, index=False, encoding="utf-8-sig")
    else:
        out = base
    return {"before": int(len(base)), "after": int(len(out)), "added": int(len(add)), "ok_after": int((out["quality"] == "ok").sum()),
            "weak_after": int((out["quality"] == "weak").sum())}


# ---------------------------------------------------------------- 2) 조회수
def week_start(d):
    """일요일 시작 주 (저장소의 주 기준: pandas W-SAT 기간의 시작일)."""
    d = pd.Timestamp(d)
    return (d - pd.Timedelta(days=(d.weekday() + 1) % 7)).normalize()


def parse_daily(body):
    """위키미디어 응답 -> 일별 Series (날짜 -> 조회수). 없는 날은 호출하는 쪽이 0 으로 채운다."""
    items = json.loads(body).get("items", [])
    if not items:
        return pd.Series(dtype="float64")
    idx = pd.to_datetime([it["timestamp"][:8] for it in items], format="%Y%m%d")
    return pd.Series([it["views"] for it in items], index=idx, dtype="float64")


def to_weekly(daily, first_day, last_day):
    """일별 -> 주간 합계. first_day~last_day(포함) 안의 '완전히 끝난 주'만 (일요일~토요일 7일 전부 범위 안)."""
    days = pd.date_range(first_day, last_day, freq="D")
    s = daily.reindex(days).fillna(0.0)
    wk = s.groupby([week_start(d) for d in days]).agg(["sum", "count"])
    return wk.loc[wk["count"] == 7, "sum"].astype("int64")


def last_complete_saturday(today=None):
    """어제까지의 일별 값이 있다고 보고, 그 안에서 가장 최근 토요일 (그 주는 완전하다). 일별 자료는 하루 늦게 올라온다."""
    t = pd.Timestamp(today or date.today()).normalize() - pd.Timedelta(days=2)
    return t - pd.Timedelta(days=(t.weekday() - 5) % 7)


def cache_path(title):
    return CACHE_DIR / (re.sub(r"[^A-Za-z0-9_.()-]", "_", title)[:150] + "__" + format(abs(hash_title(title)), "x") + ".json")


def hash_title(t):
    h = 1469598103934665603
    for ch in t.encode("utf-8"):
        h = ((h ^ ch) * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def fetch_article(title, start, end, get=http_get, use_cache=True):
    """문서 하나의 일별 조회수 Series. 같은 (제목, 시작, 끝) 요청은 캐시에서 읽는다. 404(자료 없음)면 빈 Series."""
    cp = cache_path(title)
    key = f"{start}-{end}"
    if use_cache and cp.exists():
        try:
            c = json.loads(cp.read_text(encoding="utf-8"))
            if c.get("key") == key:
                return pd.Series({pd.Timestamp(k): v for k, v in c["daily"].items()}, dtype="float64")
        except (OSError, ValueError):
            pass
    t = urllib.parse.quote(title.replace(" ", "_"), safe="")
    status, body = get(PV_URL.format(title=t, start=start, end=end))
    s = parse_daily(body) if status == 200 else pd.Series(dtype="float64")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cp.write_text(json.dumps({"key": key, "status": status, "daily": {k.strftime("%Y-%m-%d"): v for k, v in s.items()}}), encoding="utf-8")
    return s


def read_weekly(path=None):
    path = path or WEEKLY_FILE
    if not Path(path).exists():
        return pd.DataFrame()
    w = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
    w.index = pd.to_datetime(w.index)
    return w


def collect(titles_by_symbol, first_day, last_day, get=http_get, workers=2, log=print):
    """{symbol: title} -> 주 x 종목 DataFrame (first_day~last_day 안의 완전한 주). 같은 제목은 한 번만 받는다."""
    from concurrent.futures import ThreadPoolExecutor
    uniq = list(dict.fromkeys(titles_by_symbol.values()))      # 주어진 순서(시가총액 큰 순) 그대로: 중간에 멈춰도 큰 종목부터 채워져 있다
    start, end = pd.Timestamp(first_day).strftime("%Y%m%d"), pd.Timestamp(last_day).strftime("%Y%m%d")
    res, errors = {}, {}

    def one(t):
        try:
            d = fetch_article(t, start, end, get)
            if d.empty:                                    # 404 = 그 문서의 조회수 자료 없음 (이름이 바뀌었거나 없는 문서): 0 으로 두지 않고 뺀다
                return t, None, "자료 없음"
            return t, to_weekly(d, first_day, last_day), None
        except FetchError as e:
            return t, None, str(e)

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        for t, wk, err in ex.map(one, uniq):
            done += 1
            if err:
                errors[t] = err
            else:
                res[t] = wk
            if done % 50 == 0:
                log(f"  {done}/{len(uniq)} (재시도 {STATS['retries']}회)")
    cols = {s: res[t] for s, t in titles_by_symbol.items() if t in res}
    weeks = pd.date_range(week_start(first_day), week_start(last_day), freq="7D")
    out = pd.DataFrame(cols).reindex(weeks)
    return out, errors


def market_caps():
    try:
        return pd.read_csv(UNIVERSE, encoding="utf-8-sig").set_index("symbol")["market_cap"]
    except OSError:
        return pd.Series(dtype="float64")


def run_fetch(log=print, get=http_get, today=None, mapping=None):
    m = mapping if mapping is not None else pd.read_csv(MAP_FILE, encoding="utf-8-sig")
    m = m[m["quality"] == "ok"]
    m = m.assign(cap=m["symbol"].map(market_caps())).sort_values("cap", ascending=False, na_position="last")
    last = last_complete_saturday(today)
    first = pd.Timestamp("2015-07-05")                 # 2015-07-01 은 수요일: 첫 완전한 주는 07-05(일)~
    w, errors = collect(dict(zip(m["symbol"], m["title"])), first, last, get=get, log=log)
    w = w.dropna(how="all", axis=1)
    w.index.name = "week"
    w.round().astype("Int64").to_csv(WEEKLY_FILE, encoding="utf-8-sig", compression="gzip")
    return {"symbols": int(w.shape[1]), "weeks": int(w.shape[0]), "last_week": str(w.index.max().date()), "errors": len(errors)}


def save_weekly(w):
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="7D"))
    w.index.name = "week"
    w.round().astype("Int64").to_csv(WEEKLY_FILE, encoding="utf-8-sig", compression="gzip")
    return w


def run_update(log=print, get=http_get, today=None, overlap_weeks=2, mapping=None, budget_seconds=UPDATE_BUDGET, clock=time.monotonic):
    """이어 받기 (주간 업데이트용, 시간 제한). 종목마다 '자기가 받은 마지막 주'부터 새로 끝난 주까지만 받아 붙인다.
    위키미디어가 분당 10건 안팎만 받아 주므로 한 번에 다 못 하면 가장 뒤처진 종목(같으면 시가총액 큰 종목)부터 채우고, 나머지는 다음 주로 넘긴다.
    그래서 시가총액이 작은 종목의 최근 주는 최대 몇 주 늦을 수 있다 (그 칸은 비어 있고, 연구 코드는 빈 칸을 결측으로 다룬다)."""
    old = read_weekly()
    if old.empty:
        raise FetchError("처음 받기(fetch)가 아직 안 됨")
    m = mapping if mapping is not None else pd.read_csv(MAP_FILE, encoding="utf-8-sig")
    m = m[(m["quality"] == "ok") & m["symbol"].isin(old.columns)]
    title = dict(zip(m["symbol"], m["title"]))
    caps = market_caps()
    target = week_start(last_complete_saturday(today))
    lastw = {s_: old[s_].last_valid_index() for s_ in title}
    stale = [s_ for s_ in title if lastw[s_] is not None and lastw[s_] < target]
    stale.sort(key=lambda s_: (lastw[s_], -float(caps.get(s_, 0) or 0)))
    last = last_complete_saturday(today)
    t0, done, errors, by_title = clock(), 0, 0, {}
    w = old.copy()
    for sym in stale:
        if clock() - t0 > budget_seconds:
            break
        first = lastw[sym] - pd.Timedelta(weeks=overlap_weeks - 1)
        key = (title[sym], first)
        try:
            if key not in by_title:
                d = fetch_article(title[sym], first.strftime("%Y%m%d"), last.strftime("%Y%m%d"), get)
                by_title[key] = to_weekly(d, first, last) if not d.empty else None
            wk = by_title[key]
        except FetchError:
            wk = None
        if wk is None or wk.empty:
            errors += 1
            continue
        w = w.reindex(w.index.union(wk.index))
        w.loc[wk.index, sym] = wk.to_numpy()
        done += 1
        if done % 100 == 0:
            save_weekly(w)
            log(f"  {done}/{len(stale)}")
    w = save_weekly(w)
    return {"updated": done, "stale_before": len(stale), "still_stale": len(stale) - done - errors, "errors": errors,
            "last_week": str(w.index.max().date())}


def run_fill(log=print, get=http_get, today=None, mapping=None, budget_seconds=None, clock=time.monotonic):
    """주간 파일에 아직 없는 연결 종목(ok)의 2015-07 부터 전체 이력을 받아 새 열로 붙인다 (재개 가능: 받은 열은 건너뛴다).
    시가총액 큰 종목부터, 100개마다 저장. 자료 없음(404)이면 건너뛴다."""
    old = read_weekly()
    if old.empty:
        raise FetchError("처음 받기(fetch)가 아직 안 됨")
    m = mapping if mapping is not None else pd.read_csv(MAP_FILE, encoding="utf-8-sig")
    m = m[(m["quality"] == "ok") & ~m["symbol"].isin(old.columns)]
    m = m.assign(cap=m["symbol"].map(market_caps())).sort_values("cap", ascending=False, na_position="last")
    last = last_complete_saturday(today)
    first = pd.Timestamp("2015-07-05")
    t0, done, nodata, w, batch, newcols = clock(), 0, 0, old.copy(), 0, {}
    for sym, title in zip(m["symbol"], m["title"]):
        if budget_seconds and clock() - t0 > budget_seconds:
            break
        try:
            d = fetch_article(title, first.strftime("%Y%m%d"), last.strftime("%Y%m%d"), get)
        except FetchError:
            continue
        if d.empty:
            nodata += 1
            continue
        wk = to_weekly(d, first, last)
        w = w.reindex(w.index.union(wk.index))
        newcols[sym] = wk.reindex(w.index)
        done += 1
        batch += 1
        if batch >= 100:
            w = save_weekly(pd.concat([w, pd.DataFrame(newcols)], axis=1))
            newcols = {}
            batch = 0
            log(f"  {done}/{len(m)} (자료 없음 {nodata}, 재시도 {STATS['retries']}회)")
    w = save_weekly(pd.concat([w, pd.DataFrame(newcols)], axis=1) if newcols else w)
    return {"added_symbols": done, "no_data": nodata, "remaining": int(len(m)) - done - nodata, "symbols": int(w.shape[1]), "weeks": int(w.shape[0])}


# ---------------------------------------------------------------- 3) 급증
def scale_0_100(s):
    """구글 트렌드처럼 기간 안 최댓값을 100 으로 맞춘다 (급증 규칙의 '기준선 5' 가 같은 눈금에서 쓰이도록)."""
    mx = s.max()
    return s * (100.0 / mx) if mx and mx > 0 else s


def find_spikes(weekly, settings=None):
    import analysis
    settings = settings or analysis.DEFAULT_SPIKE_SETTINGS
    rows = []
    for t in weekly.columns:
        s = weekly[t].dropna().astype(float)
        if len(s) < 20:
            continue
        d = analysis.detect_spikes(scale_0_100(s), **settings)
        d = d[d["spike"]]
        if len(d):
            rows.append(pd.DataFrame({"종목": t, "급증한 주": d.index.strftime("%Y-%m-%d"), "조회수(0~100)": d["search"].round(1).to_numpy(),
                                      "기준선": d["baseline"].round(2).to_numpy()}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["종목", "급증한 주", "조회수(0~100)", "기준선"])


def run_spikes():
    w = read_weekly()
    sp = find_spikes(w)
    sp.to_csv(SPIKES_FILE, index=False, encoding="utf-8-sig")
    return {"spike_weeks": int(len(sp)), "symbols": int(sp["종목"].nunique())}


def map_extra_cli():
    sec = None
    try:
        import fill_missing_news as fmn
        raw = fmn.fetch("https://www.sec.gov/files/company_tickers.json")
        if raw:
            sec = {v["ticker"]: v["cik_str"] for v in json.loads(raw).values()}
    except Exception:  # noqa: BLE001  (SEC 표가 없어도 위키데이터 티커·검색 단계는 돈다)
        sec = None
    return build_map_extra(sec_tickers=sec)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["map", "map-extra", "fetch", "update", "spikes", "fill"])
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    fn = {"map": build_map, "map-extra": map_extra_cli, "fill": run_fill, "fetch": run_fetch, "update": run_update, "spikes": run_spikes}[a.cmd]
    print(json.dumps(fn(), ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
