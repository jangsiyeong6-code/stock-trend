"""v6 급증 주(data/new_spikes_v6.csv)의 원인 뉴스·감성 조사 (news_v5.py 와 같은 규칙, 앱 기능 아님, AI/LLM 호출 없음).

실행 (모두 재개 가능·멱등; 이미 끝난 (종목, 주)는 건너뛴다):
    python news_v6.py targets   # new_spikes_v6.csv -> news_v6_targets.csv (이미 있는 행은 그대로, 새 급증 주만 뒤에 더한다)
    python news_v6.py collect   # 1) 실적 이력 2) (실적 없는 주만) SEC EDGAR -> news_v6_evidence.jsonl
    python news_v6.py gnews     # 3) (1·2에서 원인이 안 나온 주만) Google News RSS -> news_v6_gnews.jsonl
    python news_v6.py gdelt     # 3') Google News 대신(막혔을 때) GDELT DOC 2.0 -> news_v6_gdelt.jsonl, 5초에 1건
    python news_v6.py build     # news_classification_v3_v4.csv / news_sentiment_v3_v4.csv 에 차수=v6 행 추가, docs/NEWS_V6.md 작성

news_v5 의 함수를 그대로 쓰고 경로·차수만 v6 로 바꾼다. v5 와 다른 한 가지: v5 는 사람이 Google News 헤드라인을 읽고 골랐지만,
v6 는 사람 선별 없이 규칙(fill_news_build.headline_cause 의 JUNK_TITLE 제외 + 제목에 회사명 포함)만 쓴다.
그래서 헤드라인으로 채택한 원인은 확신도를 "낮음"으로 두고 감성은 제목 단어 규칙(POS/NEG)으로 붙인다.
실적·SEC 원인은 v5 와 똑같이 규칙으로 분류한다.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import pandas as pd

import build_trends_v6 as bt


def _private_copy_of_news_v5():
    """news_v5 의 함수는 모듈 전역(경로·차수)을 읽으므로, news_v5 자체는 건드리지 않고 별도 사본에서 v6 값으로 바꿔 쓴다."""
    spec = importlib.util.spec_from_file_location("news_v5_as_v6", Path(__file__).with_name("news_v5.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nv = _private_copy_of_news_v5()
DATA = nv.DATA
nv.VERSION = "v6"
nv.TARGETS = DATA / "news_v6_targets.csv"
nv.EVIDENCE = DATA / "news_v6_evidence.jsonl"
nv.GNEWS = DATA / "news_v6_gnews.jsonl"
nv.TIMING = DATA / "news_v6_timing.json"
GDELT = DATA / "news_v6_gdelt.jsonl"
RETRY = DATA / "news_v6_gnews_retry.jsonl"   # 2차: 첫 조회에서 원인 헤드라인이 없던 주를 다른 질의 형태(티커·전체 회사명)로 다시 조회한 결과
RETRY_WIDEN = 3            # 일 (질의 날짜 범위만 넓힌다. 채택은 항상 원래 창 안의 기사만)
GDELT_GAP = 5.0            # 초 (GDELT 에 5초에 1건)
GDELT_STOP_AFTER = 3       # 연달아 이만큼 실패하면 멈춘다 (오래 기다리지 않고 나머지는 대기로 두었다가 다음 실행에서)
DOC = Path(__file__).parent / "docs" / "NEWS_V6.md"
HEADLINE_CONFIDENCE = "낮음"


def headline_candidates(key, gn):
    """Google News 헤드라인 중 규칙(회사명 포함, JUNK_TITLE 제외)을 통과한 것. 사람 선별 없음."""
    out = []
    for e in gn.get(key, {}).get("증거", []):
        res = nv.fnb.headline_cause(e["head"])
        if res:
            cat, tone = res
            out.append((9, dict(분류=cat, 요약=e["head"], 감성=tone, 근거=f"헤드라인: {e['head'][:50]}", 날짜=e["date"],
                                출처=f"{e.get('src', 'Google News')} · {e.get('domain', '')}", 링크=e["url"])))
    return out


nv.headline_candidates = headline_candidates
_read_jsonl = nv.read_jsonl


def done_news_keys():
    return {(r["종목"], r["주"]) for p in (nv.GNEWS, GDELT) for r in _read_jsonl(p)}


def retry_done_keys():
    return {(r["종목"], r["주"]) for r in _read_jsonl(RETRY)}


def pending(rec, done_gnews):
    """Google News 단계가 아직 안 끝난 주 (실적·SEC 원인이 없고 뉴스 조회가 필요한데 결과가 없다)."""
    return bool(nv.gnews_name(rec)) and not nv.sec_candidates(rec) and (rec["종목"], rec["주"]) not in done_gnews


def read_jsonl(path):
    """build 가 증거를 읽을 때, 뉴스 조회가 끝나지 않은 주는 빼서 '뉴스 없음'으로 잘못 굳히지 않는다 (나중 실행에서 채워진다)."""
    rows = _read_jsonl(path)
    if Path(path) == nv.GNEWS:               # Google News + GDELT 헤드라인을 같은 규칙으로 함께 본다
        merged = {}
        for p in (nv.GNEWS, GDELT, RETRY):
            for r in _read_jsonl(p):
                m = merged.setdefault((r["종목"], r["주"]), {**r, "증거": []})
                m["증거"] = m["증거"] + r["증거"]
        return list(merged.values())
    if Path(path) != nv.EVIDENCE:
        return rows
    done = done_news_keys()
    return [r for r in rows if not pending(r, done)]



def targets_table():
    """All v6 spike weeks; rows already in news_v6_targets.csv keep their place, new ones are appended."""
    s = pd.read_csv(bt.SPIKES, encoding="utf-8-sig")
    s["강도"] = (s["검색량"] / s["기준선"]).round(3)
    s = s.sort_values(["강도", "검색량", "종목", "급증한 주"], ascending=[False, False, True, True], kind="mergesort")
    if nv.TARGETS.exists():
        old = pd.read_csv(nv.TARGETS, encoding="utf-8-sig").drop(columns=["순위"], errors="ignore")
        seen = set(zip(old["종목"], old["급증한 주"]))
        s = pd.concat([old, s[[k not in seen for k in zip(s["종목"], s["급증한 주"])]]], ignore_index=True)
    s.insert(0, "순위", range(1, len(s) + 1))
    return s.reset_index(drop=True)


def make_targets():
    t = targets_table()
    t.to_csv(nv.TARGETS, index=False, encoding="utf-8-sig")
    print(f"조사 대상 {len(t)}개 -> {nv.TARGETS.name}")


def collect_gdelt(limit=None):
    """Google News 가 막혀서 GDELT DOC 2.0 으로 같은 헤드라인 단계를 대신한다. 5초에 1건, 429 는 짧게 두 번만 다시 해보고
    연달아 실패하면 멈춘다 (진행은 news_v6_gdelt.jsonl 에 한 줄씩 저장, 다시 실행하면 이어서)."""
    import functools
    import time
    fmn = nv.fmn
    fmn.GDELT_GAP = GDELT_GAP
    real_fetch = fmn.fetch
    fmn.fetch = functools.partial(real_fetch, retries=2)
    try:
        done = done_news_keys()
        todo = [r for r in nv.read_jsonl(nv.EVIDENCE) if pending(r, done)]
        if limit:
            todo = todo[:limit]
        print(f"GDELT {len(todo)}개 남음", flush=True)
        fails = 0
        for i, rec in enumerate(todo, 1):
            name = nv.gnews_name(rec)
            res = fmn.gdelt_evidence(name, pd.Timestamp(rec["창"][0]), pd.Timestamp(rec["창"][1]))
            if res is None:
                fails += 1
                print(f"GDELT 실패 {fails}/{GDELT_STOP_AFTER}: {rec['종목']} {rec['주']}", flush=True)
                if fails >= GDELT_STOP_AFTER:
                    print("GDELT 연속 실패, 중단 (나머지는 대기, 나중에 update_v6.py 다시 실행)", flush=True)
                    return
                continue
            fails = 0
            with open(GDELT, "a", encoding="utf-8") as f:
                f.write(json.dumps({"종목": rec["종목"], "주": rec["주"], "name": name, "증거": res}, ensure_ascii=False) + "\n")
            if i % 20 == 0:
                print(f"{i}/{len(todo)} {rec['종목']} {rec['주']} 헤드라인 {len(res)}건", flush=True)
    finally:
        fmn.fetch = real_fetch


def retry_queries(rec, name, start, end):
    """(질의, 제목 검사 함수) 목록. 티커 형태와 전체 회사명 형태. 질의 범위는 앞뒤로 넓히되 채택은 원래 창 안의 기사만."""
    from urllib.parse import quote
    tk = rec["종목"]
    a, b = start - pd.Timedelta(days=RETRY_WIDEN), end + pd.Timedelta(days=RETRY_WIDEN + 1)
    rng = f" after:{a:%Y-%m-%d} before:{b:%Y-%m-%d}"
    tick_re = re.compile(rf"(?<![A-Za-z0-9]){re.escape(tk)}(?![A-Za-z0-9])") if len(tk) >= 3 else None

    def named(t):
        return name.lower() in t.lower() or bool(tick_re and tick_re.search(t))
    out = [(quote(f'"{tk}" stock "{name}"' + rng), named)]
    full_long = re.sub(r"[,.]", "", re.sub(r"[/\\].*$", "", rec.get("회사", "")).strip()).title()
    if full_long and full_long.lower() != name.lower() and len(full_long) >= 4:
        out.append((quote(f'"{full_long}"' + rng), lambda t, fl=full_long: fl.lower() in t.lower() or name.lower() in t.lower()))
    return out


def retry_evidence(rec, name):
    """실패(None)가 하나라도 있으면 None. 원래 창 밖 날짜나 이름 없는 제목은 버린다."""
    from email.utils import parsedate_to_datetime
    from xml.etree import ElementTree as ET
    start, end = pd.Timestamp(rec["창"][0]), pd.Timestamp(rec["창"][1])
    out, seen = [], set()
    for q, ok in retry_queries(rec, name, start, end):
        raw = nv.fmn.fetch(f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en", kind="gnews")
        if raw is None:
            return None
        try:
            items = ET.fromstring(raw).findall(".//item")
        except ET.ParseError:
            return None
        for it in items:
            t = (it.findtext("title") or "").strip()
            src = it.findtext("source") or ""
            if src and t.endswith(" - " + src):
                t = t[: -len(src) - 3]
            if not ok(t) or t.lower() in seen or not it.findtext("pubDate"):
                continue
            d = parsedate_to_datetime(it.findtext("pubDate")).date()
            if not (start.date() <= d <= end.date()):
                continue
            seen.add(t.lower())
            out.append({"src": "Google News(재조회)", "date": str(d), "head": t, "url": it.findtext("link"), "domain": src})
    return out[:6]


def retry_targets():
    """첫 조회가 끝났지만 원인으로 채택할 헤드라인이 없던 주 (실적·SEC 원인도 없음). 이미 2차를 한 주는 뺀다."""
    gn = {(r["종목"], r["주"]): r for r in read_jsonl(nv.GNEWS)}
    done = retry_done_keys()
    ev = _read_jsonl(nv.EVIDENCE)
    return [r for r in ev if (r["종목"], r["주"]) in gn and (r["종목"], r["주"]) not in done and nv.gnews_name(r)
            and not nv.sec_candidates(r) and not headline_candidates((r["종목"], r["주"]), gn)]


def collect_retry(limit=None):
    """2차 조회 (Google News 다른 질의 형태). 연달아 실패하면 멈추고 다음 실행에서 이어간다."""
    todo = retry_targets()
    if limit:
        todo = todo[:limit]
    print(f"2차 재조회 {len(todo)}개 남음", flush=True)
    fails = 0
    for i, rec in enumerate(todo, 1):
        res = retry_evidence(rec, nv.gnews_name(rec))
        if res is None:
            fails += 1
            print(f"재조회 실패 {fails}/{GDELT_STOP_AFTER}: {rec['종목']} {rec['주']}", flush=True)
            if fails >= GDELT_STOP_AFTER:
                print("연속 실패, 중단 (나머지는 다음 실행에서)", flush=True)
                return
            continue
        fails = 0
        with open(RETRY, "a", encoding="utf-8") as f:
            f.write(json.dumps({"종목": rec["종목"], "주": rec["주"], "name": nv.gnews_name(rec), "증거": res}, ensure_ascii=False) + "\n")
        if i % 20 == 0:
            print(f"{i}/{len(todo)} {rec['종목']} {rec['주']} 헤드라인 {len(res)}건", flush=True)


def reclassify_retried():
    """2차 재조회에서 원인 헤드라인이 새로 나온 주의 '뉴스 없음' 행을 분류 파일에서 지운다 (이어서 build() 가 같은 규칙으로 원인 행을 다시 만든다). 멱등."""
    cls = pd.read_csv(nv.fnb.CLASS_FILE, encoding="utf-8-sig")
    gn = {(r["종목"], r["주"]): r for r in read_jsonl(nv.GNEWS)}
    hits = {k for k in retry_done_keys() if headline_candidates(k, gn)}
    drop = (cls["차수"] == nv.VERSION) & (cls["분류"] == nv.fnb.NO_NEWS) & pd.Series([k in hits for k in zip(cls["종목"], cls[nv.WEEK_COL])], index=cls.index)
    if drop.any():
        cls[~drop].to_csv(nv.fnb.CLASS_FILE, index=False, encoding="utf-8-sig")
    return int(drop.sum())


def write_doc():
    cls = pd.read_csv(nv.fnb.CLASS_FILE, encoding="utf-8-sig")
    sent = pd.read_csv(nv.fnb.SENT_FILE, encoding="utf-8-sig")
    t = cls[cls["차수"] == nv.VERSION]
    found = t[~t["분류"].isin(["미확인", nv.fnb.NO_NEWS])]
    none = int((t["분류"] == nv.fnb.NO_NEWS).sum())
    src = found["출처(날짜)"].str.extract(r"^(.*?)\(")[0].str.replace(r" · .*", "", regex=True).str.replace(r"SEC EDGAR .*", "SEC EDGAR", regex=True)
    s6 = sent.merge(found[["종목", nv.WEEK_COL]], left_on=["종목", "주"], right_on=["종목", nv.WEEK_COL])
    tone = s6["감성"].value_counts().reindex(["긍정", "부정", "중립"]).fillna(0).astype(int)
    total = len(pd.read_csv(nv.TARGETS, encoding="utf-8-sig"))
    rk = retry_done_keys()
    retried = t[[k in rk for k in zip(t["종목"], t[nv.WEEK_COL])]]
    retry_found = int((~retried["분류"].isin(["미확인", nv.fnb.NO_NEWS])).sum())
    text = f"""# v6 급증 주 뉴스 조사 (NEWS_V6): 조사한 {len(t)}건 / 전체 {total}건 (대기 {total - len(t)}건)

> `python update_v6.py` 한 번으로 새 종목 합치기 → 급증 계산 → 뉴스 조사를 이어서 한다 (끝난 것은 건너뜀). 규칙은 `docs/NEWS_V5.md`·`docs/NEWS_FILL.md`와 같다. AI/LLM 호출 없음.

- 대상: `data/new_spikes_v6.csv` (검색 수집 후 합친 종목의 급증 주 전부), 목록 `data/news_v6_targets.csv`
- **뉴스 조회 대기: {total - len(t)}건**: 실적·SEC 원인이 없어 헤드라인 조회(Google News 88건 이후 Google·GDELT 모두 이 PC를 429로 제한)가 필요한데 못 했다. 분류 파일에는 넣지 않았다('뉴스 없음'과 구별). `python update_v6.py`를 나중에 다시 실행하면 이어서 조회하고 채운다.
- **원인 뉴스를 찾은 것: {len(found)}건 / {len(t)}건**, 조사했지만 뉴스 없음 {none}건 (분류 `data/news_classification_v3_v4.csv`, 차수=`v6`)
- 감성 (`data/news_sentiment_v3_v4.csv`): 긍정 {tone['긍정']}, 부정 {tone['부정']}, 중립 {tone['중립']}
- 2차 재조회 (`python update_v6.py --retry`, 티커·전체 회사명 질의, 원래 창 안의 기사만): 첫 조회에서 원인이 없던 {len(retried)}주를 다시 조회해 {retry_found}주에서 원인 헤드라인을 찾았다 (출처는 모두 Google News). 나머지 {len(retried) - retry_found}주는 그래도 뉴스 없음이다 (`data/news_v6_gnews_retry.jsonl`).

원인으로 채택한 출처:

{nv.table(src.value_counts().rename_axis("출처").reset_index(name="주"))}

분류:

{nv.table(found["분류"].value_counts().rename_axis("분류").reset_index(name="건수"))}

확신도:

{nv.table(found["확신도"].value_counts().rename_axis("확신도").reset_index(name="건수"))}

## v5와 다른 점 (한계)

- 헤드라인은 Google이 이 PC를 막아 GDELT DOC 2.0(영어 기사, 5초에 1건)으로 받았다 (Google News 88건은 이미 받은 것 그대로). v5는 Google News 헤드라인을 사람이 읽고 골랐지만, v6는 사람 선별 없이 규칙(회사명이 제목에 있고 `JUNK_TITLE`에 걸리지 않음)만 쓴다. 이름이 같은 다른 대상·지역 소식 같은 오탐이 섞일 수 있어 헤드라인 원인은 확신도 "{HEADLINE_CONFIDENCE}"이고 감성은 제목 단어 규칙(`POS`/`NEG`)이다.
- 실적·SEC 원인은 v5와 같은 규칙이다. 실적 이력은 `earnings_results.py`로 새 종목을 받아 썼고, 받지 못한 종목은 SEC·뉴스만 본다.
- 검색 급증과 같은 창에 있다는 것만 확인했고 인과는 아니다.
"""
    DOC.write_text(text, encoding="utf-8")


def build():
    nv.read_jsonl = read_jsonl            # build 동안만 (collect/gnews 는 전체 증거를 봐야 한다)
    try:
        nv.build()
    finally:
        nv.read_jsonl = _read_jsonl
    cls = pd.read_csv(nv.fnb.CLASS_FILE, encoding="utf-8-sig")
    # 사람이 확인하지 않은 헤드라인 원인은 확신도를 낮게 둔다 (멱등: 이미 낮음이면 그대로)
    is_head = (cls["차수"] == nv.VERSION) & cls["출처(날짜)"].fillna("").str.startswith(("Google News", "GDELT"))
    sent = pd.read_csv(nv.fnb.SENT_FILE, encoding="utf-8-sig")
    cls.loc[is_head, "확신도"] = HEADLINE_CONFIDENCE
    heads = set(zip(cls.loc[is_head, "종목"], cls.loc[is_head, nv.WEEK_COL]))
    sent.loc[[k in heads for k in zip(sent["종목"], sent["주"])], "확신도"] = HEADLINE_CONFIDENCE
    cls.to_csv(nv.fnb.CLASS_FILE, index=False, encoding="utf-8-sig")
    sent.to_csv(nv.fnb.SENT_FILE, index=False, encoding="utf-8-sig")
    write_doc()


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "collect"
    lim = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else None
    {"targets": make_targets, "collect": lambda: nv.collect(lim), "gnews": lambda: nv.collect_gnews(lim), "gdelt": lambda: collect_gdelt(lim), "retry": lambda: collect_retry(lim), "build": build, "doc": write_doc}[cmd]()
