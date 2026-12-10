"""v5 급증 주 상위 1,000건(data/news_v5_targets.csv)의 원인 뉴스를 찾아 기존 분류·감성 CSV에 더한다 (분석 보조 스크립트, 앱 기능 아님).

실행 (모두 재개 가능; 응답은 data/_cache_fill_news/ 에 캐시, 끝난 (종목, 주)는 건너뜀):
    python select_news_v5.py 1000      # 대상 고르기 (강도 = 검색량/기준선)
    python news_v5.py collect          # 1) 실적 이력 2) (실적 없는 주만) SEC EDGAR -> data/news_v5_evidence.jsonl
    python news_v5.py gnews            # 3) (1·2에서 원인이 안 나온 주만) Google News RSS -> data/news_v5_gnews.jsonl
    python news_v5.py build            # 분류·감성 CSV에 v5 행 추가 (멱등), docs/NEWS_V5.md 작성

규칙은 docs/NEWS_FILL.md 와 같다 (fill_missing_news / fill_news_build 의 함수를 그대로 쓴다). 다른 점: 헤드라인은 #47 처럼 사람이 읽고 고른다
(data/news_v5_keep_headlines.txt: 종목 주 분류 감성). 감성은 SEC·실적은 규칙, 헤드라인은 고른 사람이 붙인 값이다.
"""

import json
import sys
import time
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import fill_missing_news as fmn
import fill_news_build as fnb

DATA = fmn.DATA
TARGETS = DATA / "news_v5_targets.csv"
EVIDENCE = DATA / "news_v5_evidence.jsonl"
GNEWS = DATA / "news_v5_gnews.jsonl"
TIMING = DATA / "news_v5_timing.json"
WEEK_COL = fmn.WEEK_COL
VERSION = "v5"


def targets():
    t = pd.read_csv(TARGETS, encoding="utf-8-sig")
    return [(r["종목"], r["급증한 주"], r["그룹"]) for _, r in t.iterrows()]


def read_jsonl(path):
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def tick(stage, seconds, n):
    d = json.loads(TIMING.read_text(encoding="utf-8")) if TIMING.exists() else {}
    cur = d.get(stage, {"초": 0.0, "건": 0})
    d[stage] = {"초": round(cur["초"] + seconds, 1), "건": cur["건"] + n}
    TIMING.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- 1·2 실적 이력, SEC
def collect(limit=None):
    t0, n0 = time.monotonic(), 0
    er = pd.read_csv(DATA / "earnings_results.csv")
    er["report_date"] = pd.to_datetime(er["report_date"])
    smap = fmn.sec_map()
    done = {(r["종목"], r["주"]) for r in read_jsonl(EVIDENCE)}
    todo = [t for t in targets() if (t[0], t[1]) not in done]
    if limit:
        todo = todo[:limit]
    print(f"{len(todo)}개 남음 (이미 {len(done)}개)", flush=True)
    fl_cache = {}
    for i, (sym, wk, _) in enumerate(todo, 1):
        wk_d = pd.Timestamp(wk)
        start, end = wk_d - timedelta(days=fmn.LOOKBACK_DAYS), wk_d + timedelta(days=6)
        rec = {"종목": sym, "주": wk, "창": [str(start.date()), str(end.date())], "증거": []}
        rec["증거"] += fmn.earnings_in(er, sym, start, end)
        got = smap.get(sym.upper().replace(".", "-")) or smap.get(sym.upper())
        rec["회사"] = got[1] if got else ""
        if rec["증거"]:
            rec["sec_건너뜀"] = "실적일 있음"       # 실적 발표가 원인으로 먼저 잡히므로 SEC는 보지 않는다
        elif got:
            cik = got[0]
            if cik not in fl_cache:
                fl_cache[cik] = fmn.sec_filings(cik)
            if len(fl_cache[cik]):
                rec["증거"] += fmn.edgar_evidence(cik, fl_cache[cik], start, end)
        else:
            rec["sec_없음"] = True
        with open(EVIDENCE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        n0 += 1
        if i % 20 == 0:
            print(f"{i}/{len(todo)} {sym} {wk} 증거 {len(rec['증거'])}건", flush=True)
            tick("collect", time.monotonic() - t0, n0)
            t0, n0 = time.monotonic(), 0
    tick("collect", time.monotonic() - t0, n0)


def sec_candidates(rec):
    """실적·SEC 증거만으로 만든 후보 (헤드라인 제외)."""
    return fnb.candidates((rec["종목"], rec["주"]), {(rec["종목"], rec["주"]): rec}, {}, {})


# ---------------------------------------------------------------- 3 Google News
def gnews_name(rec):
    return fmn.short_name(rec["회사"]) if rec["회사"] else ""


def collect_gnews(limit=None):
    t0, n0 = time.monotonic(), 0
    done = {(r["종목"], r["주"]) for r in read_jsonl(GNEWS)}
    todo = [r for r in read_jsonl(EVIDENCE) if (r["종목"], r["주"]) not in done and gnews_name(r) and not sec_candidates(r)]
    if limit:
        todo = todo[:limit]
    print(f"Google News {len(todo)}개 남음", flush=True)
    for i, rec in enumerate(todo, 1):
        start, end = pd.Timestamp(rec["창"][0]), pd.Timestamp(rec["창"][1])
        name = gnews_name(rec)
        res = fmn.gnews_evidence(name, start, end)
        if res is None:
            time.sleep(120)
            res = fmn.gnews_evidence(name, start, end)
        if res is None:
            print("Google News 실패, 중단 (나중에 다시 실행)", flush=True)
            tick("gnews", time.monotonic() - t0, n0)
            return
        with open(GNEWS, "a", encoding="utf-8") as f:
            f.write(json.dumps({"종목": rec["종목"], "주": rec["주"], "name": name, "증거": res}, ensure_ascii=False) + "\n")
        n0 += 1
        if i % 20 == 0:
            print(f"{i}/{len(todo)}", flush=True)
            tick("gnews", time.monotonic() - t0, n0)
            t0, n0 = time.monotonic(), 0
    tick("gnews", time.monotonic() - t0, n0)


# ---------------------------------------------------------------- 4 분류·감성
ABBR = fnb.ABBR
KEEP_FILE = DATA / "news_v5_keep_headlines.txt"      # 사람이 헤드라인을 읽고 원인으로 인정한 (종목, 주)와 분류·감성


def keep_table():
    out = {}
    for x in KEEP_FILE.read_text(encoding="utf-8").splitlines():
        if x.strip() and not x.startswith("#"):
            sym, wk, cat, tone = x.split()
            out[(sym, wk)] = (ABBR[cat], tone)
    return out


def headline_candidates(key, gn):
    """Google News 헤드라인 중 규칙(JUNK_TITLE 제외)을 통과하고 사람이 고른 (종목, 주)만."""
    keep = keep_table().get(key)
    out = []
    for e in gn.get(key, {}).get("증거", []) if keep else []:
        if fnb.headline_cause(e["head"]):
            out.append((9, dict(분류=keep[0], 요약=e["head"], 감성=keep[1], 근거=f"헤드라인: {e['head'][:50]}", 날짜=e["date"],
                                출처=f"Google News · {e.get('domain', '')}", 링크=e["url"])))
    return out


def decide(rec, gn):
    """(원인 dict 또는 None, 나머지 후보 수)."""
    key = (rec["종목"], rec["주"])
    cands = sorted(sec_candidates(rec) + headline_candidates(key, gn), key=lambda x: x[0])
    cause, rest = fnb.pick_cause(cands, pd.Timestamp(key[1]))
    return cause, len(rest)


def build():
    cls = pd.read_csv(fnb.CLASS_FILE, encoding="utf-8-sig")
    sent = pd.read_csv(fnb.SENT_FILE, encoding="utf-8-sig")
    group = {(t[0], t[1]): t[2] for t in targets()}
    ev = {(r["종목"], r["주"]): r for r in read_jsonl(EVIDENCE)}
    gn = {(r["종목"], r["주"]): r for r in read_jsonl(GNEWS)}
    have = set(zip(cls["종목"], cls[WEEK_COL]))
    rows, srows = [], []
    for key, rec in ev.items():
        if key in have:
            continue
        week = pd.Timestamp(key[1])
        cause, n_rest = decide(rec, gn)
        base = {"종목": key[0], WEEK_COL: key[1], "차수": VERSION, "그룹": group[key]}
        if cause is None:
            srcs = ["실적 이력"] + (["SEC EDGAR(8-K/공모/13D)"] if not rec.get("sec_건너뜀") else []) + (["Google News 헤드라인"] if key in gn else [])
            n_skip = sum(1 for e in rec["증거"] if e["src"] == "SEC EDGAR")
            rows.append({**base, "분류": fnb.NO_NEWS, "뉴스 성격/요약":
                         f"[{fnb.NO_NEWS}] {rec['창'][0]}~{rec['창'][1]} 창에서 {'·'.join(srcs)}을 확인했으나 원인이 될 뉴스 없음"
                         + (f" (비특이 공시 {n_skip}건 제외: 투자자 발표자료·주총·정관·보상·이사 선임 등)" if n_skip else "")
                         + ("" if rec["회사"] else " (SEC 종목표에 없어 공시·뉴스 조회 불가)"),
                         "출처(날짜)": np.nan, "링크": np.nan, "확신도": "없음", "검색상태": fnb.NOT_FOUND})
            continue
        extra = f" (같은 창의 다른 공시·보도 {n_rest}건)" if n_rest else ""
        conf = fnb.confidence(cause, week)
        rows.append({**base, "분류": cause["분류"], "뉴스 성격/요약": cause["요약"] + extra,
                     "출처(날짜)": f"{cause['출처']}({cause['날짜']})", "링크": cause["링크"], "확신도": conf, "검색상태": np.nan})
        lab = cause["감성"] or "중립"
        kind = np.nan
        if lab == "중립":
            kind = ("실적(서프라이즈 작음·혼재)" if cause.get("earn") else "실적(방향 미상)"
                    if cause["분류"] == "실적·매출 전망" and cause["출처"].startswith("SEC") else "기타 중립")
        srows.append({"종목": key[0], "주": key[1], "분류": cause["분류"], "감성": lab, "중립유형": kind,
                      "근거 한 줄": cause["근거"] or cause["요약"][:60], "확신도": conf})
    new_cls = pd.DataFrame(rows, columns=cls.columns)
    new_sent = pd.DataFrame(srows, columns=sent.columns)
    print(f"새 행 {len(new_cls)} (원인 {len(new_sent)}, 뉴스 없음 {int((new_cls['분류'] == fnb.NO_NEWS).sum())})")
    pd.concat([cls, new_cls], ignore_index=True).to_csv(fnb.CLASS_FILE, index=False, encoding="utf-8-sig")
    pd.concat([sent, new_sent], ignore_index=True).to_csv(fnb.SENT_FILE, index=False, encoding="utf-8-sig")


def table(df):
    cols = list(df.columns)
    return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)] +
                     ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])


def write_doc():
    """docs/NEWS_V5.md: 결과 숫자는 CSV 에서 읽어 쓴다."""
    cls = pd.read_csv(fnb.CLASS_FILE, encoding="utf-8-sig")
    sent = pd.read_csv(fnb.SENT_FILE, encoding="utf-8-sig")
    t = cls[cls["차수"] == VERSION]
    found = t[~t["분류"].isin(["미확인", fnb.NO_NEWS])]
    none = int((t["분류"] == fnb.NO_NEWS).sum())
    ev = read_jsonl(EVIDENCE)
    src = found["출처(날짜)"].str.extract(r"^(.*?)\(")[0].str.replace(r" · .*", "", regex=True).str.replace(r"SEC EDGAR .*", "SEC EDGAR", regex=True)
    src_tab = src.value_counts().rename_axis("출처").reset_index(name="원인으로 채택한 주")
    s5 = sent.merge(found[["종목", WEEK_COL]], left_on=["종목", "주"], right_on=["종목", WEEK_COL])
    tone = s5["감성"].value_counts().reindex(["긍정", "부정", "중립"]).fillna(0).astype(int)
    kind = s5["중립유형"].fillna("-").value_counts().rename_axis("중립 유형").reset_index(name="건수")
    cat = found["분류"].value_counts().rename_axis("분류").reset_index(name="건수")
    conf = found["확신도"].value_counts().rename_axis("확신도").reset_index(name="건수")
    tg_all = pd.read_csv(TARGETS, encoding="utf-8-sig")
    done_keys = {(r['종목'], r['주']) for r in ev}
    tg = tg_all[[k in done_keys for k in zip(tg_all['종목'], tg_all['급증한 주'])]]
    timing = json.loads(TIMING.read_text(encoding="utf-8")) if TIMING.exists() else {}
    cov = pd.DataFrame({"단계": ["1. 실적 이력 (earnings_results.csv)", "2. SEC EDGAR (실적 없는 주만)", "3. Google News RSS (1·2에서 원인이 안 나온 주만)"],
                        "본 주 수": [len(ev), sum(1 for r in ev if not r.get("sec_건너뜀") and r["회사"]), len(read_jsonl(GNEWS))]})
    text = f"""# v5 급증 주 뉴스 조사 (NEWS_V5): 조사한 {len(t)}건 / 전체 {len(tg_all)}건

> 대상 선정 `python select_news_v5.py 1000`, 수집·분류 `python news_v5.py collect|gnews|build`. 방법·규칙은 `docs/NEWS_FILL.md`와 같다. 효과 분석은 `docs/NEWS_SENTIMENT_EFFECT_V5.md`.

## 대상

`data/new_spikes_v5.csv`(급증 10,491주, 985종목) 중 **급증 강도 = 검색량 ÷ 기준선**(기준선 = 직전 8주 평균, `analysis.detect_spikes`의 급증 정의에 쓰는 값)이 큰 순서로 조사했다 (지금까지 {len(t)}건, 처음 1,000건은 PR #51, 나머지는 같은 파이프라인). 조사한 범위의 강도 {tg['강도'].min():.2f}~{tg['강도'].max():.2f}, {tg['종목'].nunique()}종목, 기간 {tg['급증한 주'].min()} ~ {tg['급증한 주'].max()}. 같은 강도면 검색량이 큰 것, 그래도 같으면 종목·주 순이라 순서가 고정이다. 목록은 `data/news_v5_targets.csv`(순위 포함). 더 조사하려면 `python select_news_v5.py <N>`으로 늘려 쓰고 `collect`·`gnews`·`build`를 다시 돌린다 (이미 한 (종목, 주)는 건너뛴다).

## 결과

- **원인 뉴스를 찾은 것: {len(found)}건 / {len(t)}건** (분류 `data/news_classification_v3_v4.csv`, 차수=`v5`)
- **조사했지만 뉴스 없음: {none}건**
- 감성 (`data/news_sentiment_v3_v4.csv`): 긍정 {tone['긍정']}, 부정 {tone['부정']}, 중립 {tone['중립']}

원인으로 채택한 출처:

{table(src_tab)}

분류:

{table(cat)}

확신도:

{table(conf)}

중립의 유형:

{table(kind)}

단계별로 본 주 수 (앞 단계에서 원인이 나오면 뒤 단계는 건너뛴다):

{table(cov)}

## 방법

창 = 급증 주 일요일 4일 전 ~ 토요일. 순서: ① 실적 이력(EPS 서프라이즈 규칙 5%·$0.02·반응 반대 3%) ② SEC EDGAR 8-K·공모·13D ③ Google News RSS 헤드라인. 원인 채택 우선순위와 "원인으로 안 치는 것"은 `docs/NEWS_FILL.md`와 같다.

**헤드라인**: #47과 같이 사람이 읽고 골랐다. Google News에서 제목에 회사명이 있고 `fill_news_build.JUNK_TITLE`에 걸리지 않은 헤드라인 약 200개 주를 읽고, 이름이 같은 다른 대상(Tidewater 기타리스트, Buckle 학교, Equitable 논문 등)·부고·지역 소식·시세 해설·이사 선임을 뺀 {len(keep_table())}개 주만 원인으로 인정했다 (`data/news_v5_keep_headlines.txt`: 종목 주 분류 감성). 실적·SEC 원인은 규칙으로 자동 분류했다.

예의·재개: SEC 초당 5건 이하, Google News 3초에 1건, 429면 Retry-After(없으면 1분부터 두 배씩)만큼 쉬고 다시 시도. User-Agent는 환경 변수 `STOCK_TREND_SEC_USER_AGENT`(값은 저장·출력하지 않음). 응답은 `data/_cache_fill_news/`에 캐시(git 제외), 수집 결과는 `data/news_v5_evidence.jsonl`, `data/news_v5_gnews.jsonl`에 남고 끝난 주는 건너뛴다.

## 걸린 시간

{table(pd.DataFrame([{"단계": k, "걸린 시간(분, 실제 처리 구간 합)": round(v['초'] / 60, 1), "건수": v['건']} for k, v in timing.items()]))}

(Google News가 3초에 1건 + 응답 시간으로 건당 약 3.9초라 지배적이다. 실적이 창에 있으면 SEC·뉴스를 건너뛰어 실적이 겹치지 않은 주만 뉴스를 조회했다 (조회한 주 수 {len(read_jsonl(GNEWS))}건). 처음 1,000건은 collect 약 4분 + gnews 약 35분이었다. 이후 조각은 건당 시간이 거의 같았다.)

## 한계

- 기준은 NEWS_FILL과 같다: 검색 급증과 같은 창에 있다는 것만 확인했고 인과는 아니다. 유료 뉴스·소셜은 못 봤다.
- 실적이 창에 있으면 SEC·뉴스는 보지 않았다 (실적이 원인으로 먼저 채택되므로). 같은 창의 다른 뉴스는 이 경우 요약에 안 나온다.
- 검색어 `<TICKER> stock`이 흔한 단어와 겹치는 종목(LZ 등)은 급증이 뉴스와 무관할 수 있다.
"""
    (Path(__file__).parent / "docs" / "NEWS_V5.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "collect"
    lim = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else None
    {"collect": lambda: collect(lim), "gnews": lambda: collect_gnews(lim), "build": lambda: (build(), write_doc()), "doc": write_doc}[cmd]()
