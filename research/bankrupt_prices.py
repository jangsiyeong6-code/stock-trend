"""파산·요건 미달·기타(나쁜 폐지)인데 가격이 없는 폐지 회사의 '마지막 값'과 가격 흔적을 채운다. 규칙 기반, 무료 공개 자료만, AI/LLM 없음.

대상: 시점 정확 목록(data/pit_universe_spans.csv.gz)에 든 폐지 회사 중 사유가 파산·요건 미달·자진·기타인데 자료 창고에 가격(일봉 30주 이상)이 없는 회사.
무엇을 찾나 (회사마다 한 줄, data/delisted_final_values.csv):
  * 마지막 값(final_value_pct): 폐지 직전 마지막 가격 대비 마지막 값. 주식이 보상 없이 소각됐다는 문장이 SEC 서류(8-K 1.03·2.01·3.03·5.01, 사후 8-K)에 있으면 -100%(0원).
    일부 보상(신주·워런트를 받음)이면 final_kind=partial 로 적고 값은 비워 둔다. 문장에서 못 찾으면 none.
  * 가격 흔적: SEC 내부자 거래(Form 4) 가격 중 폐지 전 마지막 값(data/delisted_form4_px_full.csv.gz), 폐지 전 52주 고점 대비 그 값의 낙폭.
  * 출처(final_source: SEC 서류 주소)와 확신도(confidence: 높음/보통/낮음/없음).
시도해서 막힌 길(docs/DELISTED_PRICES.md 에 정리): stockanalysis.com 은 지금 확인 화면이 떠서 자동 요청이 안 되고(우회하지 않음), 야후·나스닥·OTC Markets·Stooq 는 이 종목들의 시세를 주지 않거나 막고, FINRA 공매도 파일에는 Q 코드가 없다.
SEC 요청은 환경 변수 STOCK_TREND_SEC_USER_AGENT 만 쓰고 값은 출력·저장하지 않는다. 초당 10건 이하.

사용:  python research/bankrupt_prices.py targets | sec | build | all
"""
import argparse
import html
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
DATA = ROOT / "data"
CACHE = HERE / "cache" / "bk"
WAREHOUSE = Path(os.environ.get("STOCK_DATA_DIR", "C:/stock-data"))
BAD = ("파산", "상장 요건 미달·자진", "기타(사유 불명)")
OUT = DATA / "delisted_final_values.csv"
SLEEP = 0.2

# ---------------------------------------------------------------- 문장 규칙 (순수 함수)

ZERO_PATTERNS = [
    # 기존 주식이 소각되고 분배가 없다
    r"(common stock|equity interests?|existing equity|equity holders|stockholders|shareholders|old common|existing common|interests? in the company)[^.]{0,300}?(will receive no|receive no distribution|receive no consideration|receive no recovery|not receive any (distribution|consideration|recovery|payment)|will not receive (any )?(distribution|consideration|recovery|payment)|no distribution|without (any )?(distribution|consideration)|for no consideration|for no value|worthless|receive nothing)",
    r"(cancel|extinguish|terminat|discharg)[^.]{0,200}?(common stock|equity interests?|existing equity|shares)[^.]{0,250}?(no distribution|no consideration|no recovery|nothing|without (any )?(distribution|consideration)|for no (consideration|value))",
    r"(holders of|existing) (the )?(company.s )?(common stock|equity interests?)[^.]{0,200}?(not (be )?entitled to (any )?(recover|distribution)|are not receiving)",
    r"(shares|common stock|equity)[^.]{0,120}?(has|have) no value",
    r"no (recovery|distribution)s? (is|are|will be) (expected|made|provided|available)[^.]{0,120}?(common stock|equity|stockholders|shareholders)",
]
PARTIAL_PATTERNS = [
    r"(holders of|existing) (the )?(company.s )?(common stock|equity interests?)[^.]{0,250}?(will receive|shall receive|are entitled to receive|in exchange for|pro rata share of)[^.]{0,200}?(warrants?|new common|cash|shares of (the )?(reorganized|new))",
    r"(common stock|equity interests?)[^.]{0,120}?(will be|were|was) (exchanged|converted)[^.]{0,200}?(new common|warrants?|cash|reorganized)",
]
SIGNAL_ITEMS = ("1.03", "2.01", "3.03", "5.01", "8.01", "3.01", "1.01", "7.01")


def clean_text(raw):
    """HTML/SGML -> 한 줄 소문자 평문."""
    t = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = html.unescape(t).replace("\xa0", " ").replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", t).strip().lower()


NOISE = re.compile(r"declarations? of worthlessness|worthless(?:ness)? stock deductions?|worthless stock|worthlessness")
GUARD = re.compile(r"merger sub|right to receive|merger consideration|per share in cash|effective time|treasury shares|out-of-the-money|stock options|restricted stock unit")
PAST = re.compile(r"(were|was|have been|has been|had been|are hereby|is hereby) (canceled|cancelled|extinguished|discharged|terminated|deemed worthless|worthless)|have no value|has no value|(common stock|shares|equity interests?) (is|are) worthless")
PARTIAL_AFTER = re.compile(r"warrants|pro rata share of|will receive (its|their) |new common stock|ownership of the reorganized")


def classify_text(text):
    """문장 규칙으로 보상 없는 소각(zero) / 일부 보상(partial) / 모름(none).
    반환 (종류, 근거 문장 최대 220자, 주당 현금 또는 None, 과거형 여부). 과거형은 '소각됐다'(발효 뒤), 아니면 '소각될 것이다'(계획안)."""
    t = NOISE.sub(" ", text.lower())
    for p in ZERO_PATTERNS:
        for m in re.finditer(p, t):
            s = max(0, m.start() - 20)
            sn = t[s:s + 220]
            if GUARD.search(t[max(0, m.start() - 120):m.end() + 60]):
                continue
            past = bool(PAST.search(t[max(0, m.start() - 80):m.end() + 120]))
            if not past and PARTIAL_AFTER.search(t[m.end():m.end() + 160]):
                return "partial", sn, None, False
            return "zero", sn, None, past
    for p in PARTIAL_PATTERNS:
        m = re.search(p, t)
        if m:
            s = max(0, m.start() - 20)
            return "partial", t[s:s + 220], None, False
    return "none", "", None, False


def pick_final(votes):
    """문서마다 나온 종류(날짜순)로 회사의 최종 판단. votes: [(date, kind, item_has_103, snippet, url)].
    규칙: 가장 늦은 'zero'(보상 없음) 이후에 더 늦은 'partial' 이 없을 때만 zero. partial 이 더 늦으면 partial."""
    v = [x for x in votes if x[1] != "none"]
    if not v:
        return None
    v.sort(key=lambda x: x[0])
    z = [x for x in v if x[1] == "zero"]
    p = [x for x in v if x[1] == "partial"]
    if z and (not p or z[-1][0] >= p[-1][0]):
        return z[-1]
    if p:
        return p[-1]
    return v[-1]


def confidence(kind, filing_date, bankruptcy_date, past):
    """kind 가 zero 일 때의 확신도. 높음: 서류가 '소각됐다'(과거형, 계획 발효 뒤). 보통: '소각될 것이다'(계획안·확정 전)인데 파산 신청 뒤 서류. 낮음: 그 밖."""
    if kind == "zero":
        if past:
            return "높음"
        if bankruptcy_date is not None and pd.notna(bankruptcy_date) and filing_date is not None and pd.Timestamp(filing_date) >= pd.Timestamp(bankruptcy_date):
            return "보통"
    return "낮음"


# 문장 규칙이 잘못 잡은 것을 사람이 읽어 보고 바로잡은 목록 {cik: 이유}. 이 회사들은 판정을 none 으로 되돌린다.
MANUAL_NONE = {
    813828: "파라마운트 합병 서류의 합병 전 주식 소각 문장(회사 주식이 0원이라는 뜻이 아님)",
    867665: "워런트·지배구조 계약 포기 문장(보통주 소각이 아님)",
    1602367: "면책 거부(opt-out) 안내 문장",
    1821806: "임원 보상 약정 문장",
    1347613: "파산 시 일반론(위험 설명) 문장",
}


# ---------------------------------------------------------------- SEC

def _ua():
    ua = os.environ.get("STOCK_TREND_SEC_USER_AGENT", "").strip()
    if not ua:
        raise SystemExit("환경변수 STOCK_TREND_SEC_USER_AGENT 가 필요합니다 (값은 출력·저장하지 않습니다).")
    return ua


def sec_get(url, retries=3, timeout=60):
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": _ua(), "Accept-Encoding": "identity"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = r.read()
            time.sleep(SLEEP)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (404, 403):
                return None
            last = e
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(5 * (k + 1))
    raise RuntimeError(f"SEC 요청 실패: {url.split('?')[0]} ({type(last).__name__})")


def cached(path, url):
    path = Path(path)
    if path.exists():
        return path.read_bytes() or None
    b = sec_get(url)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b if b is not None else b"")
    return b


def filings_table(cik):
    """submissions(최근 + 오래된 보조 파일) -> 표."""
    b = cached(CACHE / "sub" / f"{cik}.json", f"https://data.sec.gov/submissions/CIK{cik:010d}.json")
    if not b:
        return pd.DataFrame()
    j = json.loads(b)
    keys = ("accessionNumber", "filingDate", "form", "items", "primaryDocument")
    frames = [pd.DataFrame({k: j["filings"]["recent"][k] for k in keys})]
    for f in j["filings"].get("files", []):
        bb = cached(CACHE / "sub" / f"{cik}_{f['name']}", f"https://data.sec.gov/submissions/{f['name']}")
        if bb:
            jj = json.loads(bb)
            frames.append(pd.DataFrame({k: jj[k] for k in keys}))
    return pd.concat(frames, ignore_index=True)


def doc_url(cik, acc, doc):
    return f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}"


def has_item(items, codes=SIGNAL_ITEMS):
    s = set(str(items).split(",")) if isinstance(items, str) else set()
    return bool(s & set(codes))


def candidate_filings(f, delist, max_docs=8):
    """폐지일 전 150일 ~ 후 1,100일의 8-K 중 신호 항목이 든 것. 1.03 이 든 것을 먼저, 그 안에서는 늦은 날짜 먼저."""
    if f.empty:
        return f
    d = pd.Timestamp(delist)
    g = f[f["form"].isin(["8-K", "8-K/A"])].copy()
    g["dt"] = pd.to_datetime(g["filingDate"])
    g = g[(g["dt"] >= d - pd.Timedelta(days=150)) & (g["dt"] <= d + pd.Timedelta(days=1100))]
    g = g[g["items"].map(has_item).astype(bool)]
    g["p"] = g["items"].fillna("").str.contains(r"1\.03|2\.01|3\.03|5\.01").astype(int)
    return g.sort_values(["p", "dt"], ascending=[False, False]).head(max_docs).sort_values("dt")


def step_sec(targets, log=print):
    rows = []
    for i, r in enumerate(targets.itertuples()):
        cik = int(r.cik)
        f = filings_table(cik)
        cands = candidate_filings(f, r.delist_date)
        votes, bankr = [], None
        if not f.empty:
            b = f[f["items"].fillna("").str.contains(r"(?:^|,)1\.03(?:,|$)")]
            if len(b):
                bankr = pd.to_datetime(b["filingDate"]).min()
        for c in cands.itertuples():
            url = doc_url(cik, c.accessionNumber, c.primaryDocument)
            try:
                b = cached(CACHE / "doc" / f"{cik}_{c.accessionNumber}.html", url)
            except RuntimeError as e:             # 일시 오류는 그 서류만 건너뛴다(캐시에 안 남으니 다시 돌리면 받는다)
                log(str(e))
                continue
            if not b:
                continue
            txt = clean_text(b.decode("utf-8", "replace"))
            kind, snip, px, past = classify_text(txt)
            eff = bool(re.search(r"effective date|consummat|emerged|plan of reorganization (was|has been) (confirmed|declared effective)|order confirming|confirmation order|became effective", txt))
            votes.append((pd.Timestamp(c.dt), kind, past, snip, url, px, c.items, past))
        has_form15 = bool(len(f[f["form"].str.startswith("15-", na=False) & (pd.to_datetime(f["filingDate"]) >= pd.Timestamp(r.delist_date) - pd.Timedelta(days=60))])) if not f.empty else False
        best = pick_final(votes)
        rows.append({"cik": cik, "n_docs": len(cands), "bankruptcy_filed": bankr, "form15": has_form15,
                     "kind": best[1] if best else "none", "filing_date": best[0] if best else pd.NaT, "effective": best[2] if best else False,
                     "past": best[7] if best else False, "bk_item": bool(best and "1.03" in str(best[6])), "items": best[6] if best else "", "snippet": best[3] if best else "", "source_url": best[4] if best else "", "cash_per_share": best[5] if best else np.nan,
                     "all_kinds": ",".join(sorted({v[1] for v in votes}))})
        if (i + 1) % 20 == 0:
            log(f"SEC {i + 1}/{len(targets)}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 장외(OTC) 시세: stockanalysis.com 에서 코드, 코드+Q 로 찾는다

SA_PAUSE = 1.2          # 요청 간격(초). 키 없는 공개 주소라 천천히
AFTER_MAX_DAYS, BEFORE_MIN_DAYS, END_SLACK_DAYS = 400, 91, 7


def accept_series(d, delist_date, today=None):
    """받은 일봉이 이 폐지 회사의 시세인지 확인(코드 재사용·다른 회사 걸러내기). d: date, close 열. 반환 (통과 여부, 이유).
    통과 조건: 폐지일 13주 전보다 앞에서 시작, 폐지일 1주 전 이후까지 이어짐, 폐지일 400일 안에 끝남(지금도 거래되면 다른 회사),
    끝난 날이 자료 끝(오늘 30일 전) 이전."""
    if d is None or len(d) < 30:
        return False, "자료 30일 미만"
    dd = pd.Timestamp(delist_date)
    a, b = pd.Timestamp(d["date"].min()), pd.Timestamp(d["date"].max())
    today = pd.Timestamp(today) if today is not None else pd.Timestamp.today().normalize()
    if a > dd - pd.Timedelta(days=BEFORE_MIN_DAYS):
        return False, "폐지 13주 전부터의 자료가 없음"
    if b < dd - pd.Timedelta(days=END_SLACK_DAYS):
        return False, "폐지일 전에 끊김"
    if b > dd + pd.Timedelta(days=AFTER_MAX_DAYS) or b >= today - pd.Timedelta(days=30):
        return False, "폐지 뒤에도 계속(코드 재사용·다른 회사 의심)"
    return True, ""


def variants(sym):
    s = sym.split(",")[0].strip() if isinstance(sym, str) else ""
    return list(dict.fromkeys([s, s + "Q"])) if s else []


def step_otc(targets, log=print):
    """대상마다 코드·코드+Q 의 일봉을 받아 통과한 것만 반환: (일봉 표(ticker 는 폐지 목록의 코드), 시도 요약 표)."""
    sys.path.insert(0, str(ROOT))
    from data_warehouse import config as wc
    from data_warehouse.collectors.us_delisted import URL, parse
    frames, tried = [], []
    for i, r in enumerate(targets.itertuples()):
        for v in variants(r.symbol):
            f = CACHE / "sa" / f"{v}.pkl"
            if f.exists():
                d = pd.read_pickle(f)
            else:
                try:
                    body = wc.http_get(URL.format(t=v), tries=2, sleep=SA_PAUSE)
                except RuntimeError:
                    log(f"{v}: 요청 실패, 건너뜀")
                    continue
                d = parse(body, v) if body else pd.DataFrame(columns=["date"])
                f.parent.mkdir(parents=True, exist_ok=True)
                d.to_pickle(f)
            if not len(d):
                continue
            d = d.copy()
            d["date"] = pd.to_datetime(d["date"])
            ok, why = accept_series(d, r.delist_date)
            tried.append({"cik": r.cik, "variant": v, "rows": len(d), "first": d["date"].min().date(), "last": d["date"].max().date(), "accepted": ok, "why": why})
            if ok:
                x = d.copy()
                x["date"] = x["date"].dt.date
                x["source"] = f"stockanalysis(OTC:{v})" if v != r.symbol else "stockanalysis"
                x["ticker"] = r.symbol.split(",")[0]
                x["cik"] = r.cik
                frames.append(x)
        if (i + 1) % 40 == 0:
            log(f"OTC {i + 1}/{len(targets)}")
    daily = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return daily, pd.DataFrame(tried)


# ---------------------------------------------------------------- 대상과 가격 흔적

def load_targets():
    """가격 없는 나쁜 폐지 회사: drop_recovery 의 세계(가격 있는 D 열)에 없는 것. cik, symbol, name, reason, delist_date, 목록 첫·끝 주."""
    sys.path.insert(0, str(HERE))
    import drop_recovery as dr
    import pit_universe as pu
    wf = HERE / "cache" / "dr_world.pkl"
    W = pd.read_pickle(wf) if wf.exists() else dr.build_world()
    u = dr.unpriced_events(W)
    u = u[u["reason"].isin(BAD)].copy()
    ev = pu.load_all_events().drop_duplicates("cik").set_index("cik")
    sp = pd.read_csv(DATA / "pit_universe_spans.csv.gz")
    sym = sp[sp["kind"] == "D"].dropna(subset=["symbol"]).drop_duplicates("cik").set_index(sp[sp["kind"] == "D"].dropna(subset=["symbol"]).drop_duplicates("cik")["cik"].astype(int))["symbol"]
    u["symbol"] = u["cik"].map(sym).fillna(u["cik"].map(ev["ticker"]))
    u["name"] = u["cik"].map(ev["name"])
    u["delist_date"] = [pd.Timestamp(ev.loc[c, "delist_date"]) if c in ev.index else pd.Timestamp(w) for c, w in zip(u["cik"], u["delist_week"])]
    u = u[["cik", "symbol", "name", "reason", "delist_date", "start", "end"]]
    if OUT.exists():            # 이전에 채운 회사(지금은 가격이 생겨 '가격 없음' 목록에서 빠진 것)도 계속 대상에 둔다
        old = pd.read_csv(OUT, parse_dates=["delist_date"]).rename(columns={"ticker": "symbol"})
        old = old[~old["cik"].isin(set(u["cik"]))]
        span = sp[sp["kind"] == "D"].groupby("cik").agg(start=("start_week", "min"), end=("end_week", "max"))
        old = old.join(span, on="cik")
        u = pd.concat([u, old[["cik", "symbol", "name", "reason", "delist_date", "start", "end"]]], ignore_index=True)
    return u.reset_index(drop=True)


def form4_trace(targets):
    """폐지 전 Form 4 가격 점: 마지막 값(가격·날짜), 그 전 52주 최고 점, 낙폭, 점 개수."""
    f = pd.read_csv(DATA / "delisted_form4_px_full.csv.gz", parse_dates=["date"])
    f = f[(f["price"] > 0) & f["code"].isin(["P", "S", "F"])]       # 시장가만(옵션 행사가 M·보상 A 등은 뺀다)
    out = []
    for r in targets.itertuples():
        g = f[f["cik"] == r.cik].sort_values("date")
        g = g[g["date"] <= pd.Timestamp(r.delist_date)]
        if g.empty:
            out.append({"cik": r.cik, "last_price": np.nan, "last_price_date": pd.NaT, "high_52w_before": np.nan, "fall_from_high": np.nan, "n_price_points": 0})
            continue
        last = g.iloc[-1]
        w = g[g["date"] >= last["date"] - pd.Timedelta(weeks=52)]
        hi = w["price"].max()
        out.append({"cik": r.cik, "last_price": float(last["price"]), "last_price_date": last["date"], "high_52w_before": float(hi),
                    "fall_from_high": float(last["price"] / hi - 1), "n_price_points": int(len(g))})
    return pd.DataFrame(out)


def build(targets, sec, f4, daily=None):
    d = targets.merge(sec, on="cik", how="left").merge(f4, on="cik", how="left")
    out = []
    otc = {}
    if daily is not None and len(daily):
        for c, g in daily.groupby("cik"):
            g = g.sort_values("date")
            g["date"] = pd.to_datetime(g["date"])
            otc[int(c)] = g
    for r in d.itertuples():
        kind = r.kind if isinstance(r.kind, str) else "none"
        if int(r.cik) in MANUAL_NONE:
            kind = "none"
        g = otc.get(int(r.cik))
        src_price = "SEC Form 4 가격" if r.n_price_points else "없음"
        otc_sym, otc_last, otc_last_date, otc_fv = "", np.nan, "", np.nan
        if g is not None:
            src_price = "stockanalysis 일봉" + ("(OTC Q 코드)" if str(g["source"].iloc[0]).startswith("stockanalysis(OTC") else "")
            otc_sym = str(g["source"].iloc[0]).split(":")[-1].rstrip(")") if "OTC:" in str(g["source"].iloc[0]) else str(g["ticker"].iloc[0])
            before = g[g["date"] <= pd.Timestamp(r.delist_date)]
            otc_last, otc_last_date = float(g["close"].iloc[-1]), g["date"].iloc[-1].date()
            if len(before) and before["close"].iloc[-1] > 0:
                otc_fv = otc_last / float(before["close"].iloc[-1]) - 1
        fv, src, conf, note = np.nan, "", "없음", ""
        if kind == "zero":
            conf = confidence("zero", r.filing_date, r.bankruptcy_filed, bool(r.past))
            fv, src = (-1.0 if conf in ("높음", "보통") else np.nan), r.source_url
            note = "주식 소각·보상 없음: " + r.snippet
        elif kind == "partial":
            conf, src, note = "낮음", r.source_url, "일부 보상 문구(최종 값 모름): " + r.snippet
        if np.isnan(fv) and not np.isnan(otc_fv) and otc_fv <= 0 and g["date"].max() > pd.Timestamp(r.delist_date) + pd.Timedelta(days=14):
            fv, kind, conf, src = otc_fv, "otc_last", "보통", "stockanalysis.com 일봉(%s): 폐지일 뒤 장외 거래 마지막 값" % otc_sym
            note = "폐지 뒤 장외(OTC) 거래의 마지막 종가를 폐지일 종가와 비교한 값(마지막 거래일이 곧 최종 가치는 아님)"
        out.append({"cik": r.cik, "ticker": r.symbol, "name": r.name, "reason": r.reason, "delist_date": r.delist_date.date(),
                    "final_value_pct": fv, "final_kind": kind, "confidence": conf, "final_source": src,
                    "bankruptcy_filed": r.bankruptcy_filed.date() if pd.notna(r.bankruptcy_filed) else "", "form15": bool(r.form15),
                    "last_price": r.last_price, "last_price_date": r.last_price_date.date() if pd.notna(r.last_price_date) else "",
                    "high_52w_before": r.high_52w_before, "fall_from_high": r.fall_from_high, "n_price_points": int(r.n_price_points),
                    "price_source": src_price, "otc_symbol": otc_sym, "otc_last_price": otc_last, "otc_last_date": otc_last_date, "note": note})
    return pd.DataFrame(out)


def weekly_closes(daily):
    """일봉 -> 주간 종가(주는 일요일 시작, 그 주 마지막 거래일의 수정종가). data/delisted_weekly.csv.gz 와 같은 열(cik, symbol, week, close)."""
    d = daily.copy()
    d["date"] = pd.to_datetime(d["date"])
    d["week"] = (d["date"] - pd.to_timedelta((d["date"].dt.day_of_week + 1) % 7, unit="D")).dt.normalize()
    d = d[d["adj_close"] > 0].sort_values("date")
    w = d.groupby(["cik", "ticker", "week"], as_index=False).agg(close=("adj_close", "last"))
    w["week"] = w["week"].dt.strftime("%Y-%m-%d")
    return w.rename(columns={"ticker": "symbol"})[["cik", "symbol", "week", "close"]]


def save(daily, out):
    """저장소 + 창고에 넣는다. 일봉은 창고 us_delisted_prices_daily 에 새 파일로 더한다(기존 파일은 건드리지 않음, 같은 코드의 옛 행은 빼고 다시 씀)."""
    sys.path.insert(0, str(ROOT))
    out.to_csv(OUT, index=False)
    if daily is None or not len(daily):
        return
    w = weekly_closes(daily)
    f = DATA / "delisted_weekly.csv.gz"
    old = pd.read_csv(f)
    old = old[~old["cik"].isin(set(w["cik"]))]
    import data_quality
    merged, _ = data_quality.clean_bad_ticks(pd.concat([old, w], ignore_index=True), order="week")   # 한 주짜리 잘못된 가격 고침
    merged, _ = data_quality.apply_reuse_keys(merged, "symbol", "cik")
    merged.sort_values(["cik", "week"]).to_csv(f, index=False)
    from data_warehouse.collectors.us_delisted import COLS
    from data_warehouse.config import dataset_dir
    from data_warehouse.store import write_parquet
    d = dataset_dir("us_delisted_prices_daily")
    x = daily[COLS].copy()
    for pq_ in sorted(d.glob("*.parquet")):
        ex = pd.read_parquet(pq_, columns=["ticker", "source"])
        if ex["source"].astype(str).str.startswith("stockanalysis(OTC").any() and pq_.name.startswith("otc_"):
            pq_.unlink()
    write_parquet(x, d / "otc_00001.parquet", sort=["ticker", "date"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["targets", "sec", "otc", "build", "all"])
    a = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    t = load_targets()
    t.to_csv(CACHE / "targets.csv", index=False)
    print("대상", len(t), t["reason"].value_counts().to_dict(), flush=True)
    if a.step == "targets":
        return
    t["delist_date"] = pd.to_datetime(t["delist_date"])
    if a.step in ("sec", "all"):
        step_sec(t).to_pickle(CACHE / "sec.pkl")
    if a.step in ("otc", "all"):
        daily, tried = step_otc(t)
        daily.to_pickle(CACHE / "otc_daily.pkl")
        tried.to_csv(CACHE / "otc_tried.csv", index=False)
        print("장외 시세 통과", daily["cik"].nunique() if len(daily) else 0, "회사,", len(daily), "행", flush=True)
    if a.step in ("build", "all"):
        sec = pd.read_pickle(CACHE / "sec.pkl")
        daily = pd.read_pickle(CACHE / "otc_daily.pkl")
        out = build(t, sec, form4_trace(t), daily)
        save(daily, out)
        print("저장:", OUT, out["final_kind"].value_counts().to_dict(), out["confidence"].value_counts().to_dict())


if __name__ == "__main__":
    main()
