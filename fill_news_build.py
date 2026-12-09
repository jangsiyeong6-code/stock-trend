"""fill_missing_news.py 가 모은 증거(data/news_fill_*.jsonl)로 '미확인' 급증 주를 채우고 감성 라벨을 붙인다.

실행:
    python fill_news_build.py          # 분류 CSV 와 감성 CSV 를 갱신한다 (멱등: 미확인 행만 바꾼다)

규칙 요약 (자세한 설명은 docs/NEWS_SENTIMENT_EFFECT.md 와 docs/NEWS_FILL.md)
  - 창: 급증 주 일요일 4일 전 ~ 토요일.
  - 원인으로 치는 것: 실적 발표(실적 이력 또는 8-K Item 2.02), 인수·합병·분사·매각, 주식 공모, 경영진(임원급) 인사,
    재무 계약(대출·사채), 배당 선언, 소송·사고 공시, 13D 신규 신고, 보도 헤드라인(제품·계약·소송·목표가 등).
  - 원인으로 치지 않는 것: 투자자 발표자료·컨퍼런스 일정, 주총 결과, 정관 개정, 보상 계획, 이사 선임/사임,
    기관 보유 지분 변동 기사, 13D 수정본. 이것만 있으면 '조사했지만 뉴스 없음'.
  - 감성은 요약문(헤드라인·공시 문구)만 보고 PR #43 과 같은 규칙으로 붙인다. 실적 발표는 EPS 서프라이즈로 붙인다.
"""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import fill_missing_news as fmn

DATA = fmn.DATA
CLASS_FILE = fmn.CLASS_FILE
SENT_FILE = DATA / "news_sentiment_v3_v4.csv"
WEEK_COL = fmn.WEEK_COL
NO_NEWS = "조사했지만 뉴스 없음"
NOT_FOUND = "검색했으나 없음"
SURPRISE_PCT = 5.0       # |EPS 서프라이즈| 가 이 % 이상이어야 방향이 뚜렷하다고 본다
SURPRISE_ABS = 0.02      # 그리고 EPS 차이가 이 달러 이상 (예상치가 0에 가까울 때의 큰 %를 거른다)
VETO_MOVE = 3.0          # 서프라이즈와 반대 방향으로 이 % 이상 움직였으면 '혼재'로 보고 중립


# ---------------------------------------------------------------- 실적 감성
def earnings_label(eps_est, eps_act, close_pct, veto=True):
    """(라벨, 근거). 서프라이즈 방향이 뚜렷하고 당일 반응이 반대로 크지 않으면 긍정/부정, 아니면 중립."""
    if pd.isna(eps_est) or pd.isna(eps_act):
        return "중립", "EPS 예상·실제 값이 없음"
    diff = float(eps_act) - float(eps_est)
    rel = diff / abs(float(eps_est)) * 100 if float(eps_est) != 0 else np.sign(diff) * 100
    txt = f"EPS 실제 {eps_act:g} vs 예상 {eps_est:g} ({rel:+.1f}%)"
    if abs(rel) < SURPRISE_PCT or abs(diff) < SURPRISE_ABS:
        return "중립", f"{txt}: 서프라이즈 작음 (±{SURPRISE_PCT:g}% 또는 ±${SURPRISE_ABS:g} 미만)"
    lab = "긍정" if diff > 0 else "부정"
    if veto and not pd.isna(close_pct) and np.sign(close_pct) == -np.sign(diff) and abs(close_pct) >= VETO_MOVE:
        return "중립", f"{txt}이나 반응일 종가 {close_pct:+.1f}%로 반대 방향: 혼재"
    return lab, f"{txt}, 반응일 종가 {close_pct:+.1f}%" if not pd.isna(close_pct) else txt


def relabel_earnings(sent, er):
    """감성 CSV의 '실적(방향 미상)' 중립 행을 실적 이력으로 다시 붙인다. 바뀐 행 수를 돌려준다."""
    er = er.copy()
    er["report_date"] = pd.to_datetime(er["report_date"])
    changed = {"긍정": 0, "부정": 0, "중립": 0, "없음": 0}
    for i, r in sent[sent["중립유형"] == "실적(방향 미상)"].iterrows():
        wk = pd.Timestamp(r["주"])
        e = er[(er["symbol"] == r["종목"]) & (er["report_date"] >= wk - pd.Timedelta(days=7)) &
               (er["report_date"] <= wk + pd.Timedelta(days=6))]
        if e.empty:
            changed["없음"] += 1
            continue
        # 주와 가장 가까운(주 안 우선) 실적일
        e = e.assign(d=(e["report_date"] - wk).abs()).sort_values("d").iloc[0]
        lab, why = earnings_label(e["eps_estimate"], e["eps_actual"], e["close_pct"])
        changed[lab] += 1
        sent.loc[i, "감성"] = lab
        sent.loc[i, "근거 한 줄"] = f"실적일 {e['report_date'].date()} {why}"
        sent.loc[i, "중립유형"] = np.nan if lab != "중립" else "실적(서프라이즈 작음·혼재)"
    return changed


# ---------------------------------------------------------------- 공시 / 헤드라인 -> 분류
JUNK_TITLE = re.compile(
    r"(shares? (sold|bought|acquired|purchased|trimmed|lifted|cut|raised)|position in|stake (in|raised|lifted|trimmed|cut)|"
    r"holdings? (raised|lifted|trimmed|cut|decreased|increased|boosted|reduced)|\b13f\b|form 11-?k|insider (selling|buying)|short interest|"
    r"institutional|invests? \$[\d.,]+ (million|thousand)? ?in|buys new|sells? \d|acquires? new|has \$[\d.,]+ (million|billion)|"
    r"to host|webcast|conference call|to present at|schedules?|to participate|annual meeting|proxy|stock (price )?(is )?(up|down)|"
    r"shares? (gap|are up|are down)|trading (down|up)|crosses? (above|below)|moving average|dividend (yield|history)|"
    r"\(NYSE|\(NASDAQ|marketbeat|zacks|ratings? (reiterated|maintained)|should you buy|is it a buy)", re.I)
CAT = [
    ("소송·규제·사고", r"lawsuit|sued|\bsues\b|probe|investigation|recall|fined|settle|hack|breach|cyber|outage|fire\b|explosion|crash|"
                    r"court|verdict|antitrust|subpoena|sanction|bankrupt|delist"),
    ("실적·매출 전망", r"earnings|results|quarter|guidance|outlook|forecast|revenue|profit|raises? (its )?(target|guidance|outlook)|"
                    r"price target|upgrade|downgrade|analyst|lowers?|cuts? (its )?(target|guidance|outlook)"),
    ("계약·투자 확대", r"acqui|merger|\bmerge|takeover|buyout|deal\b|contract|award|wins?\b|partner|agreement|invest|expan|stake in|"
                    r"spin-?off|divest|sells? (its|business)|offering|notes due|credit facility"),
    ("신제품·기술 발표", r"launch|unveil|introduc|new product|\bfda\b|approv|trial|patent|debut|releases?|rolls out|announces new"),
]
POS = re.compile(r"upgrade|raises? (its )?(price )?(target|guidance|outlook|forecast)|beats?\b|record (revenue|profit|earnings|quarter|high)|"
                 r"fda approv|approval|wins?\b|awarded|special dividend|dividend (increase|hike)|raises? (quarterly )?dividend|buyback|"
                 r"repurchase|added to s&p|joins s&p|to be acquired|agrees to be acquired|strong|surges?|jumps?|soars?", re.I)
NEG = re.compile(r"downgrade|cuts? (its )?(price )?(target|guidance|outlook|forecast)|lowers? (its )?(price )?(target|guidance|outlook)|misses?\b|"
                 r"lawsuit|sued|probe|investigation|recall|fined|breach|hack|outage|plunges?|tumbles?|falls?\b|layoffs?|"
                 r"short seller|short report|delist|bankrupt|warns?|stock offering|public offering|prices? (public )?offering", re.I)


def headline_cause(title):
    """보도 헤드라인 -> (분류, 감성, 근거) 또는 None(원인으로 안 침)."""
    if JUNK_TITLE.search(title):
        return None
    cat = "기타"
    for name, pat in CAT:
        if re.search(pat, title, re.I):
            cat = name
            break
    pos, neg = bool(POS.search(title)), bool(NEG.search(title))
    sent = "긍정" if pos and not neg else "부정" if neg and not pos else "중립"
    return cat, sent


EXEC = re.compile(r"chief (executive|financial|operating|technology|legal)|\bceo\b|\bcfo\b|\bcoo\b|(?<!vice )president|chair(man|person)", re.I)
MOVE = re.compile(r"resign|retire|appoint|named|elected|promot|depart|terminat|succe(ed|ssion)|step(s|ping)? down|hire", re.I)


def item_text(e, n=700):
    """8-K 본문에서 첫 'Item x.xx' 이후 문장."""
    m = re.search(r"/data/(\d+)/", e["url"])
    raw = fmn.fetch(fmn.doc_url(m.group(1), e["acc"], e["doc"])) if m else None
    if not raw:
        return ""
    t = fmn.html_text(raw, 300000)
    i = t.lower().find("emerging growth company")
    t2 = t[i:] if i > 0 else t
    m2 = re.search(r"\nItem\s+\d\.\d\d", t2)
    t2 = t2[m2.start():] if m2 else t2
    return re.sub(r"\s+", " ", t2).strip()[:n]


def strip_heading(body):
    """'Item 5.02 Departure of Directors ... Officers. ' 같은 항목 제목을 떼고 본문부터 돌려준다."""
    b = re.sub(r"^\s*Item\s+\d\.\d\d\.?\s*[-–]?\s*", "", body)
    m = re.match(r"^[A-Z][^.]{3,160}?\.\s+(?=[A-Z(])", b)
    if m and len(m.group(0)) < 170:
        b = b[m.end():]
    return b.strip()


def sec_cause(e):
    """SEC 제출 -> dict(분류, 요약, 감성, 근거, 우선순위) 또는 None."""
    form, items = e["form"], e.get("items", [])
    body = item_text(e) if form == "8-K" else re.sub(r"\s+", " ", e.get("body", ""))
    head = e.get("head", "")
    good_head = (bool(head) and len(head) > 25 and len(head.split()) >= 6 and not re.match(r"^(8-K|false|0000|\d|[a-z]+-\d{8})", head)
                 and "xbrl" not in head.lower() and not re.search(r"suite \d|\s/\s", head, re.I))
    if form == "8-K":
        if "2.02" in items:
            return dict(분류="실적·매출 전망", 요약=f"분기·연간 실적 발표 8-K(Item 2.02)" + (f": {head}" if good_head else ""),
                        감성=None, 근거="", pri=1, 근거출처="8-K 2.02")
        if re.search(r"investor presentation|investor highlights|conference|symposium|forum|annual meeting|annual general meeting", body[:500] + head, re.I) \
                and not re.search(r"acqui|merger|agreement", body[:300], re.I):
            return None
        if "5.02" in items and not set(items) & {"1.01", "2.01", "8.01", "7.01"} or (set(items) & {"5.02"} and not good_head):
            b = strip_heading(body[body.find("Item 5.02"):] if "Item 5.02" in body else body)
            if EXEC.search(b[:260]) and MOVE.search(b[:400]) and not re.search(r"annual meeting|incentive plan|bonus|severance plan", b[:400], re.I):
                return dict(분류="기타", 요약=f"경영진 인사 8-K(Item 5.02): {b[:230].strip()}", 감성="중립",
                            근거="경영진 인사, 주가 방향 불명", pri=4, 근거출처="8-K 5.02")
            return None
        txt = head if good_head else body[:300]
        if re.search(r"(senior|subordinated) notes due|aggregate principal amount of .{0,40}notes|underwriting agreement|credit agreement|term loan|"
                     r"revolving|private placement|receivables", body[:700], re.I)                 and not re.search(r"merger agreement|acquisition of|spin-?off", body[:400], re.I):
            return None     # 대출·사채 계약은 검색 급증의 원인으로 보지 않는다 (일상적 재무 공시)
        if re.search(r"merger|acqui|spin-?off|spinoff|divest|asset purchase|sale of|distribution in specie|completes", txt + body[:500], re.I) \
                and set(items) & {"1.01", "2.01", "8.01", "7.01", "1.02"}:
            return dict(분류="계약·투자 확대", 요약=f"인수·합병·분사 관련 8-K({','.join(items)}): {strip_heading(txt)[:230]}", 감성="중립",
                        근거="인수·합병·분사 등 구조 변화, 주가 방향 불명", pri=2, 근거출처="8-K")
        if re.search(r"dividend", txt, re.I):
            return dict(분류="기타", 요약=f"배당 발표 8-K({','.join(items)}): {strip_heading(txt)[:200]}", 감성="중립", 근거="정기 배당 선언", pri=5, 근거출처="8-K")
        if re.search(r"mistrial|court|verdict|settle|lawsuit|litigation|jury", body[:500], re.I):
            return dict(분류="소송·규제·사고", 요약=f"소송 관련 8-K({','.join(items)}): {strip_heading(body)[:230]}", 감성="중립",
                        근거="소송 경과 공시, 결과 방향 불명", pri=3, 근거출처="8-K")
        if good_head and set(items) & {"7.01", "8.01"} and not re.search(r"presentation|conference|webcast|exhibit|cap ex|operating data", head, re.I):
            return dict(분류="기타", 요약=f"보도자료 8-K({','.join(items)}): {head[:230]}", 감성=None, 근거="", pri=7, 근거출처="8-K 보도자료",
                        head=head)
        return None
    if fmn.OFFER_FORMS.match(form):
        low = body.lower()
        debt = re.search(r"notes due|senior notes|debentures|% notes|bonds", low[:1500])
        eq = re.search(r"shares of (the registrant's |our )?(class [a-c] )?common stock|common shares|ordinary shares", low[:1500])
        if eq and not debt:
            atm = " (시장가 분할 매각(ATM) 프로그램)" if re.search(r"sales agent|at the market|at-the-market", low[:2500]) else ""
            return dict(분류="기타", 요약=f"보통주 공모 투자설명서({form}){atm}", 감성="부정", 근거="주식 공모 증자", pri=2, 근거출처=form)
        return None         # 채권 공모는 원인으로 보지 않는다
    if fmn.D13_FORMS.match(form) and not form.endswith("/A"):
        return dict(분류="기타", 요약=f"5% 이상 지분 보유 신규 신고({form})", 감성="중립", 근거="지분 신고, 투자자 성격 불명", pri=5, 근거출처=form)
    return None


def load_jsonl(p):
    out = {}
    if Path(p).exists():
        for line in Path(p).read_text(encoding="utf-8").splitlines():
            j = json.loads(line)
            out[(j["종목"], j["주"])] = j
    return out



# ---------------------------------------------------------------- 보도 헤드라인: 사람이 읽고 고른 것
# Google News / GDELT 헤드라인은 이름이 같은 다른 대상(F5 카메라, Cabot 학교, Saia 감독 …), 부고, 지역 소식, 시세 해설,
# 기관 보유 지분 기사가 많이 섞인다. 아래 (종목, 주)만 "그 회사의 투자자가 반응할 만한 소식"으로 인정하고 나머지 헤드라인은 버린다.
# 값: (분류, 감성). 분류 약어 계=계약·투자 확대 신=신제품·기술 발표 소=소송·규제·사고 실=실적·매출 전망 기=기타
SEC_OVERRIDES = {   # 보도자료 제목을 읽고 분류·감성을 정한 SEC 8-K (규칙이 '기타 중립'으로 두는 것)
    ("ROIV", "2022-12-04"): ("계약·투자 확대", "중립"),       # 화이자와 TL1A 신약 후보 개발 신규 Vant 설립
    ("ROIV", "2023-01-01"): ("신제품·기술 발표", "긍정"),     # TUSCANY-2 임상 2상 통계적으로 유의한 결과
}
KEEP_HEADLINES = """
LECO 2022-06-26 신 중립
LECO 2022-07-17 신 중립
LECO 2022-11-20 계 중립
LECO 2023-11-26 신 중립
LECO 2025-11-23 신 중립
LECO 2026-06-21 기 중립
HUBS 2024-03-31 계 긍정
TRMB 2023-06-04 신 중립
TRMB 2024-12-01 신 중립
FLR 2024-02-04 계 긍정
FLR 2024-08-18 계 긍정
FLR 2026-11-15 계 중립
PCTY 2024-06-16 소 중립
SWKS 2026-04-19 실 중립
WDC 2026-01-04 신 중립
DTM 2024-11-03 계 중립
CWEN 2026-04-26 기 중립
BXMT 2023-12-03 기 부정
BKR 2022-03-06 기 중립
BKR 2024-11-03 계 중립
MDU 2025-11-16 계 중립
DXC 2026-10-18 계 중립
LDOS 2023-07-09 계 중립
LDOS 2024-02-04 신 중립
CNP 2025-11-30 계 중립
EQIX 2022-02-06 계 중립
EQIX 2022-07-10 계 중립
AMCR 2023-04-16 신 중립
AMCR 2023-07-30 기 중립
AMCR 2025-06-29 계 중립
AMCR 2026-11-22 기 긍정
CZR 2025-08-03 계 중립
AEE 2025-07-20 기 중립
AEE 2026-04-19 계 중립
CXW 2025-06-01 소 부정
FFIV 2026-09-06 소 중립
FFIV 2026-10-11 소 중립
FRPT 2024-10-20 신 중립
FRPT 2025-10-19 계 중립
IQV 2026-02-22 계 중립
PAYX 2024-07-21 소 부정
PLNT 2024-01-28 신 중립
PLNT 2024-03-17 기 부정
SAIA 2022-05-15 계 중립
SAIA 2022-10-16 계 중립
"""
ABBR = {"계": "계약·투자 확대", "신": "신제품·기술 발표", "소": "소송·규제·사고", "실": "실적·매출 전망", "기": "기타"}


def keep_table():
    out = {}
    for line in KEEP_HEADLINES.strip().splitlines():
        sym, wk, cat, sent = line.split()
        out[(sym, wk)] = (ABBR[cat], sent)
    return out


def candidates(key, ev, gd, gn):
    """한 (종목, 주)의 후보 원인 목록 [(우선순위, dict)]."""
    out = []
    rec = ev[key]
    week = pd.Timestamp(key[1])
    for e in rec["증거"]:
        if e["src"] == "실적 이력":
            lab, why = earnings_label(e["eps_estimate"], e["eps_actual"], e["close_pct"])
            eps = "" if pd.isna(e["eps_actual"]) else f": EPS 실제 {e['eps_actual']:g} vs 예상 {e['eps_estimate']:g}"
            out.append((0, dict(분류="실적·매출 전망", 요약=f"분기 실적 발표({e['date']} {e['timing']}){eps}", 감성=lab,
                                근거=f"실적일 {e['date']} {why}", 날짜=e["date"], 출처="실적 이력(earnings_results)",
                                링크=f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&type=8-K&dateb=&owner=include&count=40&CIK={key[0]}",
                                earn=True)))
        elif e["src"] == "SEC EDGAR":
            c = sec_cause(e)
            if c:
                c.update(날짜=e["date"], 출처=f"SEC EDGAR {e['form']}", 링크=e["url"])
                if key in SEC_OVERRIDES:
                    c["분류"], c["감성"] = SEC_OVERRIDES[key]
                    c["근거"] = c["근거"] or c["요약"][:60]
                out.append((c.pop("pri"), c))
    keep = keep_table().get((key[0], key[1]))
    for src, store, base in (("GDELT", gd, 8), ("Google News", gn, 9)):
        for e in store.get(key, {}).get("증거", []):
            hc = headline_cause(e["head"])
            if hc and keep:      # 규칙을 통과하고 사람이 고른 (종목, 주)만
                out.append((base, dict(분류=keep[0], 요약=f"{e['head']}", 감성=keep[1], 근거=f"헤드라인: {e['head'][:50]}", 날짜=e["date"],
                                       출처=f"{src} · {e.get('domain', '')}", 링크=e["url"])))
    return sorted(out, key=lambda x: x[0])


def pick_cause(cands, week):
    """가장 우선인 후보. 같은 우선순위면 주 안 날짜를 먼저."""
    if not cands:
        return None, []
    best = min(cands, key=lambda x: (x[0], not (week <= pd.Timestamp(x[1]["날짜"]) <= week + pd.Timedelta(days=6))))
    rest = [c for c in cands if c is not best]
    return best[1], rest


def confidence(c, week):
    d = pd.Timestamp(c["날짜"])
    inweek = week <= d <= week + pd.Timedelta(days=6)
    official = c["출처"].startswith(("SEC", "실적"))
    return ("높음" if official else "중간") if inweek else ("중간" if official else "낮음")


def build(dry=False):
    cls = pd.read_csv(CLASS_FILE, encoding="utf-8-sig")
    sent = pd.read_csv(SENT_FILE, encoding="utf-8-sig")
    er = pd.read_csv(DATA / "earnings_results.csv")
    ev, gd, gn = (load_jsonl(p) for p in (fmn.EVIDENCE, fmn.GDELT_FILE, fmn.GNEWS_FILE))
    new_sent, found, nonews = [], 0, 0
    for i, r in cls[cls["분류"] == "미확인"].iterrows():
        key = (r["종목"], r[WEEK_COL])
        if key not in ev:
            continue
        week = pd.Timestamp(key[1])
        cands = candidates(key, ev, gd, gn)
        cause, rest = pick_cause(cands, week)
        win = ev[key]["창"]
        if cause is None:
            nonews += 1
            n_skip = sum(1 for e in ev[key]["증거"] if e["src"] == "SEC EDGAR")
            gsrc = ["GDELT"] * (key in gd) + ["Google News"] * (key in gn)
            cls.loc[i, ["분류", "뉴스 성격/요약", "출처(날짜)", "링크", "확신도", "검색상태"]] = [
                NO_NEWS,
                f"[{NO_NEWS}] {win[0]}~{win[1]} 창에서 실적일 이력·SEC EDGAR(8-K/공모/13D)"
                + (f"·{'/'.join(gsrc)} 헤드라인" if gsrc else "") + "을 확인했으나 원인이 될 뉴스 없음"
                + (f" (비특이 공시 {n_skip}건 제외: 투자자 발표자료·주총·정관·보상·이사 선임 등)" if n_skip else ""),
                np.nan, np.nan, "없음", NOT_FOUND]
            new_sent.append(None)
            continue
        found += 1
        extra = f" (같은 창의 다른 공시·보도 {len(rest)}건)" if rest else ""
        cls.loc[i, ["분류", "뉴스 성격/요약", "출처(날짜)", "링크", "확신도", "검색상태"]] = [
            cause["분류"], cause["요약"] + extra, f"{cause['출처']}({cause['날짜']})", cause["링크"], confidence(cause, week), np.nan]
        kind = np.nan
        lab = cause["감성"] or "중립"
        if lab == "중립":
            kind = ("실적(서프라이즈 작음·혼재)" if cause.get("earn") else "실적(방향 미상)" if cause["분류"] == "실적·매출 전망" and cause.get("출처", "").startswith("SEC") else "기타 중립")
        new_sent.append(dict(종목=key[0], 주=key[1], 분류=cause["분류"], 감성=lab, 중립유형=kind, **{"근거 한 줄": cause["근거"] or cause["요약"][:60],
                                                                                        "확신도": confidence(cause, week)}))
    add = pd.DataFrame([x for x in new_sent if x])
    print(f"원인 찾음 {found} / 뉴스 없음 {nonews}")
    if dry:
        return cls, add
    sent = pd.concat([sent, add], ignore_index=True)
    ch = relabel_earnings(sent, er)
    print("기존 실적 중립 재라벨:", ch)
    cls.to_csv(CLASS_FILE, index=False, encoding="utf-8-sig")
    sent.to_csv(SENT_FILE, index=False, encoding="utf-8-sig")
    return cls, add


def write_fill_doc():
    """docs/NEWS_FILL.md: 이번 조사의 방법·출처·결과 (분류 CSV 와 증거 파일에서 숫자를 읽어 쓴다)."""
    cls = pd.read_csv(CLASS_FILE, encoding="utf-8-sig")
    sent = pd.read_csv(SENT_FILE, encoding="utf-8-sig")
    ev, gd, gn = (load_jsonl(p) for p in (fmn.EVIDENCE, fmn.GDELT_FILE, fmn.GNEWS_FILE))
    keys = pd.DataFrame(list(ev), columns=["종목", WEEK_COL])
    t = keys.merge(cls, on=["종목", WEEK_COL], how="left")
    none = int((t["분류"] == NO_NEWS).sum())
    left = int((t["분류"] == "미확인").sum())
    found = t[~t["분류"].isin([NO_NEWS, "미확인"])]
    src = found["출처(날짜)"].str.extract(r"^(.*?)\(")[0].str.replace(r" · .*", "", regex=True).str.replace(r"SEC EDGAR .*", "SEC EDGAR", regex=True)
    src_tab = src.value_counts().rename_axis("출처").reset_index(name="원인으로 채택한 주")
    cov = {"실적 이력(earnings_results.csv)": sum(any(e["src"] == "실적 이력" for e in r["증거"]) for r in ev.values()),
           "SEC EDGAR(8-K·424B·13D, 창 안에 공시가 있던 주)": sum(any(e["src"] == "SEC EDGAR" for e in r["증거"]) for r in ev.values()),
           "Google News RSS(제목에 회사명이 든 기사가 있던 주)": sum(bool(r["증거"]) for r in gn.values()),
           "GDELT(응답을 받은 주)": len(gd)}
    cov_tab = pd.DataFrame({"출처": list(cov), "주 수(515 중)": list(cov.values())})
    cat_tab = found["분류"].value_counts().rename_axis("분류").reset_index(name="건수")
    new_s = sent.merge(found[["종목", WEEK_COL]], left_on=["종목", "주"], right_on=["종목", WEEK_COL])
    sent_tab = new_s["감성"].value_counts().reindex(["긍정", "부정", "중립"]).fillna(0).astype(int)
    conf_tab = found["확신도"].value_counts().rename_axis("확신도").reset_index(name="건수")

    def md(df):
        cols = list(df.columns)
        return "\n".join(["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] +
                         ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)])

    text = f"""# 미확인 급증 주 515건 다시 조사 (NEWS_FILL)

> 수집은 `python fill_missing_news.py collect|gnews|gdelt`, 분류·라벨은 `python fill_news_build.py`. 분석은 `docs/NEWS_SENTIMENT_EFFECT.md`.

## 결과

`data/news_classification_v3_v4.csv`에서 분류가 `미확인`이던 515개 (종목, 주)를 다시 조사했다.

- **원인 뉴스를 찾은 것: {len(found)}건** (분류·요약·출처·링크·확신도를 기존 행과 같은 열에 채움)
- **조사했지만 뉴스 없음: {none}건** (`분류=조사했지만 뉴스 없음`, `검색상태=검색했으나 없음`, `확신도=없음`; 요약에 어떤 창·어떤 출처를 확인했는지 적음)
- 아직 `미확인`: {left}건

`미확인`은 "조사하지 않음"이고 `조사했지만 뉴스 없음`은 "조사했고 원인이 될 뉴스가 없음"이라 다른 값이다. 분석에서도 다른 그룹이다.

찾은 {len(found)}건의 분류:

{md(cat_tab)}

원인으로 채택한 출처:

{md(src_tab)}

확신도 (원 파일과 같은 뜻: 뉴스가 그 주에 일어났다는 확신. 공식 문서가 창 안에 있으면 높음, 직전 며칠이면 중간, 보도 헤드라인은 중간/낮음):

{md(conf_tab)}

새로 찾은 원인의 감성 라벨 (규칙은 NEWS_SENTIMENT_EFFECT.md 2절): 긍정 {sent_tab['긍정']}, 부정 {sent_tab['부정']}, 중립 {sent_tab['중립']}.

## 조사 방법

각 (종목, 주)에 대해 **창 = 급증 주 일요일 4일 전 ~ 토요일**을 정하고 아래를 확인했다.

1. **실적 이력** `data/earnings_results.csv`: 창 안에 실적일이 있으면 그 자체가 원인이다 (EPS 실제·예상 포함).
2. **SEC EDGAR** submissions API (`data.sec.gov`): 창 안의 8-K (항목 번호별), 424B/S-1 (공모), SC 13D. 8-K는 첨부 보도자료(EX-99) 첫머리와 본문 첫 항목을 읽었다. 현재 SEC 종목표에 없는 종목(상장폐지 등)은 SEC 조회가 안 된다.
3. **Google News RSS** (`news.google.com/rss/search`, `"회사명" after:… before:…`): 창 안의 헤드라인. 제목에 회사명이 있는 것만 받았다.
4. **GDELT DOC 2.0**: 같은 방식으로 시도했지만 요청 제한(HTTP 429)이 계속돼 {len(gd)}개 주만 응답을 받았다. 사실상 쓰지 못했다.

예의·재개: SEC는 초당 5건 이하(한도 10건), Google News 3초에 1건, GDELT 12초에 1건 + 429 후 3분 대기. 요청 헤더 User-Agent는 일반 연락처. 모든 응답은 `data/_cache_fill_news/`에 캐시된다 (git에는 올리지 않음). 수집 결과는 `data/news_fill_evidence.jsonl`(SEC·실적), `news_fill_gnews.jsonl`, `news_fill_gdelt.jsonl`에 남아 있어 같은 판단을 다시 따라갈 수 있다. 명령은 이미 끝난 (종목, 주)를 건너뛰므로 중간에 멈춰도 다시 돌리면 이어진다.

각 출처가 응답한 주 수:

{md(cov_tab)}

## 무엇을 원인으로 쳤나

- **원인으로 침**: 실적 발표(이력 또는 8-K Item 2.02), 인수·합병·분사·매각·완료, 주식 공모, C레벨·사장·의장 인사, 배당 선언, 소송·사고 공시, 13D 신규 신고, 회사 보도자료성 소식(제품·계약·투자·제휴)과 증권사 의견·공매도 보고서·소송 같은 매체 보도.
- **원인으로 안 침** (이것만 있으면 `조사했지만 뉴스 없음`): 투자자 발표자료·컨퍼런스 일정 8-K, 주총 결과, 정관 개정, 보상·인센티브 계획, 이사 선임·사임, 부사장급 인사, **대출·사채 계약과 채권 공모**(일상적 재무 공시), 13D 수정본, 기관 보유 지분 기사, 시세·밸류에이션 해설(가격을 설명하는 글은 원인이 아님), 부고·지역 소식·광고·행사.
- **Google News 헤드라인은 사람이 읽고 골랐다.** 이름이 같은 다른 대상(F5 카메라·음향, Cabot 학교·부고, Saia 감독, Trex 원장 테이프 등)이 많이 섞여서 키워드 규칙만으로는 믿을 수 없었다. 고른 목록은 `fill_news_build.KEEP_HEADLINES`에 있다.

## 한계

- 기준이 엄격하다. 기존 `미확인` 행을 만든 이전 조사도 같은 종류의 출처를 봤기 때문에 대부분 같은 결론이 나왔다 ({none}/515건이 뉴스 없음). 기존 분류 행은 컨퍼런스 일정·소규모 제휴도 원인으로 썼는데, 이번에는 투자자 발표자료와 재무 계약은 뺐다.  즉 이번 기준은 기존 행보다 엄격해서 같은 기준을 기존 행에 적용하면 일부는 빠질 것이다.
- Google News RSS는 검색어에 맞는 일부(보통 최대 수십 건)만 돌려준다. 유료 뉴스(Bloomberg·WSJ 본문), 소셜 미디어, 업종 매체는 못 봤다.
- SEC 공시는 접수일 기준이다. 장 마감 후(오후 4시 이후) 접수된 공시의 가격 반응은 다음 거래일이다.
- 헤드라인으로 찾은 원인은 날짜가 창 안이라는 것만 확인했고, 그 기사가 검색 급증을 일으켰는지는 알 수 없다 (인과가 아니라 동시 발생).
"""
    (Path(__file__).parent / "docs" / "NEWS_FILL.md").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    import sys
    build(dry="--dry" in sys.argv)
    if "--dry" not in sys.argv:
        write_fill_doc()
