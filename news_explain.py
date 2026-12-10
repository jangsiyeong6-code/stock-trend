"""Rule-based Korean explanation next to the up/down probability (no AI/LLM calls, no extra network at search time).

Three parts:
  1. 이번 주 뉴스      earnings (live earnings data) > SEC 8-K items > recent headlines classified by keyword rules
  2. 과거 비슷한 일    stored classified spike weeks (data/news_classification*.csv + news_sentiment) with the same
                       category (and tone where known): same ticker first, then same sector+size, then same sector
  3. 지금 상황과의 관계 template sentences comparing now with those cases (past patterns, never predictions)

Categories, tone and the earnings tone rule are the ones used for the stored data (fill_news_build, docs/NEWS_FILL.md).
"""

from dataclasses import dataclass, field
from datetime import timedelta
from functools import lru_cache
import re

import numpy as np
import pandas as pd

import analysis
import equity_history
import fill_news_build as fnb
from equity_search import LEGAL_SUFFIX, company_key

DATA = analysis.DATA_DIR
CLASSIFICATION = DATA / "news_classification_v3_v4.csv"
SENTIMENT = DATA / "news_sentiment_v3_v4.csv"
OLD_CLASSIFICATIONS = (DATA / "news_classification.csv", DATA / "news_classification_new.csv")
WEEK_COL = "급증한 주(일요일 시작)"
NO_NEWS = {"조사했지만 뉴스 없음", "미확인"}
NO_NEWS_TEXT = "뚜렷한 뉴스 없음"
EARNINGS_CATEGORY = "실적·매출 전망"
RECENT_DAYS = 7
SMALL_SAMPLE = 5            # fewer matching cases than this -> "표본 적음 (참고용)"
MAX_EXAMPLES = 3
MAX_EVENTS = 2
SNIPPET = 70
OLD_TONES = {"호재": "긍정", "악재": "부정", "혼재": "중립"}
EARNINGS_TEXT = re.compile(r"실적|EPS|분기|매출|earnings|results", re.I)
EARNINGS_WORDS = {"긍정": "실적 상회", "부정": "실적 하회", "중립": "실적 예상 부근·혼재"}

# 8-K item number -> (plain Korean, category, tone or None when the item alone does not say). TOPICS narrows the
# stored-case match for items whose category is broad. Items not listed
# (7.01 공정공시, 8.01 기타, 9.01 첨부, 5.03·5.07 정관·주총 ...) are routine and are not treated as news.
SEC_ITEMS = {
    "2.02": ("실적 발표·가이던스", EARNINGS_CATEGORY, None),
    "1.01": ("중요 계약 체결(인수합병 등)", "계약·투자 확대", None),
    "2.01": ("인수·매각 완료", "계약·투자 확대", "중립"),
    "5.01": ("지배구조 변경", "계약·투자 확대", None),
    "1.02": ("중요 계약 종료", "계약·투자 확대", None),
    "5.02": ("경영진·이사 변경", "기타", "중립"),
    "3.02": ("주식 추가 발행(증자)", "기타", None),
    "2.05": ("구조조정·감원", "기타", None),
    "2.06": ("자산 손상", "기타", "부정"),
    "4.01": ("감사인 변경", "기타", None),
    "3.01": ("상장 유지 요건 통보", "소송·규제·사고", "부정"),
    "4.02": ("재무제표 재작성", "소송·규제·사고", "부정"),
    "1.03": ("파산·회생 절차", "소송·규제·사고", "부정"),
}
TOPICS = {"5.02": r"경영진|CEO|CFO|COO|사임|선임|임명|인사", "3.02": r"공모|증자|주식 발행|ATM|offering",
          "2.01": r"인수|합병|분사|매각|M&A", "2.06": r"손상|상각", "4.02": r"재작성|회계"}
SEC_PRIORITY = list(SEC_ITEMS)       # dict order = importance


@dataclass(frozen=True)
class Event:
    kind: str                # 실적 | 공시 | 보도
    category: str
    tone: str | None         # 긍정|부정|중립, None = the source alone does not say
    text: str                # one Korean line shown to the user
    day: str = ""
    url: str = ""
    name: str = ""           # plain Korean name of an SEC item, e.g. 경영진·이사 변경
    topic: str = ""          # regex on the stored summary that narrows a broad category (e.g. 기타) to this kind of news
    title: str = ""          # original (English) headline, shown only in the expander
    source: str = ""

    @property
    def label(self):
        if self.kind == "실적" and self.tone in EARNINGS_WORDS:
            return EARNINGS_WORDS[self.tone]
        if self.name:
            return f"{self.name} 공시" + (f"({self.tone})" if self.tone in ("긍정", "부정") else "")
        return f"{self.category} 뉴스" + (f"({self.tone})" if self.tone else "")


def week_start(day):
    return pd.Timestamp(day).tz_localize(None).normalize().to_period("W-SAT").start_time


def clip(text, n=SNIPPET):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1].rstrip() + "…"


# ---------------------------------------------------------------- 1. 이번 주 뉴스
def earnings_event(earnings, today):
    """Latest reported quarter if it came out this week or last week; beat/miss by the stored-data tone rule."""
    event = (earnings or {}).get("latest")
    if not event:
        return None
    day = pd.Timestamp(event["report_date"])
    if day < week_start(today) - pd.Timedelta(days=7) or day > pd.Timestamp(today).tz_localize(None).normalize():
        return None
    est, act, close = event.get("eps_estimate"), event.get("eps_actual"), event.get("close_pct")
    tone, why = fnb.earnings_label(est, act, close)
    if pd.isna(est) or pd.isna(act):
        return Event("실적", EARNINGS_CATEGORY, None, f"{day:%m-%d} 실적 발표 (EPS 예상·실제 값을 찾지 못함)", f"{day:%Y-%m-%d}")
    diff = float(act) - float(est)
    surprise = event.get("surprise_pct")
    if surprise is None or pd.isna(surprise):
        surprise = diff / abs(float(est)) * 100 if float(est) else float(np.sign(diff)) * 100
    better = diff > 0
    good_bad = "좋음" if better else "나쁨"
    if tone == "중립" and "혼재" in why:
        verdict = (f"예상보다 {good_bad}(EPS 예상 대비 {surprise:+.1f}%)이지만 주가는 반대로 움직여 평가가 엇갈림")
    elif tone == "중립":
        verdict = f"예상과 비슷함, EPS 예상 대비 {surprise:+.1f}%"
    else:
        verdict = f"예상보다 {good_bad}, EPS 예상 대비 {surprise:+.1f}%"
    text = f"{day:%m-%d} 실적 발표: {verdict}"
    return Event("실적", EARNINGS_CATEGORY, tone, text, f"{day:%Y-%m-%d}")


def filing_events(filings, now):
    """Recent SEC 8-K filings -> one event per filing, described by its most important item (plain Korean)."""
    found = []
    for item in filings or []:
        parts = item.title.split(" · ")
        if len(parts) < 3 or parts[1] != "8-K" or item.accepted is None or item.accepted < now - timedelta(days=RECENT_DAYS):
            continue
        codes = [c.strip() for c in parts[2].split(",")]
        known = [c for c in SEC_PRIORITY if c in codes]
        if not known:
            continue
        name, category, tone = SEC_ITEMS[known[0]]
        day = item.accepted.date().isoformat()
        found.append(Event("공시", category, tone, f"{day[5:]} {name} 공시", day, item.url, name, TOPICS.get(known[0], "")))
    return found


# Headline rules, most specific first: (pattern, category, tone | "auto", Korean one-line summary, stored-summary topic).
# "auto" = tone from the shared POS/NEG words. The summary is what the user reads instead of the English title.
OTHER = "기타"
RULES = [
    (r"\bfda\b.{0,60}(reject|complete response|clinical hold|delay)|clinical hold|complete response letter",
     "신제품·기술 발표", "부정", "FDA 승인 보류·거절 소식", ""),
    (r"\bfda\b.{0,60}approv|approv\w*.{0,40}\bfda\b|fda (clears?|grants?|nod)", "신제품·기술 발표", "긍정", "FDA 승인 소식", ""),
    (r"\bfda\b|clinical|phase (1|2|3|i{1,3})\b|\btrials?\b", "신제품·기술 발표", None, "임상시험·FDA 관련 뉴스", ""),
    (r"(raise[sd]?|boost\w*|lift\w*|hike[sd]?|increase[sd]?)\b.{0,25}(guidance|outlook|forecast)", EARNINGS_CATEGORY, "긍정",
     "회사가 실적 전망을 높임", ""),
    (r"(cut[s]?|lower\w*|slash\w*|trim\w*|reduce[sd]?)\b.{0,25}(guidance|outlook|forecast)|profit warning|"
     r"warns?\b.{0,25}(revenue|profit|earnings|sales|demand)", EARNINGS_CATEGORY, "부정", "회사가 실적 전망을 낮춤", ""),
    (r"\bupgrad(e|es|ed)\b", EARNINGS_CATEGORY, "긍정", "애널리스트 투자의견 상향", ""),
    (r"\bdowngrad(e|es|ed)\b", EARNINGS_CATEGORY, "부정", "애널리스트 투자의견 하향", ""),
    (r"(raise[sd]?|boost\w*|lift\w*|hike[sd]?|increase[sd]?)\b.{0,40}\btargets?\b|price target (raised|increased|boosted|hiked)",
     EARNINGS_CATEGORY, "긍정", "애널리스트 목표가 상향", ""),
    (r"(cut[s]?|lower\w*|slash\w*|trim\w*|reduce[sd]?)\b.{0,40}\btargets?\b|price target (cut|lowered|slashed|reduced)",
     EARNINGS_CATEGORY, "부정", "애널리스트 목표가 하향", ""),
    (r"(beat[s]?|top[s]?|topped|surpass\w*|exceed\w*)\b.{0,40}(estimate|expectation|forecast|consensus|view)s?|"
     r"(earnings|eps|revenue|sales|profit)\b.{0,20}\b(beat[s]?|top[s]?|topped|surpass\w*|exceed\w*)",
     EARNINGS_CATEGORY, "긍정", "실적 발표: 예상보다 좋음", ""),
    (r"(miss(es|ed)?|falls? short of|short of|below|lags?|trails?)\b.{0,40}(estimate|expectation|forecast|consensus|view)s?|"
     r"(earnings|eps|revenue|sales|profit)\b.{0,20}\b(miss\w*|fall\w* short)",
     EARNINGS_CATEGORY, "부정", "실적 발표: 예상보다 나쁨", ""),
    (r"public offering|stock offering|share offering|secondary offering|prices? .{0,40}offering|at-the-market|convertible (senior )?notes|dilut",
     OTHER, "부정", "주식·채권 추가 발행 소식(기존 주주 지분이 줄 수 있음)", r"공모|증자|주식 발행|ATM|offering"),
    (r"buybacks?|repurchase", OTHER, "긍정", "자사주 매입 발표", r"자사주|매입|buyback|repurchase"),
    (r"dividend.{0,30}(cut|suspend|eliminat|slash)|(cut|suspend|eliminat|slash)\w*.{0,20}dividend", OTHER, "부정", "배당 축소·중단 소식",
     r"배당|dividend"),
    (r"(rais\w+|hik\w+|increas\w+|boost\w*|initiat\w+).{0,25}dividend|dividend.{0,20}(increase|hike|raise)", OTHER, "긍정",
     "배당 인상 소식", r"배당|dividend"),
    (r"dividend", OTHER, None, "배당 관련 발표", r"배당|dividend"),
    (r"layoffs?|lays? off|job cuts|cuts? \d[\d,]* (jobs|positions|roles)|restructuring|workforce reduction", OTHER, "부정",
     "구조조정·감원 소식", r"구조조정|감원|layoff|restructur"),
    (r"\b(ceo|cfo|coo|cto|chief \w+ officer|president|chair(man|woman|person)?)\b.{0,50}"
     r"(resign|step\w* down|retire|appoint|named|names|succe|depart|hire|promot|replace)|"
     r"(appoint\w*|names?|named|hires?|taps?)\b.{0,40}\b(ceo|cfo|coo|cto|chief \w+ officer)|steps? down|resigns?",
     OTHER, None, "경영진 변경 소식", TOPICS["5.02"]),
    (r"lawsuits?|sued|\bsues?\b|class[- ]action|litigation|\bcourt\b|verdict|settle\w*|\bjury\b|patent (case|suit|infring\w+)",
     "소송·규제·사고", "auto", "소송·재판 관련 뉴스", ""),
    (r"probe|investigat\w+|antitrust|subpoena|sanction\w*|\bfined?\b|regulat\w+|\bbans?\b|\bbanned\b|"
     r"export (curb|control|restriction)s?|tariffs?|\bftc\b|\bdoj\b", "소송·규제·사고", "auto", "규제·조사 관련 뉴스", ""),
    (r"bankrupt\w*|delist\w*|going concern", "소송·규제·사고", "부정", "파산·상장폐지 위험 뉴스", ""),
    (r"recall|explosion|\bfire\b|crash|outage|hack\w*|breach|cyber\w*", "소송·규제·사고", "부정", "사고·보안 문제 뉴스", ""),
    (r"acqui\w+|merger|\bmerges?\b|merging|takeover|buyout|spin-?off|divest\w*|sells? (its )?\w+ (unit|business|division)",
     "계약·투자 확대", "auto", "인수합병 관련 뉴스", r"인수|합병|분사|매각|M&A"),
    (r"partner\w*|collaborat\w*|alliance|agreements?|contracts?|\bdeals?\b|awarded?|\bwins?\b|supply|selected by|teams? up",
     "계약·투자 확대", "auto", "제휴·계약 관련 뉴스", ""),
    (r"invests? (\$|in )|investments? (in|of)|\bexpan(d|ds|ded|sion)\b|stake in|new (plant|factory|facility)", "계약·투자 확대", "auto", "투자·사업 확대 뉴스", ""),
    (r"launch\w*|unveil\w*|introduc\w+|debut\w*|rolls? out|new product|announces new|releases?|patent\w*", "신제품·기술 발표", "auto",
     "신제품·신기술 발표", ""),
    (r"earnings|results|quarterly|\bq[1-4]\b|fiscal (first|second|third|fourth)|revenue|profit", EARNINGS_CATEGORY, "auto", "실적 관련 뉴스", ""),
    (r"analyst|ratings?\b|initiat\w+ coverage", EARNINGS_CATEGORY, "auto", "애널리스트 평가 뉴스", ""),
]
RULES = [(re.compile(p, re.I), *rest) for p, *rest in RULES]
# Price-move chatter and roundups say nothing about a cause, so they are not news for this explanation.
NOISE_TITLE = re.compile(r"stock (trades?|moves?|slides?|climbs?|rises?|falls?|drops?|jumps?|surges?)|trades? (lower|higher)|\bsellers?\b|"
                         r"\bbuyers?\b|why .{0,40}(stock|shares)|here'?s why|what to know|should you|price prediction|"
                         r"stocks? to (buy|watch|sell)|best stocks|top stocks|\bvs\.? ", re.I)
# Market-wide stories that only mention the company in passing.
MARKET_WIDE = re.compile(r"stock market|dow jones|\bdow\b|s&p ?500|nasdaq (composite|100)|wall street|\bfutures\b|magnificent (7|seven)|"
                         r"market (rally|selloff|sell-off)|\bcpi\b|\binflation\b|fed (rate|meeting|cut|hike)|rate (cut|hike)s?|"
                         r"jobs report|treasury yields?|\bsector\b", re.I)
EPS_PCT = re.compile(r"\b(?:eps|earnings per share)\b[^.,;%]{0,30}?(\d+(?:\.\d+)?)\s?%", re.I)
EPS_USD = re.compile(r"\b(?:eps|earnings per share)\b[^.,;%$]{0,20}?\$\s?(-?\d+(?:\.\d+)?)", re.I)
DOWN_WORDS = re.compile(r"\b(down|fall|falls|fell|drop|drops|dropped|declin\w*|slump\w*|lower|decrease\w*)\b", re.I)
GENERIC_FIRST = {"american", "united", "first", "general", "global", "national", "advanced", "super", "north", "south", "western", "eastern",
                 "international", "southern", "great", "pacific", "atlantic", "capital", "digital", "energy", "health", "bank", "trust",
                 "power", "community", "premier", "applied", "standard", "allied", "core", "texas", "new", "real", "blue", "green",
                 "star", "life", "home", "water", "gold", "silver", "universal", "federal", "regional", "public", "central"}
ALIASES = {"GOOGL": ("google", "youtube"), "GOOG": ("google", "youtube"), "META": ("facebook", "instagram"),
           "AMZN": ("amazon",), "BRK-B": ("berkshire hathaway",), "BRK-A": ("berkshire hathaway",), "V": ("visa",), "MA": ("mastercard",)}
LEAD_CHARS = 30


class Mentions:
    """Does a headline clearly name this company (full or short name, or a 3+ letter ticker)? Market-wide stories do not count."""

    def __init__(self, issuer, symbol):
        full = LEGAL_SUFFIX.sub("", company_key(issuer or ""))
        names = [full] if full else []
        first = full.split()[0] if full else ""
        if len(full.split()) > 1 and len(first) >= 4 and first not in GENERIC_FIRST:
            names.append(first)                     # "Nvidia", "Palantir", "Alphabet" ...
        names += ALIASES.get((symbol or "").upper(), ())
        self.names = [re.compile(r"(?<!\w)" + r"\W+".join(map(re.escape, n.split())) + r"(?!\w)", re.I) for n in dict.fromkeys(names)]
        self.ticker = re.compile(rf"(?<!\w){re.escape(symbol)}(?!\w)") if symbol and len(symbol) >= 3 else None

    def position(self, title):
        spots = [m.start() for r in (*self.names, *([self.ticker] if self.ticker else [])) if (m := r.search(title))]
        return min(spots) if spots else None

    def __call__(self, title):
        return self.position(title) is not None and not MARKET_WIDE.search(title)

    def lead(self, title):
        """Company named near the start of the headline = the story is about it, not just a passing mention."""
        at = self.position(title)
        return at is not None and at <= LEAD_CHARS


def mentions(issuer, symbol):
    return Mentions(issuer, symbol)


def eps_note(title):
    m = EPS_PCT.search(title)
    if m:
        sign = "-" if DOWN_WORDS.search(title[:m.end()]) else "+"
        return f", EPS {sign}{float(m.group(1)):g}%"
    m = EPS_USD.search(title)
    return f", EPS {float(m.group(1)):g}달러" if m else ""


def describe_headline(title):
    """(category, tone, Korean one-line summary, topic) for a headline, or None when it is noise or matches no rule."""
    if fnb.JUNK_TITLE.search(title) or NOISE_TITLE.search(title):
        return None
    for pattern, category, tone, summary, topic in RULES:
        if pattern.search(title):
            if tone == "auto":
                pos, neg = bool(fnb.POS.search(title)), bool(fnb.NEG.search(title))
                tone = "긍정" if pos and not neg else "부정" if neg and not pos else None
            if category == EARNINGS_CATEGORY and summary.startswith("실적"):
                summary += eps_note(title)
            return category, tone, summary, topic
    return None


def classify_headline(title):
    """(category, tone) from the keyword rules; None when it is junk or nothing matches."""
    found = describe_headline(title)
    return None if found is None else found[:2]


def headline_summary(title, summary):
    """Korean headlines are shown as they are; English ones as the rule-built Korean summary."""
    return clip(title, 90) if re.search(r"[가-힣]", title) else summary


def headline_events(items, now, keep=None, rank=None):
    """Dated headlines of the last week that match a category rule (and `keep`, if given); company-specific first, then
    newest; one per category."""
    dated = sorted((i for i in items or [] if i.published and now - timedelta(days=RECENT_DAYS) <= i.published <= now
                    and (keep is None or keep(i.title))),
                   key=lambda i: i.published, reverse=True)
    if rank is not None:
        dated.sort(key=lambda i: rank(i))        # stable: newest stays first inside each rank
    out, seen = [], set()
    for item in dated:
        found = describe_headline(item.title)
        if found is None or found[0] in seen:
            continue
        category, tone, summary, topic = found
        seen.add(category)
        day = item.published.date().isoformat()
        out.append(Event("보도", category, tone, f"{day[5:]} {headline_summary(item.title, summary)}", day, item.url,
                         topic=topic, title=" ".join(item.title.split()), source=item.source))
    return out


def current_events(history, official, articles, filings, now, extra=(), keep=None):
    """Events for this week, most informative first: earnings, SEC filings, then headlines (`extra` = fallback headlines)."""
    events = []
    earn = earnings_event((history or {}).get("earnings"), now.date())
    if earn:
        events.append(earn)
    events += [e for e in filing_events(filings, now) if not (earn and e.category == EARNINGS_CATEGORY)]
    if len(events) < MAX_EVENTS:
        # The issuer's own feed is about the company by definition; other headlines must clearly name it.
        own = {id(i) for i in official}
        lead = getattr(keep, "lead", None)
        pool = [*official, *[i for i in (*articles, *extra) if keep is None or keep(i.title)]]
        rank = lambda i: 0 if id(i) in own or lead is None or lead(i.title) else 1
        events += headline_events(pool, now, rank=rank)
    return events[:MAX_EVENTS]


# ---------------------------------------------------------------- 2. stored past classified weeks
def _signature(*paths):
    return tuple((str(p), p.stat().st_mtime_ns if p.exists() else 0) for p in paths)


@lru_cache(maxsize=2)
def _load_labeled(signature):
    rows = []
    if CLASSIFICATION.exists():
        cls = pd.read_csv(CLASSIFICATION, encoding="utf-8-sig")
        cls = cls[~cls["분류"].isin(NO_NEWS)]
        if SENTIMENT.exists():
            sent = pd.read_csv(SENTIMENT, encoding="utf-8-sig").drop_duplicates(["종목", "주"])
            cls = cls.merge(sent[["종목", "주", "감성", "근거 한 줄"]], left_on=["종목", WEEK_COL], right_on=["종목", "주"], how="left")
        else:
            cls = cls.assign(감성=np.nan, **{"근거 한 줄": ""})
        text = next(c for c in cls.columns if "요약" in c)
        rows = list(zip(cls["종목"], cls[WEEK_COL], cls["분류"], cls["감성"], cls[text].astype(str), cls["근거 한 줄"].fillna("").astype(str)))
    seen = {(s, w) for s, w, *_ in rows}
    for path in OLD_CLASSIFICATIONS:
        if not path.exists():
            continue
        old = pd.read_csv(path, encoding="utf-8-sig")
        text = next(c for c in old.columns if "요약" in c)
        for _, r in old.iterrows():
            key = (r["종목"], r[WEEK_COL])
            if key in seen or r["분류"] in NO_NEWS:
                continue
            seen.add(key)
            rows.append((r["종목"], r[WEEK_COL], r["분류"], OLD_TONES.get(r.get("뉴스 성격"), np.nan), str(r[text]), ""))
    frame = pd.DataFrame(rows, columns=["symbol", "week", "category", "tone", "summary", "why"])
    frame["week"] = pd.to_datetime(frame["week"])
    return frame


def load_labeled():
    """Classified past spike weeks with a found cause: symbol, week (Sunday), category, tone (NaN = unlabelled), summary."""
    return _load_labeled(_signature(CLASSIFICATION, SENTIMENT, *OLD_CLASSIFICATIONS))


def weekly_close(bars):
    """Stored weekly bars (indexed by last session) -> close by Sunday week start."""
    return bars["close"].groupby(bars.index.to_period("W-SAT").start_time).last()


def close_series(symbol, history, weekly):
    prices = (history or {}).get("prices")
    if prices is not None and symbol in prices["Close"].columns and prices["Close"][symbol].dropna().size:
        return analysis.weekly_stats(prices, symbol)["close"]
    return weekly_close(weekly[symbol]) if symbol in weekly else None


def attach_outcomes(rows, history, weekly, as_of):
    """Add that week's move and the next week's result vs SPY (same definitions as the probability) to each row.

    Rows whose next week has not finished at `as_of` or with no prices are dropped."""
    spy = close_series(analysis.MARKET, history, {})
    if spy is None or rows.empty:
        return rows.iloc[0:0].assign(move=[], next_excess=[])
    as_of = equity_history.utc(as_of).tz_localize(None)
    out = []
    for symbol, group in rows.groupby("symbol"):
        close = close_series(symbol, history, weekly)
        if close is None:
            continue
        index = pd.date_range(min(close.index.min(), spy.index.min()), max(close.index.max(), spy.index.max()), freq="7D")
        c, s = close.reindex(index), spy.reindex(index)
        ret, spy_ret = c.pct_change(), s.pct_change()
        nxt, spy_nxt = ret.shift(-1), spy_ret.shift(-1)
        done = pd.Series(index + pd.Timedelta(days=13) <= as_of, index=index)   # next week's Saturday has passed
        excess = (nxt - spy_nxt).where(done)
        part = group.assign(move=ret.reindex(group["week"]).to_numpy(), next_excess=excess.reindex(group["week"]).to_numpy())
        out.append(part.dropna(subset=["move", "next_excess"]))
    return pd.concat(out) if out else rows.iloc[0:0].assign(move=[], next_excess=[])


def tier_of(symbol, own, profile, profiles):
    if symbol == own:
        return 1
    peer = profiles.get(symbol)
    if profile is None or peer is None or not profile.sector or peer.sector != profile.sector:
        return None
    return 2 if peer.size == profile.size else 3


def match_past(event, symbol, history, labeled, profiles, weekly, as_of):
    """Past classified weeks with the same category (and tone when the event has one), with outcomes and a tier."""
    if event is None or labeled is None or labeled.empty:
        return pd.DataFrame()
    rows = labeled[labeled["category"] == event.category]
    if event.tone:
        rows = rows[rows["tone"] == event.tone]
    if event.kind == "실적":
        rows = rows[(rows["summary"] + rows["why"]).str.contains(EARNINGS_TEXT)]
    elif event.topic:
        rows = rows[(rows["summary"] + rows["why"]).str.contains(event.topic, case=False, regex=True)]
    if history and history.get("current_week") is not None:
        rows = rows[~((rows["symbol"] == symbol) & (rows["week"] >= history["current_week"]))]
    profile = history.get("profile") if history else None
    rows = rows.assign(tier=[tier_of(s, symbol, profile, profiles) for s in rows["symbol"]]).dropna(subset=["tier"])
    if rows.empty:
        return rows
    rows = attach_outcomes(rows, history, weekly, as_of)
    return rows.assign(tier=rows["tier"].astype(int)).sort_values(["tier", "week"], ascending=[True, False])


def cause_cases(history, labeled):
    """The probability's own similar-move cases whose week has a classified cause."""
    if not history or labeled is None or labeled.empty or not history.get("cases"):
        return pd.DataFrame()
    cases = pd.DataFrame([{"symbol": c["symbol"], "week": pd.Timestamp(c["week"]), "tier": c["tier"], "move": c["move"],
                           "next_excess": c["next_excess"]} for c in history["cases"]])
    return cases.merge(labeled, on=["symbol", "week"], how="inner")


# ---------------------------------------------------------------- 3. wording
SCOPES = {1: "이 종목", 2: "같은 업종·비슷한 규모 종목", 3: "같은 업종·다른 규모 종목"}
MARKET_FIRST = "시장(SPY)"       # spelled out once; every later sentence says just "시장"
MAX_ROWS = 5
TABLE_COLUMNS = ["날짜", "종목", "무슨 일", "그 주 움직임", "다음 주 (시장 대비)"]
LEAN_MARGIN = 0.4                # weak share <= 0.4 leaned up, >= 0.6 leaned down, otherwise mixed


def stats_line(label, scope, rows, market=MARKET_FIRST):
    n = len(rows)
    weak = int((rows["next_excess"] < 0).sum())
    line = f"{scope}에서 '{label}' 같은 일이 있던 주 {n}번 중 {weak}번은 다음 주에 {market}보다 약했습니다."
    return line + (" 사례가 적어 참고만 하세요." if n < SMALL_SAMPLE else "")


def lean_of(rows):
    """'up' | 'down' | 'mixed' from how often the next week beat the market in the past cases."""
    weak = float((rows["next_excess"] < 0).mean())
    return "up" if weak <= LEAN_MARGIN else "down" if weak >= 1 - LEAN_MARGIN else "mixed"


LEAN_TEXT = {"up": "시장보다 강한 쪽(오름)으로 기울었습니다", "down": "시장보다 약한 쪽(내림)으로 기울었습니다",
             "mixed": "오름과 내림이 비슷하게 섞였습니다"}


def odds_lean(odds):
    if not odds or abs(odds["up"] - odds["down"]) < 0.04:
        return None
    return "up" if odds["up"] > odds["down"] else "down"


def agreement_line(past, odds):
    main = odds_lean(odds)
    if not odds:
        return None
    if main is None:
        return "위의 상승·하락 확률은 거의 반반이라, 과거 사례는 참고 정도로만 보세요."
    word = {"up": "상승", "down": "하락"}
    if past == "mixed":
        return "과거 사례가 한쪽으로 기울지 않아 위의 확률을 뒷받침하지도 반박하지도 않습니다."
    if past == main:
        return f"이 방향은 위의 확률이 가리키는 쪽({word[main]})과 같습니다."
    return f"위의 확률은 {word[main]} 쪽인데 과거 사례는 반대 방향이라 서로 엇갈립니다."


def context_lines(signals, earnings, today):
    """Plain sentences from data the app already shows: this week's search spike and an earnings date within 2 weeks."""
    lines = []
    search = ((signals or {}).get("current") or {}).get("search")
    if search == "급증":
        lines.append("이번 주에는 검색량도 평소보다 크게 늘었습니다.")
    elif search == "급증 이어짐":
        lines.append("검색량이 크게 늘었던 상태가 지난주부터 이어지고 있습니다.")
    upcoming = (earnings or {}).get("next")
    if upcoming:
        try:
            days = (pd.Timestamp(upcoming).normalize() - pd.Timestamp(today).tz_localize(None).normalize()).days
        except (ValueError, TypeError):
            days = None
        if days is not None and 0 <= days <= 14:
            when = "오늘" if days == 0 else f"{days}일 뒤({pd.Timestamp(upcoming):%m-%d})"
            lines.append(f"{when} 실적 발표가 예정돼 있어, 그 전후로 주가가 크게 움직일 수 있습니다.")
    return lines


def relation_lines(rows, scope, odds=None, signals=None, earnings=None, today=None):
    """Plain sentences comparing now with `rows` (past cases of the same type). Past patterns, never predictions."""
    n = len(rows)
    if n == 0:
        return ["같은 종류의 과거 사례가 저장돼 있지 않아 과거와 견주지 못했습니다.", *context_lines(signals, earnings, today)]
    weak = int((rows["next_excess"] < 0).sum())
    past = lean_of(rows)
    first = f"{scope}의 비슷한 과거 {n}번 중 {weak}번은 다음 주에 시장보다 약했습니다. 과거 흐름은 {LEAN_TEXT[past]}."
    if n < SMALL_SAMPLE:
        first += f" 다만 사례가 {n}번뿐이라 우연일 수 있으니 참고만 하세요."
    return [first, *[x for x in (agreement_line(past, odds),) if x], *context_lines(signals, earnings, today)]


def korean_text(summary, category="", n=60):
    """Stored summaries are Korean, but some end in a copied English sentence and some are only an English headline."""
    text = re.sub(r"\s*\(Item [\d.]+\)|\s*\([\d.]+(,[\d.]+)*\)", "", " ".join(str(summary).split())).replace("8-K", "공시")
    head, _, tail = text.partition(": ")
    if tail and re.search(r"[가-힣]", head) and not re.search(r"[가-힣]", tail):
        text = head
    if len(re.findall(r"[가-힣]", text)) < 0.25 * len(re.findall(r"[A-Za-z가-힣]", text)):
        found = describe_headline(text)
        return found[2].split(",")[0] if found else f"{category} 관련 보도"
    return clip(text, n)


def table_rows(rows):
    """Past cases as table rows: date, ticker, what happened, that week's move, next week against the market."""
    out = []
    for r in rows.itertuples():
        tone = f"·{r.tone}" if isinstance(r.tone, str) else ""
        side = "강함" if r.next_excess >= 0 else "약함"
        out.append({"날짜": f"{r.week:%Y-%m-%d} 주", "종목": r.symbol,
                    "무슨 일": f"{r.category}{tone}: {korean_text(r.summary, r.category)}",
                    "그 주 움직임": f"{r.move * 100:+.1f}%",
                    "다음 주 (시장 대비)": f"시장보다 {abs(r.next_excess) * 100:.1f}% {side}"})
    return out


@dataclass
class Explanation:
    events: list
    news_lines: list
    past_lines: list = field(default_factory=list)       # summary per scope
    table: list = field(default_factory=list)            # past cases of the same type (table_rows)
    cause_table: list = field(default_factory=list)      # similar-move cases that have a classified cause
    relation: list = field(default_factory=list)
    n_cases: int = 0
    small: bool = False
    notes: list = field(default_factory=list)


def explain(symbol, history, official, articles, filings, now, *, extra=(), issuer=None, labeled=None, profiles=None,
            weekly=None, signals=None):
    """Full explanation for one search result; None when there is nothing to attach it to (ETF or no history)."""
    if history is None or "error" in history or history.get("etf"):
        return None
    labeled = load_labeled() if labeled is None else labeled
    profiles = equity_history.load_profiles() if profiles is None else profiles
    weekly = equity_history.load_weekly() if weekly is None else weekly
    events = current_events(history, official, articles, filings, now, extra, mentions(issuer, symbol) if issuer else None)
    odds, earnings = history.get("probability"), history.get("earnings")
    out = Explanation(events, [e.text for e in events] or [NO_NEWS_TEXT])
    similar = cause_cases(history, labeled)
    primary = events[0] if events else None
    rows = match_past(primary, symbol, history, labeled, profiles, weekly, now)
    if primary is not None:
        if rows.empty:
            out.past_lines = [f"저장된 과거 사례 중 같은 종류({primary.label})로 다음 주 결과까지 확인되는 것이 없습니다."]
            out.relation = relation_lines(rows, "", odds, signals, earnings, now)
        else:
            for k, (tier, group) in enumerate(rows.groupby("tier")):
                out.past_lines.append(stats_line(primary.label, SCOPES[tier], group, MARKET_FIRST if k == 0 else "시장"))
            rows = rows.sort_values(["tier", "week"], ascending=[True, False])
            out.table = table_rows(rows.head(MAX_ROWS))
            focus = rows[rows["tier"] == 1] if (rows["tier"] == 1).sum() >= SMALL_SAMPLE else rows
            scope = "이 종목" if focus is not rows else "이 종목과 같은 업종"
            out.relation = relation_lines(focus, scope, odds, signals, earnings, now)
            out.n_cases, out.small = len(focus), len(focus) < SMALL_SAMPLE
    else:
        out.past_lines = ["이번 주 뚜렷한 뉴스가 없어 같은 종류의 과거 사례를 찾지 않았습니다."]
        out.relation = ["뚜렷한 뉴스가 없어 뉴스 종류별 과거 비교는 하지 않았습니다.", *context_lines(signals, earnings, now)]
    if not similar.empty:
        shown = {(r.symbol, r.week) for r in rows.head(MAX_ROWS).itertuples()} if not rows.empty else set()
        extra_rows = similar[[(s, w) not in shown for s, w in zip(similar["symbol"], similar["week"])]]
        if primary is not None:
            extra_rows = pd.concat([extra_rows[extra_rows["category"] == primary.category],
                                    extra_rows[extra_rows["category"] != primary.category]])
        extra_rows = extra_rows.assign(_t=extra_rows["tier"]).sort_values("_t", kind="stable")
        out.cause_table = table_rows(extra_rows.head(MAX_ROWS))
        out.notes.append(f"확률에 쓰인 비슷한 움직임 사례 {len(history['cases'])}건 중 원인이 분류된 것 {len(similar)}건")
    return out


GOOGLE_RSS = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"


def google_headlines(issuer, symbol, now, fetch):
    """One Google News RSS request for the last week; headlines naming the company (or a 3+ letter ticker) only.

    Any failure returns [] so the explanation just falls back to 뚜렷한 뉴스 없음."""
    from urllib.parse import quote_plus
    from official_news import SOURCE_ERRORS, issuer_news
    endpoint = GOOGLE_RSS.format(query=quote_plus(f'"{issuer}" when:7d'))
    try:
        items, _ = issuer_news(fetch(endpoint), "Google News", endpoint, now, preserve_links=True)
    except SOURCE_ERRORS:
        return []
    keep = mentions(issuer, symbol)
    return [i for i in items if keep(i.title)]
