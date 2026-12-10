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
    "3.02": ("비등록 주식 발행(증자)", "기타", None),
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
        return Event("실적", EARNINGS_CATEGORY, None, f"{day:%m-%d} 실적 발표 (EPS 예상·실제 값 없음)", f"{day:%Y-%m-%d}")
    diff = float(act) - float(est)
    surprise = event.get("surprise_pct")
    if surprise is None or pd.isna(surprise):
        surprise = diff / abs(float(est)) * 100 if float(est) else float(np.sign(diff)) * 100
    side = "상회" if diff > 0 else "하회" if diff < 0 else "부합"
    if tone == "중립" and "혼재" in why:
        verdict = f"예상 {side}({surprise:+.1f}%)했지만 주가는 반대로 움직여 호재·악재가 섞임"
    elif tone == "중립":
        verdict = f"예상과 비슷({surprise:+.1f}%)"
    else:
        verdict = f"예상 {side} ({surprise:+.1f}%)"
    text = f"{day:%m-%d} 실적 발표: EPS {float(act):g} vs 예상 {float(est):g}, {verdict}"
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
        found.append(Event("공시", category, tone, f"{day[5:]} SEC 8-K 공시: {name}", day, item.url, name, TOPICS.get(known[0], "")))
    return found


def classify_headline(title):
    """(category, tone) from keyword rules shared with the stored data; None when it is junk or nothing matches."""
    if fnb.JUNK_TITLE.search(title):
        return None
    for name, pattern in fnb.CAT:
        if re.search(pattern, title, re.I):
            pos, neg = bool(fnb.POS.search(title)), bool(fnb.NEG.search(title))
            return name, ("긍정" if pos and not neg else "부정" if neg and not pos else None)
    return None


def mentions(issuer, symbol):
    """Predicate: does a headline name the company (legal suffix dropped) or, for 3+ letter tickers, the ticker."""
    name = LEGAL_SUFFIX.sub("", company_key(issuer or ""))
    ticker = re.compile(rf"(?<!\w){re.escape(symbol)}(?!\w)") if symbol and len(symbol) >= 3 else None
    return lambda title: bool((name and f" {name} " in f" {company_key(title)} ") or (ticker and ticker.search(title)))


def headline_events(items, now, keep=None):
    """Dated headlines of the last week that match a category rule (and `keep`, if given); newest first, one per category."""
    dated = sorted((i for i in items or [] if i.published and now - timedelta(days=RECENT_DAYS) <= i.published <= now
                    and (keep is None or keep(i.title))),
                   key=lambda i: i.published, reverse=True)
    out, seen = [], set()
    for item in dated:
        found = classify_headline(item.title)
        if found is None or found[0] in seen:
            continue
        seen.add(found[0])
        day = item.published.date().isoformat()
        out.append(Event("보도", found[0], found[1], f"{day[5:]} {clip(item.title, 90)} ({item.source})", day, item.url))
    return out


def current_events(history, official, articles, filings, now, extra=(), keep=None):
    """Events for this week, most informative first: earnings, SEC filings, then headlines (`extra` = fallback headlines)."""
    events = []
    earn = earnings_event((history or {}).get("earnings"), now.date())
    if earn:
        events.append(earn)
    events += [e for e in filing_events(filings, now) if not (earn and e.category == EARNINGS_CATEGORY)]
    if len(events) < MAX_EVENTS:
        # The issuer's own feed is about the company by definition; other headlines must name it.
        events += headline_events(sorted([*official, *[i for i in (*articles, *extra) if keep is None or keep(i.title)]],
                                         key=lambda i: i.published or pd.Timestamp.min.tz_localize("UTC"), reverse=True), now)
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
def stats_line(label, scope, rows):
    n = len(rows)
    weak = int((rows["next_excess"] < 0).sum())
    mean = rows["next_excess"].mean() * 100
    small = " · 표본 적음(참고용)" if n < SMALL_SAMPLE else ""
    return f"{scope} {label} {n}번 중 {weak}번 다음 주 SPY(시장)보다 약함 (평균 {mean:+.1f}%p){small}"


def example_line(row):
    tone = f"·{row.tone}" if isinstance(row.tone, str) else ""
    return (f"{row.week:%Y-%m-%d} 주 · {row.symbol} · {row.category}{tone}: {clip(row.summary)} → "
            f"그 주 {row.move * 100:+.1f}%, 다음 주 SPY 대비 {row.next_excess * 100:+.1f}%p")


def relation_lines(event, current_move, rows, scope):
    """Template sentences comparing now with `rows` (past cases of the same type). Past patterns, not predictions."""
    n = len(rows)
    if n == 0:
        return ["비교할 같은 종류의 과거 사례가 없어 지금과 견주지 않았습니다."]
    now_dir = "상승" if current_move > 0 else "하락"
    same_dir = int((np.sign(rows["move"]) == np.sign(current_move)).sum())
    lo, hi = abs(current_move) * equity_history.SIZE_RATIO[0], abs(current_move) * equity_history.SIZE_RATIO[1]
    sim = int((rows["move"].abs().between(lo, hi) | ((rows["move"].abs() - abs(current_move)).abs() <= equity_history.SIZE_ABS)).sum())
    weak = int((rows["next_excess"] < 0).sum())
    mean = rows["next_excess"].mean() * 100
    lines = [f"같은 종류('{event.label}')의 과거 사례 {n}건({scope}) 중 {same_dir}건은 그 주 주가가 지금처럼 {now_dir}했고, "
             f"{sim}건은 변동 폭이 이번(최근 완료 주 {current_move * 100:+.1f}%)과 비슷했습니다."]
    majority = "SPY보다 약한 경우가 더 많았습니다" if weak * 2 > n else "SPY보다 강한 경우가 더 많았습니다" if weak * 2 < n \
        else "SPY보다 강한 경우와 약한 경우가 비슷했습니다"
    lines.append(f"그 다음 주에는 {n}건 중 {weak}건이 SPY보다 약했고(평균 {mean:+.1f}%p) {majority}.")
    note = "과거에 그랬던 기록일 뿐 이번 주 이후를 예측하는 것은 아닙니다."
    if n < SMALL_SAMPLE:
        note = f"사례가 {n}건뿐이라 표본이 적습니다(참고용). " + note
    lines.append(note)
    return lines


@dataclass
class Explanation:
    events: list
    news_lines: list
    past_lines: list = field(default_factory=list)       # summary per scope
    examples: list = field(default_factory=list)         # at most 3 example lines
    cause_lines: list = field(default_factory=list)      # similar-move cases that have a classified cause
    relation: list = field(default_factory=list)
    n_cases: int = 0
    small: bool = False
    notes: list = field(default_factory=list)


SCOPES = {1: "같은 종목", 2: "같은 업종·같은 규모", 3: "같은 업종·다른 규모"}


def explain(symbol, history, official, articles, filings, now, *, extra=(), issuer=None, labeled=None, profiles=None,
            weekly=None):
    """Full explanation for one search result; None when there is nothing to attach it to (ETF or no history)."""
    if history is None or "error" in history or history.get("etf"):
        return None
    labeled = load_labeled() if labeled is None else labeled
    profiles = equity_history.load_profiles() if profiles is None else profiles
    weekly = equity_history.load_weekly() if weekly is None else weekly
    events = current_events(history, official, articles, filings, now, extra, mentions(issuer, symbol) if issuer else None)
    current = history["current_move"]
    out = Explanation(events, [e.text + (f" · {e.tone} 뉴스" if e.tone in ("긍정", "부정") and e.kind != "실적" else "") for e in events]
                      or [NO_NEWS_TEXT])
    similar = cause_cases(history, labeled)
    primary = events[0] if events else None
    rows = match_past(primary, symbol, history, labeled, profiles, weekly, now)
    if primary is not None:
        out.relation = relation_lines(primary, current, rows, "")
        if rows.empty:
            out.past_lines = [f"저장된 과거 사례 중 같은 종류({primary.label})로 다음 주 결과까지 확인되는 것이 없습니다."]
        else:
            for tier, group in rows.groupby("tier"):
                out.past_lines.append(stats_line(primary.label, SCOPES[tier], group))
            rows = rows.sort_values(["tier", "week"], ascending=[True, False])
            out.examples = [example_line(r) for r in rows.head(MAX_EXAMPLES).itertuples()]
            focus = rows[rows["tier"] == 1] if (rows["tier"] == 1).sum() >= SMALL_SAMPLE else rows
            scope = "같은 종목" if focus is not rows else "같은 종목·같은 업종 포함"
            out.relation = relation_lines(primary, current, focus, scope)
            out.n_cases, out.small = len(focus), len(focus) < SMALL_SAMPLE
    else:
        out.past_lines = ["이번 주 뚜렷한 뉴스가 없어 같은 종류의 과거 사례를 찾지 않았습니다."]
        out.relation = [f"이번 주는 {NO_NEWS_TEXT}으로 최근 완료 주 {current * 100:+.1f}% 움직였습니다. "
                        "뉴스 종류별 과거 비교는 하지 않았고, 아래 비슷한 움직임 사례만 참고하세요."]
    if not similar.empty:
        shown = {(r.symbol, r.week) for r in rows.head(MAX_EXAMPLES).itertuples()} if not rows.empty else set()
        extra_rows = similar[[(s, w) not in shown for s, w in zip(similar["symbol"], similar["week"])]]
        if primary is not None:
            extra_rows = pd.concat([extra_rows[extra_rows["category"] == primary.category],
                                    extra_rows[extra_rows["category"] != primary.category]])
        out.cause_lines = [example_line(r) for r in extra_rows.head(MAX_EXAMPLES).itertuples()]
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
