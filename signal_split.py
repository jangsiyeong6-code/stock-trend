"""Search-volume and news-tone views of the same past cases `equity_history.probability` uses.

The main probability is never changed. This module only splits the case list into groups
(search spike / news tone in the case week) and reports the weighted beat-SPY share per group,
using the same tier weights. Everything is read from stored files; nothing is fetched live, so
tickers added to the stored Trends files later show up with no code change.
"""

import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

import analysis
import equity_history
from import_trends import snapshot_path

DATA = analysis.DATA_DIR
NEWS_SENTIMENT = DATA / "news_sentiment_v3_v4.csv"
NEWS_CLASSIFICATION = DATA / "news_classification_v3_v4.csv"
WEEK_COL = "급증한 주(일요일 시작)"
NO_NEWS_CLASS = "조사했지만 뉴스 없음"

SEARCH_GROUPS = ["급증", "급증 이어짐", "급증 아님", "자료 없음"]
NEWS_GROUPS = ["긍정", "부정", "중립", "뉴스 없음", "분류 안 됨"]
SEARCH_LABELS = {"급증": "검색량 급증했던 사례만", "급증 이어짐": "검색량 급증이 이어지던 주만",
                 "급증 아님": "검색량 급증이 없던 사례만", "자료 없음": "검색량 자료가 없는 사례"}
NEWS_LABELS = {"긍정": "긍정 뉴스였던 사례만", "부정": "부정 뉴스였던 사례만", "중립": "중립 뉴스였던 사례만",
               "뉴스 없음": "원인 뉴스를 못 찾은 사례만", "분류 안 됨": "뉴스 분류가 없는 사례"}
SINGLE_FILE = re.compile(r"^[A-Z][A-Z0-9.-]{0,9}$")


# ---------------------------------------------------------------- stored data
def _clean(values):
    return pd.to_numeric(values.astype(str).str.strip().replace("<1", "0"), errors="coerce")


def _read_single(path):
    """data/<T>.csv in the Google Trends export format (2 description lines first); None if it is not one."""
    with open(path, encoding="utf-8-sig") as f:
        head = f.readline()
    if not head.startswith(("카테고리", "Category")):
        return None
    df = pd.read_csv(path, skiprows=2, encoding="utf-8-sig")
    df.columns = ["week", "search"]
    df["week"] = pd.to_datetime(df["week"], errors="coerce")
    return df.dropna(subset=["week"]).set_index("week")["search"].pipe(_clean)


def _read_wide(path):
    wide = pd.read_csv(path, index_col=0, encoding="utf-8-sig")
    wide.index = pd.to_datetime(wide.index, errors="coerce")
    wide = wide[wide.index.notna()]
    return {col: _clean(wide[col]) for col in wide.columns if not str(col).startswith("Unnamed")}


def trend_sources(data=DATA, staging=None):
    """Files holding search volume, highest priority first (the first file that has a ticker wins)."""
    data = Path(data)
    own = sorted(p for p in data.glob("*.csv") if SINGLE_FILE.match(p.stem))
    wide = sorted(data.glob("weekly_us_stock_search*.csv"), key=lambda p: (p.name != "weekly_us_stock_search.csv", p.name))
    staging = Path(snapshot_path() / "trends_staging") if staging is None else Path(staging)
    done = sorted(staging.glob("*.csv")) if staging.is_dir() else []
    return own, wide, done


@lru_cache(maxsize=4)
def _load_cached(signature, data, staging):
    own, wide, done = trend_sources(data, staging)
    table = {}
    for path in own:
        series = _read_single(path)
        if series is not None:
            table.setdefault(path.stem, series)
    for path in wide:
        for ticker, series in _read_wide(path).items():
            table.setdefault(ticker, series)
    for path in done:                       # collector output: columns week,<TICKER>
        try:
            for ticker, series in _read_wide(path).items():
                table.setdefault(ticker, series)
        except (OSError, ValueError, pd.errors.ParserError):
            continue
    return table


def load_trends_table(data=DATA, staging=None):
    """{ticker: weekly search Series indexed by Sunday week start} from every stored Trends file."""
    staging = Path(snapshot_path() / "trends_staging") if staging is None else Path(staging)
    own, wide, done = trend_sources(data, staging)
    signature = tuple((str(p), p.stat().st_mtime_ns) for p in [*own, *wide, *done])
    return _load_cached(signature, Path(data), staging)


def load_news_labels(sentiment=NEWS_SENTIMENT, classification=NEWS_CLASSIFICATION):
    """{(ticker, week Timestamp): '긍정'|'부정'|'중립'|'뉴스 없음'}; weeks not listed are 'not classified'."""
    labels = {}
    if Path(sentiment).exists():
        sent = pd.read_csv(sentiment, encoding="utf-8-sig")
        for ticker, week, tone in zip(sent["종목"], pd.to_datetime(sent["주"]), sent["감성"]):
            if tone in ("긍정", "부정", "중립"):
                labels.setdefault((ticker, week), tone)
    if Path(classification).exists():
        cls = pd.read_csv(classification, encoding="utf-8-sig")
        for ticker, week, kind in zip(cls["종목"], pd.to_datetime(cls[WEEK_COL]), cls["분류"]):
            if kind == NO_NEWS_CLASS:
                labels.setdefault((ticker, week), "뉴스 없음")
    return labels


def spike_flags(series, as_of=None):
    """Per-week flags from the repo's own analysis.detect_spikes, on a gap-free weekly index.
    Unfinished weeks (as in analysis.load_trends) and weeks without an 8-week baseline are 'no data'."""
    series = series.dropna()
    if series.empty:
        return pd.DataFrame(columns=["spike", "continued", "known"])
    today = (pd.Timestamp.today() if as_of is None else pd.Timestamp(as_of)).tz_localize(None).normalize()
    series = series[series.index + pd.Timedelta(days=6) < today]
    if series.empty:
        return pd.DataFrame(columns=["spike", "continued", "known"])
    full = series.reindex(pd.date_range(series.index.min(), series.index.max(), freq="7D"))
    found = analysis.detect_spikes(full)
    return pd.DataFrame({"spike": found["spike"], "continued": found["spike_continued"],
                         "known": found["baseline"].notna() & full.notna()})


# ---------------------------------------------------------------- grouping
def search_group(flags, week):
    if flags is None or week not in flags.index or not flags.at[week, "known"]:
        return "자료 없음"
    if flags.at[week, "spike"]:
        return "급증"
    return "급증 이어짐" if flags.at[week, "continued"] else "급증 아님"


def news_group(labels, symbol, week):
    return labels.get((symbol, pd.Timestamp(week)), "분류 안 됨")


def group_stats(cases):
    """Weighted beat-SPY share of a case list, or None when it is empty (same math as the main number)."""
    stats = equity_history.probability(cases)
    return None if stats is None else {"up": stats["up"], "n": stats["n"], "low_confidence": stats["low_confidence"]}


def split_cases(cases, trends, labels, as_of=None):
    """{'search': {group: stats|None}, 'news': {...}}. Every listed group is present (None = no cases)."""
    flags = {}
    by_search = {g: [] for g in SEARCH_GROUPS}
    by_news = {g: [] for g in NEWS_GROUPS}
    for case in cases:
        symbol, week = case["symbol"], pd.Timestamp(case["week"])
        if symbol not in flags:
            flags[symbol] = spike_flags(trends[symbol], as_of) if symbol in trends else None
        by_search[search_group(flags[symbol], week)].append(case)
        by_news[news_group(labels, symbol, week)].append(case)
    return {"search": {g: group_stats(c) for g, c in by_search.items()},
            "news": {g: group_stats(c) for g, c in by_news.items()}}


def current_state(symbol, week, trends, labels, as_of=None):
    """State of the situation week from stored data only: {'search': group, 'news': group, ...}.
    search is '자료 없음' when the stored data does not cover that week; news is '분류 안 됨'
    when the week has no stored label (labels exist only for past spike weeks)."""
    week = pd.Timestamp(week)
    flags = spike_flags(trends[symbol], as_of) if symbol in trends else None
    return {"search": search_group(flags, week), "news": news_group(labels, symbol, week),
            "has_trends": symbol in trends, "week": week}


def analyze(history, as_of=None, trends=None, labels=None):
    """Signal split for one `similar_history` result; None when there is nothing to split."""
    if "error" in history or not history.get("cases"):
        return None
    trends = load_trends_table() if trends is None else trends
    labels = load_news_labels() if labels is None else labels
    cases = history["cases"]
    symbol = next((c["symbol"] for c in cases if c["tier"] == 1), None)
    symbol = symbol or history["profile"].symbol
    groups = split_cases(cases, trends, labels, as_of)
    return {**groups, "current": current_state(symbol, history["current_week"], trends, labels, as_of),
            "n": len(cases)}


def covered_tickers(data=DATA, staging=None):
    """(tickers with stored search volume, tickers with at least one news label)."""
    return len(load_trends_table(data, staging)), len({t for t, _ in load_news_labels()})
