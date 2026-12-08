"""Compare only spikes with documented timely search and official news evidence."""

from dataclasses import dataclass
from datetime import date

import exchange_calendars as xcals
import numpy as np
import pandas as pd

import analysis
from official_news import UNCLASSIFIED
from snapshot_analysis import imported_search, observed_search


EASTERN = "America/New_York"
WEEK = pd.Timedelta(days=7)
DAY = pd.Timedelta(days=1)


@dataclass
class SearchObservation:
    values: pd.Series
    source: str
    downloaded: date | None = None


def load_search_observations(root, ticker, as_of):
    local_date = pd.Timestamp(as_of).tz_convert(EASTERN).date()
    observations, error = [], None
    folder = root / "trends" / ticker
    if folder.is_dir():
        try:
            source, downloaded, values = imported_search(folder, ticker)
            if downloaded <= local_date:
                observations.append(SearchObservation(values, source, downloaded))
            else:
                error = "가져온 검색 자료의 다운로드일이 평가일 이후입니다."
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error = f"가져온 검색 자료 검증 실패 ({type(exc).__name__})"
    if ticker in analysis.TICKERS:
        verified = date(2026, 12, 6) if ticker in {"AAPL", "JPM", "XOM"} else None
        observations.append(SearchObservation(analysis.load_trends(ticker), "Google Trends 보관 자료", verified))
    else:
        groups = analysis.load_extra_tickers()
        versions = groups.loc[groups["종목"].eq(ticker), "차수"]
        for version in versions:
            downloaded = date(2026, 12, 7) if version == "v3" else None
            if downloaded is None or downloaded <= local_date:
                observations.append(SearchObservation(analysis.load_extra_trends(ticker, version),
                                                      f"Google Trends {version} 보관 자료", downloaded))
    return observations, error


def completed_search(observation, as_of):
    local_date = pd.Timestamp(as_of).tz_convert(EASTERN).date()
    if observation.downloaded:
        if observation.downloaded > local_date:
            return observation.values.iloc[:0]
        local_date = observation.downloaded
    search = observation.values.dropna()
    return search[search.index + WEEK <= pd.Timestamp(local_date)]


def post_news_search(observations, published, as_of):
    if published is None or published > as_of:
        return None
    candidates = []
    for observation in observations:
        values = completed_search(observation, as_of)
        starts = values.index.tz_localize(EASTERN)
        later = values[starts >= pd.Timestamp(published)]
        if not later.empty:
            candidates.append((later.index[-1], later.iloc[-1], observation.source))
    return max(candidates, key=lambda row: row[0], default=None)


@dataclass(frozen=True)
class HistoricalCase:
    week: pd.Timestamp
    signal: pd.Timestamp
    evidence_url: str


def comparison_cutoff(current, as_of):
    return min(pd.Timestamp(as_of), pd.Timestamp(current.published or current.accepted or as_of))


def historical_cases(observations, news, current, as_of):
    if current.reason == UNCLASSIFIED or (current.published is None and current.accepted is None):
        return []
    cutoff = comparison_cutoff(current, as_of)
    evidence = sorted(
        (item for item in news if item.reason == current.reason and item.published is not None and
         item.url != current.url and item.published < cutoff),
        key=lambda item: item.published,
    )
    cases = {}
    for observation in observations:
        if observation.downloaded is None:
            continue
        # The export gives a date only. Its end-of-day bound prevents an assumed
        # intraday entry. Older rows in today's export cannot support an old trade.
        available = (pd.Timestamp(observation.downloaded) + DAY).tz_localize(EASTERN)
        if available >= cutoff:
            continue
        spikes = observed_search(observation.values, cutoff.tz_convert(EASTERN).date(), observation.downloaded)
        for week in spikes.index[spikes["spike"]]:
            start = week.tz_localize(EASTERN)
            completed = (week + WEEK).tz_localize(EASTERN)
            next_week_end = (week + 2 * WEEK).tz_localize(EASTERN)
            signal = max(completed, available)
            if signal >= min(cutoff, next_week_end):
                continue
            match = next((item for item in evidence if start <= item.published < completed
                          and item.published <= signal), None)
            if match and (week not in cases or signal < cases[week].signal):
                cases[week] = HistoricalCase(week, signal, match.url)
    return sorted(cases.values(), key=lambda case: case.week)


def compare_cases(cases, prices, ticker, as_of):
    """First close strictly after the signal to the last scheduled next-week close."""
    if not cases or "Close" not in prices:
        return []
    start = min(case.week for case in cases) + WEEK
    end = max(case.week for case in cases) + 2 * WEEK - DAY
    calendar = xcals.get_calendar("XNYS", start=start, end=end)
    schedule = calendar.schedule.loc[start:end, "close"]
    closes = prices["Close"].reindex(columns=[ticker, analysis.MARKET])
    closes.index = pd.DatetimeIndex(closes.index).tz_localize(None)
    result = []
    for case in cases:
        next_week = case.week + WEEK
        sessions = schedule.loc[next_week:next_week + 6 * DAY]
        eligible = sessions[sessions > case.signal]
        if len(eligible) < 2 or eligible.iloc[-1] > as_of:
            continue
        paired = closes.reindex(eligible.index)
        if not (np.isfinite(paired) & paired.gt(0)).to_numpy().all():
            continue
        returns = paired.iloc[-1] / paired.iloc[0] - 1
        if np.isfinite(returns).all():
            result.append((case, eligible.index[0], eligible.index[-1], returns[ticker] > returns[analysis.MARKET]))
    return result
