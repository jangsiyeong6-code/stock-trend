"""Shared point-in-time inputs for the operational Streamlit view."""
import hashlib
import json
import re
from datetime import date, timedelta

import pandas as pd

from analysis import DEFAULT_SPIKE_SETTINGS, detect_spikes
from import_trends import parse_export


def imported_search(folder, ticker):
    source = json.loads((folder / "provenance.json").read_text(encoding="utf-8"))
    raw = (folder / "original.csv").read_bytes()
    if source["ticker"] != ticker or hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError("종목 코드 또는 원본 CSV 해시가 출처 기록과 다릅니다.")
    downloaded = date.fromisoformat(source["downloaded_on"])
    rows = parse_export(raw, ticker, downloaded)
    search = pd.Series(list(rows.values()), index=pd.to_datetime(list(rows)), name="search")
    return source["source"], downloaded, search


def observed_search(search, cutoff, downloaded=None):
    limit = pd.Timestamp(min(cutoff, downloaded) if downloaded else cutoff)
    search = search[search.index + pd.Timedelta(days=7) <= limit]
    weekly = search.asfreq("W-SUN")
    return detect_spikes(weekly, **DEFAULT_SPIKE_SETTINGS)


def news_for_week(root, ticker, week, cutoff):
    path = root / "news" / f"{ticker}.json"
    if not path.is_file():
        return None, []
    source = json.loads(path.read_text(encoding="utf-8"))
    if source["ticker"] != ticker:
        raise ValueError("보도자료 종목 코드가 일치하지 않습니다.")
    first, last = week.isoformat(), min(week + timedelta(days=6), cutoff).isoformat()
    return source, [
        item for item in source["items"]
        if item["ticker"] == ticker and first <= item["published_on"] <= last
    ]


def title_direction(title):
    positive = bool(re.search(r"\b(?:raises (?:its )?(?:guidance|outlook)|beats (?:earnings )?expectations)\b", title, re.I))
    negative = bool(re.search(r"\b(?:cuts (?:its )?(?:guidance|outlook)|misses (?:earnings )?expectations)\b", title, re.I))
    if positive and negative:
        return "양방향 표현"
    if positive:
        return "긍정 표현"
    if negative:
        return "부정 표현"
    return "판단 보류"
