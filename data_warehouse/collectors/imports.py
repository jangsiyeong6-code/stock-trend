"""저장소(data/)에 이미 있는 수집 결과(PR #19–#26 등)를 창고 Parquet 로 옮긴다. 원본 파일이 바뀐 것만 다시 만든다 (멱등).
넓은 표(주 x 종목)는 긴 표로 바꿔 SQL 로 다루기 쉽게 한다."""
import glob
import os

import pandas as pd

from .. import config
from ..config import log, REPO
from ..store import write_dataset

NEWS_COLS = {"종목": "ticker", "급증한 주(일요일 시작)": "spike_week", "분류": "category", "뉴스 성격/요약": "summary", "출처(날짜)": "source",
             "링크": "url", "확신도": "confidence", "차수": "round", "그룹": "group", "검색상태": "search_status",
             "실적주여부": "earnings_week", "다음주_초과수익률": "next_week_excess_return"}
SPIKE_COLS = {"종목": "ticker", "그룹": "group", "급증한 주": "spike_week", "검색량": "search_value", "기준선": "baseline",
              "직전 8주 평균": "prior_8w_avg", "직전 4주 수익률(%)": "prior_4w_return_pct", "다음 주 초과수익률(%)": "next_week_excess_return_pct"}


def read(path, **kw):
    return pd.read_csv(path, encoding="utf-8-sig", low_memory=False, **kw)


def wide_to_long(df, id_col, var="ticker", val="value"):
    df = df.rename(columns={df.columns[0]: id_col}) if id_col not in df.columns else df
    long = df.melt(id_col, var_name=var, value_name=val).dropna(subset=[val])
    return long


def trends(files):
    parts = []
    for f in files:
        name = os.path.basename(f)
        ver = name.replace("weekly_us_stock_search", "").replace(".csv", "").lstrip("_") or "v1"
        x = wide_to_long(read(f), "week", val="search_value")
        x.insert(0, "version", ver)
        parts.append(x)
    df = pd.concat(parts, ignore_index=True)
    df["week"] = pd.to_datetime(df["week"]).dt.date
    return df


def concat_years(files):
    return pd.concat([read(f) for f in files], ignore_index=True)


def to_date(df, *cols):
    for c in cols:
        if c in df:
            df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
    return df


def src(*patterns):
    out = []
    for p in patterns:
        out += sorted(glob.glob(str(REPO / "data" / p)))
    return out


# (dataset, 원본 패턴들, 만드는 함수)
SPECS = [
    ("news_causes", ["news_classification_v3_v4.csv"], lambda f: to_date(read(f[0]).rename(columns=NEWS_COLS), "spike_week")),
    ("news_returns", ["news_returns_v3_v4.csv"], lambda f: to_date(read(f[0]).rename(columns=NEWS_COLS), "spike_week")),
    ("google_trends_weekly", ["weekly_us_stock_search*.csv"], trends),
    ("trend_spike_weeks", ["new_spikes_v6.csv"], lambda f: to_date(read(f[0]).rename(columns=SPIKE_COLS), "spike_week")),
    ("wikipedia_pageviews_weekly", ["wikipedia_pageviews_weekly.csv.gz"], lambda f: to_date(wide_to_long(read(f[0]), "week", val="views"), "week")),
    ("short_interest", ["short_interest_20*.csv.gz"], lambda f: to_date(concat_years(f), "settle", "avail")),
    ("short_volume_weekly", ["short_volume_weekly_20*.csv.gz"], lambda f: to_date(concat_years(f), "week")),
    ("insider_weekly", ["insider_weekly.csv.gz"], lambda f: to_date(read(f[0]), "week")),
    ("inst13f_quarterly", ["inst13f_quarterly.csv.gz"], lambda f: to_date(read(f[0]), "period", "avail")),
    ("filings_events_weekly", ["filings_events_weekly.csv.gz"], lambda f: to_date(read(f[0]), "week")),
    ("fundamentals_quarterly", ["fundamentals_quarterly.csv.gz"], lambda f: to_date(read(f[0]), "end", "avail")),
    ("shares_outstanding_repo", ["shares_outstanding.csv.gz", "delisted_shares_outstanding.csv.gz"], lambda f: to_date(concat_years(f), "cover_date", "avail")),
    ("market_positioning_weekly", ["market_positioning_weekly.csv.gz"], lambda f: to_date(read(f[0]), "week")),
    ("macro_weekly", ["macro_weekly.csv"], lambda f: to_date(read(f[0]), "week")),
    ("weekly_prices", ["weekly_prices.csv.gz"], lambda f: to_date(read(f[0]), "session")),
    ("delisted_weekly_prices", ["delisted_weekly.csv.gz"], lambda f: to_date(read(f[0]), "week")),
    ("delisted_final_values", ["delisted_final_values.csv"], lambda f: to_date(read(f[0]), "delist_date", "bankruptcy_filed", "last_price_date", "otc_last_date")),
    ("delisted_events", ["delisted_events.csv"], lambda f: to_date(read(f[0]), "delist_filed", "delist_date", "float_date", "last_periodic")),
    ("delisted_insider_weekly", ["delisted_insider_weekly.csv.gz"], lambda f: to_date(read(f[0]), "delist_date", "week")),
    ("delisted_short_interest", ["delisted_short_interest.csv.gz"], lambda f: read(f[0])),
    ("delisted_short_volume_weekly", ["delisted_short_volume_weekly.csv.gz"], lambda f: to_date(read(f[0]), "week")),
    ("delisted_inst13f_quarterly", ["delisted_inst13f_quarterly.csv.gz"], lambda f: read(f[0])),
    ("earnings_results", ["earnings_results.csv"], lambda f: to_date(read(f[0]), "report_date", "reaction_date")),
    ("earnings_dates", ["earnings_dates_v4.csv"], lambda f: to_date(read(f[0]).rename(columns={"종목": "ticker", "실적일": "earnings_date"}), "earnings_date")),
    ("sp1500_members", ["sp1500_members.csv"], lambda f: read(f[0])),
    ("ticker_profiles", ["ticker_profiles.csv"], lambda f: read(f[0])),
    ("universe_300m", ["universe_300m.csv"], lambda f: read(f[0])),
    ("paper_lab", ["paper_lab.csv"], lambda f: read(f[0])),
    ("failure_risk", ["failure_risk.csv"], lambda f: to_date(read(f[0]), "as_of")),
    ("pit_universe_spans", ["pit_universe_spans.csv.gz"], lambda f: to_date(read(f[0]), "start_week", "end_week")),
    ("pit_listings_finra", ["pit_finra_symbols.csv.gz"], lambda f: to_date(read(f[0]), "first", "last")),
    ("pit_recovered_events", ["pit_recovered_events.csv"], lambda f: to_date(read(f[0]), "delist_date", "last_periodic")),
    ("pit_dow30_history", ["pit_dow30_history.csv"], lambda f: to_date(read(f[0]), "date")),
    ("pit_extra_weekly_prices", ["pit_extra_weekly.csv.gz"], lambda f: to_date(read(f[0]), "week")),
    ("delisted_filings_events_weekly", ["delisted_filings_events_weekly.csv.gz"], lambda f: to_date(read(f[0]), "week")),
    ("delisted_form4_prices", ["delisted_form4_px_full.csv.gz"], lambda f: to_date(read(f[0]), "date")),
    ("delisted_fundamentals_quarterly", ["delisted_fundamentals_quarterly.csv.gz"], lambda f: to_date(read(f[0]), "end", "avail")),
]


def signature(files):
    return {os.path.basename(f): [os.path.getsize(f), int(os.path.getmtime(f))] for f in files}


def run(only=None):
    st = config.load_state("imports")
    done, skipped = [], []
    for name, pats, fn in SPECS:
        if only and name not in only:
            continue
        files = src(*pats)
        if not files:
            skipped.append(name)
            continue
        sig = signature(files)
        if st.get(name) == sig and (config.root() / name).exists():
            continue
        try:
            df = fn(files)
            for c in df.columns:
                if df[c].dtype == object and c not in ("url",):
                    df[c] = df[c].astype("string")
            write_dataset(name, df)
            st[name] = sig
            config.save_state("imports", st)
            done.append(f"{name}({len(df):,})")
        except Exception as e:  # noqa: BLE001
            log(f"imports {name} 실패 {type(e).__name__}: {str(e)[:100]}")
            skipped.append(name)
    log(f"imports: 새로 만든 것 {len(done)}개 {done}; 건너뜀 {skipped}")
    return {"status": "ok", "detail": f"{len(done)}개 갱신"}
