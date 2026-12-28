"""수집한 자료의 품질 점검과 안전한 고침 (규칙 기반, AI 호출 없음). 설명: docs/DATA_QUALITY.md

    python data_quality.py                  점검만 하고 data/data_quality_report.json·.txt 를 쓴다 (새 문제가 있으면 경고, 종료 코드 4)
    python data_quality.py --fix            저장소 자료(data/weekly_prices.csv.gz, data/delisted_weekly.csv.gz)의 잘못된 한 주짜리 가격을 고친다
    python data_quality.py --fix-warehouse  자료 창고(STOCK_DATA_DIR)의 중복 행·말이 안 되는 수정종가·마스터의 폐지일 오류를 고친다
    python data_quality.py --save-baseline  지금의 문제 개수를 '알려진 수준'으로 저장한다 (이보다 늘면 경고)

고치는 방법은 모두 '만드는 코드'의 함수(아래 clean_*)이고, 만드는 코드(build_weekly_prices.py, 창고 수집기)도 같은 함수를 부른다.
점검 함수(audit_*)는 읽기만 한다.
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPORT_JSON = DATA / "data_quality_report.json"
REPORT_TXT = DATA / "data_quality_report.txt"
BASELINE = DATA / "data_quality_baseline.json"

OUTLIER_FACTOR = 3.0        # 한 주 종가가 앞뒤 주의 3배 이상이거나 1/3 이하
NEIGHBOUR_TOL = 0.15        # 그런데 앞주와 뒷주는 서로 15% 안
MIN_NEIGHBOUR_PRICE = 0.05  # 앞뒤 주 가격이 5센트 미만인 동전주 구간은 잔 숫자 흔들림이 커서 이 규칙에서 뺀다
LOW_DOLLAR_VOLUME = 1e6     # 그 주 거래대금(종가 x 거래량)이 100만 달러 미만이면 '거의 거래 없는 주'로 본다
MIN_CAP = 3e8
SPLIT_RATIOS = (2, 3, 4, 5, 10, 20)
ADJ_RATIO_RANGE = (1e-3, 1e2)   # 수정종가/종가가 이 범위 밖이면 야후 오류로 본다


# ---------------------------------------------------------------- 고치는 함수 (만드는 코드가 부른다)
def bad_tick_mask(df, group="symbol", order="session", price="close", volume=None):
    """한 주만 튀었다가 바로 돌아오고(앞뒤 주 가격은 서로 비슷) 그 주 거래가 거의 없는 줄 = 잘못된 호가·체결 (야후 오류).
    진짜 급등락(GME 2021-01 등)은 거래대금이 커서 걸리지 않는다. volume 이 없는 표(상장폐지 주간 종가)는 3배 이상 튄 것만 본다."""
    d = df.sort_values([group, order])
    g = d.groupby(group, sort=False)[price]
    prev, nxt = g.shift(1), g.shift(-1)
    up = (d[price] >= OUTLIER_FACTOR * prev) & (d[price] >= OUTLIER_FACTOR * nxt)
    down = (d[price] * OUTLIER_FACTOR <= prev) & (d[price] * OUTLIER_FACTOR <= nxt)
    calm = (nxt / prev - 1).abs() <= NEIGHBOUR_TOL
    mask = (up | down) & calm & (prev >= MIN_NEIGHBOUR_PRICE) & (nxt >= MIN_NEIGHBOUR_PRICE)
    if volume is not None:
        mask &= (d[volume] <= 0) | (d[price] * d[volume] < LOW_DOLLAR_VOLUME)
    return mask.reindex(df.index).fillna(False)


def clean_bad_ticks(df, group="symbol", order="session", price="close", volume=None, open_col=None):
    """잘못된 한 주를 앞주 종가로 이어 붙인다(그 주 수익률 0%, 다음 주에 진짜 수익률). 줄을 지우지 않아 주 간격이 그대로다.
    (고친 표, 고친 줄 수) 를 돌려준다."""
    mask = bad_tick_mask(df, group, order, price, volume)
    if not mask.any():
        return df, 0
    out = df.sort_values([group, order]).copy()
    m = mask.reindex(out.index)
    prev = out.groupby(group, sort=False)[price].shift(1)
    out.loc[m, price] = prev[m]
    if open_col:
        out.loc[m, open_col] = prev[m]
    return out.sort_index(), int(m.sum())


def clean_adj_close(df):
    """수정종가가 없거나(-inf, 0, 음수) 종가의 1000분의 1 미만·100배 초과(야후 오류, 예: 1e17) 이면 비운다(NaN). (표, 고친 줄 수)."""
    if "adj_close" not in df:
        return df, 0
    r = df["adj_close"] / df["close"].where(df["close"] > 0)
    bad = df["adj_close"].notna() & (~np.isfinite(df["adj_close"]) | (df["adj_close"] <= 0) | (r < ADJ_RATIO_RANGE[0]) | (r > ADJ_RATIO_RANGE[1]))
    if not bad.any():
        return df, 0
    out = df.copy()
    out.loc[bad, "adj_close"] = np.nan
    return out, int(bad.sum())


def clean_master_delist(master):
    """상장 중(status=listed)인 종목에는 폐지일·폐지 사유를 두지 않는다 (같은 코드를 다른 회사가 이어 쓰거나 거래소만 옮긴 경우가 폐지로 잘못 붙던 것)."""
    out = master.copy()
    bad = (out["status"] == "listed") & (out["delist_date"].notna() | out["delist_reason"].notna())
    out.loc[bad, ["delist_date", "delist_reason"]] = None
    return out, int(bad.sum())


# ---------------------------------------------------------------- 점검 함수 (읽기만)
def _count(mask):
    return int(mask.sum())


def audit_weekly_prices(w):
    """data/weekly_prices.csv.gz 모양의 표(symbol, session, open, close, volume) 점검. 개수와 종목 수를 돌려준다."""
    d = w.sort_values(["symbol", "session"]).copy()
    d["s"] = pd.to_datetime(d["session"])
    res = {"rows": len(d), "symbols": int(d["symbol"].nunique())}
    res["duplicate_weeks"] = _count(d.duplicated(["symbol", "session"]))
    for col in ("open", "close"):
        res[f"nonpositive_{col}"] = _count(d[col] <= 0)
    res["missing_values"] = int(d[["open", "close", "volume"]].isna().sum().sum())
    d["week"] = d["s"].dt.to_period("W-SAT").dt.start_time
    res["duplicate_calendar_weeks"] = _count(d.duplicated(["symbol", "week"]))
    span = d.groupby("symbol")["week"].agg(["min", "max", "nunique"])
    missing = ((span["max"] - span["min"]).dt.days // 7 + 1) - span["nunique"]
    res["missing_weeks"] = int(missing.clip(lower=0).sum())
    res["symbols_with_missing_weeks"] = int((missing > 0).sum())
    res["midweek_session_rows"] = _count(~d["s"].dt.day_of_week.isin([3, 4]))     # 목·금이 아닌 마지막 거래일 = 덜 채워진 주
    d["ret"] = d.groupby("symbol")["close"].pct_change()
    for r in SPLIT_RATIOS:       # 분할·병합 비율과 맞는 하루 점프 (진짜 폭락·급등과 섞여 있어 '의심' 개수)
        lo, hi = (1 - 1 / r) * 0.97, (1 - 1 / r) * 1.03
        res[f"split_like_jumps_{r}"] = _count((d["ret"] < -lo) & (d["ret"] > -hi))
    res["split_like_rows_total"] = sum(res[f"split_like_jumps_{r}"] for r in SPLIT_RATIOS)
    mask = bad_tick_mask(d, volume="volume")
    res["bad_tick_rows"] = _count(mask)
    res["bad_tick_symbols"] = int(d.loc[mask, "symbol"].nunique())
    res["zero_volume_rows"] = _count(d["volume"] <= 0)
    res["flat_close_rows"] = _count(d.groupby("symbol")["close"].diff() == 0)
    return res


def audit_delisted_weekly(dw, events=None):
    """data/delisted_weekly.csv.gz (cik, symbol, week, close) 점검: 중복·0 이하·한 주짜리 튐·폐지일과 마지막 가격 주의 차이."""
    d = dw.sort_values(["symbol", "week"])
    res = {"rows": len(d), "symbols": int(d["symbol"].nunique()), "duplicate_weeks": _count(d.duplicated(["symbol", "week"])),
           "nonpositive_close": _count(d["close"] <= 0)}
    res["bad_tick_rows"] = _count(bad_tick_mask(d, order="week"))
    if events is not None and len(events):
        e = events.dropna(subset=["ticker"]).drop_duplicates("ticker").set_index("ticker")["delist_date"]
        last = d.groupby("symbol")["week"].max()
        diff = (pd.to_datetime(last) - pd.to_datetime(last.index.map(e))).dt.days
        res["symbols_priced_over_90d_after_delisting"] = int((diff > 90).sum())
    return res


def audit_events(ev):
    """data/delisted_events.csv 점검: 같은 코드를 쓴 서로 다른 회사, 폐지일이 서류일+10일로 '추정'인지."""
    e = ev.dropna(subset=["ticker"])
    dup = e[e["ticker"].duplicated(keep=False)]
    gap = (pd.to_datetime(ev["delist_date"]) - pd.to_datetime(ev["delist_filed"])).dt.days
    return {"events": len(ev), "tickers_used_by_more_than_one_company": int(dup["ticker"].nunique()), "events_without_ticker": int(ev["ticker"].isna().sum()),
            "delist_date_is_filing_plus_10d_estimate": _count(gap == 10), "still_listed_flag_true": _count(ev["still_listed"].astype(str) == "True")}


def audit_universe(u):
    """data/universe_300m.csv 점검: 시가총액 3억 달러 미만·결측·중복·거래소 코드 이상·해외 보통주."""
    return {"rows": len(u), "below_300m": _count(u["market_cap"] < MIN_CAP), "missing_cap": int(u["market_cap"].isna().sum()),
            "duplicate_symbols": _count(u["symbol"].duplicated()), "unknown_exchange_code": _count(~u["exchange"].isin(["NYSE", "NASDAQ", "NYSE American"])),
            "foreign_ordinary_shares_by_name": _count(u["name"].str.contains(r"Ordinary Shares|Subordinate Voting|Common Shares", case=False, regex=True)),
            "price_below_5": _count(u["price"] < 5)}


def audit_spans(s, w=None):
    """data/pit_universe_spans.csv.gz 점검: 거꾸로 된 기간·겹치는 기간, 그리고 폐지로 끝난 회사의 코드를 다른 회사가 이어 쓰며 주간 가격이 이어지는 경우."""
    d = s.assign(a=pd.to_datetime(s["start_week"]), b=pd.to_datetime(s["end_week"])).sort_values(["symbol", "a"])
    res = {"spans": len(d), "end_before_start": _count(d["b"] < d["a"]), "overlapping_spans": _count(d["a"] <= d.groupby("symbol")["b"].shift())}
    if w is not None:
        g = w.assign(s=pd.to_datetime(w["session"])).groupby("symbol")["s"].agg(["min", "max"])
        x = d[(d["kind"] == "D") & d["symbol"].isin(g.index)]
        wmin, wmax = x["symbol"].map(g["min"]), x["symbol"].map(g["max"])
        res["delisted_spans_where_ticker_price_continues_after"] = _count((wmin <= x["b"]) & (wmax > x["b"] + pd.Timedelta(days=60)))
    return res


def audit_warehouse(root):
    """창고 일봉(us_prices_daily)·마스터(us_master) 점검. duckdb 가 없거나 창고가 없으면 None."""
    root = Path(root)
    pdir, mdir = root / "us_prices_daily", root / "us_master"
    if not pdir.exists() or not mdir.exists():
        return None
    try:
        import duckdb
    except ImportError:
        return None
    con = duckdb.connect()
    P = f"read_parquet('{(pdir / '*.parquet').as_posix()}')"
    M = f"read_parquet('{(mdir / '*.parquet').as_posix()}')"
    row = con.sql(f"""select count(*) rows, count(distinct ticker) tickers,
        count(*) - (select count(*) from (select 1 from {P} group by ticker, date)) duplicate_rows,
        count(*) filter (where close is null or close <= 0) nonpositive_close,
        count(*) filter (where adj_close <= 0 or adj_close = 'inf'::double or isnan(adj_close)) nonpositive_adj_close,
        count(*) filter (where adj_close > 0 and close > 0 and (adj_close/close > {ADJ_RATIO_RANGE[1]} or adj_close/close < {ADJ_RATIO_RANGE[0]})) absurd_adj_close,
        count(*) filter (where high < low) high_below_low,
        count(*) filter (where close > high*1.001 or close < low*0.999) close_outside_range
        from {P}""").fetchall()[0]
    res = dict(zip(["rows", "tickers", "duplicate_rows", "nonpositive_close", "nonpositive_adj_close", "absurd_adj_close", "high_below_low", "close_outside_range"], map(int, row)))
    m = con.sql(f"select status, delist_date, delist_reason, ticker, last_price from {M}").df()
    res["master_rows"] = len(m)
    res["master_duplicate_tickers"] = _count(m["ticker"].duplicated())
    res["master_listed_with_delist_date"] = _count((m["status"] == "listed") & m["delist_date"].notna())
    late = pd.to_datetime(m["last_price"], errors="coerce") > pd.to_datetime(m["delist_date"], errors="coerce") + pd.Timedelta(days=400)
    res["master_delisted_but_priced_400d_after"] = _count((m["status"] == "delisted") & late)      # 코드 재사용 의심 (참고용)
    return res


def unadjusted_splits(w, splits):
    """주간 가격에서 분할·병합이 가격에 반영되지 않은 곳: 일봉의 분할(1.5배 이상 또는 2/3 이하)이 있었던 주에 주간 종가가 분할 비율만큼 뛰었으면 '미반영'.
    w = 주간 가격 표, splits = (ticker, date, splits) 표 (창고 일봉에서 뽑는다). 미반영 줄 수를 돌려준다."""
    d = w.sort_values(["symbol", "session"]).copy()
    d["ret"] = d.groupby("symbol")["close"].pct_change()
    d["ps"] = pd.to_datetime(d.groupby("symbol")["session"].shift())
    d["s"] = pd.to_datetime(d["session"])
    sp = splits[((splits["splits"] >= 1.5) | (splits["splits"] <= 0.67)) & (splits["splits"] > 0)].assign(date=lambda x: pd.to_datetime(x["date"]))
    m = d.assign(ticker=d["symbol"].str.replace(".", "-", regex=False)).merge(sp, on="ticker")
    m = m[(m["date"] > m["ps"]) & (m["date"] <= m["s"])]
    return _count(((1 / (1 + m["ret"])) / m["splits"] - 1).abs() < 0.15)


def run_audit(data=DATA, warehouse=None):
    """모든 점검을 돌려 {이름: {지표: 값}} 을 돌려준다. 자료 파일이 없으면 그 부분은 빠진다."""
    out = {}
    wp = Path(data) / "weekly_prices.csv.gz"
    w = pd.read_csv(wp, dtype={"symbol": str}) if wp.exists() else None
    if w is not None:
        out["weekly_prices"] = audit_weekly_prices(w)
    ev_path = Path(data) / "delisted_events.csv"
    ev = pd.read_csv(ev_path, dtype={"ticker": str}) if ev_path.exists() else None
    if ev is not None:
        out["delisted_events"] = audit_events(ev)
    dwp = Path(data) / "delisted_weekly.csv.gz"
    if dwp.exists():
        out["delisted_weekly"] = audit_delisted_weekly(pd.read_csv(dwp, dtype={"symbol": str}), ev)
    up = Path(data) / "universe_300m.csv"
    if up.exists():
        out["universe_300m"] = audit_universe(pd.read_csv(up, encoding="utf-8-sig"))
    sp = Path(data) / "pit_universe_spans.csv.gz"
    if sp.exists():
        out["pit_universe_spans"] = audit_spans(pd.read_csv(sp), w)
    if warehouse is not None:
        wh = audit_warehouse(warehouse)
        if wh:
            if w is not None:
                import duckdb
                sp = duckdb.connect().sql(f"select ticker, date, splits from read_parquet('{(Path(warehouse) / 'us_prices_daily' / '*.parquet').as_posix()}') where splits > 0 and splits <> 1 and date >= '2016-12-01'").df()
                wh["weekly_unadjusted_splits"] = unadjusted_splits(w, sp)
            out["warehouse"] = wh
    return out


# 이 지표들이 알려진 수준보다 늘면 '새 문제'로 경고한다 (나머지 지표는 참고용 숫자).
WATCH = {
    "weekly_prices": ["duplicate_weeks", "nonpositive_close", "nonpositive_open", "missing_values", "duplicate_calendar_weeks", "missing_weeks", "bad_tick_rows", "midweek_session_rows"],
    "delisted_weekly": ["duplicate_weeks", "nonpositive_close", "bad_tick_rows"],
    "delisted_events": ["events_without_ticker"],
    "universe_300m": ["below_300m", "missing_cap", "duplicate_symbols"],
    "pit_universe_spans": ["end_before_start"],
    "warehouse": ["weekly_unadjusted_splits", "duplicate_rows", "nonpositive_close", "nonpositive_adj_close", "absurd_adj_close", "master_listed_with_delist_date"],
}


def compare(report, baseline):
    """경고 목록: 감시 지표가 기준선보다 늘었으면 한 줄씩. 기준선이 없으면 0 을 기준으로 본다."""
    warns = []
    for part, keys in WATCH.items():
        for k in keys:
            if part in report and k in report[part]:
                now, base = report[part][k], (baseline or {}).get(part, {}).get(k, 0)
                if now > base:
                    warns.append(f"{part}.{k}: {now:,} (알려진 수준 {base:,})")
    return warns


def render_text(report, warns, today=None):
    lines = [f"자료 품질 점검 {today or date.today().isoformat()}  (설명: docs/DATA_QUALITY.md)", ""]
    for part, vals in report.items():
        lines.append(f"[{part}]")
        lines += [f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}" for k, v in vals.items()]
    lines += ["", "경고 " + (f"{len(warns)}건" if warns else "없음 (새 문제 없음)")]
    lines += [f"  - {w}" for w in warns]
    return "\n".join(lines) + "\n"


def write_report(report, warns, data=DATA, today=None):
    data = Path(data)
    payload = {"date": today or date.today().isoformat(), "warnings": warns, "report": report}
    (data / "data_quality_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    (data / "data_quality_report.txt").write_text(render_text(report, warns, today), encoding="utf-8")


def load_baseline(data=DATA):
    p = Path(data) / "data_quality_baseline.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# ---------------------------------------------------------------- 고치기 (저장소 자료)
def fix_repo(data=DATA):
    """저장소 주간 가격 파일 둘의 한 주짜리 잘못된 가격을 고친다. 몇 줄을 고쳤는지 돌려준다."""
    out = {}
    p = Path(data) / "weekly_prices.csv.gz"
    if p.exists():
        w = pd.read_csv(p, dtype={"symbol": str})
        w, n = clean_bad_ticks(w, volume="volume", open_col="open")
        if n:
            w.sort_values(["symbol", "session"]).to_csv(p, index=False, compression="gzip")
        out["weekly_prices"] = n
    p = Path(data) / "delisted_weekly.csv.gz"
    if p.exists():
        d = pd.read_csv(p, dtype={"symbol": str})
        d, n = clean_bad_ticks(d, order="week")
        if n:
            d.sort_values(["cik", "week"]).to_csv(p, index=False, compression="gzip")
        out["delisted_weekly"] = n
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="자료 품질 점검·고침")
    ap.add_argument("--fix", action="store_true")
    ap.add_argument("--fix-warehouse", action="store_true")
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--no-warehouse", action="store_true", help="창고 점검을 건너뜀")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if a.fix:
        print("고친 줄 수:", fix_repo())
    wh = None
    if not a.no_warehouse:
        try:
            from data_warehouse import config
            wh = config.root()
        except Exception:
            wh = None
    if a.fix_warehouse:
        from data_warehouse import repair
        print("창고 고침:", repair.run_all())
    report = run_audit(DATA, wh)
    baseline = load_baseline()
    warns = compare(report, baseline)
    if a.save_baseline:
        BASELINE.write_text(json.dumps({p: {k: report[p][k] for k in ks if k in report[p]} for p, ks in WATCH.items() if p in report}, ensure_ascii=False, indent=1), encoding="utf-8")
        warns = []
    write_report(report, warns)
    print(render_text(report, warns))
    return 4 if warns else 0


if __name__ == "__main__":
    sys.exit(main())
