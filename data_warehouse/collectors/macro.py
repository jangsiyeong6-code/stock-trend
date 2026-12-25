"""거시·시장 보조 자료 (모두 무료·키 없음):
  fred_series / fred_meta : FRED 지표 수백 개 (긴 표: series_id, date, value). 값은 '최신 수정치' (당시 첫 발표값이 아님).
  treasury_yield_curve    : 미 재무부 일별 수익률 곡선 (1990-)
  fama_french             : Ken French 라이브러리 팩터·업종 수익률 (일별/월별)
  cboe_indexes            : CBOE 지수 (VIX 계열, SKEW, VVIX, PUT, BXM, 상관관계지수 등) 일별
"""
import io
import re
import time
import zipfile
from datetime import date

import pandas as pd

from .. import config
from ..config import log, root
from ..store import write_dataset


# ---------------------------------------------------------------- FRED
def fred(deadline=None):
    import collect_macro as cm                                  # 저장소의 기존 FRED 내려받기·재시도 로직을 그대로 쓴다
    from ..fred_series import series
    raw = root() / "_raw" / "fred"
    raw.mkdir(parents=True, exist_ok=True)
    meta, parts = [], []
    for sid, title, grp in series():
        f = raw / f"{sid}.csv"
        status = "ok"
        refresh = f.exists() and time.time() - f.stat().st_mtime > 6 * 86400
        if not f.exists() or refresh:
            if deadline and time.monotonic() > deadline:
                status = "skipped_time"
            else:
                try:
                    s = cm.fetch_series(sid)
                    s.rename("value").rename_axis("date").to_csv(f)
                    time.sleep(0.4)
                except Exception as e:  # noqa: BLE001
                    status = f"failed:{type(e).__name__}"
        if f.exists():
            try:
                x = pd.read_csv(f, parse_dates=["date"])
                x["series_id"] = sid
                x["date"] = x["date"].dt.date
                parts.append(x[["series_id", "date", "value"]])
                meta.append({"series_id": sid, "title": title, "grp": grp, "start": x["date"].min() if len(x) else None,
                             "end": x["date"].max() if len(x) else None, "rows": len(x), "status": "ok" if status.startswith("skipped") else status})
                continue
            except (ValueError, KeyError):
                status = "failed:parse"
        meta.append({"series_id": sid, "title": title, "grp": grp, "start": None, "end": None, "rows": 0, "status": status})
    if not parts:
        return {"status": "skipped", "detail": "FRED 에서 한 개도 못 받음"}
    write_dataset("fred_series", pd.concat(parts, ignore_index=True), sort=["series_id", "date"])
    write_dataset("fred_meta", pd.DataFrame(meta))
    bad = [m["series_id"] for m in meta if m["status"].startswith("failed")]
    log(f"FRED {len(parts)}개 저장, 실패 {len(bad)}개: {bad[:20]}")
    return {"status": "ok"}


# ---------------------------------------------------------------- Treasury
TREAS = ("https://home.treasury.gov/resource-center/data-chart-center/interest-rates/daily-treasury-rates.csv/{y}/all"
         "?type=daily_treasury_yield_curve&field_tdr_date_value={y}&page&_format=csv")


def parse_treasury(text, year=None):
    df = pd.read_csv(io.StringIO(text))
    df.columns = [re.sub(r"\s+", "", c).lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.date
    return df.dropna(subset=["date"])


def treasury(**_):
    frames = []
    for y in range(1990, date.today().year + 1):
        b = config.http_get(TREAS.format(y=y), sleep=0.5)
        if b:
            frames.append(parse_treasury(b.decode("utf-8", "replace"), y))
    if not frames:
        return {"status": "skipped", "detail": "재무부 응답 없음"}
    df = pd.concat(frames, ignore_index=True)
    for c in df.columns:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    write_dataset("treasury_yield_curve", df.drop_duplicates("date").sort_values("date"))
    log(f"treasury_yield_curve {len(df):,}행")
    return {"status": "ok"}


# ---------------------------------------------------------------- Fama-French
FF = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/{}_CSV.zip"
FF_FILES = ["F-F_Research_Data_Factors_daily", "F-F_Research_Data_5_Factors_2x3_daily", "F-F_Momentum_Factor_daily",
            "F-F_Research_Data_Factors", "F-F_Research_Data_5_Factors_2x3", "F-F_Momentum_Factor", "49_Industry_Portfolios_daily",
            "49_Industry_Portfolios", "10_Industry_Portfolios_daily", "25_Portfolios_5x5_Daily", "F-F_ST_Reversal_Factor_daily", "F-F_LT_Reversal_Factor_daily"]


def parse_french(text, max_blocks=2):
    """Ken French CSV (여러 블록이 한 파일에 있음) -> 긴 표 (block, date, name, value). 값 -99.99/-999 는 결측. 순수 함수."""
    lines, blocks, cur, header = text.splitlines(), [], [], None
    for i, ln in enumerate(lines):
        parts = [p.strip() for p in ln.split(",")]
        if parts and re.fullmatch(r"\d{6}|\d{8}", parts[0]) and len(parts) > 1:
            cur.append(parts)
        else:
            if cur:
                blocks.append((header, cur))
                cur = []
            if len(parts) > 2 and not parts[0]:
                header = parts[1:]
    if cur:
        blocks.append((header, cur))
    out = []
    for b, (hdr, rows) in enumerate(blocks[:max_blocks]):
        n = len(rows[0]) - 1
        names = hdr if hdr and len(hdr) == n else [f"c{k}" for k in range(n)]
        df = pd.DataFrame(rows).iloc[:, :n + 1]
        df.columns = ["date"] + names
        fmt = "%Y%m%d" if len(df["date"].iloc[0]) == 8 else "%Y%m"
        df["date"] = pd.to_datetime(df["date"], format=fmt).dt.date
        long = df.melt("date", var_name="name", value_name="value")
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        long.loc[long["value"] <= -99, "value"] = None
        long.insert(0, "block", b)
        out.append(long)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["block", "date", "name", "value"])


def french(**_):
    parts = []
    for name in FF_FILES:
        b = config.http_get(FF.format(name), sleep=0.5)
        if not b:
            log(f"Fama-French {name} 없음")
            continue
        z = zipfile.ZipFile(io.BytesIO(b))
        txt = z.read(z.namelist()[0]).decode("latin-1")
        df = parse_french(txt)
        df.insert(0, "file", name)
        parts.append(df)
    if not parts:
        return {"status": "skipped", "detail": "Ken French 라이브러리 응답 없음"}
    write_dataset("fama_french", pd.concat(parts, ignore_index=True), sort=["file", "block", "name", "date"])
    return {"status": "ok"}


# ---------------------------------------------------------------- CBOE
CBOE = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{}_History.csv"
CBOE_SYMS = ["VIX", "VIX9D", "VIX3M", "VIX6M", "VIX1Y", "VVIX", "SKEW", "PUT", "BXM", "BXMD", "BFLY", "CNDR", "VXN", "RVX", "VXD", "VXEEM", "OVX", "GVZ",
             "EVZ", "VXEFA", "VXAPL", "VXAZN", "VXGOG", "VXGS", "VXIBM", "COR1M", "COR3M", "COR6M", "COR9M", "COR1Y", "DSPX", "SPXPV", "WPUT", "CLL", "PPUT", "VPD", "VPN", "VOLI"]


def parse_cboe(text, symbol):
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lower() for c in df.columns]
    df["date"] = pd.to_datetime(df[df.columns[0]], errors="coerce").dt.date
    if "close" not in df.columns:
        df["close"] = pd.to_numeric(df[df.columns[1]], errors="coerce")
    for c in ("open", "high", "low"):
        if c not in df.columns:
            df[c] = float("nan")
    df.insert(0, "symbol", symbol)
    return df.dropna(subset=["date"])[["symbol", "date", "open", "high", "low", "close"]]


def cboe(**_):
    parts = []
    for s in CBOE_SYMS:
        try:
            b = config.http_get(CBOE.format(s), sleep=0.3, tries=2)
        except RuntimeError:
            b = None
        if b:
            try:
                parts.append(parse_cboe(b.decode("utf-8", "replace"), s))
            except Exception as e:  # noqa: BLE001
                log(f"CBOE {s} 읽기 실패 {type(e).__name__}")
    if not parts:
        return {"status": "skipped", "detail": "CBOE 응답 없음"}
    df = pd.concat(parts, ignore_index=True)
    write_dataset("cboe_indexes", df, sort=["symbol", "date"])
    log(f"cboe_indexes {df['symbol'].nunique()}개 지수, {len(df):,}행")
    return {"status": "ok"}


# ---------------------------------------------------------------- FINRA 일별 공매도 거래량
FINRA = "https://cdn.finra.org/equity/regsho/daily/CNMSshvol{d}.txt"
FINRA_START = date(2018, 8, 1)


def parse_finra(text):
    df = pd.read_csv(io.StringIO(text), sep="|", dtype=str)
    df = df[df["Date"].str.fullmatch(r"\d{8}", na=False)]
    out = pd.DataFrame({"date": pd.to_datetime(df["Date"], format="%Y%m%d").dt.date, "ticker": df["Symbol"].str.strip(),
                        "short_volume": pd.to_numeric(df["ShortVolume"], errors="coerce"),
                        "short_exempt_volume": pd.to_numeric(df["ShortExemptVolume"], errors="coerce"),
                        "total_volume": pd.to_numeric(df["TotalVolume"], errors="coerce"), "market": df["Market"]})
    return out


def finra_daily(deadline=None, months_back=None):
    """FINRA 일별 공매도 거래량(종목별, 2018-08–). 지난 달까지는 한 번 받으면 끝, 이번 달·지난 달은 매번 다시. 달 단위 파일 -> 이어받기."""
    from ..store import write_parquet
    from ..config import dataset_dir, check_room
    today = date.today()
    out = dataset_dir("finra_short_volume_daily")
    y, m = FINRA_START.year, FINRA_START.month
    if months_back:
        t = today.year * 12 + today.month - 1 - months_back
        y, m = max((FINRA_START.year, FINRA_START.month), (t // 12, t % 12 + 1))
    n = 0
    while (y, m) <= (today.year, today.month):
        target = out / f"m_{y}{m:02d}.parquet"
        recent = (today.year * 12 + today.month) - (y * 12 + m) <= 1
        if not target.exists() or recent:
            if deadline and time.monotonic() > deadline:
                log("FINRA 일별: 시간 제한으로 멈춤 (이어서)")
                break
            check_room(expected_bytes=30 * 1024 * 1024)
            frames = []
            for d in pd.bdate_range(date(y, m, 1), date(y, m, 1) + pd.offsets.MonthEnd(0)):
                if d.date() > today or d.date() < FINRA_START:
                    continue
                try:
                    b = config.http_get(FINRA.format(d=d.strftime("%Y%m%d")), sleep=0.15, tries=3)
                except RuntimeError:
                    b = None
                if b:
                    frames.append(parse_finra(b.decode("utf-8", "replace")))
            if frames:
                write_parquet(pd.concat(frames, ignore_index=True), target, sort=["ticker", "date"])
                n += 1
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    log(f"finra_short_volume_daily: 새로 만든/갱신한 달 {n}개")
    return {"status": "ok"}
