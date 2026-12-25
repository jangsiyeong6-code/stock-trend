"""거시지표(FRED 공개 CSV, 키 없음) -> 주간 표. 규칙 기반, AI/LLM 호출 없음.

    python collect_macro.py            -> data/macro_weekly.csv   (주 x 지표: 그 주 금요일 장 마감 시점에 '이미 공개돼 있던' 가장 최근 값)

지표                설명                                       빈도   공개 지연(일)  비고
DGS10, DGS2        미국채 10년·2년 금리                         일     1            다음 날 오후 공개
T10Y2Y, T10Y3M     10년-2년, 10년-3개월 금리차                  일     1
BAA10Y             Baa 회사채 - 10년 국채 스프레드 (전 기간)     일     1            기존 연구가 쓰는 신용 스프레드
BAMLH0A0HYM2       하이일드 스프레드 (공개 CSV 는 최근 3년만)    일     1            라이선스로 과거가 잘림 (그 기간만 쓸 수 있다)
VIXCLS             VIX 종가                                    일     1
DTWEXBGS           달러 광의지수                                일     7            주 단위로 늦게 올라옴
NFCI               시카고 연은 금융여건지수                      주     5            금요일 값, 다음 주 수요일 공개 (과거 값이 매주 다시 계산됨: 약한 선견 가능)
ICSA               신규 실업수당 청구                           주     5            토요일 끝나는 주 값, 그 다음 목요일 공개 (그 주 금요일 시점엔 직전 주 값)
UNRATE             실업률                                       월     35           그 달 값은 다음 달 첫 금요일쯤 공개 -> 달의 1일 + 35일 (보수적)
SAHMREALTIME       Sahm 규칙 침체 지표(실시간)                   월     35

'공개 지연' = 값의 날짜 + 지연일 이 지난 뒤에야 그 값을 쓸 수 있다고 본다. 한 주의 값은 그 주 금요일까지 쓸 수 있던 가장 최근 값이다
(예측에는 이 값만 쓴다: 그 주 금요일 종가 시점의 정보). FRED 는 수정된 최신 값을 주므로 ICSA 같은 지표의 '당시 첫 발표값'과 조금 다를 수 있다 (한계).
"""
import io
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
OUT = ROOT / "data" / "macro_weekly.csv"
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={id}"
UA = "stock-trend-research/1.0 (github.com/jangsiyeong6-code/stock-trend)"
START = "1999-01-03"

# 지표 -> 공개 지연(일)
SERIES = {"DGS10": 1, "DGS2": 1, "T10Y2Y": 1, "T10Y3M": 1, "BAA10Y": 1, "BAMLH0A0HYM2": 1, "VIXCLS": 1,
          "DTWEXBGS": 7, "NFCI": 5, "ICSA": 5, "UNRATE": 35, "SAHMREALTIME": 35}


def fetch_series(sid, opener=urllib.request.urlopen, sleep=time.sleep, tries=4):
    """FRED CSV 하나 -> Series(날짜 -> 값, 빈 값 '.' 은 뺀다). 재시도 지수 백오프."""
    req = urllib.request.Request(URL.format(id=sid), headers={"User-Agent": UA})
    delay = 2.0
    for i in range(tries):
        try:
            with opener(req, timeout=60) as r:
                text = r.read().decode("utf-8", "replace")
            return parse_csv(text, sid)
        except (urllib.error.URLError, TimeoutError, OSError, ValueError):
            if i == tries - 1:
                raise
            sleep(delay)
            delay *= 2


def parse_csv(text, sid):
    df = pd.read_csv(io.StringIO(text), na_values=[".", ""])
    if df.shape[1] != 2:
        raise ValueError(f"{sid}: 열이 2개가 아님")
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    s = df.dropna().set_index("date")["value"].astype(float)
    if s.empty:
        raise ValueError(f"{sid}: 값 없음")
    return s


def to_weekly(series, lag_days, weeks):
    """일(또는 주·월) 관측 -> 주간(일요일 시작) as-of 값. 주 t 의 값 = 날짜+지연일 <= 그 주 금요일(t+5일) 인 가장 최근 관측."""
    s = series.sort_index()
    avail = s.index + pd.Timedelta(days=lag_days)
    cutoff = weeks + pd.Timedelta(days=5)
    pos = avail.searchsorted(cutoff, side="right") - 1          # avail 이 정렬돼 있다 (날짜+고정일)
    vals = pd.Series([s.iloc[p] if p >= 0 else float("nan") for p in pos], index=weeks)
    return vals


def build(fetch=fetch_series, existing=None, weeks=None, today=None, log=print):
    """지표별로 따로 받는다: 실패한 지표는 이전 파일의 열을 그대로 두고(없으면 뺀다) 나머지는 갱신. -> (표, {지표: 상태})"""
    today = pd.Timestamp(today or pd.Timestamp.today()).normalize()
    if weeks is None:
        weeks = pd.date_range(START, today - pd.Timedelta(days=(today.weekday() + 1) % 7), freq="7D")
        weeks = weeks[weeks + pd.Timedelta(days=6) < today]                  # 끝난 주만
    cols, status = {}, {}
    for sid, lag in SERIES.items():
        try:
            s = fetch(sid)
            cols[sid] = to_weekly(s, lag, weeks)
            status[sid] = {"status": "ok", "first": str(s.index.min().date()), "last": str(s.index.max().date())}
        except Exception as exc:                                              # noqa: BLE001 - 지표 하나의 실패가 다른 지표를 막지 않는다
            status[sid] = {"status": "failed", "detail": f"{type(exc).__name__}: {str(exc)[:80]}"}
            if existing is not None and sid in existing.columns:
                cols[sid] = existing[sid].reindex(weeks)
                status[sid]["detail"] += " (이전 값 유지)"
        log(f"  {sid}: {status[sid]['status']}")
    out = pd.DataFrame(cols, index=weeks)
    out.index.name = "week"
    return out, status


def run(log=print):
    existing = pd.read_csv(OUT, index_col=0, parse_dates=True) if OUT.exists() else None
    out, status = build(existing=existing, log=log)
    ok = [k for k, v in status.items() if v["status"] == "ok"]
    if not ok:
        raise RuntimeError("FRED 에서 받은 지표가 하나도 없음")
    out.round(4).to_csv(OUT)
    return {"series_ok": len(ok), "series_failed": [k for k in status if k not in ok], "weeks": int(len(out)), "last_week": str(out.index.max().date())}


if __name__ == "__main__":
    import json
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print(json.dumps(run(), ensure_ascii=False, indent=1))
