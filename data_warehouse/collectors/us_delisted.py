"""상장폐지(및 야후에 없는) 미국 종목 일봉 보충: stockanalysis.com 공개 시세 API (키 없음, 1.2초 간격, 없는 종목은 빈 응답).
야후에는 없지만 이 곳에는 상장폐지 종목의 일봉(시가·고가·저가·종가·수정종가·거래량)이 남아 있는 경우가 많다.
us_delisted_prices_daily : ticker, date, open, high, low, close, adj_close, volume, source   (야후 일봉과 열 이름이 같음; 배당·분할 열은 없음)
주의: 비공식 공개 주소라 언제든 막히거나 바뀔 수 있다. 막히면 건너뛴다."""
import json
import re
import time

import pandas as pd

from .. import config
from ..config import log, dataset_dir, check_room, StopStep
from ..store import write_parquet

URL = "https://stockanalysis.com/api/symbol/s/{t}/history?range=Max&period=Daily"
COLS = ["ticker", "date", "open", "high", "low", "close", "adj_close", "volume", "source"]
JUNK = re.compile(r"(?:-W|-WT|-U|-R|\.W|\.U|\.R|W|R|U)$")        # 워런트·권리·유닛 꼴 (상장 종목 중 시세 없는 것에서 뺀다)


def parse(body, ticker):
    """응답 JSON -> 표. 순수 함수."""
    d = json.loads(body).get("data") or []
    if isinstance(d, dict):
        d = d.get("data") or []
    if not d:
        return pd.DataFrame(columns=COLS)
    x = pd.DataFrame(d).rename(columns={"t": "date", "o": "open", "h": "high", "l": "low", "c": "close", "a": "adj_close", "v": "volume"})
    x["date"] = pd.to_datetime(x["date"]).dt.date
    for c in COLS[2:-1]:
        x[c] = pd.to_numeric(x.get(c), errors="coerce")
    x.insert(0, "ticker", ticker)
    x["source"] = "stockanalysis"
    return x[COLS].drop_duplicates("date").sort_values("date")


def targets():
    m = pd.read_parquet(config.root() / "us_master" / "data.parquet")
    nd = set(config.load_state("us_prices_daily").get("no_data", []))
    a = m[(m["status"] == "delisted") & m["yahoo_ticker"].isin(nd | set(m.loc[m["first_price"].isna(), "yahoo_ticker"]))]
    b = m[(m["status"] == "listed") & m["yahoo_ticker"].isin(nd) & ~m["ticker"].str.contains(JUNK) & ~m["ticker"].str.contains(r"[-.]")]
    return [t for t in dict.fromkeys(list(a["ticker"]) + list(b["ticker"])) if re.fullmatch(r"[A-Z][A-Z0-9]{0,5}", t)]


def run(deadline=None, batch=100, pause=1.2):
    out = dataset_dir("us_delisted_prices_daily")
    st = config.load_state("us_delisted")
    done, empty, n = set(st.get("done", [])), set(st.get("empty", [])), st.get("batches", 0)
    todo = [t for t in targets() if t not in done]
    log(f"us_delisted: 대상 {len(todo)}개 남음")
    blocked = 0
    for i in range(0, len(todo), batch):
        if deadline and time.monotonic() > deadline:
            break
        check_room(expected_bytes=20 * 1024 * 1024)
        frames = []
        for t in todo[i:i + batch]:
            try:
                body = config.http_get(URL.format(t=t), tries=3, sleep=pause)
            except RuntimeError:
                blocked += 1
                if blocked >= 20:
                    log("us_delisted: 응답이 계속 실패해 멈춤 (이어받기 가능)")
                    return {"status": "skipped", "detail": "차단/오류"}
                continue
            blocked = 0
            f = parse(body, t) if body else pd.DataFrame(columns=COLS)
            if len(f):
                frames.append(f)
            else:
                empty.add(t)
            done.add(t)
        n += 1
        if frames:
            write_parquet(pd.concat(frames, ignore_index=True), out / f"b_{n:05d}.parquet", sort=["ticker", "date"])
        st.update(done=sorted(done), empty=sorted(empty), batches=n)
        config.save_state("us_delisted", st)
        log(f"us_delisted: {len(done)}개 처리, 자료 없음 {len(empty)}개")
    return {"status": "ok"}
