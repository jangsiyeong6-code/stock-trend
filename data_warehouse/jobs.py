"""수집 작업 목록. 각 작업은 독립적이고 멱등(이어받기 가능)이며 한도 초과(StopStep) 시 정상적으로 멈춘다."""
import os
import time
from pathlib import Path

import pandas as pd

from . import config
from .config import log, root, StopStep, MissingUA


def job_us_master(**_):
    from .collectors import us_master
    pr = price_ranges("us_prices_daily") or {}
    for t, (a, b) in (price_ranges("us_delisted_prices_daily") or {}).items():     # 야후에 없던 종목은 보충 자료의 범위로
        pr.setdefault(t.replace(".", "-"), (a, b))
    us_master.run(price_range=pr)


def price_ranges(dataset):
    import duckdb
    d = root() / dataset
    if not d.exists() or not list(d.rglob("*.parquet")):
        return None
    con = duckdb.connect()
    r = con.execute(f"select ticker, min(date), max(date) from read_parquet('{d.as_posix()}/**/*.parquet') group by 1").fetchall()
    return {t: (a, b) for t, a, b in r}


def us_universe():
    p = root() / "us_master" / "data.parquet"
    if not p.exists():
        job_us_master()
    m = pd.read_parquet(p, columns=["yahoo_ticker", "status"])
    return sorted(m["yahoo_ticker"].dropna().unique())


def weekly_prices(dataset, universe, days, deadline, extra_full=None):
    """주간 갱신 공통: (1) 처음 보는 종목은 전체 기간으로 받고 (2) 시세가 있던 종목은 최근 days 일만 받아 incr_ 파일로 붙인다.
    시세가 없던 종목(no_data)과 아직 시도하지 않은 종목은 건드리지 않는다 (야후가 없는 종목 요청에 요청 한도를 건다)."""
    from .collectors import yf_daily
    base = config.load_state(dataset)
    seen = set(base.get("done", []))
    new = [t for t in universe if t not in seen]
    if new:
        yf_daily.collect(dataset, new, deadline=deadline)                       # 새 상장: 전체 기간 (기본 상태 파일에 기록)
        base = config.load_state(dataset)
    have = [t for t in base.get("done", []) if t not in set(base.get("no_data", [])) and t in set(universe) | set(extra_full or [])]
    start = (pd.Timestamp.today() - pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    yf_daily.collect(dataset, have, batch=200, start=start, tag=f"_incr_{time.strftime('%Y%m%d')}", deadline=deadline)
    from . import repair
    config.log(f"{dataset}: 갱신 파일이 앞선 파일과 겹친 줄 정리 {repair.dedupe_dataset(dataset)}")     # 같은 (종목, 날짜) 는 나중 값만


def job_us_prices(incremental_days=None, deadline=None, **_):
    from .collectors import yf_daily
    tick = us_universe()
    if incremental_days:
        weekly_prices("us_prices_daily", tick, incremental_days, deadline)
    else:
        yf_daily.collect("us_prices_daily", tick, deadline=deadline)
    job_us_master()                                            # 첫·마지막 가격일 갱신


def job_us_prices_retry(deadline=None, **_):
    from .collectors import yf_daily
    yf_daily.collect("us_prices_daily", us_universe(), deadline=deadline, retry_missing=True)
    job_us_master()


def job_sec(refresh=False, **_):
    from .collectors import sec_bulk
    sec_bulk.run(refresh=refresh)


def job_etf_index(incremental_days=None, deadline=None, **_):
    from . import lists
    from .collectors import yf_daily
    tick = list(dict.fromkeys(lists.ETFS + lists.INDEXES + lists.FX + lists.FUTURES))
    if incremental_days:
        weekly_prices("etf_index_daily", tick, incremental_days, deadline)
    else:
        yf_daily.collect("etf_index_daily", tick, deadline=deadline)


def job_korea(deadline=None, incremental_days=None, **_):
    from .collectors import korea
    return korea.run(deadline=deadline, incremental_days=incremental_days)


def job_kr_naver(deadline=None, **_):
    from .collectors import korea
    return korea.naver_fill(deadline=deadline)


def job_us_delisted(deadline=None, **_):
    from .collectors import us_delisted
    return us_delisted.run(deadline=deadline)


def job_crypto(incremental_days=None, deadline=None, **_):
    from .collectors import crypto
    return crypto.incremental(incremental_days, deadline) if incremental_days else crypto.run()


def job_fred(deadline=None, **_):
    from .collectors import macro
    return macro.fred(deadline=deadline)


def job_treasury(**_):
    from .collectors import macro
    return macro.treasury()


def job_french(**_):
    from .collectors import macro
    return macro.french()


def job_cboe(**_):
    from .collectors import macro
    return macro.cboe()


def job_finra(deadline=None, incremental_days=None, **_):
    from .collectors import macro
    return macro.finra_daily(deadline=deadline, months_back=1 if incremental_days else None)


def job_financials(**_):
    """재무제표(financials, financials_facts): sec_facts 에서 만든다. 인터넷 요청 없음, 이어하기 가능."""
    import collect_financials
    collect_financials.build()
    collect_financials.write_summary()


def job_imports(**_):
    from .collectors import imports
    return imports.run()


JOBS = {"us_master": job_us_master, "us_prices": job_us_prices, "us_prices_retry": job_us_prices_retry, "sec": job_sec, "etf_index": job_etf_index, "korea": job_korea, "kr_naver": job_kr_naver, "us_delisted": job_us_delisted,
        "crypto": job_crypto, "fred": job_fred, "treasury": job_treasury, "french": job_french, "cboe": job_cboe, "imports": job_imports, "financials": job_financials, "finra": job_finra}


def run_job(name, **kw):
    try:
        res = JOBS[name](**kw)
        return dict(res) if isinstance(res, dict) else {"status": "ok"}
    except MissingUA as e:
        log(f"{name}: {e}")
        return {"status": "skipped", "detail": str(e)}
    except StopStep as e:
        log(f"{name}: 멈춤 — {e}")
        return {"status": "stopped", "detail": str(e)}


SEC_REFRESH_DAYS = 100


def weekly(minutes=40, today=None):
    """주간 증분: 새 주의 자료만 덧붙인다. 작업마다 격리(하나가 실패해도 다음은 돈다), 전체 시간 제한, 창고가 없으면 건너뜀."""
    if not (os.environ.get(config.ENV_DIR) or config.DEFAULT_DIR) or not Path(os.environ.get(config.ENV_DIR) or config.DEFAULT_DIR).exists():
        return {"status": "skipped", "detail": "창고 폴더가 없음 (처음 한 번 python -m data_warehouse collect 로 받기)"}
    t0 = time.monotonic()
    end = t0 + minutes * 60
    plan = [("imports", {}), ("us_master", {}), ("us_prices", {"incremental_days": 14}), ("etf_index", {"incremental_days": 14}),
            ("korea", {"incremental_days": 14}), ("crypto", {"incremental_days": 10}), ("fred", {}), ("treasury", {}), ("cboe", {}), ("french", {}), ("finra", {"incremental_days": 1})]
    results = {}
    from .collectors import sec_bulk
    if sec_bulk.stale_days() > SEC_REFRESH_DAYS or config.load_state("build_sec").get("active"):
        plan.append(("sec", {"refresh": True}))               # 분기에 한 번쯤 SEC 일괄 파일을 새로 받아 바꿔 끼운다
    for name, kw in plan:
        if time.monotonic() > end:
            results[name] = {"status": "skipped", "detail": "시간 제한"}
            continue
        try:
            results[name] = run_job(name, deadline=end, **kw)
        except Exception as e:  # noqa: BLE001 - 격리가 목적
            results[name] = {"status": "failed", "detail": f"{type(e).__name__}: {config.scrub(str(e))[:120]}"}
    try:
        from . import catalog, derive
        derive.no_data_tickers()
        catalog.build(write_repo=False, samples=False)
        derive.build_duckdb()
    except Exception as e:  # noqa: BLE001
        results["catalog"] = {"status": "failed", "detail": f"{type(e).__name__}"}
    bad = [n for n, r in results.items() if r.get("status") == "failed"]
    log("주간 창고 갱신: " + ", ".join(f"{n}={r.get('status')}" for n, r in results.items()))
    return {"status": "failed" if len(bad) == len(results) else "ok", "results": results, "failed": bad}
