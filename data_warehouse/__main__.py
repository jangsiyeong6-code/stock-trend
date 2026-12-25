import argparse
import sys

from . import jobs


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m data_warehouse", description="로컬 주식 자료 창고 (기본 위치 C:\\stock-data, 환경 변수 STOCK_DATA_DIR 로 바꿈)")
    ap.add_argument("cmd", choices=["status", "collect", "catalog", "duckdb", "weekly", "jobs", "docs"], help="status=요약 보기, collect=수집, catalog=카탈로그 다시 만들기, duckdb=SQL 파일 만들기, weekly=주간 증분")
    ap.add_argument("names", nargs="*", help="collect 할 작업 이름 (생략하면 전부)")
    ap.add_argument("--minutes", type=float, default=40, help="weekly 시간 제한(분)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from . import catalog, derive
    if a.cmd == "jobs":
        print("\n".join(jobs.JOBS))
    elif a.cmd == "collect":
        for n in a.names or list(jobs.JOBS):
            print(n, jobs.run_job(n))
    elif a.cmd == "status":
        cat = catalog.load_catalog()
        print(catalog.status_text(catalog.build(write=False, samples=False)))
    elif a.cmd == "catalog":
        derive.shares_outstanding()
        derive.no_data_tickers()
        cat = catalog.build()
        print(catalog.status_text(cat))
    elif a.cmd == "docs":
        from . import docs_table
        print(docs_table.update())
    elif a.cmd == "duckdb":
        print(derive.build_duckdb())
    elif a.cmd == "weekly":
        res = jobs.weekly(minutes=a.minutes)
        print(res)
        return {"ok": 0, "skipped": 3}.get(res.get("status"), 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
