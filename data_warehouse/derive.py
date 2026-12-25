"""이미 받은 자료에서 만드는 작은 표들 + DuckDB 파일."""
import duckdb
import pandas as pd

from . import config, catalog
from .config import root, log
from .meta import DATASETS
from .store import write_dataset


def shares_outstanding():
    d = root() / "sec_facts"
    if not list(d.glob("*.parquet")):
        return {"status": "skipped", "detail": "sec_facts 없음"}
    con = duckdb.connect()
    df = con.execute(f"""select cik, period_end as cover_date, value as shares, filed, form, accn
        from read_parquet('{d.as_posix()}/*.parquet') where tag = 'EntityCommonStockSharesOutstanding' and value > 0""").df()
    write_dataset("us_shares_outstanding", df.sort_values(["cik", "filed"]))
    log(f"us_shares_outstanding {len(df):,}행")
    return {"status": "ok"}


def no_data_tickers():
    rows = []
    for ds in ("us_prices_daily", "etf_index_daily", "kr_prices_daily"):
        st = config.load_state(ds)
        rows += [{"dataset": ds, "ticker": t} for t in st.get("no_data", [])]
    for f in sorted((root() / "_state").glob(f"us_prices_daily_incr_*.json")) if (root() / "_state").exists() else []:
        pass
    if rows:
        write_dataset("us_no_data_tickers", pd.DataFrame(rows))
    return {"status": "ok"}


def build_duckdb(path=None):
    """warehouse.duckdb: 각 데이터셋을 SQL 뷰로 묶는다. 폴더를 옮겼다면 다시 실행."""
    path = path or root() / "warehouse.duckdb"
    con = duckdb.connect(str(path))
    n = 0
    for name in sorted(p.name for p in root().iterdir() if p.is_dir() and not p.name.startswith("_")):
        files = catalog.dataset_files(name)
        if not files:
            continue
        g = catalog.glob_of(name)
        key = DATASETS.get(name, {}).get("key")
        cols = [r[0] for r in duckdb.connect().execute(f"describe select * from read_parquet('{g}', union_by_name=true)").fetchall()]
        if key and all(k in cols for k in key) and any(f.name.startswith("incr_") for f in files):
            part = ", ".join(f'"{k}"' for k in key)
            sql = (f"select * exclude (filename, _rn) from (select *, row_number() over (partition by {part} order by filename desc) as _rn "
                   f"from read_parquet('{g}', union_by_name=true, filename=true)) where _rn = 1")
        else:
            sql = f"select * from read_parquet('{g}', union_by_name=true)"
        con.execute(f'create or replace view "{name}" as {sql}')
        n += 1
    con.close()
    log(f"DuckDB 뷰 {n}개 -> {path}")
    return path
