"""load(name, **filters) -> pandas DataFrame.

    load("us_prices_daily", ticker="AAPL", start="2020-01-01")
    load("fred_series", series_id=["DGS10", "DGS2"], columns=["series_id", "date", "value"])
    load("sec_facts", cik=320193, tag="Assets", filed_before="2023-01-01")
    load("us_master", where="status = 'delisted'", limit=100)

열 이름=값(또는 값 목록)은 같은지 비교, start/end 는 그 데이터셋의 날짜 열(카탈로그의 date_col) 범위, filed_before 는 같은 날짜 열이
그 날짜 '이하'인 것만(시점 정확한 분석용), where 는 DuckDB SQL 조건(직접 쓴 것만 넣을 것), columns 는 가져올 열, limit 는 행 수 제한."""
import re

import duckdb

from .config import root
from .meta import DATASETS

RESERVED = {"columns", "start", "end", "limit", "where", "filed_before", "latest_only"}


def _ident(x):
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", x):
        raise ValueError(f"열 이름이 올바르지 않음: {x}")
    return f'"{x}"'


def parquet_glob(name):
    d = root() / name
    if not d.exists() or not list(d.rglob("*.parquet")):
        raise FileNotFoundError(f"데이터셋 '{name}' 이(가) 창고({root()})에 없음. python -m data_warehouse status 로 확인")
    return d.as_posix() + "/**/*.parquet"


def build_query(name, schema_cols, columns=None, start=None, end=None, limit=None, where=None, filed_before=None, **filters):
    """(sql, params). 순수 함수 (시험 대상). schema_cols: 실제 열 이름 목록."""
    meta = DATASETS.get(name, {})
    dc = meta.get("date_col")
    key = meta.get("key")
    conds, params = [], []
    for col, val in filters.items():
        if col not in schema_cols:
            raise KeyError(f"'{name}' 에 '{col}' 열이 없음 (있는 열: {', '.join(schema_cols)})")
        if isinstance(val, (list, tuple, set)):
            conds.append(f"{_ident(col)} in ({', '.join('?' for _ in val)})")
            params += list(val)
        else:
            conds.append(f"{_ident(col)} = ?")
            params.append(val)
    for cond, v in ((">=", start), ("<=", end), ("<=", filed_before)):
        if v is not None:
            if not dc or dc not in schema_cols:
                raise KeyError(f"'{name}' 은(는) 날짜 열이 없어 start/end/filed_before 를 쓸 수 없음")
            conds.append(f"{_ident(dc)} {cond} cast(? as timestamp)")
            params.append(str(v))
    if where:
        conds.append(f"({where})")
    sel = ", ".join(_ident(c) for c in columns) if columns else "*"
    if columns:
        bad = [c for c in columns if c not in schema_cols]
        if bad:
            raise KeyError(f"없는 열: {bad}")
    g = parquet_glob(name)
    dedup = bool(key) and all(k in schema_cols for k in key)
    src = f"read_parquet('{g}', union_by_name=true, filename=true)" if dedup else f"read_parquet('{g}', union_by_name=true)"
    w = (" where " + " and ".join(conds)) if conds else ""
    if dedup:
        part = ", ".join(_ident(k) for k in key)
        sql = (f"select {sel} from (select *, row_number() over (partition by {part} order by filename desc) as _rn from {src}{w}) "
               f"where _rn = 1")
        if not columns:
            sql = f"select * exclude (filename, _rn) from (select *, row_number() over (partition by {part} order by filename desc) as _rn from {src}{w}) where _rn = 1"
    else:
        sql = f"select {sel} from {src}{w}"
    if limit:
        sql += f" limit {int(limit)}"
    return sql, params


def load(name, **kw):
    g = parquet_glob(name)
    con = duckdb.connect()
    cols = [r[0] for r in con.execute(f"describe select * from read_parquet('{g}', union_by_name=true)").fetchall()]
    sql, params = build_query(name, cols, **kw)
    return con.execute(sql, params).df()
