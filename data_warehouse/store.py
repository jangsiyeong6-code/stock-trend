"""Parquet 쓰기 도구: 원자적 저장(임시 파일 -> 교체), zstd 압축."""
import os
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .config import dataset_dir


def write_parquet(df, path, sort=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if sort:
        df = df.sort_values(sort, kind="stable")
    tmp = path.with_suffix(".tmp")
    pq.write_table(pa.Table.from_pandas(df.reset_index(drop=True), preserve_index=False), tmp, compression="zstd", compression_level=6)
    os.replace(tmp, path)
    return path


def write_dataset(name, df, filename="data.parquet", sort=None, replace=True):
    """작은 데이터셋 하나를 통째로 쓴다 (replace=True 면 기존 parquet 를 지운다)."""
    d = dataset_dir(name)
    if replace:
        for old in d.rglob("*.parquet"):
            if old.name != filename:
                old.unlink()
    return write_parquet(df, d / filename, sort=sort)


def dataset_files(name):
    from .config import root
    d = root() / name
    return sorted(d.rglob("*.parquet")) if d.exists() else []
