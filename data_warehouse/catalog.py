"""카탈로그: 실제 파일을 읽어 행 수·기간·크기·최근 갱신을 채우고 meta.py 의 설명과 합쳐 catalog.json 으로 쓴다."""
import json
from datetime import datetime
from pathlib import Path

import duckdb

from . import config
from .config import root, PKG_DIR
from .meta import DATASETS

CATALOG_REPO = PKG_DIR / "catalog.json"
SAMPLES = PKG_DIR / "samples"


def dataset_files(name):
    d = root() / name
    return sorted(d.rglob("*.parquet")) if d.exists() else []


def glob_of(name):
    return (root() / name).as_posix() + "/**/*.parquet"


def describe(name, meta=None, con=None):
    """한 데이터셋의 실제 통계 + 설명. 파일이 없으면 status='absent'."""
    meta = meta if meta is not None else DATASETS.get(name, {})
    files = dataset_files(name)
    out = {"name": name, **{k: meta.get(k) for k in ("group", "ko", "en", "source", "freq", "date_col", "key", "pit", "gaps", "note")}}
    if not files:
        out.update(status="absent", rows=0, size_bytes=0, columns=[], start=None, end=None, last_update=None, files=0)
        return out
    con = con or duckdb.connect()
    g = glob_of(name)
    cols = con.execute(f"describe select * from read_parquet('{g}', union_by_name=true)").fetchall()
    rows = con.execute(f"select count(*) from read_parquet('{g}', union_by_name=true)").fetchone()[0]
    dc = meta.get("date_col")
    start = end = None
    if dc and any(c[0] == dc for c in cols):
        start, end = con.execute(f'select min("{dc}"), max("{dc}") from read_parquet(\'{g}\', union_by_name=true)').fetchone()
    last = max(f.stat().st_mtime for f in files)
    out.update(status="ok", rows=int(rows), size_bytes=sum(f.stat().st_size for f in files), files=len(files),
               columns=[{"name": c[0], "type": c[1]} for c in cols], start=str(start)[:10] if start is not None else None,
               end=str(end)[:10] if end is not None else None, last_update=datetime.fromtimestamp(last).strftime("%Y-%m-%d"))
    return out


def build(write=True, samples=True, write_repo=True):
    con = duckdb.connect()
    names = list(DATASETS)
    extra = sorted(p.name for p in root().iterdir() if p.is_dir() and not p.name.startswith("_") and p.name not in DATASETS) if root().exists() else []
    cat = {"generated": datetime.now().strftime("%Y-%m-%d %H:%M"), "warehouse_dir": "(STOCK_DATA_DIR 또는 C:\\stock-data)", "datasets": {}}
    for n in names + extra:
        cat["datasets"][n] = describe(n, DATASETS.get(n, {"ko": "(설명 없음)", "en": "(no description)"}), con)
    cat["total_bytes"] = sum(d["size_bytes"] for d in cat["datasets"].values())
    cat["free_bytes"] = config.free_bytes()
    if write or not write_repo:
        text = json.dumps(cat, ensure_ascii=False, indent=1, default=str)
        (root() / "catalog.json").write_text(text, encoding="utf-8")
        if write_repo:
            CATALOG_REPO.write_text(text, encoding="utf-8")
    if samples:
        make_samples(cat, con)
    return cat


def make_samples(cat, con, n=20):
    SAMPLES.mkdir(exist_ok=True)
    for name, d in cat["datasets"].items():
        if d["status"] != "ok":
            continue
        df = con.execute(f"select * from read_parquet('{glob_of(name)}', union_by_name=true) limit {n}").df()
        df.to_csv(SAMPLES / f"{name}.csv", index=False, encoding="utf-8-sig")


def load_catalog():
    f = root() / "catalog.json"
    if not f.exists():
        f = CATALOG_REPO
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def fmt_size(b):
    return f"{b / 1e9:.2f}GB" if b >= 1e9 else f"{b / 1e6:.1f}MB" if b >= 1e5 else f"{b / 1e3:.0f}KB"


def status_text(cat=None):
    cat = cat or build(write=False, samples=False)
    lines = [f"창고 위치: {root()}", f"카탈로그 생성: {cat['generated']}", ""]
    lines.append(f"{'이름':28} {'행 수':>13} {'크기':>9}  {'기간':23} 최근갱신   상태")
    for n, d in cat["datasets"].items():
        per = f"{d['start']} – {d['end']}" if d.get("start") else ""
        lines.append(f"{n:28} {d['rows']:>13,} {fmt_size(d['size_bytes']):>9}  {per:23} {d.get('last_update') or '-':10} {d['status']}")
    lines.append("")
    lines.append(f"합계 {fmt_size(cat['total_bytes'])} (상한 {config.CAP_GB:.0f}GB), C: 여유 {fmt_size(config.free_bytes())}")
    return "\n".join(lines)
