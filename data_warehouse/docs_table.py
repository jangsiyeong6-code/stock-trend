"""docs/DATA_WAREHOUSE.md 의 표를 카탈로그에서 다시 채운다 (<!-- TABLE --> ... <!-- /TABLE --> 사이)."""
import re

from . import catalog
from .config import REPO

DOC = REPO / "docs" / "DATA_WAREHOUSE.md"
GROUP_ORDER = ["미국 종목", "지수·ETF", "한국", "코인", "재무(SEC)", "거시", "저장소 자료"]


def short(text, n=80):
    t = text.split(":")[0] if ":" in text[:60] else text
    return (t if len(t) <= n else t[:n].rstrip() + "…").replace("|", "/")


def table(cat):
    out = ["| 자료 이름 | 내용 | 기간 | 행 수 | 크기 |", "|---|---|---|---|---|"]
    ds = cat["datasets"]
    for g in GROUP_ORDER:
        for n, d in ds.items():
            if d.get("group") != g or d["status"] != "ok":
                continue
            per = f"{d['start']} – {d['end']}" if d.get("start") else "스냅샷"
            out.append(f"| `{n}` | {short(d['ko'])} | {per} | {d['rows']:,} | {catalog.fmt_size(d['size_bytes'])} |")
    out.append(f"| **합계** | | | | **{catalog.fmt_size(cat['total_bytes'])}** (상한 15GB) |")
    return "\n".join(out)


def update(cat=None):
    cat = cat or catalog.load_catalog()
    text = DOC.read_text(encoding="utf-8")
    new = re.sub(r"<!-- TABLE -->.*?<!-- /TABLE -->", lambda m: "<!-- TABLE -->\n" + table(cat) + "\n<!-- /TABLE -->", text, flags=re.S)
    DOC.write_text(new, encoding="utf-8")
    return DOC
