"""Refresh a local index of public US Department of Justice press releases and blog titles."""
import argparse
from datetime import date, datetime, timezone
from html import unescape
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.parse import urlencode, urlparse
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

from import_trends import snapshot_path
from refresh_status import record_refresh

API = "https://www.justice.gov/api/v1/press_releases.json"
BLOG_API = "https://www.justice.gov/api/v1/blog_entries.json"
POLICY = "https://www.justice.gov/legalpolicies"
DOJ_SCOPE_NOTE = (
    "미국 법무부가 공개한 법 집행·규제 관련 자료입니다. 자동 연결은 제목에 Apple Inc.가 명시된 AAPL 자료만 다룹니다. "
    "이 목록은 공식 자료를 찾는 데 쓰며, 투자심리 분석이나 수익률 집계에 포함하지 않습니다."
)
COMPANIES = {"AAPL": ("Apple", r"\bApple\s+Inc\b")}


def fetch_items(ticker, since, through, endpoint, kind):
    query, company = COMPANIES[ticker]
    records = {}
    page = 0
    eastern = ZoneInfo("America/New_York")
    while True:
        params = {"fields": "uuid,title,date,url", "sort": "date", "direction": "DESC", "pagesize": 50, "page": page}
        if endpoint == API:
            params["parameters[title]"] = query
        url = f"{endpoint}?{urlencode(params)}"
        request = Request(url, headers={"User-Agent": "stock-trend local refresh", "Accept": "application/json"})
        with urlopen(request, timeout=20) as response:
            payload = json.load(response)
        info = payload["metadata"]["resultset"]
        if int(info["page"]) != page or int(payload["metadata"]["responseInfo"]["status"]) != 200:
            raise ValueError("DOJ 응답의 페이지 또는 상태가 예상과 다릅니다.")
        items = payload["results"]
        dated = [(datetime.fromtimestamp(int(item["date"]), tz=eastern).date(), item) for item in items]
        for published, item in dated:
            title = " ".join(unescape(re.sub(r"<[^>]+>", " ", item["title"])).split())
            link = urlparse(item["url"])
            if (since <= published <= through and re.search(company, title, flags=re.I)
                    and link.scheme == "https" and link.netloc in {"www.justice.gov", "justice.gov"}):
                records[item["uuid"]] = {
                    "id": item["uuid"], "ticker": ticker, "published_on": published.isoformat(),
                    "title": title, "url": item["url"], "kind": kind,
                }
        if not dated or dated[-1][0] < since or 50 * (page + 1) >= int(info["count"]):
            break
        page += 1
        sleep(0.3)
    return sorted(records.values(), key=lambda row: (row["published_on"], row["id"]), reverse=True)


def refresh(ticker, since, through, root, *, include_blog=False):
    today = datetime.now(ZoneInfo("America/New_York")).date()
    if ticker not in COMPANIES or not since <= through <= today:
        raise ValueError("지원 종목과 조회 날짜 범위를 확인하세요.")
    rows = fetch_items(ticker, since, through, API, "보도자료")
    sources = [API]
    if include_blog:
        sleep(0.3)
        rows.extend(fetch_items(ticker, since, through, BLOG_API, "공식 블로그"))
        sources.append(BLOG_API)
    rows = sorted({row["id"]: row for row in rows}.values(), key=lambda row: (row["published_on"], row["id"]), reverse=True)
    folder = root / "news"
    folder.mkdir(parents=True, exist_ok=True)
    destination = folder / f"{ticker}.json"
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder, delete=False) as file:
        stage = Path(file.name)
    try:
        stage.write_text(json.dumps({
            "sources": sources, "reuse_policy": POLICY, "ticker": ticker, "since": since.isoformat(),
            "through": through.isoformat(), "retrieved_at": datetime.now(timezone.utc).isoformat(), "items": rows,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.replace(destination)
    finally:
        stage.unlink(missing_ok=True)
    return destination, len(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ticker", choices=sorted(COMPANIES), required=True)
    parser.add_argument("--since", type=date.fromisoformat, required=True)
    parser.add_argument("--through", type=date.fromisoformat, required=True)
    parser.add_argument("--snapshot", type=Path, default=snapshot_path())
    parser.add_argument("--include-blog", action="store_true", help="공식 블로그도 조회합니다.")
    args = parser.parse_args()
    try:
        path, count = refresh(args.ticker, args.since, args.through, args.snapshot, include_blog=args.include_blog)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        record_refresh(args.snapshot, "미국 법무부", args.ticker, "실패", str(exc))
        parser.exit(1, f"DOJ 갱신 실패: {exc}\n")
    record_refresh(args.snapshot, "미국 법무부", args.ticker, "완료", f"{args.since} ~ {args.through}, 제목 {count}건")
    print(f"{path}: {count}건")
