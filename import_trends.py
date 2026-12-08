"""Import a single-ticker, US weekly Google Trends export into a local snapshot."""
import argparse
import csv
import hashlib
import io
import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlparse

from refresh_status import record_refresh

DEFAULT_SNAPSHOT = Path(__file__).resolve().parent / "refresh-data"


def snapshot_path():
    return Path(os.environ.get("STOCK_TREND_SNAPSHOT", DEFAULT_SNAPSHOT))


def parse_export(raw, ticker, downloaded_on):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")), strict=True)
    header = next((row for row in reader if row), [])
    if len(header) == 1 and header[0].startswith(("Category:", "카테고리:")):
        header = next((row for row in reader if row), [])
    if len(header) != 2 or header[0] not in {"Week", "주"}:
        raise ValueError("형식 오류: 주 시작일과 지수 열 하나가 필요합니다.")
    if header[1].casefold() not in {f"{ticker.lower()} stock: ({region})" for region in ("united states", "미국")}:
        raise ValueError(f"종목·검색어 불일치: CSV에 미국 {ticker} stock 열이 필요합니다. 확인한 열: {header[1]}")
    values = {}
    previous = None
    for row in reader:
        if not row:
            continue
        if len(row) != 2 or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", row[0]):
            raise ValueError(f"{reader.line_num}행의 주 시작일 또는 열 수가 잘못되었습니다.")
        week = date.fromisoformat(row[0])
        if week in values:
            raise ValueError(f"중복 주 시작일: {week}")
        if week.weekday() != 6 or week > downloaded_on:
            raise ValueError(f"날짜 오류: {week}은 다운로드일 이전의 일요일이어야 합니다.")
        if previous and week < previous:
            raise ValueError(f"날짜 순서 오류: {previous} 뒤에 {week}이 있습니다.")
        if previous and week - previous != timedelta(days=7):
            raise ValueError(f"누락된 주: {previous + timedelta(days=7)}을 예상했으나 {week}이 있습니다.")
        value = row[1].strip()
        if value != "<1" and not re.fullmatch(r"(100|[0-9]{1,2})", value):
            raise ValueError(f"{reader.line_num}행 검색 지수 누락 또는 형식 오류: 0~100 또는 <1이 필요합니다.")
        values[week] = 0 if value == "<1" else int(value)
        previous = week
    if sum(week + timedelta(days=7) <= downloaded_on for week in values) < 9:
        raise ValueError("완료된 주가 9개 이상 필요합니다.")
    return values


def import_export(path, ticker, downloaded_on, source, root):
    ticker = ticker.upper()
    if not re.fullmatch(r"[A-Z][A-Z0-9.-]{0,9}", ticker) or downloaded_on > date.today():
        raise ValueError("종목 코드 또는 다운로드 날짜를 확인하세요.")
    url = urlparse(source)
    query = parse_qs(url.query)
    if (url.scheme != "https" or url.netloc != "trends.google.com" or url.path.rstrip("/") != "/trends/explore"
            or query.get("geo") != ["US"] or query.get("q", [""])[0].casefold() != f"{ticker.lower()} stock"
            or len(query.get("q", [])) != 1 or query.get("gprop", [""]) != [""]):
        raise ValueError(f"출처·검색어 불일치: 미국 웹 검색의 {ticker} stock 공유 URL이 필요합니다.")
    raw = path.read_bytes()
    values = parse_export(raw, ticker, downloaded_on)
    parent = root / "trends"
    target = parent / ticker
    if target.exists():
        raise ValueError(f"{ticker}가 이미 있습니다. 새 스냅숏 폴더를 사용하세요.")
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as temporary:
        stage = Path(temporary) / ticker
        stage.mkdir()
        (stage / "original.csv").write_bytes(raw)
        (stage / "provenance.json").write_text(json.dumps({
            "ticker": ticker, "source": source, "downloaded_on": downloaded_on.isoformat(),
            "recorded_at": datetime.now(timezone.utc).isoformat(),
            "filename": path.name, "sha256": hashlib.sha256(raw).hexdigest(),
            "first_week": min(values).isoformat(), "last_week": max(values).isoformat(),
            "rows": len(values),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        stage.rename(target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--ticker", required=True)
    parser.add_argument("--downloaded-on", required=True, type=date.fromisoformat)
    parser.add_argument("--source", required=True)
    parser.add_argument("--snapshot", type=Path, default=snapshot_path())
    args = parser.parse_args()
    try:
        target = import_export(args.csv, args.ticker, args.downloaded_on, args.source, args.snapshot)
    except (ValueError, OSError, csv.Error) as exc:
        record_refresh(args.snapshot, "Google Trends", args.ticker, "실패", str(exc))
        parser.exit(1, f"{exc}\n")
    record_refresh(args.snapshot, "Google Trends", args.ticker, "완료", f"{args.csv.name} 가져오기 완료")
    print(target)
