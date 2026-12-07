"""Store a local event for each completed or rejected refresh command."""
from datetime import datetime, timezone
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
from uuid import uuid4


def record_refresh(root, operation, ticker, status, detail):
    when = datetime.now(timezone.utc)
    folder = root / "refresh-status"
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=folder) as temporary:
            staged = Path(temporary) / "event.json"
            staged.write_text(json.dumps({
                "time_utc": when.isoformat(), "operation": operation, "ticker": ticker.upper(),
                "status": status, "detail": detail,
            }, ensure_ascii=False), encoding="utf-8")
            staged.rename(folder / f"{when:%Y%m%dT%H%M%S%fZ}-{uuid4().hex}.json")
    except OSError as exc:
        print(f"갱신 기록을 저장하지 못했습니다: {exc}", file=sys.stderr)


def recent_refreshes(root, limit=10):
    paths = sorted((root / "refresh-status").glob("*.json"), reverse=True)[:limit]
    return [json.loads(path.read_text(encoding="utf-8")) for path in paths]
