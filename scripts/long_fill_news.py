"""Long-running news retry driver: keeps calling news_v6.collect_retry, and when Google News blocks (429/503) waits with
exponential backoff (5 min up to 1 hour) and resumes. Also tries GDELT again now and then. Resumable (progress is one jsonl line per week).

    python scripts/long_fill_news.py [--max-hours 48]
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import news_v6 as n6  # noqa: E402


def lines():
    p = n6.RETRY
    return sum(1 for _ in open(p, encoding="utf-8")) if p.exists() else 0


def stamp(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def main(argv):
    max_h = float(argv[argv.index("--max-hours") + 1]) if "--max-hours" in argv else 48
    t_end = time.time() + max_h * 3600
    n6.nv.fmn.GNEWS_GAP = 5.0
    backoff, last_gdelt = 300, 0.0
    while time.time() < t_end:
        todo = len(n6.retry_targets())
        stamp(f"remaining {todo}")
        if not todo:
            break
        before = lines()
        n6.collect_retry()
        gained = lines() - before
        stamp(f"gained {gained} this pass")
        backoff = 300 if gained >= 30 else min(backoff * 2, 3600)
        if gained and len(n6.retry_targets()) == 0:
            break
        if time.time() - last_gdelt > 4 * 3600:
            last_gdelt = time.time()
            stamp("trying GDELT")
            try:
                n6.collect_gdelt()
            except Exception as e:  # noqa: BLE001
                stamp(f"gdelt error {e}")
        stamp(f"sleep {backoff}s")
        time.sleep(backoff)


if __name__ == "__main__":
    main(sys.argv[1:])
