"""매주 한 번 도는 자동 업데이트 (이 PC의 예약 작업이 부른다. GitHub Actions 는 쓰지 않는다: 구글이 클라우드 IP 를 막고 SEC User-Agent 는 이 PC 의 환경 변수로만 둔다).

    python weekly_update.py --clone "%LOCALAPPDATA%\\stock-trend-weekly\\stock-trend"            # 실제 실행
    python weekly_update.py --clone <폴더> --dry-run                                           # 아무것도 바꾸지 않고 무엇을 할지만 확인

전용 복제본(--clone)에서만 일한다: fetch -> main 으로 fast-forward (작업 트리가 더럽거나 main 이 아니면 아무것도 안 하고 멈춘다).
단계는 서로 격리된다 (한 단계가 실패해도 다음 단계는 돈다, 단계별 결과를 기록).
  1. prices      주간 가격 새 주 붙이기          build_weekly_prices.py --extend
  2. trends      구글 트렌드 확인(응답할 때만)     수집기가 도는 중이면 건너뜀. 주간 값 갱신 경로는 아직 없다(아래 참고)
  3. news        새·미완 급증 주 뉴스 원인         update_v6.py --gnews (시간 제한), 그 뒤 news_v6.py build
  4. paper       종이 거래 기록                    research/paper_tracker.py
  5. short / insider / f13   공매도(FINRA) · 내부자 거래(Form 4) · 13F 기관 보유   collect_short_insider_13f.py (SEC 단계는 User-Agent 가 없으면 건너뜀)
  6. filings / market   SEC 공시 사건·재무(XBRL) · VIX·CFTC 포지셔닝   collect_filings_earnings.py (filings 는 User-Agent 가 없으면 건너뜀)
  7. wikipedia   위키백과 조회수 새 주 붙이기       collect_wikipedia.py update, spikes (연결표가 없거나 위키미디어가 막으면 건너뜀)
  8. macro       FRED 거시지표 주간 표 갱신          collect_macro.py (지표별로 격리: 못 받은 지표는 이전 값 유지)
  1b. price_ranges 종목별 앞으로 가격 범위(1개월·6개월·1년)   build_price_ranges.py (prices 바로 뒤, 실패하면 이전 파일 그대로)
  10. ledger     예측 장부: 이번 주 사이트 예측값을 data/prediction_ledger/ 에 덧붙임 (failure_risk 바로 뒤, 덧붙이기만 함)   prediction_ledger.py
  11. ledger_check 기간이 끝난 지난 예측을 실제 결과와 견줘 data/prediction_ledger_summary.* 작성 (맨 끝 단계, 테스트 앞)   check_prediction_ledger.py
  12. data_quality 자료 품질 점검: 가격·폐지·종목 목록·창고를 읽기만 하고 data/data_quality_report.* 를 씀, 새 문제는 경고 (맨 끝 단계, 테스트 앞)   data_quality.py
  9. warehouse   로컬 자료 창고(STOCK_DATA_DIR, 기본 C:\\stock-data; git 밖) 에 새 주 자료 덧붙이기   python -m data_warehouse weekly (창고가 없으면 건너뜀)
  13. financials 재무제표(SEC XBRL): 새로 공시한 회사만 다시 받아 창고 financials 를 갱신하고 data/financials_summary.csv.gz 를 씀   collect_financials.py weekly (warehouse 바로 뒤, User-Agent·창고가 없으면 건너뜀)
그다음 테스트를 돌리고, 통과했고 바뀐 파일이 허용 목록(data/**, docs/NEWS_V6.md)뿐이면 "weekly data update YYYY-MM-DD" 로 커밋해 main 에 올린다.
아니면 auto/weekly-YYYYMMDD 브랜치로만 올리고 멈춘다 (force push 없음). 로그와 상태는 <복제본>/.weekly/ (git 밖).
SEC User-Agent 는 환경 변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽히고 이 스크립트는 값을 읽거나 기록하지 않는다 (로그에서도 가린다). AI/LLM 호출 없음.

구글 트렌드: 지금 저장소에는 이미 가진 종목의 '이번 주 값만' 더하는 방법이 없다 (구글이 조회 기간마다 0-100 눈금을 다시 잡아서, 종목당 5년치를
45-90초 간격으로 다시 받아야 한다). 그래서 이 단계는 구글이 응답하는지·수집기가 비었는지 확인하고, 이 복제본의 refresh-data/trends_staging 에
새 CSV 가 있을 때만 합친다. 오래 걸리는 수집은 별도 수집기(collect_trends.py)의 몫이다.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import date, datetime
from pathlib import Path, PurePosixPath

ALLOWED_PREFIXES = ("data/",)                      # 데이터 파일 (종이 거래 기록 data/paper_lab.csv 포함)
ALLOWED_FILES = ("docs/NEWS_V6.md",)               # news_v6.py build 가 매번 다시 쓰는 요약 문서
STATE_DIR = ".weekly"
LOCK_MAX_AGE = 12 * 3600
NEWS_MINUTES = 90
STEP_TIMEOUT = {"prices": 60 * 60, "paper": 15 * 60, "tests": 30 * 60, "newdata_b": 60 * 60, "newdata_c": 60 * 60, "wikipedia": 50 * 60, "macro": 10 * 60, "failure_risk": 15 * 60, "warehouse": 75 * 60, "financials": 60 * 60, "price_ranges": 10 * 60, "ledger": 15 * 60, "ledger_check": 15 * 60, "data_quality": 20 * 60}
UA_ENV = "STOCK_TREND_SEC_USER_AGENT"


# ---------------------------------------------------------------- pure helpers (tested)
def is_allowed(path):
    p = PurePosixPath(str(path).replace("\\", "/")).as_posix()
    if ".." in p.split("/") or p.startswith("/"):
        return False
    return p in ALLOWED_FILES or any(p.startswith(x) for x in ALLOWED_PREFIXES)


def parse_porcelain_z(text):
    """`git status --porcelain -z` output -> list of changed paths (a rename lists both the new and the old path)."""
    out, parts, i = [], text.split("\0"), 0
    while i < len(parts):
        e = parts[i]
        i += 1
        if len(e) < 4:
            continue
        out.append(e[3:])
        if e[0] in "RC" or e[1] in "RC":
            if i < len(parts) and parts[i]:
                out.append(parts[i])
            i += 1
    return out


def disallowed(paths):
    return [p for p in paths if not is_allowed(p)]


def run_steps(steps, log):
    """steps: [(name, fn)], fn() -> dict with at least 'status' (ok / skipped / failed). An exception never stops the others."""
    results = {}
    for name, fn in steps:
        t0 = time.monotonic()
        try:
            res = dict(fn() or {"status": "ok"})
        except Exception as exc:                                    # noqa: BLE001 - isolation is the point
            res = {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"}
            log(traceback.format_exc())
        res.setdefault("status", "ok")
        res["seconds"] = round(time.monotonic() - t0, 1)
        results[name] = res
        log(f"[{name}] {res['status']}" + (f" - {res['detail']}" if res.get("detail") else ""))
    return results


def scrub(text):
    ua = os.environ.get(UA_ENV, "").strip()
    return text.replace(ua, "***") if len(ua) >= 4 else text


# ---------------------------------------------------------------- context
class Ctx:
    def __init__(self, clone, dry_run=False, news_minutes=NEWS_MINUTES, python=None, today=None):
        self.clone = Path(clone)
        self.dry_run = dry_run
        self.news_minutes = news_minutes
        self.python = python or sys.executable
        self.today = today or date.today()
        self.state = self.clone / STATE_DIR
        self.logfile = self.state / f"weekly-{self.today:%Y%m%d}.log"

    def log(self, msg):
        line = scrub(f"{datetime.now():%Y-%m-%d %H:%M:%S} {msg}")
        print(line, flush=True)
        try:
            self.state.mkdir(parents=True, exist_ok=True)
            with open(self.logfile, "a", encoding="utf-8") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def git(self, *args, check=True):
        p = subprocess.run(["git", *args], cwd=self.clone, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if check and p.returncode:
            raise RuntimeError(f"git {args[0]} failed: {scrub(p.stderr.strip())[:300]}")
        return p

    def run(self, args, timeout, name):
        """Run a child process in the clone; output goes to the log. Returns (returncode, timed_out)."""
        self.log(f"$ {' '.join(a if a != self.python else 'python' for a in args)}")
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        proc = subprocess.Popen(args, cwd=self.clone, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace")
        timed_out = False
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True) if os.name == "nt" else proc.kill()
            out, _ = proc.communicate()
        tail = "\n".join((out or "").strip().splitlines()[-25:])
        self.log(f"[{name}] output (last lines):\n{scrub(tail)}")
        return proc.returncode, timed_out


# ---------------------------------------------------------------- counts (rows added / pending)
def counts(clone):
    import pandas as pd
    d = Path(clone) / "data"
    c = {}

    def rows(name, **kw):
        p = d / name
        try:
            return len(pd.read_csv(p, **kw)) if p.exists() else 0
        except Exception:                                           # noqa: BLE001
            return None
    c["weekly_prices_rows"] = rows("weekly_prices.csv.gz")
    c["spike_weeks_v6"] = rows("new_spikes_v6.csv", encoding="utf-8-sig")
    c["paper_lab_rows"] = rows("paper_lab.csv")
    c["wikipedia_weekly_rows"] = rows("wikipedia_pageviews_weekly.csv.gz")
    c["macro_weekly_rows"] = rows("macro_weekly.csv")
    try:
        cls = pd.read_csv(d / "news_classification_v3_v4.csv", encoding="utf-8-sig", usecols=["차수", "분류"])
        v6 = cls[cls["차수"] == "v6"]
        total = len(pd.read_csv(d / "news_v6_targets.csv", encoding="utf-8-sig", usecols=[0]))
        c["news_v6_classified"] = len(v6)
        c["news_v6_causes"] = int((~v6["분류"].isin(["미확인", "조사했지만 뉴스 없음"])).sum())
        c["news_v6_pending"] = total - len(v6)
    except Exception:                                               # noqa: BLE001
        c["news_v6_pending"] = None
    return c


def diff_counts(before, after):
    return {k: (after[k] - before[k]) if isinstance(after.get(k), int) and isinstance(before.get(k), int) else None
            for k in after if k.endswith("rows") or k in ("spike_weeks_v6", "news_v6_classified", "news_v6_causes")}


# ---------------------------------------------------------------- steps
def collector_running():
    """True if collect_trends.py (the separate Trends backlog collector) has a live process on this PC."""
    if os.name == "nt":
        ps = ("Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '*collect_trends.py*' } | "
              "Measure-Object | Select-Object -ExpandProperty Count")
        p = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True)
        return p.stdout.strip() not in ("", "0")
    p = subprocess.run(["pgrep", "-f", "collect_trends.py"], capture_output=True, text=True)
    return bool(p.stdout.strip())


def google_answers():
    """(True, '') if Google Trends answers the way the collector needs; else (False, reason). One light request, no data kept."""
    import collect_trends
    try:
        collect_trends.Client()
        return True, ""
    except Exception as exc:                                        # noqa: BLE001
        return False, f"{type(exc).__name__}: {str(exc)[:120]}"


def step_prices(ctx):
    rc, to = ctx.run([ctx.python, "build_weekly_prices.py", "--extend"], STEP_TIMEOUT["prices"], "prices")
    if to:
        return {"status": "failed", "detail": "시간 초과"}
    return {"status": "ok" if rc == 0 else "failed", "detail": "" if rc == 0 else f"종료 코드 {rc}"}


def step_trends(ctx, running=collector_running, probe=google_answers):
    if running():
        return {"status": "skipped", "detail": "트렌드 수집기가 돌고 있어 건드리지 않음"}
    ok, why = probe()
    if not ok:
        return {"status": "skipped", "detail": f"구글 트렌드가 응답하지 않음 ({why})"}
    staging = ctx.clone / "refresh-data" / "trends_staging"
    if not any(staging.glob("*.csv")):
        return {"status": "skipped", "detail": "구글은 응답하지만 이 복제본에 합칠 새 수집 파일이 없음 (주간 값 갱신 경로 없음, 수집기의 몫)"}
    rc, to = ctx.run([ctx.python, "update_v6.py", "--no-news"], 20 * 60, "trends")
    return {"status": "ok" if rc == 0 and not to else "failed"}


def step_news(ctx):
    rc, to = ctx.run([ctx.python, "update_v6.py", "--gnews"], ctx.news_minutes * 60, "news")
    detail = f"시간 제한 {ctx.news_minutes}분에서 멈춤 (남은 주는 다음 주에 이어서)" if to else ("" if rc == 0 else f"종료 코드 {rc}")
    # 시간 제한으로 멈췄어도 이미 받은 증거는 분류 파일에 반영한다 (멱등)
    rc2, to2 = ctx.run([ctx.python, "news_v6.py", "build"], 15 * 60, "news-build")
    if rc2 or to2:
        return {"status": "failed", "detail": "분류 만들기 실패 " + detail}
    return {"status": "failed" if (rc and not to) else "ok", "detail": detail}


def step_paper(ctx):
    rc, to = ctx.run([ctx.python, "research/paper_tracker.py"], STEP_TIMEOUT["paper"], "paper")
    return {"status": "ok" if rc == 0 and not to else "failed", "detail": "" if rc == 0 else f"종료 코드 {rc}"}


def step_new_data_b(ctx, names):
    """새 자료 B(collect_short_insider_13f.py): 공매도(FINRA) · 내부자 거래 · 13F. 종료 코드 0 = 성공, 3 = SEC User-Agent 가 없어 건너뜀, 그 밖 = 실패."""
    rc, to = ctx.run([ctx.python, "collect_short_insider_13f.py", *names], STEP_TIMEOUT["newdata_b"], "+".join(names))
    if to:
        return {"status": "failed", "detail": "시간 초과"}
    if rc == 3:
        return {"status": "skipped", "detail": f"환경 변수 {UA_ENV} 가 없어 SEC 단계를 건너뜀"}
    return {"status": "ok" if rc == 0 else "failed", "detail": "" if rc == 0 else f"종료 코드 {rc}"}


def step_new_data_c(ctx, names):
    """새 자료 C(collect_filings_earnings.py): SEC 공시 사건 · XBRL 재무 · 시장 포지셔닝(VIX·CFTC). 종료 코드 0 = 성공, 3 = SEC User-Agent 가 없어 건너뜀, 그 밖 = 실패."""
    rc, to = ctx.run([ctx.python, "collect_filings_earnings.py", *names], STEP_TIMEOUT["newdata_c"], "+".join(names))
    if to:
        return {"status": "failed", "detail": "시간 초과"}
    if rc == 3:
        return {"status": "skipped", "detail": f"환경 변수 {UA_ENV} 가 없어 SEC 단계를 건너뜀"}
    return {"status": "ok" if rc == 0 else "failed", "detail": "" if rc == 0 else f"종료 코드 {rc}"}


def step_wikipedia(ctx):
    """위키백과 조회수: 이미 받은 파일의 끝부분만 이어 받고 급증 주를 다시 뽑는다. 연결표·기존 자료가 없으면(처음 받기는 오래 걸려 수동) 건너뛴다."""
    if not (ctx.clone / "data" / "wikipedia_map.csv").exists() or not (ctx.clone / "data" / "wikipedia_pageviews_weekly.csv.gz").exists():
        return {"status": "skipped", "detail": "연결표/주간 자료가 아직 없음 (collect_wikipedia.py map, fetch 를 한 번 수동으로)"}
    rc, to = ctx.run([ctx.python, "collect_wikipedia.py", "update"], STEP_TIMEOUT["wikipedia"], "wikipedia")
    if to or rc:
        return {"status": "skipped", "detail": "시간 초과" if to else f"종료 코드 {rc} (이전 파일 그대로, 다음 주에 이어서)"}
    rc, to = ctx.run([ctx.python, "collect_wikipedia.py", "spikes"], 5 * 60, "wikipedia-spikes")
    return {"status": "ok" if rc == 0 and not to else "failed", "detail": "" if rc == 0 else f"급증 주 계산 종료 코드 {rc}"}


def step_macro(ctx):
    """FRED 거시지표 주간 표 (키 없음). 지표별 실패는 collect_macro 안에서 격리되고, 하나도 못 받으면 종료 코드가 0 이 아니다 -> 건너뜀."""
    rc, to = ctx.run([ctx.python, "collect_macro.py"], STEP_TIMEOUT["macro"], "macro")
    if to or rc:
        return {"status": "skipped", "detail": "시간 초과" if to else f"종료 코드 {rc} (이전 파일 그대로)"}
    return {"status": "ok"}


def step_warehouse(ctx):
    """자료 창고(git 밖) 증분 갱신. 종료 코드 0 = 성공, 3 = 창고 없음 등으로 건너뜀, 그 밖 = 실패. 시간 초과면 받은 것은 남고 다음 주에 이어서."""
    rc, to = ctx.run([ctx.python, "-m", "data_warehouse", "weekly", "--minutes", "60"], STEP_TIMEOUT["warehouse"], "warehouse")
    if to:
        return {"status": "skipped", "detail": "시간 초과 (받은 것은 그대로, 다음 주에 이어서)"}
    if rc == 3:
        return {"status": "skipped", "detail": "창고가 없거나 갱신할 것이 없어 건너뜀"}
    return {"status": "ok" if rc == 0 else "failed", "detail": "" if rc == 0 else f"종료 코드 {rc}"}


def step_financials(ctx):
    """재무제표(collect_financials.py weekly): 지난 며칠 새 정기보고서를 낸 회사만 SEC 에서 다시 받아 창고 financials 를 바꿔 끼우고 data/financials_summary.csv.gz 를 다시 쓴다.
    종료 코드 0 = 성공, 3 = User-Agent 나 창고가 없어 건너뜀, 그 밖 = 실패. 다른 단계와 격리돼 있고 시간 초과면 받은 것은 남고 다음 주에 이어서."""
    rc, to = ctx.run([ctx.python, "collect_financials.py", "weekly", "--minutes", "45"], STEP_TIMEOUT["financials"], "financials")
    if to:
        return {"status": "skipped", "detail": "시간 초과 (받은 것은 그대로, 다음 주에 이어서)"}
    if rc == 3:
        return {"status": "skipped", "detail": f"환경 변수 {UA_ENV} 나 창고가 없어 건너뜀"}
    return {"status": "ok" if rc == 0 else "failed", "detail": "" if rc == 0 else f"종료 코드 {rc}"}


def step_failure_risk(ctx):
    """실패 위험 등급(failure_risk_score.py score): 위 공매도·13F·내부자·공시·재무 단계가 갱신한 표로 data/failure_risk.csv 를 다시 만든다. 실패하면 이전 파일 그대로."""
    rc, to = ctx.run([ctx.python, "failure_risk_score.py", "score"], STEP_TIMEOUT["failure_risk"], "failure_risk")
    if to or rc:
        return {"status": "skipped", "detail": "시간 초과" if to else f"종료 코드 {rc} (이전 파일 그대로)"}
    return {"status": "ok"}


def step_price_ranges(ctx):
    """종목별 앞으로 가격 범위(build_price_ranges.py): 새 가격으로 data/price_ranges.csv 를 다시 만든다. 실패하면 이전 파일 그대로."""
    rc, to = ctx.run([ctx.python, "build_price_ranges.py"], STEP_TIMEOUT["price_ranges"], "price_ranges")
    if to or rc:
        return {"status": "skipped", "detail": "시간 초과" if to else f"종료 코드 {rc} (이전 파일 그대로)"}
    return {"status": "ok"}


def step_ledger(ctx):
    """예측 장부(prediction_ledger.py): 이번 주 사이트 예측값을 data/prediction_ledger/ 에 덧붙인다 (같은 주는 건너뜀, 과거 줄은 안 고침)."""
    rc, to = ctx.run([ctx.python, "prediction_ledger.py"], STEP_TIMEOUT["ledger"], "ledger")
    return {"status": "ok" if rc == 0 and not to else "failed", "detail": "시간 초과" if to else ("" if rc == 0 else f"종료 코드 {rc}")}


def step_ledger_check(ctx):
    """장부 확인(check_prediction_ledger.py): 기간이 끝난 예측을 실제 결과와 견주어 data/prediction_ledger_summary.* 를 쓴다."""
    rc, to = ctx.run([ctx.python, "check_prediction_ledger.py"], STEP_TIMEOUT["ledger_check"], "ledger_check")
    return {"status": "ok" if rc == 0 and not to else "failed", "detail": "시간 초과" if to else ("" if rc == 0 else f"종료 코드 {rc}")}


def step_data_quality(ctx):
    """자료 품질 점검(data_quality.py): 주간 가격·폐지·종목 목록·창고를 읽기만 하고 data/data_quality_report.json·.txt 를 쓴다.
    종료 코드 0 = 새 문제 없음, 4 = 알려진 수준(data/data_quality_baseline.json)보다 늘어난 문제 있음(경고만, 실패 아님), 그 밖 = 실패.
    다른 단계와 격리돼 있어 이 단계가 실패해도 아무것도 막지 않는다."""
    rc, to = ctx.run([ctx.python, "data_quality.py"], STEP_TIMEOUT["data_quality"], "data_quality")
    if to:
        return {"status": "failed", "detail": "시간 초과"}
    if rc == 4:
        return {"status": "ok", "detail": "경고: 새 자료 문제가 있음 -> data/data_quality_report.txt 확인"}
    return {"status": "ok" if rc == 0 else "failed", "detail": "" if rc == 0 else f"종료 코드 {rc}"}


def build_steps(ctx):
    return [("prices", lambda: step_prices(ctx)), ("price_ranges", lambda: step_price_ranges(ctx)), ("trends", lambda: step_trends(ctx)),
            ("news", lambda: step_news(ctx)), ("paper", lambda: step_paper(ctx)),
            ("insider", lambda: step_new_data_b(ctx, ["shares", "insider"])),
            ("short", lambda: step_new_data_b(ctx, ["short", "shvol"])),
            ("f13", lambda: step_new_data_b(ctx, ["f13"])),
            ("filings", lambda: step_new_data_c(ctx, ["filings", "facts"])),
            ("market", lambda: step_new_data_c(ctx, ["market"])),
            ("failure_risk", lambda: step_failure_risk(ctx)),
            ("ledger", lambda: step_ledger(ctx)),
            ("wikipedia", lambda: step_wikipedia(ctx)), ("macro", lambda: step_macro(ctx)),
            ("warehouse", lambda: step_warehouse(ctx)),
            ("financials", lambda: step_financials(ctx)),
            ("ledger_check", lambda: step_ledger_check(ctx)),
            ("data_quality", lambda: step_data_quality(ctx))]


# ---------------------------------------------------------------- git
def prepare_clone(ctx):
    """Abort (return reason) unless the clone is a clean checkout of main that can be fast-forwarded."""
    if not (ctx.clone / ".git").exists():
        return "복제본이 아님 (.git 없음)"
    branch = ctx.git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    if branch != "main":
        return f"main 브랜치가 아님 ({branch})"
    dirty = parse_porcelain_z(ctx.git("status", "--porcelain", "-z", "--untracked-files=all").stdout)
    if dirty:
        return f"작업 트리가 깨끗하지 않음 ({len(dirty)}개 파일, 예: {dirty[0]})"
    ctx.git("fetch", "origin")
    p = ctx.git("merge", "--ff-only", "origin/main", check=False)
    if p.returncode:
        return "main 을 fast-forward 할 수 없음 (로컬 main 에 올라가지 않은 커밋이 있음)"
    return None


def publish(ctx, tests_ok, changed):
    """Commit and push. Returns a dict describing what happened. Never force-pushes."""
    day = ctx.today
    msg = f"weekly data update {day:%Y-%m-%d}"
    bad = disallowed(changed)
    if not changed:
        return {"action": "none", "detail": "바뀐 파일 없음"}
    to_main = tests_ok and not bad
    if to_main:
        ctx.git("add", "-A")
        ctx.git("commit", "-m", msg)
        p = ctx.git("push", "origin", "HEAD:main", check=False)
        if p.returncode == 0:
            return {"action": "pushed_main", "detail": msg}
        ctx.log(f"main push 거절됨: {scrub(p.stderr.strip())[:200]}")
        ctx.git("reset", "--soft", "HEAD~1")                      # 다시 auto 브랜치 경로로
        why = "main push 거절"
    else:
        why = "테스트 실패" if not tests_ok else f"허용 목록 밖 파일 변경: {', '.join(bad[:5])}"
    name = f"auto/weekly-{day:%Y%m%d}"
    if ctx.git("ls-remote", "--heads", "origin", name).stdout.strip():
        name += f"-{datetime.now():%H%M}"
    ctx.git("checkout", "-b", name)
    ctx.git("add", "-A")
    ctx.git("commit", "-m", f"{msg} ({why})")
    ctx.git("push", "origin", name)
    ctx.git("checkout", "main")
    ctx.git("reset", "--hard", "origin/main")                      # 다음 주를 위해 복제본을 main 으로 되돌린다 (브랜치는 남음)
    return {"action": "pushed_branch", "branch": name, "detail": why}


# ---------------------------------------------------------------- main
def write_status(ctx, status):
    ctx.state.mkdir(parents=True, exist_ok=True)
    (ctx.state / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")


def acquire_lock(ctx):
    ctx.state.mkdir(parents=True, exist_ok=True)
    lock = ctx.state / "run.lock"
    if lock.exists() and time.time() - lock.stat().st_mtime < LOCK_MAX_AGE:
        return False
    lock.write_text(str(os.getpid()), encoding="utf-8")
    return True


def exclude_state_dir(ctx):
    info = ctx.clone / ".git" / "info" / "exclude"
    try:
        info.parent.mkdir(parents=True, exist_ok=True)
        cur = info.read_text(encoding="utf-8") if info.exists() else ""
        if f"/{STATE_DIR}/" not in cur:
            info.write_text(cur.rstrip("\n") + f"\n/{STATE_DIR}/\n", encoding="utf-8")
    except OSError:
        pass


def main(argv=None, steps_factory=build_steps, tests_runner=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clone", required=True, type=Path, help="전용 복제본 폴더")
    ap.add_argument("--dry-run", action="store_true", help="아무것도 바꾸지 않고 할 일만 보여준다")
    ap.add_argument("--news-minutes", type=int, default=NEWS_MINUTES, help="뉴스 조회 시간 제한(분)")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ctx = Ctx(a.clone, a.dry_run, a.news_minutes)
    status = {"started": datetime.now().isoformat(timespec="seconds"), "dry_run": a.dry_run, "steps": {}}
    if not ctx.clone.exists():
        print(f"복제본 폴더가 없습니다: {ctx.clone}")
        return 2
    exclude_state_dir(ctx)
    if not acquire_lock(ctx):
        ctx.log("이미 실행 중인 작업이 있어 건너뜀 (run.lock)")
        return 0
    try:
        reason = prepare_clone(ctx)
        if reason:
            status.update(result="aborted", reason=reason)
            ctx.log(f"중단: {reason}")
            return 1
        names = [n for n, _ in steps_factory(ctx)]
        before = counts(ctx.clone)
        if a.dry_run:
            ctx.log("dry-run: 아래 단계를 실제로 하지 않고 확인만 한다")
            for n in names + ["tests", "publish"]:
                ctx.log(f"  would run: {n}")
            status.update(result="dry-run", would_run=names + ["tests", "publish"], counts=before)
            return 0
        status["steps"] = run_steps(steps_factory(ctx), ctx.log)
        changed = parse_porcelain_z(ctx.git("status", "--porcelain", "-z", "--untracked-files=all").stdout)
        tests_ok = True
        if changed:
            rc, to = (tests_runner or (lambda: ctx.run([ctx.python, "-m", "pytest", "-q", "-x"], STEP_TIMEOUT["tests"], "tests")))()
            tests_ok = rc == 0 and not to
        status["steps"]["tests"] = {"status": "ok" if tests_ok else "failed", "detail": "" if changed else "바뀐 파일 없어 건너뜀"}
        status["changed_files"] = len(changed)
        status["publish"] = publish(ctx, tests_ok, changed)
        ctx.log(f"publish: {status['publish']}")
        after = counts(ctx.clone)
        status.update(result="done", rows_added=diff_counts(before, after), counts=after,
                      still_pending_news=after.get("news_v6_pending"))
        return 0
    except Exception as exc:                                        # noqa: BLE001
        status.update(result="error", reason=f"{type(exc).__name__}: {scrub(str(exc))[:300]}")
        ctx.log(scrub(traceback.format_exc()))
        return 1
    finally:
        status["finished"] = datetime.now().isoformat(timespec="seconds")
        write_status(ctx, status)
        try:
            (ctx.state / "run.lock").unlink()
        except OSError:
            pass


if __name__ == "__main__":
    sys.exit(main())
