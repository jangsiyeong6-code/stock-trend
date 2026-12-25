"""창고 위치·용량 한도·공통 도구 (무료 공개 자료만, 규칙 기반, AI/LLM 호출 없음)."""
import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ENV_DIR = "STOCK_DATA_DIR"
UA_ENV = "STOCK_TREND_SEC_USER_AGENT"
DEFAULT_DIR = r"C:\stock-data"
CAP_GB = 15.0            # 창고 전체 상한
MIN_FREE_GB = 15.0       # C: 남은 공간이 이 밑으로 내려가면 그 단계는 멈춘다
GB = 1024 ** 3
PKG_DIR = Path(__file__).resolve().parent
REPO = PKG_DIR.parent
GENERIC_UA = "stock-trend-warehouse/1.0 (research; free public data)"


class StopStep(Exception):
    """용량 한도 때문에 이 단계를 멈춘다 (오류가 아니라 정상적인 중단: 받은 것은 그대로 남는다)."""


def root():
    p = Path(os.environ.get(ENV_DIR) or DEFAULT_DIR)
    p.mkdir(parents=True, exist_ok=True)
    return p


def dataset_dir(name):
    p = root() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def state_path(name):
    p = root() / "_state"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"{name}.json"


def load_state(name, default=None):
    f = state_path(name)
    if f.exists():
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except ValueError:
            pass
    return {} if default is None else default


def save_state(name, state):
    f = state_path(name)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)


def folder_bytes(path):
    total = 0
    for dp, _, files in os.walk(path):
        for fn in files:
            try:
                total += os.path.getsize(os.path.join(dp, fn))
            except OSError:
                pass
    return total


def free_bytes(path=None):
    return shutil.disk_usage(str(path or root())).free


def check_room(expected_bytes=0, cap_gb=CAP_GB, min_free_gb=MIN_FREE_GB, size_fn=folder_bytes, free_fn=free_bytes):
    """큰 내려받기 전에 부른다. 창고가 상한을 넘거나 C: 여유가 min_free_gb 밑으로 떨어질 것 같으면 StopStep."""
    free = free_fn()
    if free - expected_bytes < min_free_gb * GB:
        raise StopStep(f"C: 남은 공간 {free / GB:.1f}GB — {min_free_gb:.0f}GB 밑으로 내려가므로 멈춤")
    used = size_fn(root())
    if used + expected_bytes > cap_gb * GB:
        raise StopStep(f"창고 크기 {used / GB:.1f}GB — 상한 {cap_gb:.0f}GB 도달로 멈춤")


def log(msg, name="warehouse"):
    line = scrub(time.strftime("%Y-%m-%d %H:%M:%S ") + str(msg))
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode("ascii", "replace").decode(), flush=True)
    try:
        d = root() / "_logs"
        d.mkdir(exist_ok=True)
        with open(d / f"{name}.log", "a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass


def sec_ua():
    return os.environ.get(UA_ENV, "").strip()


def scrub(text):
    ua = sec_ua()
    return text.replace(ua, "***") if len(ua) >= 4 else text


def need_sec_ua():
    ua = sec_ua()
    if not ua:
        raise MissingUA(f"환경 변수 {UA_ENV} 가 없어 SEC 단계를 건너뜀")
    return ua


class MissingUA(Exception):
    pass


def http_get(url, headers=None, tries=5, timeout=60, sleep=0.0, sec=False, opener=urllib.request.urlopen, nap=time.sleep):
    """GET -> bytes. 404·403·400 은 None. 그 밖의 실패는 지수 백오프로 다시 시도. sec=True 면 SEC User-Agent(환경 변수) 를 쓴다 (값은 기록하지 않는다)."""
    h = {"User-Agent": need_sec_ua() if sec else GENERIC_UA, "Accept-Encoding": "identity", **(headers or {})}
    last = None
    for k in range(tries):
        try:
            with opener(urllib.request.Request(url, headers=h), timeout=timeout) as r:
                data = r.read()
            if sleep:
                nap(sleep)
            return data
        except urllib.error.HTTPError as e:
            if e.code in (404, 403, 400):
                return None
            last = e
            nap(min(90, 2 ** k) * (5 if e.code in (418, 429) else 1))
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = e
            nap(min(60, 2 ** k))
    raise RuntimeError(scrub(f"{url[:80]} 실패: {type(last).__name__}"))


def sec_get(url, tries=5):
    return http_get(url, sec=True, sleep=0.13, tries=tries)
