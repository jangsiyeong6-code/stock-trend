"""앱 전체 점검 스크립트: 검색 화면에 여러 종목을 넣어 보고, 각 페이지를 열어 시간·오류를 잰다.
사용: python scripts/site_health.py [종목...]   (인터넷 필요, 결과는 표로 출력)"""
import re
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ["AAPL", "MSFT", "BRK.B", "GEF.B", "BF.B", "TSM", "BABA", "GME", "SNDL", "RIVN", "ARM", "CAVA",
          "XYZNOPE", "SPY", "SIVB", "WORK", "ZZZZ", "삼성전자", "apple"]
BAD_TEXT = re.compile(r"Traceback|Exception|nan%|\bNaN\b|\binf\b|None", re.I)


def sections(at):
    keys = {"eq_chart", "eq_summary", "eq_odds", "eq_failure_risk", "eq_price_ranges", "eq_cases", "eq_news"}
    return keys


def check(symbol):
    t0 = time.time()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    at.text_input[0].set_value(symbol)
    at.button[0].click()
    at.run()
    secs = time.time() - t0
    problems = []
    if at.exception:
        problems += [f"EXC {e.value[:120]}" for e in at.exception]
    problems += [f"error: {e.value[:120]}" for e in at.error]
    problems += [f"warning: {w.value[:120]}" for w in at.warning]
    blob = "\n".join(m.value for m in [*at.markdown, *at.info, *at.warning, *at.error, *at.caption])
    if "~" in blob.replace("&#126;", ""):
        problems.append("tilde in text")
    for m in re.finditer(r"(-?\d+(?:\.\d+)?)%", blob):
        if abs(float(m.group(1))) > 100 and "범위" not in blob[max(0, m.start() - 20):m.start()]:
            pass
    for m in BAD_TEXT.finditer(blob):
        problems.append(f"suspicious text '{m.group(0)}'")
    return secs, at, problems


if __name__ == "__main__":
    for s in sys.argv[1:] or SAMPLE:
        try:
            secs, at, problems = check(s)
            print(f"{s:10} {secs:6.1f}s subheaders={len(at.subheader)} {problems}")
        except Exception as exc:  # noqa: BLE001
            print(f"{s:10} CRASH {exc!r}")
