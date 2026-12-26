"""research/earnings_moves.py 의 순수 함수 시험 (자료 창고 없이 돈다)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import earnings_moves as em  # noqa: E402


def test_reaction_date_after_close_and_weekend():
    # 2024-05-02(목) 20:30 UTC = 뉴욕 16:30 -> 장 마감 뒤 -> 다음 영업일(금)
    # 2024-05-03(금) 21:00 UTC = 뉴욕 17:00 -> 주말을 건너 월요일
    # 2024-05-02(목) 12:00 UTC = 뉴욕 08:00 -> 같은 날
    d = em.reaction_date(["2024-05-02T20:30:00.000Z", "2024-05-03T21:00:00.000Z", "2024-05-02T12:00:00.000Z"])
    assert list(d.dt.strftime("%Y-%m-%d")) == ["2024-05-03", "2024-05-06", "2024-05-02"]


def test_week_start_is_sunday():
    w = em.week_start(["2024-05-06", "2024-05-05", "2024-05-11"])
    assert list(w.dt.strftime("%Y-%m-%d")) == ["2024-05-05", "2024-05-05", "2024-05-05"]


def _filings():
    return pd.DataFrame({
        "form": ["10-Q", "8-K", "10-K", "10-Q", "8-K"],
        "filing_date": pd.to_datetime(["2024-05-10", "2024-05-02", "2024-02-20", "2024-08-09", "2024-07-30"]),
        "report_date": pd.to_datetime(["2024-03-31", "2024-05-02", "2023-12-31", "2024-06-30", "2024-07-30"]),
        "acceptance": ["2024-05-10T20:00:00.000Z", "2024-05-02T20:10:00.000Z", "2024-02-20T21:00:00.000Z", "2024-08-09T20:00:00.000Z", "2024-07-30T12:00:00.000Z"],
        "items": ["", "2.02,9.01", "", "", "2.02"]})


def test_match_events_prefers_8k_and_falls_back_to_periodic():
    e = em.match_events(_filings())
    assert list(e["src"]) == ["periodic", "k8", "k8"]            # 10-K 는 8-K 가 없어 접수일, 나머지 둘은 8-K 2.02
    assert list(e["react"].dt.strftime("%Y-%m-%d")) == ["2024-02-21", "2024-05-03", "2024-07-30"]
    assert list(e["week"].dt.strftime("%Y-%m-%d")) == ["2024-02-18", "2024-04-28", "2024-07-28"]


def test_clean_weeks_needs_two_consecutive_8k_events():
    e = em.match_events(_filings())
    weeks = pd.date_range("2024-02-04", periods=30, freq="7D")
    m = em.clean_weeks(e, weeks)
    # 첫 발표(periodic)와 둘째 사이는 깨끗하지 않음, 둘째~셋째(8-K 둘, 86일 간격) 사이는 깨끗
    assert not m[weeks <= pd.Timestamp("2024-04-28")].any()
    assert m[(weeks > pd.Timestamp("2024-04-28")) & (weeks <= pd.Timestamp("2024-07-28"))].all()
    assert not m[weeks > pd.Timestamp("2024-07-28")].any()


def test_expected_flags_use_only_past_events():
    weeks = pd.date_range("2020-01-05", periods=120, freq="7D")
    ev = [weeks[10]]                                               # 한 번만 발표
    f4 = em.expected_flags(ev, weeks, 4)
    # 작년 같은 분기: 발표 주 + 52 = 62 이 w+1..w+4 안에 들어가는 w = 58..61
    assert f4[58:62].all() and not f4[57] and not f4[62]
    # 직전 발표 + 13 = 23 이 들어가는 w = 19..22 (다음 발표가 없어 아직 유효)
    assert f4[19:23].all() and not f4[18]
    # 미래 정보 없음: 발표(10) 이전에는 아무 깃발도 없다
    assert not f4[:10].any()


def test_actual_flags_window():
    weeks = pd.date_range("2020-01-05", periods=30, freq="7D")
    f = em.actual_flags([weeks[10]], weeks, 3)
    assert f[7:10].all() and not f[6] and not f[10]


def test_holm_monotone_and_capped():
    out = em.holm([0.01, 0.04, 0.03])
    assert np.allclose(out, [0.03, 0.06, 0.06])
    assert (em.holm([0.5, 0.9]) <= 1).all()


def test_block_boot_mean_detects_positive_mean_and_not_zero():
    rng = np.random.default_rng(1)
    wk = np.repeat(np.arange(200), 5)
    pos = em.block_boot_mean(wk, rng.normal(0.02, 0.05, len(wk)), B=300, block=4)
    zero = em.block_boot_mean(wk, rng.normal(0.0, 0.05, len(wk)), B=300, block=4)
    assert pos["p"] < 0.01 and pos["구간"][0] > 0
    assert zero["p"] > 0.05
