import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import check_rise_calibration as crc  # noqa: E402


def test_fit_intercept_recovers_shift():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 200000)
    z = np.log(p / (1 - p)) - 0.4                       # 실제는 p 보다 낮다: 절편 -0.4
    y = (rng.uniform(size=p.size) < 1 / (1 + np.exp(-z))).astype(float)
    a = crc.fit_intercept(p, y, np.ones_like(p))
    assert abs(a + 0.4) < 0.03
    assert abs(crc.apply_intercept(p, a).mean() - y.mean()) < 0.003      # 보정 뒤 평균이 실제와 같다


def test_fit_intercept_zero_when_calibrated():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.1, 0.9, 200000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    assert abs(crc.fit_intercept(p, y, np.ones_like(p))) < 0.03


def test_fit_intercept_respects_weights():
    p = np.array([0.5, 0.5])
    y = np.array([1.0, 0.0])
    a = crc.fit_intercept(p, y, np.array([3.0, 1.0]))
    assert abs(crc.sigmoid(a) - 0.75) < 1e-6


def test_size_bucket():
    assert crc.size_bucket(5e8) == "3억–10억 달러"
    assert crc.size_bucket(2e9) == "10억–50억 달러"
    assert crc.size_bucket(1e10) == "50억–200억 달러"
    assert crc.size_bucket(5e10) == "200억 달러 이상"
    assert crc.size_bucket(float("nan")) == "크기 모름"
    assert crc.size_bucket(1e8) == "3억–10억 달러"          # 계산 오차로 3억 밑이면 가장 작은 칸


def test_calib_table_weights_and_ece():
    p = np.array([0.2, 0.2, 0.8, 0.8])
    y = np.array([0.0, 0.0, 1.0, 1.0])
    rows, ece = crc.calib_table(p, y, np.ones(4), k=2)
    assert len(rows) == 2 and abs(ece - 0.2) < 1e-9
    assert abs(rows[0]["실제 비율"]) < 1e-9 and abs(rows[1]["실제 비율"] - 1) < 1e-9


def test_summarize_basic():
    p = np.array([0.6, 0.6, 0.6, 0.6])
    y = np.array([1.0, 0.0, 0.0, 0.0])
    s = crc.summarize(p, y, np.ones(4))
    assert abs(s["차이(예측-실제)"] - 0.35) < 1e-9
    assert abs(s["Brier"] - ((0.4 ** 2) + 3 * 0.36) / 4) < 1e-9
    assert abs(s["Brier(실제 평균만 말함)"] - 0.25 * 0.75) < 1e-9


def test_last_run_cuts_old_company_with_same_ticker():
    d = list(pd.date_range("2010-01-01", periods=10, freq="7D")) + list(pd.date_range("2015-01-01", periods=10, freq="7D"))
    assert crc.last_run(d) == 10
    assert crc.last_run(d[10:]) == 0
    assert crc.last_run([]) == 0


def test_weekly_from_daily_takes_last_day_of_week():
    idx = pd.to_datetime(["2020-01-06", "2020-01-10", "2020-01-13"])          # 월, 금, 월
    w = crc.weekly_from_daily(pd.Series([1.0, 2.0, 3.0], index=idx))
    assert list(w.values) == [2.0, 3.0]


def test_recal_walk_uses_only_finished_rows():
    # 2020 년 행은 실제 100% 오름(결과가 2021 안에 끝남), 2021 년 행은 0% -> 2021 에 적용할 절편은 2020 행(1 월 1 일 전에 끝난 것)만 본다
    wk = pd.to_datetime(["2020-03-01"] * 50 + ["2020-12-20"] * 50 + ["2021-03-01"] * 50)
    F = pd.DataFrame({"week": wk, "p": 0.5, "y": [1.0] * 50 + [0.0] * 50 + [0.0] * 50, "w": 1.0})
    pc, coefs = crc.recal_walk(F, h=4)                                            # MIN_RECAL_WEIGHT 보다 작아 아무 해도 보정하지 않는다
    assert coefs == {} and np.isnan(pc).all()
    old = crc.MIN_RECAL_WEIGHT
    try:
        crc.MIN_RECAL_WEIGHT = 10
        pc, coefs = crc.recal_walk(F, h=4)
    finally:
        crc.MIN_RECAL_WEIGHT = old
    # 2021-01-01 전에 끝난 행 = 2020-03-01 의 50행(y=1)만 (2020-12-20 + 4주 = 2021 년이라 제외)
    assert list(coefs) == [2021] and coefs[2021]["a"] > 5
    assert np.isnan(pc[:100]).all() and (pc[100:] > 0.99).all()


def test_recal_fixed_applies_only_after_split():
    wk = pd.to_datetime(["2021-01-04"] * 20 + ["2022-02-07"] * 20)
    F = pd.DataFrame({"week": wk, "p": 0.5, "y": [1.0] * 10 + [0.0] * 10 + [1.0] * 20, "w": 1.0})
    pc, a, n = crc.recal_fixed(F, h=4)
    assert n == 20 and abs(a) < 1e-6 and np.isnan(pc[:20]).all() and np.allclose(pc[20:], 0.5)
