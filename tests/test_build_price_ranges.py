"""build_price_ranges.py 와 price_ranges_view.py 의 시험. 네트워크·큰 자료 없이 돈다."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import build_price_ranges as bpr  # noqa: E402
import price_ranges_view as view  # noqa: E402


def panel(n_weeks=120, symbols=("AAA", "BBB"), seed=0, short=("SHORT",), vol=(0.02, 0.06)):
    rng = np.random.default_rng(seed)
    weeks = pd.date_range("2020-01-03", periods=n_weeks, freq="7D")
    rows = []
    for s, v in zip(symbols, vol):
        px = 50 * np.exp(np.cumsum(rng.normal(0, v, n_weeks)))
        rows += [(s, w.date().isoformat(), p) for w, p in zip(weeks, px)]
    for s in short:                                   # 가격 기록이 20주뿐인 새 종목
        px = 20 * np.exp(np.cumsum(rng.normal(0, 0.03, 20)))
        rows += [(s, w.date().isoformat(), p) for w, p in zip(weeks[-20:], px)]
    return pd.DataFrame(rows, columns=["symbol", "session", "close"])


def test_ranges_are_ordered_and_nested():
    out = bpr.build(panel(n_weeks=300, symbols=tuple(f"S{i}" for i in range(80)), vol=tuple([0.03] * 80)))
    ok = out[out["status"] == "ok"]
    assert len(ok) == 80
    for h in bpr.HORIZONS:
        assert (ok[f"{h}_80_lo"] < ok[f"{h}_50_lo"]).all() and (ok[f"{h}_50_lo"] < 1).all()
        assert (ok[f"{h}_50_hi"] < ok[f"{h}_80_hi"]).all() and (ok[f"{h}_50_hi"] > 1).all()
    assert (ok["1y_80_hi"] - ok["1y_80_lo"] > ok["1m_80_hi"] - ok["1m_80_lo"]).all()      # 기간이 길수록 넓다


def test_riskier_stock_gets_wider_range_and_short_history_is_flagged():
    out = bpr.build(panel()).set_index("symbol")
    assert out.loc["SHORT", "status"] == "자료 부족" and pd.isna(out.loc["SHORT", "1m_80_lo"])
    assert out.loc["BBB", "status"] == "ok"
    assert out.loc["BBB", "6m_80_hi"] - out.loc["BBB", "6m_80_lo"] > out.loc["AAA", "6m_80_hi"] - out.loc["AAA", "6m_80_lo"]
    assert (out["as_of"] == out["as_of"].iloc[0]).all() and out.loc["AAA", "base_price"] > 0


def test_delisted_stock_without_last_week_is_left_out():
    p = panel()
    p = p[~((p["symbol"] == "AAA") & (p["session"] == p["session"].max()))]
    assert "AAA" not in set(bpr.build(p)["symbol"])


def test_calibration_uses_only_finished_outcomes():
    """마지막 h주 안에 시작한 주는 결과가 없으므로 보정에 쓰이지 않는다: 마지막 주 가격을 바꿔도 h 가 크면 영향이 같은 행만 변한다."""
    p = panel(n_weeks=300, symbols=tuple(f"S{i}" for i in range(80)), vol=tuple([0.03] * 80))
    close = p.pivot_table(index="session", columns="symbol", values="close")
    blend = bpr.sigma_blend(close)
    q = bpr.calibration_quantiles(close, blend, 4)
    assert q is not None and q[0.10] < q[0.25] < 0 < q[0.75] < q[0.90]
    assert bpr.calibration_quantiles(close.iloc[:50, :3], bpr.sigma_blend(close.iloc[:50, :3]), 52) is None      # 표본 부족이면 보정 안 함


def test_range_ratios_normal_and_calibrated():
    r = bpr.range_ratios(0.05, 4)                                     # M2: 대칭 정규
    lo, hi = r[80]
    assert abs(np.log(lo) + np.log(hi)) < 1e-9 and hi > r[50][1] > 1
    q = {0.10: -1.5, 0.25: -0.6, 0.75: 0.7, 0.90: 1.4}
    c = bpr.range_ratios(0.05, 4, q)
    assert abs(c[80][0] - np.exp(-1.5 * 0.05 * 2)) < 1e-9 and abs(c[50][1] - np.exp(0.7 * 0.05 * 2)) < 1e-9


def test_methods_match_research_choice():
    assert bpr.METHOD == {"1m": "M4", "6m": "M4", "1y": "M2"}
    assert list(bpr.OUT.parts[-2:]) == ["data", "price_ranges.csv"]


def rec(**kw):
    r = {"symbol": "X", "as_of": "2026-12-18", "base_price": 100.0, "status": "ok"}
    for h in ("1m", "6m", "1y"):
        r.update({f"{h}_50_lo": 0.95, f"{h}_50_hi": 1.07, f"{h}_80_lo": 0.90, f"{h}_80_hi": 1.15})
    r.update(kw)
    return r


def test_view_table_shows_prices_and_percent():
    intro, rows = view.card_text(rec())
    assert [r["기간"] for r in rows] == ["1개월 뒤", "6개월 뒤", "1년 뒤"]
    assert rows[0]["80% 범위"] == "90.00 – 115.00 (−10% – +15%)"
    assert rows[0]["50% 범위"] == "95.00 – 107.00 (−5% – +7%)"
    assert "2026-12-18" in intro


def test_view_short_history_and_missing_show_message_not_range():
    t, rows = view.card_text(rec(status="자료 부족"))
    assert rows == [] and "40주" in t
    t, rows = view.card_text(None)
    assert rows == [] and "없어요" in t


def test_view_warning_and_no_tilde():
    text = " ".join(view.WARNING)
    assert "3분의 1" in text and "오를지 내릴지" in text and "1년 범위" in text and "무너지는" in text
    for s in [text, view.NO_HISTORY, view.NOT_FOUND, view.range_cell(100, 0.9, 1.1), view.card_text(rec())[0]]:
        assert "~" not in s


def test_view_lookup_is_case_insensitive():
    t = pd.DataFrame([rec(symbol="ABC")])
    assert view.lookup(t, "abc")["symbol"] == "ABC" and view.lookup(t, "ZZZ") is None


def test_weekly_update_registers_price_ranges_after_prices():
    import weekly_update as wu
    names = [n for n, _ in wu.build_steps(wu.Ctx(Path("."), True))]
    assert names.index("price_ranges") == names.index("prices") + 1
    assert wu.is_allowed("data/price_ranges.csv")
