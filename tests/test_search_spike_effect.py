import unittest

import numpy as np
import pandas as pd

import analysis
import earnings_flag
import search_spike_effect as sse


def series(values, start="2022-01-02"):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="7D"))


class SpikeFlagTest(unittest.TestCase):
    def test_flag_does_not_use_future_values(self):
        rng = np.random.default_rng(1)
        full = series(np.r_[rng.integers(5, 15, 30), [60, 70, 10, 12], rng.integers(5, 15, 20)])
        flags_full, cont_full, _ = sse.spike_flags(full)
        for cut in range(10, len(full)):
            part_flags, part_cont, _ = sse.spike_flags(full.iloc[:cut])
            pd.testing.assert_series_equal(part_flags, flags_full.iloc[:cut])
            pd.testing.assert_series_equal(part_cont, cont_full.iloc[:cut])

    def test_changing_future_does_not_change_past_flags(self):
        base = series([10] * 12 + [30] + [10] * 6)
        changed = base.copy()
        changed.iloc[15:] = 999
        a = sse.spike_flags(base)[0].iloc[:15]
        b = sse.spike_flags(changed)[0].iloc[:15]
        pd.testing.assert_series_equal(a, b)

    def test_matches_repo_definition_first_week_only(self):
        s = series([10] * 10 + [25, 30, 10, 10])
        spike, cont, has_base = sse.spike_flags(s)
        self.assertEqual(list(s.index[spike]), [s.index[10]])
        self.assertEqual(list(s.index[cont]), [s.index[11]])
        self.assertFalse(has_base.iloc[:8].any())
        pd.testing.assert_series_equal(spike, analysis.detect_spikes(s)["spike"])


class EarningsStatusTest(unittest.TestCase):
    def test_same_as_flag_week(self):
        days = ["2022-01-27", "2022-04-28", "2022-07-28", "2022-10-27", "2023-01-26", "2023-08-01"]
        table = pd.DataFrame({"종목": "X", "실적일": days})
        weeks = pd.date_range("2022-01-02", "2023-07-30", freq="7D")
        got = sse.earnings_status(weeks, days)
        want = [earnings_flag.flag_week("X", w, table)[1] for w in weeks]
        self.assertEqual(list(got), want)

    def test_no_dates_is_unknown(self):
        self.assertEqual(list(sse.earnings_status(pd.date_range("2022-01-02", periods=2, freq="7D"), [])),
                         ["알수없음"] * 2)


def fake_panel(spike_effect=0.0, n_ticker=20, n_week=120, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(n_ticker):
        for w in range(n_week):
            move = rng.normal(0, 0.05)
            spike = rng.random() < 0.1
            ex = rng.normal(0, 0.03) + (spike_effect if spike else 0)
            rows.append(dict(ticker=f"T{t}", week=pd.Timestamp("2022-01-02") + pd.Timedelta(weeks=w),
                             spike=spike, spike_continued=False, has_baseline=True, move=move,
                             volume_ratio=1.0, earn_week="아니오", earn_next_week="아니오",
                             excess_1w=ex, excess_4w=ex, sample="기존30"))
    return pd.DataFrame(rows)


class MatchingTest(unittest.TestCase):
    def test_prepare_drops_continued_and_buckets(self):
        panel = pd.DataFrame({
            "ticker": "A", "week": pd.date_range("2022-01-02", periods=4, freq="7D"),
            "spike": [True, False, False, False], "spike_continued": [False, True, False, False],
            "has_baseline": [True, True, True, False], "move": [0.04, -0.06, 0.01, 0.2],
            "volume_ratio": 1.2, "earn_week": "아니오", "earn_next_week": "아니오",
            "excess_1w": [0.01, 0.02, -0.01, 0.0], "excess_4w": np.nan, "sample": "기존30",
        })
        p = sse.prepare(panel)
        self.assertEqual(len(p), 2)  # 이어진 주와 기준선 없는 주 제외
        self.assertEqual(list(p["size"]), ["3~5%", "<3%"])
        self.assertEqual(list(p["direction"]), ["상승", "상승"])

    def test_matched_effect_compares_within_cell_only(self):
        # 상승 큰 주: 급증은 항상 이김. 하락 주: 급증도 평범도 반반. 칸을 무시하면 차이가 부풀려진다.
        rows = []
        def add(spike, direction, ex, n):
            for _ in range(n):
                rows.append(dict(ticker="A", spike=spike, direction=direction, size="3~5%",
                                 earn_week="아니오", excess_1w=ex))
        add(True, "상승", 0.01, 10); add(False, "상승", 0.01, 10)
        add(False, "하락", -0.01, 30); add(False, "하락", 0.01, 30)
        p = pd.DataFrame(rows)
        beat, ex, n_spike, n_used = sse.matched_effect(p)
        self.assertAlmostEqual(beat, 0.0)
        self.assertEqual((n_spike, n_used), (10, 10))
        raw = sse.raw_compare(p)
        self.assertGreater(raw["급증"]["이긴비율(%)"], raw["평범"]["이긴비율(%)"])

    def test_spike_without_control_cell_is_dropped(self):
        p = pd.DataFrame([
            dict(ticker="A", spike=True, direction="상승", size="12%+", earn_week="아니오", excess_1w=0.02),
            dict(ticker="A", spike=False, direction="하락", size="3~5%", earn_week="아니오", excess_1w=0.02),
        ])
        self.assertEqual(sse.matched_effect(p)[2:], (1, 0))

    def test_recovers_planted_effect_and_null(self):
        null = sse.prepare(fake_panel(0.0))
        planted = sse.prepare(fake_panel(0.03, seed=1))
        b0, e0, *_ = sse.matched_effect(null)
        b1, e1, *_ = sse.matched_effect(planted)
        self.assertLess(abs(e0), 0.6)
        self.assertGreater(e1, 2.0)
        self.assertGreater(b1, 10)
        self.assertGreater(sse.permutation_p(null, n_perm=200), 0.01)
        self.assertLess(sse.permutation_p(planted, n_perm=200), 0.05)

    def test_bootstrap_interval_covers_planted_effect(self):
        p = sse.prepare(fake_panel(0.03, seed=2))
        lo, hi = sse.cluster_bootstrap(p, lambda s: sse.matched_effect(s)[1], n_boot=60)
        self.assertLess(lo, 3.0)
        self.assertGreater(hi, 3.0)


if __name__ == "__main__":
    unittest.main()
