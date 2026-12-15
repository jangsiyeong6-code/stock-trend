import tempfile
import unittest
from pathlib import Path

import pandas as pd

import build_trends_v6 as bt
import news_v6 as n6

WEEKS = pd.date_range("2025-01-05", periods=30, freq="7D")


def write_staging(folder, ticker, values):
    rows = "\n".join(f"{w:%Y-%m-%d},{v}" for w, v in zip(WEEKS, values))
    (folder / f"{ticker}.csv").write_text(f"week,{ticker}\n{rows}\n", encoding="utf-8")


def flat_with_spike(level, spike_at=20, spike=60):
    v = [level] * len(WEEKS)
    v[spike_at] = spike
    return v


class MergeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.staging = root / "staging"
        self.staging.mkdir()
        self.paths = dict(wide_path=root / "wide.csv", groups_path=root / "groups.csv",
                          spikes_path=root / "spikes.csv", excluded_path=root / "excluded.csv")
        write_staging(self.staging, "ZZA", flat_with_spike(10))
        write_staging(self.staging, "ZZLOW", [1] * len(WEEKS))       # mean 1 < 5 -> excluded

    def tearDown(self):
        self.tmp.cleanup()

    def merge(self):
        return bt.merge(staging=self.staging, **self.paths)

    def test_adds_kept_excludes_low_volume_and_finds_spikes(self):
        s = self.merge()
        self.assertEqual((s["added"], s["excluded"]), (1, 1))
        wide = pd.read_csv(self.paths["wide_path"], index_col=0)
        self.assertEqual(list(wide.columns), ["ZZA"])
        self.assertEqual(list(pd.read_csv(self.paths["excluded_path"])["종목"]), ["ZZLOW"])
        spikes = pd.read_csv(self.paths["spikes_path"])
        self.assertEqual(list(spikes["종목"]), ["ZZA"])
        self.assertEqual(spikes["급증한 주"].iloc[0], f"{WEEKS[20]:%Y-%m-%d}")
        self.assertEqual(list(pd.read_csv(self.paths["groups_path"], index_col=0)["그룹"]), ["기타"])

    def test_second_run_changes_nothing(self):
        self.merge()
        before = {k: p.read_bytes() for k, p in self.paths.items()}
        s = self.merge()
        self.assertEqual((s["added"], s["excluded"], s["new_spikes"]), (0, 0, 0))
        self.assertEqual(before, {k: p.read_bytes() for k, p in self.paths.items()})

    def test_later_run_adds_only_the_new_ticker(self):
        self.merge()
        spikes_before = pd.read_csv(self.paths["spikes_path"])
        write_staging(self.staging, "ZZB", flat_with_spike(12, spike_at=15, spike=70))
        s = self.merge()
        self.assertEqual((s["added"], s["excluded"], s["total_tickers"]), (1, 0, 2))
        wide = pd.read_csv(self.paths["wide_path"], index_col=0)
        self.assertEqual(list(wide.columns), ["ZZA", "ZZB"])
        spikes = pd.read_csv(self.paths["spikes_path"])
        self.assertEqual(spikes[spikes["종목"] == "ZZA"].reset_index(drop=True).to_dict(), spikes_before.to_dict())
        self.assertEqual(set(spikes["종목"]), {"ZZA", "ZZB"})

    def test_staging_is_never_modified(self):
        before = {p.name: p.read_bytes() for p in self.staging.iterdir()}
        self.merge()
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.staging.iterdir()})

    def test_ticker_already_in_repo_is_skipped(self):
        earlier = sorted(bt.earlier_tickers())[0]
        write_staging(self.staging, earlier, flat_with_spike(10))
        s = self.merge()
        self.assertIn(earlier, s["earlier"])
        self.assertNotIn(earlier, pd.read_csv(self.paths["wide_path"], index_col=0).columns)

    def test_unfinished_last_week_is_kept_but_has_no_spike(self):
        today = pd.Timestamp.today().normalize()
        this_week = today - pd.Timedelta(days=(today.weekday() + 1) % 7)
        weeks = pd.date_range(end=this_week, periods=30, freq="7D")
        rows = "\n".join(f"{w:%Y-%m-%d},{10 if w != this_week else 90}" for w in weeks)
        (self.staging / "ZZC.csv").write_text(f"week,ZZC\n{rows}\n", encoding="utf-8")
        self.merge()
        self.assertIn(f"{this_week:%Y-%m-%d}", pd.read_csv(self.paths["wide_path"], index_col=0).index)
        spikes = pd.read_csv(self.paths["spikes_path"])
        self.assertNotIn(f"{this_week:%Y-%m-%d}", set(spikes[spikes["종목"] == "ZZC"]["급증한 주"]))


class TargetsTest(unittest.TestCase):
    def test_targets_keep_old_rows_and_append_new_spikes_only(self):
        with tempfile.TemporaryDirectory() as d:
            old_s, old_t = bt.SPIKES, n6.nv.TARGETS
            try:
                bt.SPIKES, n6.nv.TARGETS = Path(d) / "s.csv", Path(d) / "t.csv"
                pd.DataFrame({"종목": ["A", "B"], "그룹": ["기타"] * 2, "급증한 주": ["2025-01-05"] * 2,
                              "검색량": [50, 30], "기준선": [10, 10]}).to_csv(bt.SPIKES, index=False, encoding="utf-8-sig")
                n6.make_targets()
                first = pd.read_csv(n6.nv.TARGETS, encoding="utf-8-sig")
                pd.DataFrame({"종목": ["A", "B", "C"], "그룹": ["기타"] * 3, "급증한 주": ["2025-01-05"] * 3,
                              "검색량": [50, 30, 90], "기준선": [10, 10, 10]}).to_csv(bt.SPIKES, index=False, encoding="utf-8-sig")
                n6.make_targets()
                second = pd.read_csv(n6.nv.TARGETS, encoding="utf-8-sig")
            finally:
                bt.SPIKES, n6.nv.TARGETS = old_s, old_t
        self.assertEqual(list(second["종목"]), ["A", "B", "C"])          # C is strongest but is appended
        self.assertEqual(list(second["종목"][:2]), list(first["종목"]))
        self.assertEqual(list(second["순위"]), [1, 2, 3])


class HeadlineRuleTest(unittest.TestCase):
    def test_rule_only_headline_is_a_cause_unless_junk(self):
        key = ("ZZ", "2025-01-05")
        good = {key: {"증거": [{"head": "Zed Inc announces acquisition of Foo", "date": "2025-01-07", "url": "http://x", "domain": "d"}]}}
        self.assertEqual(len(n6.headline_candidates(key, good)), 1)
        self.assertEqual(n6.headline_candidates(key, {}), [])


if __name__ == "__main__":
    unittest.main()
