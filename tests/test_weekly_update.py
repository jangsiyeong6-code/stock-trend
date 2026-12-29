import json
import subprocess
import tempfile
import unittest
from datetime import date
from pathlib import Path

import weekly_update as wu


def git(cwd, *a):
    return subprocess.run(["git", *a], cwd=cwd, capture_output=True, text=True, check=True).stdout


class AllowlistTest(unittest.TestCase):
    def test_allowed_and_not(self):
        for p in ("data/paper_lab.csv", "data/news_v6_gnews.jsonl", "data\\weekly_prices.csv.gz", "docs/NEWS_V6.md"):
            self.assertTrue(wu.is_allowed(p), p)
        for p in ("app.py", "weekly_update.py", "docs/OTHER.md", "tests/test_x.py", "database/x.csv", "data/../app.py", "/data/x.csv"):
            self.assertFalse(wu.is_allowed(p), p)

    def test_porcelain_z_with_rename_and_untracked(self):
        text = " M data/a.csv\0?? data/new file.csv\0R  data/new.csv\0app.py\0"
        paths = wu.parse_porcelain_z(text)
        self.assertEqual(paths, ["data/a.csv", "data/new file.csv", "data/new.csv", "app.py"])
        self.assertEqual(wu.disallowed(paths), ["app.py"])


class StepIsolationTest(unittest.TestCase):
    def test_failure_does_not_stop_next_steps(self):
        logs, ran = [], []

        def boom():
            raise RuntimeError("x")

        res = wu.run_steps([("a", lambda: ran.append("a") or {"status": "ok"}), ("b", boom),
                            ("c", lambda: ran.append("c") or {"status": "skipped", "detail": "d"})], logs.append)
        self.assertEqual(ran, ["a", "c"])
        self.assertEqual([res[k]["status"] for k in "abc"], ["ok", "failed", "skipped"])
        self.assertIn("RuntimeError", res["b"]["detail"])

    def test_trends_skips_when_collector_running_or_google_blocked(self):
        ctx = wu.Ctx(Path("."), True)
        r = wu.step_trends(ctx, running=lambda: True, probe=lambda: self.fail("must not probe"))
        self.assertEqual(r["status"], "skipped")
        r = wu.step_trends(ctx, running=lambda: False, probe=lambda: (False, "HTTP 429"))
        self.assertEqual(r["status"], "skipped")
        self.assertIn("429", r["detail"])

    def test_scrub_hides_user_agent(self):
        import os
        os.environ[wu.UA_ENV] = "secret-agent-value"
        try:
            self.assertEqual(wu.scrub("a secret-agent-value b"), "a *** b")
        finally:
            del os.environ[wu.UA_ENV]


class CloneTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.remote = root / "remote.git"
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(self.remote)], check=True)
        seed = root / "seed"
        seed.mkdir()
        git(seed, "init", "-q", "-b", "main")
        git(seed, "config", "user.email", "t@example.com")
        git(seed, "config", "user.name", "t")
        (seed / "data").mkdir()
        (seed / "data" / "a.csv").write_text("x\n", encoding="utf-8")
        (seed / "app.py").write_text("print(1)\n", encoding="utf-8")
        git(seed, "add", "-A")
        git(seed, "commit", "-q", "-m", "init")
        git(seed, "remote", "add", "origin", str(self.remote))
        git(seed, "push", "-q", "origin", "main")
        self.clone = root / "clone"
        subprocess.run(["git", "clone", "-q", str(self.remote), str(self.clone)], check=True)
        git(self.clone, "config", "user.email", "t@example.com")
        git(self.clone, "config", "user.name", "t")

    def tearDown(self):
        self.tmp.cleanup()

    def ctx(self):
        return wu.Ctx(self.clone, False, today=date(2026, 12, 26))

    def test_dirty_or_wrong_branch_aborts(self):
        (self.clone / "data" / "a.csv").write_text("changed\n", encoding="utf-8")
        self.assertIn("깨끗하지", wu.prepare_clone(self.ctx()))
        git(self.clone, "checkout", "-q", "--", "data/a.csv")
        git(self.clone, "checkout", "-q", "-b", "other")
        self.assertIn("main 브랜치가 아님", wu.prepare_clone(self.ctx()))

    def test_clean_main_fast_forwards(self):
        self.assertIsNone(wu.prepare_clone(self.ctx()))

    def test_data_only_and_tests_pass_goes_to_main(self):
        (self.clone / "data" / "a.csv").write_text("new\n", encoding="utf-8")
        (self.clone / "data" / "b.csv").write_text("b\n", encoding="utf-8")
        changed = wu.parse_porcelain_z(git(self.clone, "status", "--porcelain", "-z", "--untracked-files=all"))
        res = wu.publish(self.ctx(), True, changed)
        self.assertEqual(res["action"], "pushed_main")
        self.assertIn("weekly data update 2026-12-26", git(self.remote, "log", "-1", "--format=%s", "main"))

    def test_other_files_or_failed_tests_go_to_auto_branch(self):
        for tests_ok, touch in ((True, "app.py"), (False, "data/a.csv")):
            with self.subTest(tests_ok=tests_ok):
                (self.clone / touch).write_text("zzz\n", encoding="utf-8")
                changed = wu.parse_porcelain_z(git(self.clone, "status", "--porcelain", "-z", "--untracked-files=all"))
                before = git(self.remote, "rev-parse", "main").strip()
                res = wu.publish(self.ctx(), tests_ok, changed)
                self.assertEqual(res["action"], "pushed_branch")
                self.assertEqual(git(self.remote, "rev-parse", "main").strip(), before)       # main untouched
                self.assertIn(res["branch"], git(self.remote, "branch", "--list"))
                self.assertEqual(git(self.clone, "rev-parse", "--abbrev-ref", "HEAD").strip(), "main")
                self.assertEqual(git(self.clone, "status", "--porcelain").strip(), "")

    def test_dry_run_changes_nothing_and_writes_status(self):
        head = git(self.clone, "rev-parse", "HEAD")
        called = []
        code = wu.main(["--clone", str(self.clone), "--dry-run"],
                       steps_factory=lambda c: [("prices", lambda: called.append(1))])
        self.assertEqual(code, 0)
        self.assertEqual(called, [])
        self.assertEqual(git(self.clone, "rev-parse", "HEAD"), head)
        self.assertEqual(git(self.clone, "status", "--porcelain").strip(), "")          # .weekly/ is excluded from git
        status = json.loads((self.clone / ".weekly" / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["result"], "dry-run")
        self.assertIn("prices", status["would_run"])

    def test_real_run_isolates_failure_and_pushes_data(self):
        def ok():
            (self.clone / "data" / "a.csv").write_text("weekly\n", encoding="utf-8")
            return {"status": "ok"}

        def bad():
            raise RuntimeError("down")

        code = wu.main(["--clone", str(self.clone)], steps_factory=lambda c: [("bad", bad), ("good", ok)],
                       tests_runner=lambda: (0, False))
        self.assertEqual(code, 0)
        st = json.loads((self.clone / ".weekly" / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(st["steps"]["bad"]["status"], "failed")
        self.assertEqual(st["steps"]["good"]["status"], "ok")
        self.assertEqual(st["publish"]["action"], "pushed_main")

    def test_dirty_clone_aborts_main(self):
        (self.clone / "app.py").write_text("dirty\n", encoding="utf-8")
        self.assertEqual(wu.main(["--clone", str(self.clone)], steps_factory=lambda c: []), 1)
        st = json.loads((self.clone / ".weekly" / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(st["result"], "aborted")


if __name__ == "__main__":
    unittest.main()


class ExtendPricesTest(unittest.TestCase):
    def test_extend_appends_only_weeks_after_last_session(self):
        import pandas as pd
        import build_weekly_prices as bwp
        old = pd.DataFrame({"symbol": ["AAA"] * 2, "session": ["2026-11-27", "2026-12-04"], "open": 1.0, "close": 1.0, "volume": 1})
        days = pd.bdate_range("2026-11-16", "2026-12-18")
        daily = pd.DataFrame({"Open": 2.0, "Close": 3.0, "Volume": 10}, index=days)
        cols = pd.MultiIndex.from_product([["Open", "Close", "Volume"], ["AAA"]])
        data = pd.DataFrame({(c, "AAA"): daily[c] for c in ("Open", "Close", "Volume")}, index=days)
        data.columns = cols
        real = bwp.download
        bwp.download = lambda symbols, start: data
        try:
            new, failed = bwp.extend(old, ["AAA", "NOPE"], pd.Timestamp("2026-12-21"))
        finally:
            bwp.download = real
        self.assertEqual(list(new["session"]), ["2026-12-11", "2026-12-18"])
        self.assertEqual(failed, [])


class NewDataStepsTest(unittest.TestCase):
    def fake_ctx(self, tmp, rcs):
        ctx = wu.Ctx(Path(tmp), True)
        calls = []

        def run(args, timeout, name):
            calls.append((name, args[1:]))
            return rcs.pop(0), False
        ctx.run = run
        ctx.calls = calls
        return ctx

    def test_wikipedia_skips_without_map_and_never_calls_network(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = self.fake_ctx(d, [])
            r = wu.step_wikipedia(ctx)
            self.assertEqual(r["status"], "skipped")
            self.assertEqual(ctx.calls, [])

    def test_wikipedia_update_then_spikes_and_failure_is_skipped_not_fatal(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "data").mkdir()
            (Path(d) / "data" / "wikipedia_map.csv").write_text("x")
            (Path(d) / "data" / "wikipedia_pageviews_weekly.csv.gz").write_text("x")
            ctx = self.fake_ctx(d, [0, 0])
            self.assertEqual(wu.step_wikipedia(ctx)["status"], "ok")
            self.assertEqual([c[1] for c in ctx.calls], [["collect_wikipedia.py", "update"], ["collect_wikipedia.py", "spikes"]])
            ctx = self.fake_ctx(d, [1])
            r = wu.step_wikipedia(ctx)
            self.assertEqual(r["status"], "skipped")
            self.assertEqual(len(ctx.calls), 1)                                  # 실패하면 급증 주를 다시 뽑지 않는다

    def test_macro_step_skips_on_failure(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(wu.step_macro(self.fake_ctx(d, [0]))["status"], "ok")
            self.assertEqual(wu.step_macro(self.fake_ctx(d, [1]))["status"], "skipped")

    def test_warehouse_step_maps_exit_codes(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(wu.step_warehouse(self.fake_ctx(d, [0]))["status"], "ok")
            self.assertEqual(wu.step_warehouse(self.fake_ctx(d, [3]))["status"], "skipped")
            self.assertEqual(wu.step_warehouse(self.fake_ctx(d, [1]))["status"], "failed")
            ctx = self.fake_ctx(d, [0])
            wu.step_warehouse(ctx)
            self.assertEqual(ctx.calls[0][1][:3], ["-m", "data_warehouse", "weekly"])

    def test_financials_step_maps_exit_codes_and_runs_after_warehouse(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(wu.step_financials(self.fake_ctx(d, [0]))["status"], "ok")
            self.assertEqual(wu.step_financials(self.fake_ctx(d, [3]))["status"], "skipped")
            self.assertEqual(wu.step_financials(self.fake_ctx(d, [1]))["status"], "failed")
            ctx = self.fake_ctx(d, [0])
            wu.step_financials(ctx)
            self.assertEqual(ctx.calls[0][1][:2], ["collect_financials.py", "weekly"])
        names = [n for n, _ in wu.build_steps(wu.Ctx(Path("."), True))]
        self.assertLess(names.index("warehouse"), names.index("financials"))
        self.assertLess(names.index("financials"), names.index("data_quality"))

    def test_data_quality_step_warns_but_never_fails_on_new_problems(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(wu.step_data_quality(self.fake_ctx(d, [0]))["status"], "ok")
            warn = wu.step_data_quality(self.fake_ctx(d, [4]))
            self.assertEqual(warn["status"], "ok")
            self.assertIn("경고", warn["detail"])
            self.assertEqual(wu.step_data_quality(self.fake_ctx(d, [1]))["status"], "failed")
            ctx = self.fake_ctx(d, [0])
            wu.step_data_quality(ctx)
            self.assertEqual(ctx.calls[0][1][0], "data_quality.py")

    def test_failure_risk_step_skips_on_failure_and_runs_after_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(wu.step_failure_risk(self.fake_ctx(d, [0]))["status"], "ok")
            self.assertEqual(wu.step_failure_risk(self.fake_ctx(d, [1]))["status"], "skipped")
        names = [n for n, _ in wu.build_steps(wu.Ctx(Path("."), True))]
        for dep in ("insider", "short", "f13", "filings"):
            self.assertLess(names.index(dep), names.index("failure_risk"))

    def test_steps_registered_in_order_and_isolated(self):
        names = [n for n, _ in wu.build_steps(wu.Ctx(Path("."), True))]
        self.assertEqual(names[-6:], ["wikipedia", "macro", "warehouse", "financials", "ledger_check", "data_quality"])
        self.assertEqual(names.index("ledger"), names.index("failure_risk") + 1)
        self.assertLess(names.index("price_ranges"), names.index("ledger"))
        self.assertIn("paper", names)
