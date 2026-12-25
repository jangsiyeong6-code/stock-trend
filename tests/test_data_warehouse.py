"""data_warehouse 시험: 작은 가짜 자료만 쓴다 (진짜 창고·네트워크 없음)."""
import json
import os
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from data_warehouse import catalog, config, derive, jobs, loader, store
from data_warehouse.collectors import imports, korea, macro, sec_bulk, us_delisted, us_master, yf_daily


class TmpWarehouse(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self._env = mock.patch.dict(os.environ, {config.ENV_DIR: self._tmp.name})
        self._env.start()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._env.stop()
        self._tmp.cleanup()


class ConfigTests(TmpWarehouse):
    def test_root_follows_env_and_creates_dir(self):
        self.assertEqual(config.root(), self.root)

    def test_check_room_stops_when_free_space_would_drop_below_floor(self):
        gb = config.GB
        with self.assertRaises(config.StopStep):
            config.check_room(expected_bytes=5 * gb, free_fn=lambda: 18 * gb, size_fn=lambda p: 0)
        config.check_room(expected_bytes=2 * gb, free_fn=lambda: 18 * gb, size_fn=lambda p: 0)      # 16GB 남음 -> 통과

    def test_check_room_stops_at_warehouse_cap(self):
        gb = config.GB
        with self.assertRaises(config.StopStep):
            config.check_room(expected_bytes=gb, free_fn=lambda: 100 * gb, size_fn=lambda p: int(14.5 * gb))

    def test_sec_user_agent_required_and_scrubbed(self):
        with mock.patch.dict(os.environ, {config.UA_ENV: ""}):
            with self.assertRaises(config.MissingUA):
                config.need_sec_ua()
        with mock.patch.dict(os.environ, {config.UA_ENV: "Secret Name secret@example.org"}):
            self.assertNotIn("secret@example.org", config.scrub("x Secret Name secret@example.org y"))

    def test_http_get_returns_none_on_404_and_retries(self):
        import urllib.error
        calls = []

        def opener(req, timeout):
            calls.append(1)
            if len(calls) < 3:
                raise urllib.error.URLError("boom")
            raise urllib.error.HTTPError(req.full_url, 404, "nf", {}, None)
        self.assertIsNone(config.http_get("http://x", opener=opener, nap=lambda s: None))
        self.assertEqual(len(calls), 3)


def prices(tickers, days=5, start="2024-01-02"):
    rows = []
    for t in tickers:
        for i, d in enumerate(pd.bdate_range(start, periods=days)):
            rows.append({"ticker": t, "date": d.date(), "open": 1.0 + i, "high": 2.0, "low": 0.5, "close": 1.5 + i, "adj_close": 1.4 + i,
                         "volume": 100.0, "dividends": 0.0, "splits": 0.0})
    return pd.DataFrame(rows)


class LoaderTests(TmpWarehouse):
    def setUp(self):
        super().setUp()
        store.write_parquet(prices(["AAA", "BBB"]), self.root / "us_prices_daily" / "b_00001.parquet")

    def test_filters_dates_columns_limit(self):
        df = loader.load("us_prices_daily", ticker="AAA", start="2024-01-03", end="2024-01-05", columns=["ticker", "date", "close"])
        self.assertEqual(list(df.columns), ["ticker", "date", "close"])
        self.assertEqual(len(df), 3)
        self.assertEqual(set(df["ticker"]), {"AAA"})
        self.assertEqual(len(loader.load("us_prices_daily", ticker=["AAA", "BBB"], limit=4)), 4)

    def test_unknown_column_and_missing_dataset_raise(self):
        with self.assertRaises(KeyError):
            loader.load("us_prices_daily", nope=1)
        with self.assertRaises(FileNotFoundError):
            loader.load("does_not_exist")
        with self.assertRaises(ValueError):
            loader._ident("a; drop table x")

    def test_where_clause(self):
        df = loader.load("us_prices_daily", where="close > 3")
        self.assertTrue((df["close"] > 3).all())

    def test_incremental_file_overrides_older_rows(self):
        newer = prices(["AAA"], days=1, start="2024-01-02")
        newer["close"] = 99.0
        store.write_parquet(newer, self.root / "us_prices_daily" / "incr_20240110_00001.parquet")
        df = loader.load("us_prices_daily", ticker="AAA")
        self.assertEqual(len(df), 5)                                         # 같은 (ticker,date) 는 한 줄
        self.assertEqual(float(df.loc[df["date"] == pd.Timestamp(2024, 1, 2), "close"].iloc[0]), 99.0)
        self.assertNotIn("filename", df.columns)

    def test_dataset_without_date_col_rejects_date_filter(self):
        store.write_dataset("us_master", pd.DataFrame({"ticker": ["A"], "name": ["x"]}))
        with self.assertRaises(KeyError):
            loader.load("us_master", start="2020-01-01")
        self.assertEqual(len(loader.load("us_master", ticker="A")), 1)


class CatalogTests(TmpWarehouse):
    def test_describe_counts_range_and_absent(self):
        store.write_parquet(prices(["AAA"]), self.root / "us_prices_daily" / "b_00001.parquet")
        d = catalog.describe("us_prices_daily")
        self.assertEqual((d["status"], d["rows"], d["start"], d["end"]), ("ok", 5, "2024-01-02", "2024-01-08"))
        self.assertIn("close", [c["name"] for c in d["columns"]])
        self.assertTrue(d["ko"] and d["en"] and d["source"])
        self.assertEqual(catalog.describe("kr_master")["status"], "absent")

    def test_build_writes_catalog_and_samples_and_status_text(self):
        store.write_parquet(prices(["AAA"]), self.root / "us_prices_daily" / "b_00001.parquet")
        with mock.patch.object(catalog, "CATALOG_REPO", self.root / "repo_catalog.json"), mock.patch.object(catalog, "SAMPLES", self.root / "samples"):
            cat = catalog.build()
        self.assertTrue((self.root / "catalog.json").exists())
        self.assertTrue((self.root / "repo_catalog.json").exists())
        self.assertTrue((self.root / "samples" / "us_prices_daily.csv").exists())
        self.assertEqual(json.loads((self.root / "catalog.json").read_text(encoding="utf-8"))["datasets"]["us_prices_daily"]["rows"], 5)
        text = catalog.status_text(cat)
        self.assertIn("us_prices_daily", text)
        self.assertIn("2024-01-02 – 2024-01-08", text)

    def test_every_dataset_has_korean_and_english_text(self):
        from data_warehouse.meta import DATASETS
        for n, m in DATASETS.items():
            self.assertTrue(m["ko"] and m["en"] and m["source"] and m["freq"], n)
            for text in (m["ko"], m["en"], m["pit"], m["gaps"]):
                self.assertNotIn("~", text, n)                                  # '~' 는 마크다운에서 취소선

    def test_duckdb_views(self):
        import duckdb
        store.write_parquet(prices(["AAA", "BBB"]), self.root / "us_prices_daily" / "b_00001.parquet")
        path = derive.build_duckdb()
        con = duckdb.connect(str(path), read_only=True)
        self.assertEqual(con.execute("select count(*) from us_prices_daily").fetchone()[0], 10)


class CollectorPureTests(unittest.TestCase):
    def test_tidy_long_table_and_missing(self):
        idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
        cols = pd.MultiIndex.from_product([["AAA", "BBB"], ["Open", "High", "Low", "Close", "Adj Close", "Volume", "Dividends", "Stock Splits"]])
        raw = pd.DataFrame(np.nan, index=idx, columns=cols)
        raw["AAA"] = 1.0
        df, missing = yf_daily.tidy(raw, ["AAA", "BBB", "CCC"])
        self.assertEqual(missing, ["BBB", "CCC"])
        self.assertEqual(list(df.columns), yf_daily.COLS)
        self.assertEqual(len(df), 2)

    def test_collect_resumes_and_does_not_mark_rate_limited_as_missing(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {config.ENV_DIR: d}):
            seq = [(pd.DataFrame(columns=yf_daily.COLS), [], True),                 # 429: 아무것도 못 받음
                   (prices(["AAA"]), ["ZZZ"], False)]
            with mock.patch.object(yf_daily, "download_batch", side_effect=seq), mock.patch.object(yf_daily.time, "sleep"):
                st = yf_daily.collect("us_prices_daily", ["AAA", "ZZZ"], batch=5)
            self.assertEqual(st["no_data"], ["ZZZ"])
            self.assertEqual(sorted(st["done"]), ["AAA", "ZZZ"])
            with mock.patch.object(yf_daily, "download_batch", side_effect=AssertionError("이미 끝났으면 다시 받지 않는다")):
                yf_daily.collect("us_prices_daily", ["AAA", "ZZZ"], batch=5)

    def test_facts_rows_long_table(self):
        doc = {"cik": 320193, "facts": {"us-gaap": {"Assets": {"units": {"USD": [
            {"end": "2023-09-30", "val": 352583000000, "accn": "0000320193-23-000106", "fy": 2023, "fp": "FY", "form": "10-K", "filed": "2023-11-03", "frame": "CY2023Q3I"},
            {"start": "2022-10-01", "end": "2023-09-30", "val": 1, "accn": "a", "fy": 2023, "fp": "FY", "form": "10-K", "filed": "2023-11-04"}]}}}}}
        df = sec_bulk.facts_rows(doc)
        self.assertEqual(len(df), 2)
        self.assertEqual(set(df.columns), set(sec_bulk.FACT_COLS))
        self.assertEqual(df["filed"].iloc[0], date(2023, 11, 3))
        self.assertTrue((df["cik"] == 320193).all())
        self.assertTrue(sec_bulk.facts_rows({"cik": 1, "facts": {}}).empty)

    def test_submissions_parsing(self):
        doc = {"cik": "0000320193", "name": "Apple Inc.", "sic": "3571", "sicDescription": "Electronic Computers", "tickers": ["AAPL"], "exchanges": ["Nasdaq"],
               "formerNames": [{"name": "Apple Computer", "from": "1977", "to": "2007-01-09T00:00:00.000Z"}],
               "filings": {"recent": {"accessionNumber": ["a1", "a2"], "filingDate": ["2024-02-01", "2024-03-01"], "reportDate": ["2023-12-30", ""],
                                      "acceptanceDateTime": ["x", "y"], "form": ["10-Q", "8-K"], "items": ["", "2.02,9.01"], "size": [10, 20],
                                      "isXBRL": [1, 0], "primaryDocument": ["d.htm", "e.htm"]}}}
        row = sec_bulk.company_row(doc)
        self.assertEqual((row["cik"], row["tickers"], row["sic"]), (320193, "AAPL", "3571"))
        f = sec_bulk.filing_rows(doc["filings"]["recent"], 320193)
        self.assertEqual(list(f["form"]), ["10-Q", "8-K"])
        self.assertEqual(f["items"].iloc[1], "2.02,9.01")
        self.assertTrue(sec_bulk.keep_filings(doc, set()))
        self.assertFalse(sec_bulk.keep_filings({"cik": 5, "tickers": []}, set()))
        self.assertTrue(sec_bulk.keep_filings({"cik": 5, "tickers": []}, {5}))
        self.assertTrue(sec_bulk.filing_rows({}, 1).empty)

    def test_nasdaq_files_skip_test_issues_and_symbols_with_dollar(self):
        nas = ("Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n"
               "AAPL|Apple|Q|N|N|100|N|N\nZTST|Test|Q|Y|N|100|N|N\nQQQ|Invesco QQQ|G|N|N|100|Y|N\nFile Creation Time: 1|||||||\n")
        oth = ("ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
               "IBM|IBM|N|IBM|N|100|N|IBM\nBRK.B|Berkshire|N|BRK.B|N|100|N|BRK.B\nXX$A|Pref|N|XX$A|N|100|N|XX$A\nFile Creation Time: 1||||||\n")
        df = us_master.parse_nasdaq_files(nas, oth)
        self.assertEqual(sorted(df["ticker"]), ["AAPL", "BRK.B", "IBM", "QQQ"])
        self.assertTrue(df.set_index("ticker").loc["QQQ", "is_etf"])
        self.assertEqual(us_master.yahoo("BRK.B"), "BRK-B")

    def test_build_master_merges_listed_sec_and_delisted(self):
        listed = pd.DataFrame({"ticker": ["AAPL"], "name": ["Apple"], "exchange": ["NASDAQ"], "is_etf": [False]})
        sec = pd.DataFrame({"cik": [320193, 999], "name": ["Apple", "Otc Co"], "ticker": ["AAPL", "OTCX"], "sec_exchange": ["Nasdaq", "OTC"]})
        dl = pd.DataFrame({"cik": [5], "ticker": ["GONE"], "name": ["Gone Inc"], "sic": ["2834"], "sic_desc": ["Pharma"], "delist_date": ["2020-05-01"], "delist_reason": ["파산"]})
        comp = pd.DataFrame({"cik": [320193], "sic": ["3571"], "sic_desc": ["Computers"]})
        m = us_master.build_master(listed, sec, dl, comp).set_index("ticker")
        self.assertEqual(set(m.index), {"AAPL", "OTCX", "GONE"})
        self.assertEqual(m.loc["AAPL", "sic"], "3571")
        self.assertEqual(m.loc["GONE", "status"], "delisted")
        self.assertEqual(str(m.loc["GONE", "delist_date"])[:10], "2020-05-01")
        self.assertEqual(m.loc["OTCX", "status"], "listed")

    def test_ticker_history_keeps_first_seen_and_updates_last_seen(self):
        d1, d2 = date(2026, 1, 1), date(2026, 2, 1)
        snap = pd.DataFrame({"cik": [1], "ticker": ["AAA"], "exchange": ["N"], "source": ["s"]})
        h = us_master.merge_history(None, snap, d1)
        h2 = us_master.merge_history(h, snap, d2)
        self.assertEqual((h2["first_seen"].iloc[0], h2["last_seen"].iloc[0]), (d1, d2))
        snap2 = pd.DataFrame({"cik": [1], "ticker": ["BBB"], "exchange": ["N"], "source": ["s"]})
        self.assertEqual(len(us_master.merge_history(h2, snap2, d2)), 2)

    def test_french_parser_blocks_and_missing(self):
        text = ("This file was created...\n\n,Mkt-RF,SMB,HML,RF\n20240102, 0.5, -0.1, 0.2, 0.01\n20240103, -99.99, 0.1, 0.3, 0.01\n\n Annual\n,Mkt-RF\n2023, 5\n")
        df = macro.parse_french(text)
        self.assertEqual(set(df["name"]), {"Mkt-RF", "SMB", "HML", "RF"})
        self.assertTrue(df[(df["name"] == "Mkt-RF") & (df["date"] == date(2024, 1, 3))]["value"].isna().all())

    def test_cboe_and_treasury_parsers(self):
        c = macro.parse_cboe("DATE,SKEW\n01/02/1990,126.09\n", "SKEW")
        self.assertEqual((c["close"].iloc[0], c["date"].iloc[0]), (126.09, date(1990, 1, 2)))
        c2 = macro.parse_cboe("DATE,OPEN,HIGH,LOW,CLOSE\n01/02/1990,1,2,0.5,1.5\n", "VIX")
        self.assertEqual(c2["close"].iloc[0], 1.5)
        t = macro.parse_treasury('Date,"1 Mo","10 Yr"\n01/02/2024,5.5,4.0\n')
        self.assertEqual(list(t.columns), ["date", "1mo", "10yr"])

    def test_finra_parser_handles_fractional_volume(self):
        text = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\r\n20240102|A|214302|2595|425742|B,Q,N\r\n20261224|B|73441.9|654|352137.8|Q\r\n"
        df = macro.parse_finra(text)
        self.assertEqual(list(df["ticker"]), ["A", "B"])
        self.assertEqual(df["date"].iloc[0], date(2024, 1, 2))
        self.assertAlmostEqual(df["short_volume"].iloc[1], 73441.9)

    def test_stockanalysis_parse_and_junk_filter(self):
        body = json.dumps({"status": 200, "data": [{"t": "2023-03-09", "o": 1, "h": 2, "l": 0.5, "c": 1.5, "a": 1.5, "v": 10}, {"t": "2023-03-08", "o": 1, "h": 2, "l": 0.5, "c": 1.6, "a": 1.6, "v": 5}]})
        df = us_delisted.parse(body, "SIVB")
        self.assertEqual(list(df["date"]), [date(2023, 3, 8), date(2023, 3, 9)])
        self.assertEqual(list(df.columns), us_delisted.COLS)
        self.assertTrue(us_delisted.parse(json.dumps({"status": 200, "data": []}), "X").empty)
        self.assertTrue(us_delisted.JUNK.search("ABCDW") and us_delisted.JUNK.search("XYZU") and not us_delisted.JUNK.search("ABCD"))

    def test_naver_frame(self):
        raw = pd.DataFrame({"Open": [1.0], "High": [2.0], "Low": [0.5], "Close": [1.5], "Volume": [10], "Change": [0.01]}, index=pd.to_datetime(["2013-07-23"]))
        raw.index.name = "Date"
        f = korea.naver_frame(raw, "037630.KQ")
        self.assertEqual((f["ticker"].iloc[0], f["date"].iloc[0], f["source"].iloc[0]), ("037630.KQ", date(2013, 7, 23), "naver"))
        self.assertTrue(korea.naver_frame(None, "x").empty)

    def test_korea_master_merges_delisted(self):
        listing = pd.DataFrame({"Code": ["005930", "035720"], "Name": ["삼성전자", "카카오"], "Market": ["KOSPI", "KOSDAQ"]})
        dl = pd.DataFrame({"Symbol": ["999999", "005930"], "Name": ["폐지사", "삼성전자"], "Market": ["KOSDAQ", "KOSPI"],
                           "ListingDate": ["2001-01-01", None], "DelistingDate": ["2020-01-01", None], "Reason": ["파산", None]})
        m = korea.master_from_listing(listing, dl).set_index("code")
        self.assertEqual(m.loc["005930", "yahoo_ticker"], "005930.KS")
        self.assertEqual(m.loc["035720", "yahoo_ticker"], "035720.KQ")
        self.assertEqual(m.loc["999999", "status"], "delisted")
        self.assertEqual(len(m), 3)

    def test_wide_to_long_and_trends(self):
        wide = pd.DataFrame({"": ["2024-01-07", "2024-01-14"], "AAA": [10, np.nan], "BBB": [0, 5]})
        long = imports.wide_to_long(wide, "week", val="search_value")
        self.assertEqual(len(long), 3)                                         # 빈 칸은 뺀다
        self.assertEqual(set(long.columns), {"week", "ticker", "search_value"})


class ImportAndWeeklyTests(TmpWarehouse):
    def test_imports_are_idempotent_and_skip_missing(self):
        repo = self.root / "repo"
        (repo / "data").mkdir(parents=True)
        pd.DataFrame({"week": ["2024-01-07"], "VIX": [14.0]}).to_csv(repo / "data" / "macro_weekly.csv", index=False)
        with mock.patch.object(imports, "REPO", repo):
            r = imports.run(only=["macro_weekly", "weekly_prices"])
            self.assertEqual(r["status"], "ok")
            mtime = (self.root / "macro_weekly" / "data.parquet").stat().st_mtime_ns
            imports.run(only=["macro_weekly"])
            self.assertEqual((self.root / "macro_weekly" / "data.parquet").stat().st_mtime_ns, mtime)   # 원본이 안 바뀌면 다시 안 만든다
        self.assertEqual(len(loader.load("macro_weekly")), 1)

    def test_weekly_skips_when_warehouse_folder_missing(self):
        with mock.patch.dict(os.environ, {config.ENV_DIR: str(self.root / "nope")}):
            self.assertEqual(jobs.weekly(minutes=1)["status"], "skipped")

    def test_weekly_isolates_failures_and_respects_time_box(self):
        def boom(**kw):
            raise RuntimeError("x")
        fake = {n: (lambda **kw: {"status": "ok"}) for n in ("imports", "us_master", "us_prices", "etf_index", "korea", "crypto", "fred", "treasury", "cboe", "french", "finra", "sec")}
        fake["fred"] = boom
        with mock.patch.dict(jobs.JOBS, fake), mock.patch("data_warehouse.collectors.sec_bulk.stale_days", return_value=0), \
                mock.patch("data_warehouse.derive.build_duckdb"), mock.patch("data_warehouse.derive.no_data_tickers"):
            res = jobs.weekly(minutes=5)
            self.assertEqual(res["failed"], ["fred"])
            self.assertEqual(res["results"]["cboe"]["status"], "ok")
            res0 = jobs.weekly(minutes=0)
            self.assertTrue(all(r["status"] == "skipped" for r in res0["results"].values()))

    def test_weekly_prices_new_tickers_full_then_incremental_only_for_known_good(self):
        config.save_state("us_prices_daily", {"done": ["AAA", "BBB", "GONE"], "no_data": ["GONE"]})
        calls = []

        def fake_collect(dataset, tickers, **kw):
            calls.append((sorted(tickers), kw.get("start") is not None))
            if kw.get("start") is None:
                st = config.load_state("us_prices_daily")
                st["done"] = sorted(set(st["done"]) | set(tickers))
                config.save_state("us_prices_daily", st)
        with mock.patch("data_warehouse.collectors.yf_daily.collect", side_effect=fake_collect):
            jobs.weekly_prices("us_prices_daily", ["AAA", "BBB", "GONE", "NEW"], 14, None)
        self.assertEqual(calls[0], (["NEW"], False))                            # 새 종목은 전체 기간
        self.assertEqual(calls[1], (["AAA", "BBB", "NEW"], True))               # 시세 없던 종목(GONE)은 뺀다

    def test_run_job_maps_stop_and_missing_ua(self):
        def stop(**kw):
            raise config.StopStep("꽉 참")

        def noua(**kw):
            raise config.MissingUA("no ua")
        with mock.patch.dict(jobs.JOBS, {"a": stop, "b": noua}):
            self.assertEqual(jobs.run_job("a")["status"], "stopped")
            self.assertEqual(jobs.run_job("b")["status"], "skipped")


class RepoHygieneTests(unittest.TestCase):
    def test_docs_and_meta_avoid_tilde(self):
        doc = config.REPO / "docs" / "DATA_WAREHOUSE.md"
        if doc.exists():
            self.assertNotIn("~", doc.read_text(encoding="utf-8"))

    def test_committed_catalog_is_small_and_has_no_personal_info(self):
        f = config.PKG_DIR / "catalog.json"
        if f.exists():
            self.assertLess(f.stat().st_size, 600_000)
            self.assertNotIn("@", f.read_text(encoding="utf-8"))
        total = sum(p.stat().st_size for p in (config.PKG_DIR / "samples").glob("*")) if (config.PKG_DIR / "samples").exists() else 0
        self.assertLess(total, 3_000_000)
