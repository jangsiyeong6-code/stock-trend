import os
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import collect_short_insider_13f as c  # noqa: E402
import new_data_b_experiment as ex  # noqa: E402
import weekly_update as wu  # noqa: E402

UNI = {"AAPL": "AAPL", "BRK-B": "BRK.B", "TSLA": "TSLA"}


class HelperTest(unittest.TestCase):
    def test_ticker_normalisation(self):
        self.assertEqual(c.norm_ticker(" brk.b "), "BRK-B")
        self.assertEqual(UNI[c.norm_ticker("BRK.B")], "BRK.B")

    def test_publication_lag_is_never_before_settlement(self):
        s = pd.Series(pd.to_datetime(["2024-12-13", "2024-12-31"]))
        a = c.avail_si(s)
        self.assertEqual(a[0], pd.Timestamp("2024-12-25"))           # 8 영업일 (12/25 는 휴일이지만 달력 영업일만 쓴다: 더 보수적이지 않아도 정산일보다 뒤)
        self.assertTrue((a > s).all())

    def test_anchor_dates(self):
        d = c.si_anchor_dates(pd.Timestamp("2024-01-01"), pd.Timestamp("2024-03-31"))
        self.assertEqual(len(d), 6)
        self.assertIn(pd.Timestamp("2024-02-29"), d)


class WriteTest(unittest.TestCase):
    def test_gzip_is_deterministic_and_yearly_files_split_by_year(self):
        import tempfile
        df = pd.DataFrame({"ticker": ["A", "A"], "settle": pd.to_datetime(["2023-12-29", "2024-01-12"]), "v": [1, 2]})
        self.assertEqual(c.to_gz_bytes(df), c.to_gz_bytes(df.copy()))
        with tempfile.TemporaryDirectory() as t, mock.patch.object(c, "DATA", Path(t)):
            c.write_yearly(df, "x", "settle")
            files = sorted(p.name for p in Path(t).iterdir())
            self.assertEqual(files, ["x_2023.csv.gz", "x_2024.csv.gz"])
            before = (Path(t) / "x_2023.csv.gz").stat().st_mtime_ns
            c.write_yearly(df, "x", "settle")                                   # 같은 내용이면 파일을 건드리지 않는다
            self.assertEqual((Path(t) / "x_2023.csv.gz").stat().st_mtime_ns, before)
            self.assertEqual(len(c.read_yearly("x", parse_dates=["settle"])), 2)


class RatioTest(unittest.TestCase):
    def test_si_ratios_use_only_shares_known_at_publication(self):
        si = pd.DataFrame({"ticker": ["A", "A"], "settle": pd.to_datetime(["2024-01-31", "2024-06-14"]),
                           "avail": pd.to_datetime(["2024-02-12", "2024-06-26"]), "short": [100.0, 300.0], "prev_short": [90.0, 100.0],
                           "adv": [50.0, 100.0], "dtc": [2.0, 3.0]})
        sh = pd.DataFrame({"ticker": ["A", "A"], "avail": pd.to_datetime(["2024-01-01", "2024-07-01"]), "shares": [1000.0, 2000.0]})
        d = c.add_si_ratios(si, sh)
        self.assertEqual(d["shares_out"].tolist(), [1000.0, 1000.0])         # 7/1 에 공개된 2000 은 6/26 시점엔 아직 모른다
        self.assertEqual(d["si_pct"].tolist(), [10.0, 30.0])
        self.assertEqual(d["dtc_calc"].tolist(), [2.0, 3.0])
        self.assertTrue(c.add_si_ratios(si, None)["si_pct"].isna().all())


class ClassShareSymbolTest(unittest.TestCase):
    """FINRA 는 클래스 주식 코드에서 점을 빼고(BRKB, 잔고 파일) 슬래시를 쓴다(BRK/B, 일별 거래량 파일)."""

    UNI2 = {"AAPL": "AAPL", "BRK-B": "BRK.B", "BF-A": "BF.A", "BFA": "BFA", "GEF-B": "GEF.B"}

    def test_slash_is_normalised_like_dot(self):
        self.assertEqual(c.norm_ticker("BRK/B"), "BRK-B")

    def test_finra_keys_adds_flat_code_but_never_overrides(self):
        k = c.finra_keys(self.UNI2)
        self.assertEqual(k["BRKB"], "BRK.B")
        self.assertEqual(k["GEFB"], "GEF.B")
        self.assertEqual(k["BFA"], "BFA")                           # 원래 코드가 이긴다 (BF.A 가 BFA 를 가로채지 않는다)
        self.assertEqual(k["AAPL"], "AAPL")

    def test_parse_si_and_shvol_find_class_shares(self):
        si = ("accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|marketClassCode|currentShortPositionQuantity|"
              "previousShortPositionQuantity|stockSplitFlag|averageDailyVolumeQuantity|daysToCoverQuantity|revisionFlag|changePercent|changePreviousNumber|settlementDate\n"
              "20241213|BRKB|Berk|A|NYSE|70|60||10|7.00||1|1|2024-12-13\n")
        self.assertEqual(c.parse_finra_si(si, self.UNI2)["ticker"].tolist(), ["BRK.B"])
        sv = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n20241216|BRK/B|40|0|100|B,Q,N\n"
        self.assertEqual(c.parse_shvol(sv, self.UNI2)["ticker"].tolist(), ["BRK.B"])

    def test_read_shares_merges_extra_and_prefers_frames(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d, mock.patch.object(c, "DATA", Path(d)):
            pd.DataFrame({"ticker": ["A"], "cover_date": ["2024-01-31"], "shares": [10], "avail": ["2024-02-14"]}).to_csv(Path(d) / "shares_outstanding.csv.gz", index=False)
            self.assertEqual(len(c.read_shares()), 1)
            pd.DataFrame({"ticker": ["A", "B"], "cover_date": ["2024-01-31", "2024-01-31"], "shares": [99, 5], "avail": ["2024-02-14"] * 2}).to_csv(
                Path(d) / "shares_outstanding_extra.csv.gz", index=False)
            m = c.read_shares().set_index("ticker")
            self.assertEqual(m.loc["A", "shares"], 10)              # frames 값이 이긴다
            self.assertEqual(m.loc["B", "shares"], 5)               # frames 에 없는 종목은 보충


class FinraTest(unittest.TestCase):
    SI = ("accountingYearMonthNumber|symbolCode|issueName|issuerServicesGroupExchangeCode|marketClassCode|currentShortPositionQuantity|"
          "previousShortPositionQuantity|stockSplitFlag|averageDailyVolumeQuantity|daysToCoverQuantity|revisionFlag|changePercent|changePreviousNumber|settlementDate\n"
          "20241213|AAPL|Apple|A|NYSE|1000|800||500|2.00||25|200|2024-12-13\n"
          "20241213|ZZZZ|Other|A|NYSE|5|5||5|1.00||0|0|2024-12-13\n"
          "20241213|BRK-B|Berk|A|NYSE|70|60||10|7.00||1|1|2024-12-13\n")

    def test_parse_short_interest_keeps_only_universe(self):
        d = c.parse_finra_si(self.SI, UNI)
        self.assertEqual(sorted(d["ticker"]), ["AAPL", "BRK.B"])
        self.assertEqual(d.loc[d["ticker"] == "AAPL", "short"].iloc[0], 1000)

    def test_quoted_format_since_2026_09_is_read_the_same(self):
        lines = self.SI.strip().split(chr(10))
        quoted = chr(10).join("|".join('"' + x + '"' if x else "" for x in line.split("|")) for line in lines) + chr(10)
        a, b = c.parse_finra_si(self.SI, UNI), c.parse_finra_si(quoted, UNI)
        self.assertEqual(len(b), 2)
        pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
        txt = ('"Date"|"Symbol"|"ShortVolume"|"ShortExemptVolume"|"TotalVolume"|"Market"' + chr(10) +
               '"20260915"|"AAPL"|"40"|"0"|"100"|"B,Q,N"' + chr(10))
        self.assertEqual(c.parse_shvol(txt, UNI)["short_vol"].iloc[0], 40)

    def test_bad_format_returns_none(self):
        self.assertIsNone(c.parse_finra_si("a|b\n1|2\n", UNI))

    def test_shvol_weekly_sum(self):
        txt = "Date|Symbol|ShortVolume|ShortExemptVolume|TotalVolume|Market\n"
        frames = []
        for day in ("20241216", "20241217", "20241223"):
            frames.append(c.parse_shvol(txt + f"{day}|AAPL|40|0|100|B,Q,N\n{day}|ZZZZ|1|0|2|B\n", UNI))
        w = c.weekly_shvol(pd.concat(frames))
        self.assertEqual(len(w), 2)                                  # 12/16~17 은 한 주, 12/23 은 다음 주
        first = w.sort_values("week").iloc[0]
        self.assertEqual((first["short_vol"], first["total_vol"], first["days"]), (80, 200, 2))
        self.assertEqual(first["week"], pd.Timestamp("2024-12-15"))   # 일요일 시작


def _insider_tables(rows):
    """rows: (acc, symbol, filing 'dd-MON-yyyy', doc type, owner cik, relationship, code, shares, price)."""
    sub = pd.DataFrame([(r[0], r[2], r[3], r[1]) for r in rows], columns=["ACCESSION_NUMBER", "FILING_DATE", "DOCUMENT_TYPE", "ISSUERTRADINGSYMBOL"])
    own = pd.DataFrame([(r[0], r[4], r[5]) for r in rows], columns=["ACCESSION_NUMBER", "RPTOWNERCIK", "RPTOWNER_RELATIONSHIP"])
    tr = pd.DataFrame([(r[0], r[6], str(r[7]), str(r[8])) for r in rows], columns=["ACCESSION_NUMBER", "TRANS_CODE", "TRANS_SHARES", "TRANS_PRICEPERSHARE"])
    return sub.drop_duplicates("ACCESSION_NUMBER"), own, tr


class InsiderTest(unittest.TestCase):
    def test_reduce_filters_codes_relationships_and_universe(self):
        rows = [("a1", "AAPL", "03-JAN-2024", "4", "1", "Officer", "P", 100, 10.0),
                ("a2", "AAPL", "03-JAN-2024", "4", "2", "Director", "S", 10, 20.0),
                ("a3", "AAPL", "03-JAN-2024", "4", "3", "Director", "A", 10, 20.0),     # 보상 지급(A): 제외
                ("a4", "AAPL", "03-JAN-2024", "4", "4", "Other", "P", 10, 20.0),        # 임원·이사·10% 아님: 제외
                ("a5", "ZZZZ", "03-JAN-2024", "4", "5", "Officer", "P", 10, 20.0),      # 우리 종목 아님
                ("a6", "AAPL", "03-JAN-2024", "5", "6", "Officer", "P", 10, 20.0)]      # Form 4 아님
        d = c.reduce_insider(*_insider_tables(rows), UNI)
        self.assertEqual(sorted(d["accession"]), ["a1", "a2"])
        self.assertEqual(float(d.loc[d["accession"] == "a1", "value"].iloc[0]), 1000.0)
        self.assertEqual(int(d.loc[d["accession"] == "a2", "sign"].iloc[0]), -1)
        self.assertEqual(d["filed"].iloc[0], pd.Timestamp("2024-01-03"))

    def _tx(self, items):
        return pd.DataFrame([{"accession": f"x{i}", "ticker": "AAPL", "filed": pd.Timestamp(f), "sign": s, "value": v, "owners": o}
                             for i, (f, s, v, o) in enumerate(items)])

    def test_cluster_needs_three_distinct_buyers_within_30_days(self):
        tx = self._tx([("2024-03-04", 1, 100.0, "1"), ("2024-03-12", 1, 50.0, "2"), ("2024-03-12", 1, 25.0, "2"),
                       ("2024-03-27", 1, 10.0, "3"), ("2024-03-27", -1, 400.0, "9")])
        w = c.insider_weekly(tx).set_index("week")
        self.assertEqual(w.loc[pd.Timestamp("2024-03-24"), "nb30"], 3)
        self.assertEqual(w.loc[pd.Timestamp("2024-03-24"), "cluster"], 1)
        self.assertEqual(w.loc[pd.Timestamp("2024-03-10"), "cluster"], 0)       # 그 시점엔 아직 2명 (미래 매수를 세지 않는다)
        self.assertEqual(w.loc[pd.Timestamp("2024-03-10"), "nb30"], 2)
        last = w.loc[pd.Timestamp("2024-03-24")]
        self.assertEqual((last["buy_value"], last["sell_value"], last["net_value"]), (10.0, 400.0, -390.0))
        self.assertEqual(w.loc[pd.Timestamp("2024-03-10"), "buy_value"], 75.0)  # 같은 사람이 두 번 사도 금액은 합산, 사람 수는 1

    def test_same_buyer_repeated_counts_once_and_old_buys_expire(self):
        tx = self._tx([("2024-01-02", 1, 1.0, "1"), ("2024-01-03", 1, 1.0, "1"), ("2024-01-04", 1, 1.0, "2"), ("2024-02-20", 1, 1.0, "3")])
        w = c.insider_weekly(tx).set_index("week")
        self.assertEqual(w.loc[pd.Timestamp("2024-01-07"), "nb30"], 2)
        self.assertEqual(w.loc[pd.Timestamp("2024-02-18"), "nb30"], 1)         # 1월 매수는 30일이 지나 빠졌다


class F13Test(unittest.TestCase):
    def test_period_agg_respects_deadline_amendments_and_options(self):
        subm = pd.DataFrame({"ACCESSION_NUMBER": ["a", "b", "c", "d"], "FILING_DATE": ["10-FEB-2024", "14-FEB-2024", "16-FEB-2024", "01-FEB-2024"],
                             "SUBMISSIONTYPE": ["13F-HR", "13F-HR", "13F-HR", "13F-HR/A"], "CIK": ["1", "2", "3", "4"],
                             "PERIODOFREPORT": ["31-DEC-2023"] * 4})
        info = pd.DataFrame({"ACCESSION_NUMBER": ["a", "a", "b", "c", "d", "a"], "CUSIP": ["037833100"] * 5 + ["88160R101"],
                             "SSHPRNAMT": ["10", "5", "20", "99", "99", "7"], "SSHPRNAMTTYPE": ["SH", "SH", "SH", "SH", "SH", "SH"],
                             "PUTCALL": [np.nan, np.nan, np.nan, np.nan, np.nan, "Put"]})
        d = c.f13_period_agg(info, subm, {"037833100", "88160R101"})
        self.assertEqual(len(d), 1)
        r = d.iloc[0]
        # a(10+5) + b(20) 만: c 는 45일(2/14) 뒤인 2/16 접수라 제외, d 는 정정, Put 옵션 제외
        self.assertEqual((r["holders"], r["shares"]), (2, 35))
        self.assertEqual(c.f13_filers(subm)["filers"].iloc[0], 2)

    def test_quarterly_availability_and_change(self):
        parts = pd.DataFrame({"period": pd.to_datetime(["2023-09-30", "2023-12-31", "2024-03-31"]), "cusip": ["X"] * 3,
                              "holders": [100, 110, 90], "shares": [1e6, 1.1e6, 9e5]})
        filers = pd.DataFrame({"period": parts["period"], "filers": [5000, 5100, 5200]})
        q = c.f13_quarterly([parts], {"X": "AAPL"}, filers)
        self.assertEqual((q["avail"] - q["period"]).dt.days.unique().tolist(), [46])
        self.assertTrue(np.isnan(q["holders_chg"].iloc[0]))
        self.assertEqual(q["holders_chg"].tolist()[1:], [10, -20])

    def test_figi_prefers_us_composite_common_stock(self):
        resp = [{"data": [{"ticker": "AAPL", "exchCode": "UA", "marketSector": "Equity", "securityType": "Common Stock"},
                          {"ticker": "AAPL", "exchCode": "US", "marketSector": "Equity", "securityType": "Common Stock"}]},
                {"warning": "No identifier found."}]
        self.assertEqual(c.parse_figi(resp, ["037833100", "000000000"]), {"037833100": "AAPL"})

    def test_links_are_newest_first(self):
        html = ('<a href="/files/structureddata/data/form-13f-data-sets/2023q4_form13f.zip">a</a>'
                '<a href="/files/datastandardsinnovation/data/form-13f-data-sets/01sep2026-30nov2026_form13f.zip">b</a>'
                '<a href="/files/structureddata/data/form-13f-data-sets/01dec2024-28feb2025_form13f.zip">c</a>')
        with mock.patch.object(c, "http_get", return_value=html.encode()):
            links = c.f13_links({})
        self.assertEqual([c.f13_label(u) for u in links], ["01sep2026-30nov2026", "01dec2024-28feb2025", "2023q4"])

    def test_window_end_parsing(self):
        self.assertEqual(c._f13_end("https://x/2023q4_form13f.zip"), pd.Timestamp("2023-12-31"))
        self.assertEqual(c._f13_end("https://x/01dec2024-28feb2025_form13f.zip"), pd.Timestamp("2025-02-28"))


class SharesTest(unittest.TestCase):
    def test_shares_table(self):
        frames = [[{"cik": 320193, "end": "2024-04-19", "val": 15_000_000_000}, {"cik": 1, "end": "2024-04-19", "val": 5}]]
        d = c.shares_table(frames, {320193: "AAPL"}, UNI)
        self.assertEqual(len(d), 1)
        self.assertEqual((d["avail"] - d["cover_date"]).dt.days.iloc[0], 14)


class RunTest(unittest.TestCase):
    def test_sec_steps_skip_without_user_agent_and_finra_still_runs(self):
        with mock.patch.dict(os.environ, {c.UA_ENV: ""}):
            with mock.patch.dict(c.STEPS, {"short": lambda today=None: {"status": "ok"}}):
                res = c.run(["short", "insider", "f13"])
        self.assertEqual([res[k]["status"] for k in ("short", "insider", "f13")], ["ok", "skipped", "skipped"])
        self.assertNotIn("ST", res["insider"]["detail"].replace("STOCK_TREND_SEC_USER_AGENT", ""))   # 이름만 말하고 값은 없다

    def test_one_failure_does_not_stop_others(self):
        def boom(today=None):
            raise RuntimeError("x")
        with mock.patch.dict(c.STEPS, {"short": boom, "shvol": lambda today=None: {"status": "ok"}}):
            res = c.run(["short", "shvol"])
        self.assertEqual((res["short"]["status"], res["shvol"]["status"]), ("failed", "ok"))

    def test_exit_codes(self):
        with mock.patch.object(c, "run", return_value={"a": {"status": "ok"}, "b": {"status": "skipped"}}):
            self.assertEqual(c.main(["short"]), 3)
        with mock.patch.object(c, "run", return_value={"a": {"status": "failed"}}):
            self.assertEqual(c.main(["short"]), 1)

    def test_source_has_no_email_or_secret(self):
        for f in (ROOT / "collect_short_insider_13f.py", ROOT / "research" / "new_data_b_experiment.py"):
            text = f.read_text(encoding="utf-8")
            self.assertNotRegex(text, r"[\w.]+@[\w.]+\.\w+")


class WeeklyStepTest(unittest.TestCase):
    def test_step_maps_exit_codes(self):
        class Ctx:
            python = "python"

            def __init__(self, rc, to=False):
                self.rc, self.to = rc, to

            def run(self, args, timeout, name):
                return self.rc, self.to
        self.assertEqual(wu.step_new_data_b(Ctx(0), ["short"])["status"], "ok")
        self.assertEqual(wu.step_new_data_b(Ctx(3), ["f13"])["status"], "skipped")
        self.assertEqual(wu.step_new_data_b(Ctx(1), ["f13"])["status"], "failed")
        self.assertEqual(wu.step_new_data_b(Ctx(0, True), ["f13"])["status"], "failed")

    def test_steps_registered_and_isolated(self):
        names = [n for n, _ in wu.build_steps(wu.Ctx(Path("."), True))]
        for n in ("short", "insider", "f13"):
            self.assertIn(n, names)
        self.assertTrue(wu.is_allowed("data/insider_weekly.csv.gz"))


class ExperimentHelperTest(unittest.TestCase):
    def test_asof_uses_only_published_values_and_drops_stale(self):
        weeks = pd.date_range("2024-01-07", periods=12, freq="7D")
        t = pd.DataFrame({"ticker": ["A", "A"], "avail": pd.to_datetime(["2024-01-17", "2024-02-14"]), "v": [1.0, 2.0]})
        out = ex.asof_by_week(t, ["v"], "avail", weeks, stale_weeks=3)["v"]["A"]
        self.assertTrue(np.isnan(out[pd.Timestamp("2024-01-07")]))                 # 아직 공개 전
        self.assertEqual(out[pd.Timestamp("2024-01-14")], 1.0)                     # 1/17 이 속한 주: 그 주 끝에서는 알 수 있다
        self.assertEqual(out[pd.Timestamp("2024-02-04")], 1.0)
        self.assertEqual(out[pd.Timestamp("2024-02-11")], 2.0)                     # 2/14 가 속한 주부터 새 값
        self.assertEqual(out[pd.Timestamp("2024-02-25")], 2.0)
        old = ex.asof_by_week(t.iloc[:1], ["v"], "avail", weeks, stale_weeks=3)["v"]["A"]
        self.assertTrue(np.isnan(old[pd.Timestamp("2024-02-11")]))                 # 4주 지난 값은 버린다

    def test_forward_min_needs_full_window(self):
        cw = pd.DataFrame({"A": [100.0, 90.0, 95.0, 80.0, np.nan]}, index=pd.date_range("2024-01-07", periods=5, freq="7D"))
        m = ex.fwd_min(cw, 2)["A"]
        self.assertAlmostEqual(m.iloc[0], -0.10)
        self.assertAlmostEqual(m.iloc[1], 80 / 90 - 1)
        self.assertTrue(np.isnan(m.iloc[3]))


if __name__ == "__main__":
    unittest.main()
