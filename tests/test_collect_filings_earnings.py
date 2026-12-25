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
import collect_filings_earnings as c  # noqa: E402
import new_data_c_experiment as ex  # noqa: E402
import weekly_update as wu  # noqa: E402


class ClassifyTest(unittest.TestCase):
    def test_form_and_item_rules(self):
        self.assertEqual(c.classify_filing("NT 10-K", ""), ["nt10k"])
        self.assertEqual(c.classify_filing("NT 10-Q", ""), ["nt10q"])
        self.assertEqual(sorted(c.classify_filing("8-K", "2.02,5.02,9.01")), ["i202", "i502"])
        self.assertEqual(c.classify_filing("8-K", "4.02"), ["i402"])
        self.assertEqual(c.classify_filing("8-K", "7.01"), [])
        self.assertEqual(c.classify_filing("S-3ASR", ""), ["s3"])
        self.assertEqual(c.classify_filing("424B5", ""), ["b424"])
        self.assertEqual(c.classify_filing("424B2", ""), [])            # 은행 구조화 채권: 증자 신호 아님
        self.assertEqual(c.classify_filing("10-K", ""), [])
        self.assertEqual(c.classify_filing("8-K", None), [])

    def test_item_numbers_match_whole_items_only(self):
        self.assertEqual(c.classify_filing("8-K", "1.03"), ["i103"])
        self.assertEqual(c.classify_filing("8-K", "11.03"), [])

    def test_filings_from_json_respects_first_date_and_tickers(self):
        d = {"filings": {"recent": {"form": ["NT 10-K", "8-K", "NT 10-K"], "filingDate": ["2020-03-30", "2020-05-01", "2010-01-01"],
                                    "items": ["", "5.02", ""]}}}
        rows = c.filings_from_json(d, ["A", "B"])
        self.assertEqual(sorted(rows), [("A", "2020-03-30", "nt10k"), ("A", "2020-05-01", "i502"),
                                        ("B", "2020-03-30", "nt10k"), ("B", "2020-05-01", "i502")])

    def test_weekly_events_count_by_sunday_week(self):
        w = c.weekly_events([("A", "2024-01-02", "nt10k"), ("A", "2024-01-05", "nt10k"), ("A", "2024-01-08", "i502")])
        self.assertEqual(len(w), 2)
        first = w.iloc[0]
        self.assertEqual((first["week"], first["nt10k"]), (pd.Timestamp("2023-12-31"), 2))
        self.assertEqual(w.iloc[1]["i502"], 1)


def fact(start, end, val, filed):
    return {"start": start, "end": end, "val": val, "filed": filed}


class QuarterizeTest(unittest.TestCase):
    def test_ytd_differences_and_direct_quarter(self):
        facts = [fact("2023-01-01", "2023-03-31", 10, "2023-05-01"),
                 fact("2023-01-01", "2023-06-30", 25, "2023-08-01"),      # 누적 -> Q2 = 15
                 fact("2023-04-01", "2023-06-30", 15, "2023-08-01"),
                 fact("2023-01-01", "2023-09-30", 45, "2023-11-01"),      # Q3 = 20
                 fact("2023-01-01", "2023-12-31", 70, "2024-02-20")]      # Q4 = 25
        q = c.quarterize(facts)
        self.assertEqual({k: v[0] for k, v in q.items()}, {"2023-03-31": 10, "2023-06-30": 15, "2023-09-30": 20, "2023-12-31": 25})
        self.assertEqual(q["2023-12-31"][1], "2024-02-20")               # 공개일은 두 값 중 늦은 쪽

    def test_earliest_filing_wins_over_restatement(self):
        facts = [fact("2023-01-01", "2023-03-31", 10, "2023-05-01"), fact("2023-01-01", "2023-03-31", 99, "2024-05-01")]
        self.assertEqual(c.quarterize(facts)["2023-03-31"], (10, "2023-05-01"))

    def test_direct_only_skips_derived_quarters(self):
        facts = [fact("2023-01-01", "2023-03-31", 100, "2023-05-01"), fact("2023-01-01", "2023-12-31", 110, "2024-02-20")]
        self.assertEqual(list(c.quarterize(facts, direct_only=True)), ["2023-03-31"])

    def test_instants_and_concept_fallback(self):
        gaap = {"Revenues": {"units": {"USD": [fact("2023-01-01", "2023-03-31", 5, "2023-05-01")]}},
                "SalesRevenueNet": {"units": {"USD": [fact("2019-01-01", "2019-03-31", 3, "2019-05-01"), fact("2023-01-01", "2023-03-31", 7, "2023-05-01")]}}}
        m = c.merged(gaap, c.FLOWS["rev"], "USD", c.quarterize)
        self.assertEqual(m["2023-03-31"][0], 5)                          # 앞 개념 우선
        self.assertEqual(m["2019-03-31"][0], 3)                          # 앞 개념에 없는 분기는 뒤 개념으로
        self.assertEqual(c.instants([{"end": "2023-03-31", "val": 1, "filed": "2023-05-01"}, {"end": "2023-03-31", "val": 2, "filed": "2024-01-01"}]),
                         {"2023-03-31": (1, "2023-05-01")})

    def test_company_rows_available_date_is_last_part(self):
        d = {"facts": {"us-gaap": {
            "NetIncomeLoss": {"units": {"USD": [fact("2023-01-01", "2023-03-31", 10, "2023-05-01")]}},
            "Assets": {"units": {"USD": [{"end": "2023-03-31", "val": 100, "filed": "2023-05-03"}]}}}}}
        rows = c.company_rows("A", d)
        self.assertEqual(len(rows), 1)
        self.assertEqual((rows[0]["ni"], rows[0]["assets"], rows[0]["avail"]), (10, 100, "2023-05-03"))


class MarketParseTest(unittest.TestCase):
    def test_vix_and_put_call(self):
        v = c.read_cboe_vix("DATE,OPEN,HIGH,LOW,CLOSE\n01/04/2011,1,1,1,16.5\n01/05/2011,1,1,1,15.5\n")
        self.assertEqual(v.iloc[-1], 15.5)
        pc = c.read_cboe_pc("disclaimer text\nmore\nDATE,CALL,PUT,TOTAL,P/C Ratio\n10/03/2019, 1, 2, 3, 1.37\n10/04/2019, 1, 2, 3, 1.05\n")
        self.assertEqual(pc.iloc[-1], 1.05)
        self.assertTrue(c.read_cboe_pc("nothing here").empty)

    def test_cot_uses_release_date_and_both_name_styles(self):
        hdr = ('"Market_and_Exchange_Names","Report_Date_as_YYYY-MM-DD","Open_Interest_All","Lev_Money_Positions_Long_All","Lev_Money_Positions_Short_All",'
               '"Asset_Mgr_Positions_Long_All","Asset_Mgr_Positions_Short_All"\n')
        txt = (hdr + '"E-MINI S&P 500 - CHICAGO MERCANTILE EXCHANGE","2024-01-02",1000,100,300,500,100\n'
               '"E-MINI S&P 500 STOCK INDEX - CHICAGO MERCANTILE EXCHANGE","2013-01-01",1000,400,100,0,0\n'
               '"MICRO E-MINI S&P 500 INDEX - CHICAGO MERCANTILE EXCHANGE","2024-01-02",5,1,1,1,1\n')
        d = c.parse_cot(txt)
        self.assertEqual(d.index[-1], pd.Timestamp("2024-01-05"))        # 화요일 + 3일 = 금요일
        self.assertAlmostEqual(d["cot_es_lev"].iloc[-1], -0.2)
        self.assertAlmostEqual(d["cot_es_am"].iloc[-1], 0.4)
        self.assertEqual(len(d), 2)                                      # 마이크로 계약은 섞이지 않는다

    def test_weekly_last_takes_last_value_of_week(self):
        s = pd.Series([1.0, 2.0, 3.0], index=pd.to_datetime(["2024-01-01", "2024-01-05", "2024-01-09"]))
        weeks = pd.date_range("2023-12-31", periods=2, freq="7D")
        self.assertEqual(c.weekly_last(s, weeks).tolist(), [2.0, 3.0])


class RunTest(unittest.TestCase):
    def test_sec_steps_skip_without_user_agent_and_market_still_runs(self):
        with mock.patch.dict(os.environ, {c.base.UA_ENV: ""}):
            with mock.patch.dict(c.STEPS, {"market": lambda: {"status": "ok"}}):
                res = c.run(["market", "filings", "facts"])
        self.assertEqual([res[k]["status"] for k in ("market", "filings", "facts")], ["ok", "skipped", "skipped"])

    def test_failure_isolated_and_exit_codes(self):
        def boom():
            raise RuntimeError("x")
        with mock.patch.dict(c.STEPS, {"market": boom, "facts": lambda: {"status": "ok"}}):
            res = c.run(["market", "facts"])
        self.assertEqual((res["market"]["status"], res["facts"]["status"]), ("failed", "ok"))
        with mock.patch.object(c, "run", return_value={"a": {"status": "ok"}, "b": {"status": "skipped"}}):
            self.assertEqual(c.main(["market"]), 3)
        with mock.patch.object(c, "run", return_value={"a": {"status": "failed"}}):
            self.assertEqual(c.main(["market"]), 1)

    def test_source_has_no_email(self):
        for f in (ROOT / "collect_filings_earnings.py", ROOT / "research" / "new_data_c_experiment.py"):
            self.assertNotRegex(f.read_text(encoding="utf-8"), r"[\w.]+@[\w.]+\.\w+")

    def test_weekly_steps_registered_and_exit_codes(self):
        class Ctx:
            python = "python"

            def __init__(self, rc, to=False):
                self.rc, self.to = rc, to

            def run(self, args, timeout, name):
                return self.rc, self.to
        self.assertEqual(wu.step_new_data_c(Ctx(0), ["market"])["status"], "ok")
        self.assertEqual(wu.step_new_data_c(Ctx(3), ["filings"])["status"], "skipped")
        self.assertEqual(wu.step_new_data_c(Ctx(1), ["facts"])["status"], "failed")
        names = [n for n, _ in wu.build_steps(wu.Ctx(Path("."), True))]
        for n in ("filings", "market", "short", "f13"):
            self.assertIn(n, names)
        self.assertTrue(wu.is_allowed("data/fundamentals_quarterly.csv.gz"))


def quarters(ticker, eps, start="2021-03-31"):
    ends = pd.date_range(start, periods=len(eps), freq="QE")
    return pd.DataFrame({"ticker": ticker, "end": ends, "avail": ends + pd.Timedelta(days=30), "eps": eps})


class FeatureTest(unittest.TestCase):
    def _fund(self, **kw):
        f = quarters("A", [1.0, 1.1, 1.2, 1.3, 1.5, 1.4, 1.6, 1.9, 2.0, 2.0, 2.3, 2.5])
        for c_ in ["rev", "ni", "cfo", "opinc", "intexp", "dsh", "assets", "liab", "equity", "ca", "cl", "ltd", "cash", "re"]:
            f[c_] = np.nan
        f["ni"], f["cfo"], f["opinc"], f["intexp"], f["rev"] = 10.0, 12.0, 20.0, 2.0, 100.0
        f["assets"], f["liab"], f["equity"], f["ca"], f["cl"], f["cash"], f["re"] = 200.0, 100.0, 100.0, 80.0, 40.0, 50.0, 30.0
        for k, v in kw.items():
            f[k] = v
        return f

    def test_sue_uses_same_quarter_last_year_and_needs_history(self):
        f = ex.fund_rows(self._fund())
        self.assertAlmostEqual(f["eps_diff"].iloc[4], 0.5)               # 1.5 - 1.0
        self.assertTrue(np.isnan(f["eps_diff"].iloc[2]))                 # 1년 전이 없다
        self.assertTrue(f["sue"].iloc[:7].isna().all())                  # 직전 차이 4개 전에는 표준편차를 못 낸다
        self.assertTrue(np.isfinite(f["sue"].iloc[-1]))

    def test_ttm_needs_four_consecutive_quarters_and_accruals(self):
        f = self._fund()
        f = f.drop(index=[5]).reset_index(drop=True)                     # 한 분기 빠짐 -> 그 주변 TTM 은 비어야
        r = ex.fund_rows(f)
        self.assertTrue(r["ni_ttm"].iloc[3:8].isna().any())
        g = ex.fund_rows(self._fund())
        self.assertAlmostEqual(g["accruals"].iloc[-1], (40.0 - 48.0) / 200.0)

    def test_gc_proxy_and_interest_coverage_without_interest(self):
        f = ex.fund_rows(self._fund(cfo=-30.0, equity=-5.0, cash=20.0, intexp=np.nan))
        self.assertEqual(f["gc_proxy"].iloc[-1], 1.0)                    # 자기자본<0, 현금 20 < 1년 소진 120
        self.assertEqual(f["intcov"].iloc[-1], 30.0)                     # 이자 비용 없음 -> 부담 없음(상한)
        g = ex.fund_rows(self._fund())
        self.assertEqual(g["gc_proxy"].iloc[-1], 0.0)

    def test_altman_and_term_structure(self):
        z = ex.altman_z(pd.Series([0.2]), pd.Series([0.15]), pd.Series([0.1]), pd.Series([1.0]), pd.Series([300.0]), pd.Series([100.0]))
        self.assertAlmostEqual(float(z.iloc[0]), 1.2 * 0.2 + 1.4 * 0.15 + 3.3 * 0.1 + 0.6 * 3.0 + 1.0)
        self.assertTrue(np.isnan(ex.altman_z(pd.Series([0.2]), pd.Series([0.15]), pd.Series([0.1]), pd.Series([1.0]), pd.Series([300.0]), pd.Series([-5.0])).iloc[0]))
        t = ex.vix_term(pd.DataFrame({"vix9d": [30.0], "vix": [25.0], "vix3m": [22.0], "vix6m": [21.0]}))
        self.assertGreater(t["vts_short"].iloc[0], 0)                    # 단기가 더 높다 = 역전
        self.assertGreater(t["vts_mid"].iloc[0], 0)

    def test_filing_flags_start_the_week_after_the_event(self):
        weeks = pd.date_range("2024-01-07", periods=6, freq="7D")
        ev = pd.DataFrame({"week": [weeks[1]], "ticker": ["A"]})
        for col in ["nt10k", "nt10q", "i401", "i402", "i502", "i301", "i103", "i206", "i202", "s3", "b424"]:
            ev[col] = 0
        ev["nt10k"] = 1
        with mock.patch.object(ex.pd, "read_csv", return_value=ev):
            F, _, _ = ex.filing_features(weeks, ["A"])
        self.assertEqual(F["nt52"]["A"].tolist()[:3], [0.0, 0.0, 1.0])   # 사건 주(1) 다음 주(2)부터 1

    def test_first_event_flag_dedups_within_quiet_window(self):
        weeks = pd.date_range("2024-01-07", periods=40, freq="7D")
        m = pd.DataFrame(0, index=weeks, columns=["A"])
        m.iloc[[2, 5, 35], 0] = 1
        flag = ex.first_event_flag(m).to_numpy()
        self.assertEqual(np.flatnonzero(flag).tolist(), [2, 35])

    def test_event_lift(self):
        rows = pd.DataFrame({"y": [1.0, 0.0, 1.0, 0.0], "e": [0.25] * 4})
        r = ex.event_lift(rows, np.ones(4, bool), "y", "e")
        self.assertEqual((r["사건 수"], r["사건 후 비율"], r["배율"]), (4, 0.5, 2.0))
        self.assertIsNone(ex.event_lift(rows, np.zeros(4, bool), "y", "e"))


if __name__ == "__main__":
    unittest.main()
