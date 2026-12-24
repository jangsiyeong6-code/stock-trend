import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "research"))
import collect_delisted_b as cd  # noqa: E402
import delisted_event_study as es  # noqa: E402


def events():
    return pd.DataFrame({"cik": [1, 2, 3], "ticker": ["AAA", "AAA", "BBB"], "tk": ["AAA", "AAA", "BBB"], "name": ["Alpha Corp", "Alpha Holdings Inc", "Beta Inc"],
                         "win_start": pd.to_datetime(["2018-01-01", "2021-01-01", "2018-01-01"]),
                         "win_end": pd.to_datetime(["2019-12-31", "2022-12-31", "2019-12-31"])})


class MatchTest(unittest.TestCase):
    def test_name_normalisation(self):
        self.assertEqual(cd.norm_name("Aceto Corp."), cd.norm_name("ACETO CORPORATION"))
        self.assertEqual(cd.norm_name("Time Warner Inc. (New)"), "TIME WARNER")

    def test_finra_symbols_include_bankruptcy_q(self):
        m = cd.finra_universe(events())
        self.assertEqual(m["AAAQ"], "AAA")

    def test_reused_ticker_goes_to_the_company_whose_window_contains_the_date(self):
        rows = pd.DataFrame({"ticker": ["AAA", "AAA", "AAA"], "settle": pd.to_datetime(["2019-03-01", "2021-06-01", "2020-06-01"])})
        d = cd.assign_ticker_rows(rows, events(), "settle", {})
        self.assertEqual(sorted(zip(d["settle"].dt.year, d["cik"])), [(2019, 1), (2021, 2)])      # 2020 은 어느 창에도 없다

    def test_overlapping_windows_are_dropped_as_ambiguous(self):
        ev = events()
        ev.loc[1, "win_start"] = pd.Timestamp("2019-01-01")
        rows = pd.DataFrame({"ticker": ["AAA"], "settle": pd.to_datetime(["2019-06-01"])})
        self.assertTrue(cd.assign_ticker_rows(rows, ev, "settle", {}).empty)

    def test_rows_overlapping_a_live_stock_with_the_same_code_are_dropped(self):
        rows = pd.DataFrame({"ticker": ["BBB", "BBB"], "settle": pd.to_datetime(["2018-06-01", "2019-06-01"])})
        d = cd.assign_ticker_rows(rows, events(), "settle", {"BBB": pd.Timestamp("2019-01-01")})
        self.assertEqual(d["settle"].dt.year.tolist(), [2018])

    def test_13f_name_match_skips_live_cusips_and_ambiguous_names(self):
        ev = events()
        got = cd.match_13f_names({"111": "ALPHA CORP", "222": "BETA INC", "333": "BETA INC", "444": "GAMMA"}, ev, {"333"})
        self.assertEqual(got, {"222": 3})                      # Alpha 는 사건 2개가 같은 이름이라 모호 -> 제외, 333 은 지금 종목, GAMMA 는 사건 없음


class InsiderCikTest(unittest.TestCase):
    def test_matches_on_issuer_cik_not_ticker(self):
        sub = pd.DataFrame({"ACCESSION_NUMBER": ["a", "b"], "FILING_DATE": ["03-JAN-2020", "03-JAN-2020"], "DOCUMENT_TYPE": ["4", "4"],
                            "ISSUERTRADINGSYMBOL": ["ZZZ", "ZZZ"], "ISSUERCIK": ["0000000001", "0000000099"]})
        own = pd.DataFrame({"ACCESSION_NUMBER": ["a", "b"], "RPTOWNERCIK": ["7", "8"], "RPTOWNER_RELATIONSHIP": ["Officer", "Officer"]})
        tr = pd.DataFrame({"ACCESSION_NUMBER": ["a", "b"], "TRANS_CODE": ["S", "S"], "TRANS_SHARES": ["10", "10"], "TRANS_PRICEPERSHARE": ["2", "2"]})
        d = cd.reduce_insider_cik(sub, own, tr, {1})
        self.assertEqual(d["ticker"].tolist(), ["1"])
        self.assertEqual(float(d["value"].iloc[0]), 20.0)


class StudyTest(unittest.TestCase):
    def test_sic_to_sector(self):
        self.assertEqual(es.sic_to_sector("2834"), "Healthcare")
        self.assertEqual(es.sic_to_sector("1311"), "Energy")
        self.assertEqual(es.sic_to_sector("6022"), "Financial Services")
        self.assertEqual(es.sic_to_sector("7372"), "Technology")
        self.assertEqual(es.sic_to_sector("4911"), "Utilities")
        self.assertEqual(es.sic_to_sector(""), "Industrials")

    def test_bootstrap_ci_covers_mean_and_flags_zero(self):
        x = np.r_[np.full(100, 1.0), np.full(100, 3.0)]
        r = es.boot_ci(x)
        self.assertAlmostEqual(r["평균"], 2.0)
        self.assertLess(r["CI95"][0], 2.0 < r["CI95"][1] and 2.0 or 0)
        self.assertGreater(r["CI95"][0], 1.5)
        self.assertLess(r["p"], 0.01)
        z = es.boot_ci(np.r_[np.full(100, 1.0), np.full(100, -1.0)])
        self.assertGreater(z["p"], 0.5)
        self.assertIsNone(es.boot_ci([1.0, 2.0])["CI95"])


if __name__ == "__main__":
    unittest.main()
