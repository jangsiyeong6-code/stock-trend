import os
import tempfile
import unittest
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import collect_financials as cf
import financials as F
import financials_view as fv

COLS = ["cik", "taxonomy", "tag", "unit", "period_start", "period_end", "value", "accn", "fy", "fp", "form", "filed"]


def fact(tag, start, end, val, filed, form="10-Q", fp="Q1", fy=2023, unit="USD", tax="us-gaap", cik=1, accn=None):
    return dict(cik=cik, taxonomy=tax, tag=tag, unit=unit, period_start=start, period_end=end, value=val, accn=accn or f"{filed}-{form}",
                fy=fy, fp=fp, form=form, filed=filed)


def df(rows):
    return pd.DataFrame(rows, columns=COLS)


def year(y, q, cfo, assets=1000.0, eq=400.0, ni=(1, 1, 1, 1)):
    """한 회계연도(1–12월) 사실. q·cfo 는 4분기 값 4개. 매출은 1–3분기 직접 값 + 연간, 영업현금흐름은 누적값만(10-Q 현금흐름처럼)."""
    rows = []
    ends = [(f"{y}-01-01", f"{y}-03-31", f"{y}-05-05", "Q1"), (f"{y}-04-01", f"{y}-06-30", f"{y}-08-04", "Q2"), (f"{y}-07-01", f"{y}-09-30", f"{y}-11-03", "Q3")]
    for s, e, filed, fp in ends:
        rows.append(fact("Revenues", s, e, q[len(rows)], filed, fp=fp, fy=y))
    rows.append(fact("Revenues", f"{y}-01-01", f"{y}-12-31", sum(q), f"{y + 1}-02-20", "10-K", "FY", y))
    rows.append(fact("NetIncomeLoss", f"{y}-01-01", f"{y}-12-31", sum(ni), f"{y + 1}-02-20", "10-K", "FY", y))
    cum = 0
    for i, (s, e, filed, fp) in enumerate(ends):
        cum += cfo[i]
        rows.append(fact("NetCashProvidedByUsedInOperatingActivities", f"{y}-01-01", e, cum, filed, fp=fp, fy=y))
    rows.append(fact("NetCashProvidedByUsedInOperatingActivities", f"{y}-01-01", f"{y}-12-31", sum(cfo), f"{y + 1}-02-20", "10-K", "FY", y))
    for i, (s, e, filed, fp) in enumerate(ends):
        rows.append(fact("Assets", None, e, assets, filed, fp=fp, fy=y))
        rows.append(fact("StockholdersEquity", None, e, eq, filed, fp=fp, fy=y))
    rows.append(fact("Assets", None, f"{y}-12-31", assets, f"{y + 1}-02-20", "10-K", "FY", y))
    rows.append(fact("StockholdersEquity", None, f"{y}-12-31", eq, f"{y + 1}-02-20", "10-K", "FY", y))
    return rows


class MappingTest(unittest.TestCase):
    def test_priority_picks_first_tag_per_filing(self):
        rows = [fact("SalesRevenueNet", "2023-01-01", "2023-03-31", 90, "2023-05-05"),
                fact("Revenues", "2023-01-01", "2023-03-31", 100, "2023-05-05")]
        lg = F.extract_long(df(rows))
        self.assertEqual(len(lg), 1)
        self.assertEqual(lg.iloc[0]["tag"], "Revenues")
        self.assertEqual(lg.iloc[0]["field"], "revenue")

    def test_later_filing_keeps_the_first_tag_so_no_fake_restatement(self):
        a, b = "CashAndCashEquivalentsAtCarryingValue", "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
        rows = [fact(a, None, "2023-03-31", 100.0, "2023-05-05"),
                fact(b, None, "2023-03-31", 120.0, "2024-05-05", accn="n"), fact(a, None, "2023-03-31", 100.0, "2024-05-05", accn="n")]
        lg = F.extract_long(df(rows))
        self.assertEqual(list(lg["value"]), [100.0])                                  # 다른 태그(제한 현금 포함)가 있어도 처음 태그를 따라간다
        later_only_other_tag = [fact(a, None, "2023-03-31", 100.0, "2023-05-05"), fact(b, None, "2023-03-31", 120.0, "2024-05-05")]
        self.assertEqual(list(F.extract_long(df(later_only_other_tag))["value"]), [100.0])  # 나중에 다른 태그로만 나온 값은 새 버전이 아니다

    def test_unmapped_tag_and_other_forms_are_ignored(self):
        rows = [fact("SomethingElse", "2023-01-01", "2023-03-31", 1, "2023-05-05"), fact("Revenues", "2023-01-01", "2023-03-31", 5, "2023-05-05", form="8-K")]
        self.assertTrue(F.extract_long(df(rows)).empty)

    def test_every_field_has_a_gaap_tag_and_taxonomy_is_known(self):
        for f, (kind, tags) in F.FIELDS.items():
            self.assertIn(kind, ("flow", "stock", "eps", "shares"))
            self.assertTrue(any(t[0] == "us-gaap" for t in tags), f)
            self.assertTrue(all(t[0] in F.TAXONOMIES for t in tags), f)

    def test_ifrs_foreign_filer_keeps_currency_and_taxonomy(self):
        rows = [fact("Revenue", "2023-01-01", "2023-12-31", 500, "2024-03-01", "20-F", "FY", 2023, "EUR", "ifrs-full"),
                fact("ProfitLossFromOperatingActivities", "2023-01-01", "2023-12-31", 90, "2024-03-01", "20-F", "FY", 2023, "EUR", "ifrs-full"),
                fact("Assets", None, "2023-12-31", 900, "2024-03-01", "20-F", "FY", 2023, "EUR", "ifrs-full"),
                fact("DilutedEarningsLossPerShare", "2023-01-01", "2023-12-31", 1.5, "2024-03-01", "20-F", "FY", 2023, "EUR/shares", "ifrs-full")]
        long, wide = F.build(df(rows))
        y = wide[wide["ptype"] == "Y"].iloc[0]
        self.assertEqual((y["taxonomy"], y["currency"], y["revenue"], y["operating_income"], y["eps_diluted"]), ("ifrs-full", "EUR", 500, 90, 1.5))
        self.assertTrue(np.isnan(y["pe"]))                                     # 달러가 아니면 PER 없음
        self.assertTrue((wide["ptype"] == "Y").all())                          # 분기 없는 외국 회사에 가짜 분기 줄을 만들지 않는다

    def test_other_currency_facts_dropped(self):
        rows = [fact("Assets", None, "2023-12-31", 900, "2024-03-01", "20-F", "FY", 2023, "EUR", "ifrs-full"),
                fact("Assets", None, "2023-12-31", 990, "2024-03-01", "20-F", "FY", 2023, "USD", "ifrs-full", accn="x"),
                fact("Revenue", "2023-01-01", "2023-12-31", 500, "2024-03-01", "20-F", "FY", 2023, "EUR", "ifrs-full")]
        lg = F.extract_long(df(rows))
        self.assertEqual(set(lg["unit"]), {"EUR"})


class VersionTest(unittest.TestCase):
    base = dict(start="2023-01-01", end="2023-03-31")

    def test_restatement_is_a_new_version_but_same_and_rounding_values_are_not(self):
        rows = [fact("Revenues", "2023-01-01", "2023-03-31", 100.0, "2023-05-05"),
                fact("Revenues", "2023-01-01", "2023-03-31", 100.0, "2024-05-05", fy=2024),          # 다음 해 비교 열: 같은 값
                fact("Revenues", "2023-01-01", "2023-03-31", 100.01, "2024-08-05", fy=2024),         # 0.01%: 반올림 수준
                fact("Revenues", "2023-01-01", "2023-03-31", 95.0, "2024-11-05", fy=2024)]            # 재작성
        lg = F.extract_long(df(rows))
        self.assertEqual(list(lg["value"]), [100.0, 95.0])
        self.assertEqual(lg.iloc[0]["fy"], 2023)                              # 기간의 회계연도는 처음 공시 기준

    def test_amendment_kept_even_if_same_value(self):
        rows = [fact("Revenues", "2023-01-01", "2023-12-31", 560.0, "2024-02-20", "10-K", "FY"),
                fact("Revenues", "2023-01-01", "2023-12-31", 560.0, "2024-04-20", "10-K/A", "FY")]
        lg = F.extract_long(df(rows))
        self.assertEqual(list(lg["form"]), ["10-K", "10-K/A"])
        wide = F.to_wide(F.build_periods(lg))
        self.assertEqual(len(wide[wide["ptype"] == "Y"]), 2)

    def test_point_in_time_rows_carry_forward_earlier_values(self):
        rows = [fact("Revenues", "2023-01-01", "2023-03-31", 100.0, "2023-05-05"),
                fact("NetIncomeLoss", "2023-01-01", "2023-03-31", 10.0, "2023-05-05"),
                fact("Revenues", "2023-01-01", "2023-03-31", 95.0, "2024-05-05", fy=2024)]
        wide = F.to_wide(F.build_periods(F.extract_long(df(rows))))
        q = wide[wide["ptype"] == "Q"].sort_values("filed")
        self.assertEqual(list(q["revenue"]), [100.0, 95.0])
        self.assertEqual(list(q["net_income"]), [10.0, 10.0])                    # 새 공시 줄에도 그 시점까지 알려진 순이익이 들어 있다


class PeriodTest(unittest.TestCase):
    def setUp(self):
        self.facts = df(year(2022, [100, 110, 120, 130], [10, 12, 14, 16]) + year(2023, [130, 140, 150, 160], [20, 22, 24, 26]))
        self.long = F.extract_long(self.facts)
        self.per = F.build_periods(self.long)

    def get(self, field, ptype, end):
        return self.per[(self.per["field"] == field) & (self.per["ptype"] == ptype) & (self.per["period_end"] == pd.Timestamp(end))]

    def test_q4_derived_when_only_three_quarters_and_annual_exist(self):
        r = self.get("revenue", "Q", "2023-12-31")
        self.assertEqual(len(r), 1)
        self.assertEqual(r.iloc[0]["value"], 160)                                  # 연간 580 - (130+140+150)
        self.assertTrue(bool(r.iloc[0]["derived"]))
        self.assertEqual(r.iloc[0]["fp"], "Q4")
        self.assertEqual(r.iloc[0]["filed"], pd.Timestamp("2024-02-20"))

    def test_cash_flow_quarters_from_cumulative_differences(self):
        v = {e: self.get("cfo", "Q", e).iloc[0] for e in ("2023-03-31", "2023-06-30", "2023-09-30", "2023-12-31")}
        self.assertEqual([v[e]["value"] for e in v], [20, 22, 24, 26])
        self.assertEqual([bool(v[e]["derived"]) for e in v], [False, True, True, True])
        self.assertEqual(v["2023-06-30"]["filed"], pd.Timestamp("2023-08-04"))      # 알려진 날 = 두 값이 모두 공시된 날

    def test_direct_quarter_wins_over_derived(self):
        r = self.get("revenue", "Q", "2023-06-30")
        self.assertEqual(len(r), 1)
        self.assertFalse(bool(r.iloc[0]["derived"]))

    def test_balance_sheet_attached_to_year_and_quarter_ends(self):
        self.assertEqual(len(self.get("total_assets", "Y", "2023-12-31")), 1)
        self.assertEqual(len(self.get("total_assets", "Q", "2023-09-30")), 1)
        self.assertEqual(len(self.get("total_assets", "Q", "2023-12-31")), 1)

    def test_duration_classes_include_52_53_week_years(self):
        self.assertEqual(F.classify_duration(364), "FY")
        self.assertEqual(F.classify_duration(371), "FY")
        self.assertEqual(F.classify_duration(91), "Q")
        self.assertEqual(F.classify_duration(182), "C6")
        self.assertEqual(F.classify_duration(273), "C9")
        self.assertIsNone(F.classify_duration(45))
        self.assertIsNone(F.classify_duration(None))


class RatioTest(unittest.TestCase):
    def setUp(self):
        rows = year(2022, [100, 100, 100, 100], [10, 10, 10, 10], ni=(10, 10, 10, 10)) + year(2023, [120, 120, 120, 120], [10, 10, 10, 10], ni=(20, 20, 20, 20))
        extra = []
        for y in (2022, 2023):
            for s, e, filed, fp in [(f"{y}-01-01", f"{y}-03-31", f"{y}-05-05", "Q1"), (f"{y}-04-01", f"{y}-06-30", f"{y}-08-04", "Q2"), (f"{y}-07-01", f"{y}-09-30", f"{y}-11-03", "Q3")]:
                n = 20 if y == 2023 else 10
                extra += [fact("NetIncomeLoss", s, e, n, filed, fp=fp, fy=y), fact("GrossProfit", s, e, 50, filed, fp=fp, fy=y),
                          fact("OperatingIncomeLoss", s, e, 30, filed, fp=fp, fy=y), fact("EarningsPerShareDiluted", s, e, n / 10, filed, fp=fp, fy=y, unit="USD/shares"),
                          fact("AssetsCurrent", None, e, 300.0, filed, fp=fp, fy=y), fact("LiabilitiesCurrent", None, e, 150.0, filed, fp=fp, fy=y),
                          fact("LongTermDebtNoncurrent", None, e, 100.0, filed, fp=fp, fy=y), fact("LongTermDebtCurrent", None, e, 20.0, filed, fp=fp, fy=y),
                          fact("PaymentsToAcquirePropertyPlantAndEquipment", s, e, 4, filed, fp=fp, fy=y)]
            extra.append(fact("EarningsPerShareDiluted", f"{y}-01-01", f"{y}-12-31", 4.0 if y == 2023 else 4.0, f"{y + 1}-02-20", "10-K", "FY", y, unit="USD/shares"))
        self.facts = df(rows + extra)

    def wide(self, price=None):
        return F.build(self.facts, price)[1]

    def row(self, w, ptype, end):
        return w[(w["ptype"] == ptype) & (w["period_end"] == pd.Timestamp(end))].iloc[-1]

    def test_margins_and_balance_ratios(self):
        r = self.row(self.wide(), "Q", "2023-09-30")
        self.assertAlmostEqual(r["gross_margin"], 50 / 120)
        self.assertAlmostEqual(r["op_margin"], 30 / 120)
        self.assertAlmostEqual(r["net_margin"], 20 / 120)
        self.assertAlmostEqual(r["current_ratio"], 2.0)
        self.assertEqual(r["debt"], 120.0)                                         # 장기 100 + 1년 안에 갚을 20
        self.assertAlmostEqual(r["debt_to_equity"], 120 / 400)
        self.assertAlmostEqual(r["fcf"], r["cfo"] - 4)

    def test_growth_ttm_and_roe(self):
        w = self.wide()
        r = self.row(w, "Q", "2023-09-30")
        self.assertAlmostEqual(r["rev_yoy"], 0.2)                                  # 120 vs 100
        self.assertAlmostEqual(r["ni_yoy"], 1.0)
        self.assertAlmostEqual(r["ttm_revenue"], 100 + 120 * 3)                    # 2022 4분기 + 2023 1–3분기
        self.assertAlmostEqual(r["ttm_net_income"], 10 + 20 * 3)
        self.assertAlmostEqual(r["roe"], 70 / 400)
        y = self.row(w, "Y", "2023-12-31")
        self.assertAlmostEqual(y["rev_yoy"], (480 - 400) / 400)
        self.assertAlmostEqual(y["ttm_revenue"], 480)

    def test_ttm_missing_when_a_quarter_is_missing(self):
        w = self.wide()
        self.assertTrue(np.isnan(self.row(w, "Q", "2022-03-31")["ttm_revenue"]))      # 앞선 분기가 없다

    def test_growth_not_defined_when_prior_not_positive(self):
        self.assertTrue(np.isnan(F._growth(pd.Series([5.0]), pd.Series([-2.0])).iloc[0]))
        self.assertTrue(np.isnan(F._growth(pd.Series([5.0]), pd.Series([0.0])).iloc[0]))

    def test_pe_ps_use_filing_date_price(self):
        def price(wide):
            return pd.DataFrame({"cik": wide["cik"], "filed": wide["filed"], "price": 50.0}).drop_duplicates(["cik", "filed"])
        w = self.wide(price)
        y = self.row(w, "Y", "2023-12-31")
        self.assertEqual(y["price"], 50.0)
        self.assertAlmostEqual(y["pe"], 50.0 / 4.0)                                # 연간 EPS 4.0
        q = self.row(w, "Q", "2023-09-30")
        self.assertAlmostEqual(q["pe"], 50.0 / (1.0 + 2 * 3))                      # 2022 4분기 EPS 1.0(연간 4.0 - 1–3분기 합 3.0) + 2023 1–3분기 6.0
        self.assertTrue(np.isnan(self.row(self.wide(), "Q", "2023-09-30")["pe"]))   # 가격이 없으면 PER 없음

    def test_negative_equity_gives_no_ratio(self):
        rows = year(2023, [1, 1, 1, 1], [1, 1, 1, 1], eq=-5.0)
        rows += [fact("LongTermDebtNoncurrent", None, "2023-12-31", 10.0, "2024-02-20", "10-K", "FY", 2023)]
        _, w = F.build(df(rows))
        self.assertTrue(w["debt_to_equity"].isna().all())

    def test_debt_total_tag_wins_and_gross_profit_fallback(self):
        rows = [fact("LongTermDebt", None, "2023-12-31", 300.0, "2024-02-20", "10-K", "FY"), fact("LongTermDebtNoncurrent", None, "2023-12-31", 200.0, "2024-02-20", "10-K", "FY"),
                fact("Revenues", "2023-01-01", "2023-12-31", 100.0, "2024-02-20", "10-K", "FY"), fact("CostOfRevenue", "2023-01-01", "2023-12-31", 60.0, "2024-02-20", "10-K", "FY"),
                fact("Assets", None, "2023-12-31", 1.0, "2024-02-20", "10-K", "FY")]
        _, w = F.build(df(rows))
        y = w[w["ptype"] == "Y"].iloc[0]
        self.assertEqual((y["debt"], y["gross_profit"]), (300.0, 40.0))


class SummaryTest(unittest.TestCase):
    def test_summary_keeps_latest_five_years_and_eight_quarters_in_thousands(self):
        rows = []
        for y in range(2015, 2024):
            rows += year(y, [100e6, 100e6, 100e6, 100e6], [1e6] * 4)
        _, w = F.build(df(rows))
        s = F.summary_rows(w)
        self.assertEqual((s["ptype"] == "Y").sum(), 5)
        self.assertEqual((s["ptype"] == "Q").sum(), 8)
        self.assertEqual(s[s["ptype"] == "Y"]["period_end"].max(), "2023-12-31")
        top = s[s["ptype"] == "Y"].sort_values("period_end").iloc[-1]
        self.assertEqual(top["revenue"], 400000.0)                                 # 4억 달러 -> 천 단위 40만

    def test_summary_is_latest_version_only(self):
        rows = [fact("Revenues", "2023-01-01", "2023-12-31", 560.0, "2024-02-20", "10-K", "FY"), fact("Revenues", "2023-01-01", "2023-12-31", 500.0, "2024-09-20", "10-K/A", "FY"),
                fact("Assets", None, "2023-12-31", 1.0, "2024-02-20", "10-K", "FY")]
        _, w = F.build(df(rows))
        s = F.summary_rows(w)
        self.assertEqual(len(s), 1)
        self.assertEqual(s.iloc[0]["form"], "10-K/A")


class WeeklyTest(unittest.TestCase):
    IDX = ("Form Type   Company Name                                                  CIK         Date Filed  File Name\n"
           "---------------------------------------------------------------------------------------------------------\n"
           "10-K        APPLE INC                                                     320193      20261230    edgar/data/320193/0000320193-26-000001.txt\n"
           "10-Q/A      Some Co Inc.                                                  12345       20261230    edgar/data/12345/0000012345-26-000002.txt\n"
           "8-K         Other Co                                                      777         20261230    edgar/data/777/0000000777-26-000003.txt\n"
           "20-F        FOREIGN PLC                                                   999         20261230    edgar/data/999/0000000999-26-000004.txt\n")

    def test_parse_index_keeps_only_periodic_forms(self):
        got = cf.parse_index(self.IDX)
        self.assertEqual(got, [("10-K", 320193, "20261230"), ("10-Q/A", 12345, "20261230"), ("20-F", 999, "20261230")])

    def test_days_to_scan_skips_weekends_and_looks_back(self):
        days = cf.days_to_scan(date(2026, 12, 25), date(2026, 12, 30))
        self.assertEqual(days[0], date(2026, 12, 21))
        self.assertTrue(all(d.weekday() < 5 for d in days))
        self.assertEqual(days[-1], date(2026, 12, 30))
        self.assertEqual(cf.days_to_scan(None, date(2026, 12, 30))[0], date(2026, 12, 23))

    def test_find_new_filers_limits_to_universe_and_uses_gentle_fetch(self):
        calls = []

        def fake(url):
            calls.append(url)
            return self.IDX.encode() if "20261230" in url else None
        got = cf.find_new_filers([date(2026, 12, 29), date(2026, 12, 30)], {320193, 999}, fake)
        self.assertEqual(got, [999, 320193])
        self.assertEqual(len(calls), 2)
        self.assertIn("2026/QTR4/form.20261230.idx", calls[1])

    def test_request_gap_is_below_sec_limit(self):
        self.assertGreaterEqual(cf.REQUEST_GAP, 0.2)                                # 초당 5건 이하 (SEC 한도 10건)

    def test_replace_ciks_swaps_only_those_companies(self):
        old = os.environ.get("STOCK_DATA_DIR")
        with tempfile.TemporaryDirectory() as d:
            os.environ["STOCK_DATA_DIR"] = d
            try:
                base = pd.DataFrame({"cik": [1, 1, 2, 3], "ptype": "Y", "period_end": pd.to_datetime(["2022-12-31", "2023-12-31", "2023-12-31", "2023-12-31"]).date,
                                     "filed": pd.to_datetime(["2023-02-01"] * 4).date, "revenue": [1.0, 2.0, 3.0, 4.0]})
                from data_warehouse.store import write_parquet
                from data_warehouse import config
                write_parquet(base, config.dataset_dir("financials") / "fin_0000.parquet")
                new = pd.DataFrame({"cik": [2, 2], "ptype": "Y", "period_end": pd.to_datetime(["2023-12-31", "2024-12-31"]).date,
                                    "filed": pd.to_datetime(["2024-02-01"] * 2).date, "revenue": [30.0, 31.0]})
                cf.replace_ciks("financials", new, [2], "fin")
                got = pd.read_parquet(config.dataset_dir("financials") / "fin_0000.parquet").sort_values(["cik", "period_end"])
                self.assertEqual(list(got["cik"]), [1, 1, 2, 2, 3])
                self.assertEqual(list(got[got["cik"] == 2]["revenue"]), [30.0, 31.0])
                self.assertEqual(list(got[got["cik"] == 1]["revenue"]), [1.0, 2.0])
            finally:
                if old is None:
                    os.environ.pop("STOCK_DATA_DIR", None)
                else:
                    os.environ["STOCK_DATA_DIR"] = old

    def test_gz_output_is_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            x = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
            cf.write_csv_gz(x, Path(d) / "a.csv.gz")
            first = (Path(d) / "a.csv.gz").read_bytes()
            cf.write_csv_gz(x, Path(d) / "b.csv.gz")
            self.assertEqual(first, (Path(d) / "b.csv.gz").read_bytes())


class ViewHelperTest(unittest.TestCase):
    def rows(self):
        base = dict(cik=1, taxonomy="us-gaap", currency="USD", form="10-K", filed="2024-02-20", derived=0, revenue=478834000.0, operating_income=-1500.0, net_income=132175000.0,
                    eps_diluted=8.98, fcf=1000.0, debt=78114000.0, cash=36305000.0, total_assets=1.0, equity=1.0, gross_margin=0.4879, op_margin=0.33, net_margin=0.276,
                    rev_yoy=0.15, ni_yoy=-0.2, debt_to_equity=0.7, current_ratio=1.02, roe=1.18, pe=32.4, ps=8.1)
        return pd.DataFrame([{**base, "ptype": "Y", "period_end": "2022-12-31", "fp": "FY"}, {**base, "ptype": "Y", "period_end": "2023-12-31", "fp": "FY"},
                             {**base, "ptype": "Q", "period_end": "2023-09-30", "fp": "Q3", "derived": 1}, {**base, "ptype": "Q", "period_end": "2023-12-31", "fp": "Q4", "derived": 1}])

    def test_money_and_unit_text(self):
        self.assertEqual(fv.money_text(478834000.0), "4,788억 달러")
        self.assertEqual(fv.money_text(1_260_000_000.0), "1.3조 달러")
        self.assertEqual(fv.money_text(-1500.0), "−150만 달러")
        self.assertEqual(fv.money_text(None), "–")
        self.assertEqual(fv.money_text(5.0, "EUR"), "5,000 EUR")
        self.assertEqual(fv.scale_unit(5e8)[1], "억")

    def test_ratio_text(self):
        self.assertEqual(fv.pct_text(0.15), "+15.0%")
        self.assertEqual(fv.pct_text(-0.2), "−20.0%")
        self.assertEqual(fv.pct_plain(0.4879), "48.8%")
        self.assertEqual(fv.x_text(32.4), "32.4배")
        self.assertEqual(fv.x_text(float("nan")), "–")

    def test_lookup_status_accepts_dot_and_dash(self):
        st = pd.DataFrame({"ticker": ["BRK-B", "AAPL"], "cik": [1067983, 320193], "status": ["ok", "ok"]})
        self.assertEqual(fv.lookup_status(st, "BRK.B")["cik"], 1067983)
        self.assertEqual(fv.lookup_status(st, "aapl")["cik"], 320193)
        self.assertIsNone(fv.lookup_status(st, "ZZZZ"))

    def test_tables_and_charts(self):
        y, q = fv.split_rows(self.rows())
        self.assertEqual(len(y), 2)
        self.assertEqual(len(q), 2)
        t = fv.table_frame(y)
        self.assertEqual(list(t.columns), ["2022-12 (연간)", "2023-12 (연간)"])
        self.assertIn("매출", t.index)
        self.assertEqual(t.loc["매출", "2023-12 (연간)"], "4,788억 달러")
        self.assertEqual(t.loc["주당순이익(EPS, 희석)", "2023-12 (연간)"], "8.98")
        data, unit = fv.chart_data(y)
        self.assertEqual(set(data["항목"]), {"매출", "순이익"})
        self.assertEqual(unit, "억 달러")
        r = fv.ratio_frame(y, q)
        self.assertEqual(list(r.columns), ["최근 연간 (2023-12)", "최근 분기 (2023-12)"])
        self.assertEqual(r.loc["PER(공시일 주가 ÷ 최근 4분기 EPS)"].iloc[0], "32.4배")

    def test_notes_and_reasons(self):
        rows = self.rows()
        self.assertIn(fv.NOTE_DERIVED, fv.notes_for(rows, "ok"))
        foreign = rows.assign(taxonomy="ifrs-full", currency="EUR")
        notes = fv.notes_for(foreign[foreign["ptype"] == "Y"], "foreign")
        self.assertIn(fv.NOTE_FOREIGN, notes)
        self.assertIn(fv.NOTE_ANNUAL_ONLY, notes)
        self.assertIn(fv.NOTE_NONUSD, notes)
        for s in ("no_xbrl", "no_cik", "stale", None):
            self.assertTrue(fv.reason_for({"status": s} if s else None))
        self.assertEqual(fv.asof_text(rows), "2024-02-20 공시(10-K) 기준")

    def test_no_tilde_in_user_text(self):
        for text in list(fv.REASONS.values()) + [fv.NOTE_FOREIGN, fv.NOTE_ANNUAL_ONLY, fv.NOTE_DERIVED, fv.NOTE_NONUSD, fv.NOTE_PIT, fv.SOURCE]:
            self.assertNotIn("~", text)
        self.assertNotIn("~", Path(fv.__file__).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
