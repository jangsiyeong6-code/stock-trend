import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import pandas as pd

import collect_wikipedia as cw


def bindings(rows):
    out = []
    for r in rows:
        b = {"item": {"value": "http://www.wikidata.org/entity/" + r["qid"]}, "ticker": {"value": r["ticker"]},
             "exLabel": {"value": r["ex"]}, "title": {"value": r["title"]}, "itemLabel": {"value": r["name"]}}
        if r.get("end"):
            b["end"] = {"value": "2020-01-01T00:00:00Z"}
        out.append(b)
    return out


class MappingTest(unittest.TestCase):
    def setUp(self):
        self.uni = pd.DataFrame({"symbol": ["AAPL", "ZZZ", "NOPE", "AMD"], "name": ["Apple Inc. Common Stock", "Zeta Zeta Corp", "Nobody Inc", "Advanced Micro Devices, Inc."],
                                 "exchange": ["NASDAQ", "NYSE", "NYSE", "NASDAQ"]})
        self.wd = cw.parse_bindings(bindings([
            {"qid": "Q1", "ticker": "AAPL", "ex": "Nasdaq", "title": "Apple Inc.", "name": "Apple"},
            {"qid": "Q2", "ticker": "ZZZ", "ex": "New York Stock Exchange", "title": "Old Zed", "name": "Old Zed Holdings", "end": True},
            {"qid": "Q3", "ticker": "ZZZ", "ex": "New York Stock Exchange", "title": "Zeta Zeta", "name": "Zeta Zeta Corporation"},
            {"qid": "Q4", "ticker": "AMD", "ex": "Nasdaq", "title": "AMD", "name": "AMD"},
        ]))

    def test_match_prefers_active_listing_and_name(self):
        m = cw.match_universe(self.uni, self.wd).set_index("symbol")
        self.assertEqual(m.loc["AAPL", "title"], "Apple Inc.")
        self.assertEqual(m.loc["ZZZ", "title"], "Zeta Zeta")            # 상장 종료 표기가 붙은 후보보다 현재 상장 후보
        self.assertEqual(m.loc["ZZZ", "quality"], "ok")
        self.assertNotIn("NOPE", m.index)                                # 후보 없음 -> 연결 안 함 (지어내지 않는다)

    def test_weak_when_names_do_not_overlap(self):
        m = cw.match_universe(self.uni, self.wd).set_index("symbol")
        self.assertEqual(m.loc["AMD", "quality"], "weak")                # 이름이 겹치지 않으면 분석에서 뺀다

    def test_exchange_class(self):
        self.assertEqual(cw.exchange_class("Nasdaq"), "NASDAQ")
        self.assertEqual(cw.exchange_class("New York Stock Exchange"), "NYSE")
        self.assertEqual(cw.exchange_class("NYSE American"), "NYSE American")


class WeeklyTest(unittest.TestCase):
    def test_week_start_is_sunday(self):
        self.assertEqual(cw.week_start("2021-12-12"), pd.Timestamp("2021-12-12"))      # 일요일
        self.assertEqual(cw.week_start("2021-12-18"), pd.Timestamp("2021-12-12"))      # 토요일
        self.assertEqual(cw.week_start("2021-12-19"), pd.Timestamp("2021-12-19"))

    def test_to_weekly_keeps_only_complete_weeks_and_fills_missing_days_with_zero(self):
        days = pd.date_range("2021-12-08", "2021-12-30")                               # 수 ~ 목
        daily = pd.Series(1.0, index=days).drop(pd.Timestamp("2021-12-14"))            # 하루는 응답에 없음(0)
        wk = cw.to_weekly(daily, "2021-12-08", "2021-12-30")
        self.assertEqual(list(wk.index), [pd.Timestamp("2021-12-12"), pd.Timestamp("2021-12-19")])   # 12-26 주는 토요일(01-01)이 없어 제외
        self.assertEqual(wk.iloc[0], 6)
        self.assertEqual(wk.iloc[1], 7)

    def test_last_complete_saturday(self):
        self.assertEqual(cw.last_complete_saturday("2026-12-24"), pd.Timestamp("2026-12-19"))   # 목요일: 12-22 까지 -> 12-19(토)
        self.assertEqual(cw.last_complete_saturday("2026-12-21"), pd.Timestamp("2026-12-19"))   # 월요일: 일요일(19)까지 -> 12-19
        self.assertEqual(cw.last_complete_saturday("2026-12-26"), pd.Timestamp("2026-12-19"))   # 토요일 당일은 아직 안 올라옴

    def test_parse_daily(self):
        body = json.dumps({"items": [{"timestamp": "2021121200", "views": 5}, {"timestamp": "2021121300", "views": 7}]}).encode()
        s = cw.parse_daily(body)
        self.assertEqual(s.loc["2021-12-13"], 7)
        self.assertTrue(cw.parse_daily(json.dumps({"items": []}).encode()).empty)


class HttpTest(unittest.TestCase):
    def test_retries_on_429_then_succeeds_and_user_agent_is_generic(self):
        calls, sleeps = [], []

        class Resp:
            status = 200

            def read(self):
                return b"{}"

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def opener(req, timeout):
            calls.append(req)
            if len(calls) < 3:
                raise urllib.error.HTTPError(req.full_url, 429, "x", {"Retry-After": "3"}, None)
            return Resp()

        with mock.patch.object(cw, "MIN_INTERVAL", 0):
            status, body = cw.http_get("https://example.org/x", sleep=sleeps.append, opener=opener)
        self.assertEqual((status, len(calls)), (200, 3))
        self.assertIn(3.0, sleeps)                                                    # Retry-After 를 지킨다
        ua = calls[0].get_header("User-agent")
        self.assertIn("stock-trend-research", ua)
        self.assertNotIn("@", ua)                                                     # 개인 이메일 없음

    def test_404_returns_empty(self):
        def opener(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 404, "x", {}, None)
        with mock.patch.object(cw, "MIN_INTERVAL", 0):
            self.assertEqual(cw.http_get("https://example.org/x", opener=opener), (404, b""))

    def test_gives_up_after_retries(self):
        def opener(req, timeout):
            raise urllib.error.URLError("down")
        with mock.patch.object(cw, "MIN_INTERVAL", 0), mock.patch.object(cw, "RETRIES", 2):
            with self.assertRaises(cw.FetchError):
                cw.http_get("https://example.org/x", sleep=lambda s: None, opener=opener)


class FetchAndUpdateTest(unittest.TestCase):
    def fake_get(self, per_title):
        def get(url, **kw):
            title = urllib_unquote(url.split("/user/")[1].split("/daily/")[0])
            if title not in per_title:
                return 404, b""
            start, end = url.rsplit("/daily/", 1)[1].split("/")
            days = pd.date_range(start, end)
            items = [{"timestamp": d.strftime("%Y%m%d00"), "views": per_title[title]} for d in days]
            return 200, json.dumps({"items": items}).encode()
        return get

    def test_cache_makes_second_run_offline_and_update_extends(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with mock.patch.object(cw, "CACHE_DIR", d / "cache"), mock.patch.object(cw, "WEEKLY_FILE", d / "w.csv.gz"), \
                    mock.patch.object(cw, "MAP_FILE", d / "map.csv"):
                m = pd.DataFrame({"symbol": ["AAA", "BBB"], "title": ["Alpha", "Missing page"], "quality": ["ok", "ok"]})
                get = self.fake_get({"Alpha": 10})
                first = pd.Timestamp("2021-12-12")
                w, errors = cw.collect({"AAA": "Alpha", "BBB": "Missing page"}, first, pd.Timestamp("2022-01-01"), get=get, log=lambda *_: None)
                self.assertEqual(list(w.columns), ["AAA"])                                # 문서가 없으면(404) 0 으로 두지 않고 뺀다
                self.assertEqual(errors, {"Missing page": "자료 없음"})
                self.assertEqual(w["AAA"].iloc[0], 70)
                # 같은 요청은 캐시에서: 네트워크를 쓰면 실패하게 해 둔다
                w2, _ = cw.collect({"AAA": "Alpha"}, first, pd.Timestamp("2022-01-01"), get=lambda *a, **k: self.fail("cache miss"), log=lambda *_: None)
                self.assertEqual(w2["AAA"].iloc[0], 70)
                # 이어 받기
                cw.run_fetch(log=lambda *_: None, get=get, today="2022-01-06", mapping=m.assign(quality="ok"))
                old = cw.read_weekly()
                self.assertIn("AAA", old.columns)
                self.assertNotIn("BBB", old.columns)
                n_old = len(old)
                res = cw.run_update(log=lambda *_: None, get=get, today="2022-01-20", mapping=m)
                new = cw.read_weekly()
                self.assertGreater(len(new), n_old)
                self.assertEqual(res["last_week"], str(new.index.max().date()))
                self.assertEqual((res["updated"], res["still_stale"]), (1, 0))
                self.assertTrue((new["AAA"].dropna() == 70).all())
                # 같은 날 다시 돌리면 받을 것이 없다 (네트워크를 쓰면 실패)
                res2 = cw.run_update(log=lambda *_: None, get=lambda *a, **k: self.fail("no need"), today="2022-01-20", mapping=m)
                self.assertEqual(res2["updated"], 0)

    def test_update_respects_time_budget_and_carries_rest_over(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            with mock.patch.object(cw, "CACHE_DIR", d / "cache"), mock.patch.object(cw, "WEEKLY_FILE", d / "w.csv.gz"):
                m = pd.DataFrame({"symbol": ["AAA", "CCC"], "title": ["Alpha", "Gamma"], "quality": ["ok", "ok"]})
                get = self.fake_get({"Alpha": 10, "Gamma": 3})
                cw.run_fetch(log=lambda *_: None, get=get, today="2022-01-06", mapping=m)
                ticks = iter(range(0, 1000, 100))
                res = cw.run_update(log=lambda *_: None, get=get, today="2022-01-20", mapping=m, budget_seconds=150, clock=lambda: next(ticks))
                self.assertEqual(res["updated"], 2 - res["still_stale"])
                self.assertGreaterEqual(res["still_stale"], 0)
                res = cw.run_update(log=lambda *_: None, get=get, today="2022-01-20", mapping=m)
                self.assertEqual(res["still_stale"], 0)
                new = cw.read_weekly()
                self.assertTrue(new["CCC"].dropna().iloc[-1] == 21)


def urllib_unquote(s):
    import urllib.parse
    return urllib.parse.unquote(s).replace("_", " ")


class SpikeTest(unittest.TestCase):
    def test_spike_rule_matches_search_rule_after_scaling(self):
        weeks = pd.date_range("2020-01-05", periods=40, freq="7D")
        v = [100] * 40
        v[30] = 450
        sp = cw.find_spikes(pd.DataFrame({"AAA": v, "FLAT": [100] * 40}, index=weeks))
        self.assertEqual(list(sp["종목"]), ["AAA"])
        self.assertEqual(sp["급증한 주"].iloc[0], str(weeks[30].date()))


if __name__ == "__main__":
    unittest.main()


class ExtraMappingTest(unittest.TestCase):
    def test_ticker_in_wikitext(self):
        self.assertTrue(cw.ticker_in_wikitext("AAOI", "| traded_as = {{NASDAQ|AAOI}}"))
        self.assertTrue(cw.ticker_in_wikitext("AAT", "| traded_as = [[NYSE]]: AAT"))
        self.assertTrue(cw.ticker_in_wikitext("ABC", "Nasdaq: ABC, S&P 500 component"))
        self.assertFalse(cw.ticker_in_wikitext("AA", "{{NASDAQ|AAPL}}"))          # 앞부분만 같은 다른 티커는 안 됨
        self.assertFalse(cw.ticker_in_wikitext("ZZ", "no listing here"))

    def test_clean_company_name(self):
        self.assertEqual(cw.clean_company_name("Applied Optoelectronics, Inc. Common Stock"), "Applied Optoelectronics Inc")

    def _api(self, pages):
        body = json.dumps({"query": {"pages": {str(i): {"title": t, "index": i + 1, "revisions": [{"slots": {"main": {"*": txt}}}]}
                                               for i, (t, txt) in enumerate(pages)}}}).encode()
        return lambda url, **k: (200, body)

    def test_search_match_needs_name_and_ticker(self):
        ok = cw.match_by_search("AAT", "American Assets Trust, Inc. Common Stock",
                                self._api([("American Assets Trust", "{{Infobox company|traded_as={{NYSE|AAT}}}}")]))
        self.assertEqual((ok["title"], ok["quality"], ok["tier"]), ("American Assets Trust", "ok", 4))
        # 이름이 다른 문서는 티커가 있어도 채택하지 않는다
        self.assertIsNone(cw.match_by_search("AAT", "American Assets Trust", self._api([("Fort Bend County", "NYSE: AAT")])))
        # 이름은 같은데 머리말에 티커가 없으면 weak (분석에서 뺀다)
        weak = cw.match_by_search("AAT", "American Assets Trust", self._api([("American Assets Trust", "A company.")]))
        self.assertEqual(weak["quality"], "weak")
        # 이름이 일부만 겹치고 티커도 없으면 연결 안 함
        self.assertIsNone(cw.match_by_search("AAT", "American Assets Trust", self._api([("American Assets", "A company.")])))

    def test_fill_adds_only_missing_symbols(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            weeks = pd.date_range("2015-07-05", periods=3, freq="7D")
            old = pd.DataFrame({"OLD": [1, 2, 3]}, index=weeks)
            old.index.name = "week"
            old.to_csv(d / "w.csv.gz", compression="gzip")
            mapping = pd.DataFrame({"symbol": ["OLD", "NEW", "BAD"], "title": ["Old", "New", "Bad"], "quality": ["ok", "ok", "weak"]})

            def get(url, **k):
                return 200, json.dumps({"items": [{"timestamp": (pd.Timestamp("2015-07-05") + pd.Timedelta(days=i)).strftime("%Y%m%d") + "00", "views": 10}
                                                  for i in range(21)]}).encode()
            with mock.patch.object(cw, "WEEKLY_FILE", d / "w.csv.gz"), mock.patch.object(cw, "CACHE_DIR", d / "cache"):
                r = cw.run_fill(log=lambda *_: None, get=get, today="2015-07-27", mapping=mapping)
                self.assertEqual(r["added_symbols"], 1)
                w = cw.read_weekly()
            self.assertEqual(list(w.columns), ["OLD", "NEW"])
            self.assertEqual(w["NEW"].tolist(), [70, 70, 70])
