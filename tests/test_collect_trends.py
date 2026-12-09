import json
import unittest
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import collect_trends as ct


def ts(day):
    return str(int(datetime.fromisoformat(day).replace(tzinfo=UTC).timestamp()))


def payload(days, value=10):
    pts = [{"time": ts(d), "value": [value]} for d in days]
    return ")]}',\n" + json.dumps({"default": {"timelineData": pts}})


class FakeClient:
    def __init__(self, values):
        self.values, self.calls = values, []

    def fetch(self, ticker):
        self.calls.append(ticker)
        return [("2026-11-29", self.values[ticker]), ("2026-12-06", self.values[ticker])]


class CollectTrendsTest(unittest.TestCase):
    def test_parse_timeline(self):
        rows = ct.parse_timeline(payload(["2026-11-22", "2026-11-29"], 7))
        self.assertEqual(rows, [("2026-11-22", 7), ("2026-11-29", 7)])

    def test_parse_rejects_non_sunday_and_garbage(self):
        with self.assertRaises(ValueError):
            ct.parse_timeline(payload(["2026-11-23"]))
        with self.assertRaises(ValueError):
            ct.parse_timeline("<html>blocked</html>")

    def test_resume_skips_done_and_flags_low_volume(self):
        with TemporaryDirectory() as d:
            staging = Path(d)
            ct.write_ticker("AAA", [("2026-11-29", 50)], staging)
            client = FakeClient({"BBB": 2, "CCC": 40})
            state = ct.run(["AAA", "BBB", "CCC"], staging, client=client, sleep=lambda s: None)
            self.assertEqual(client.calls, ["BBB", "CCC"])
            self.assertEqual(state["low_volume"], ["BBB"])
            self.assertTrue((staging / "BBB.csv").exists())  # raw file kept
            self.assertEqual(ct.remaining(["AAA", "BBB", "CCC"], staging), [])
            self.assertEqual(json.loads((staging / "status.json").read_text("utf-8"))["remaining"], 0)

    def test_backoff_on_block_then_success(self):
        class Flaky(FakeClient):
            def fetch(self, t):
                if not self.calls:
                    self.calls.append(t)
                    raise ct.Blocked("HTTP 429")
                return super().fetch(t)
        sleeps = []
        with TemporaryDirectory() as d:
            flaky = Flaky({"AAA": 30})
            ct.Client = lambda: flaky  # the collector re-creates its client after a block
            state = ct.run(["AAA"], Path(d), client=flaky, sleep=sleeps.append, delay=(1, 1), backoff=(300, 3600))
            self.assertEqual(sleeps[0], 300)
            self.assertEqual(state["done"], 1)


if __name__ == "__main__":
    unittest.main()


class BatchedTest(unittest.TestCase):
    def test_rescale_and_chunk(self):
        self.assertEqual(ct.rescale([("a", 5), ("b", 20), ("c", 0)]), [("a", 25), ("b", 100), ("c", 0)])
        self.assertEqual(ct.chunk_by_volume({"A": 3, "B": 1, "C": 2}, size=2), [["B", "C"], ["A"]])

    def test_parse_multi(self):
        pts = [{"time": ts("2026-11-29"), "value": [1, 2]}]
        body = ")]}'," + json.dumps({"default": {"timelineData": pts}})
        self.assertEqual(ct.parse_multi(body, 2), [[("2026-11-29", 1)], [("2026-11-29", 2)]])
