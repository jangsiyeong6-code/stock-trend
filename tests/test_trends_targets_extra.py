import unittest
from types import SimpleNamespace as NS

import build_trends_targets_extra as b


class TargetsTests(unittest.TestCase):
    def test_filters_etf_cap_and_already_collected(self):
        listings = [NS(symbol="AAA", etf=False), NS(symbol="BBB", etf=False), NS(symbol="CCC", etf=False),
                    NS(symbol="ETF1", etf=True), NS(symbol="NOCAP", etf=False)]
        caps = {"AAA": 5e8, "BBB": 1e8, "CCC": 9e9, "ETF1": 9e9}
        self.assertEqual(b.targets(listings, caps, {"CCC"}), ["AAA"])


if __name__ == "__main__":
    unittest.main()
