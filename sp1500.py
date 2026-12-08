"""S&P Composite 1500 membership (S&P 500 + MidCap 400 + SmallCap 600) from Wikipedia's constituent tables.

Run:  python sp1500.py   (writes data/sp1500_members.csv: symbol, index, name, as_of)
"""

import re
from datetime import date

import pandas as pd
import requests
from bs4 import BeautifulSoup

import analysis

OUT = analysis.DATA_DIR / "sp1500_members.csv"
PAGES = {"S&P 500": "List_of_S%26P_500_companies", "S&P 400": "List_of_S%26P_400_companies",
         "S&P 600": "List_of_S%26P_600_companies"}
URL = "https://en.wikipedia.org/wiki/"
HEADERS = {"User-Agent": "stock-trend-data-build/1.0"}
SYMBOL_HEADERS = ("symbol", "ticker symbol", "ticker")
NAME_HEADERS = ("security", "company")


def parse_constituents(html, index):
    """Rows (symbol, index, name) from the 'constituents' table of a Wikipedia S&P list page."""
    table = BeautifulSoup(html, "html.parser").find("table", id="constituents")
    if table is None:
        raise ValueError(f"{index}: constituents table not found")
    rows = table.find_all("tr")
    head = [c.get_text(" ", strip=True).lower() for c in rows[0].find_all(["th", "td"])]
    sym = next(i for i, h in enumerate(head) if h in SYMBOL_HEADERS)
    name = next((i for i, h in enumerate(head) if h in NAME_HEADERS), None)
    out = []
    for row in rows[1:]:
        cells = row.find_all(["th", "td"])
        if len(cells) <= sym:
            continue
        symbol = re.sub(r"\[.*?\]", "", cells[sym].get_text(strip=True)).upper().replace(" ", "")
        if symbol:
            out.append({"symbol": symbol, "index": index,
                        "name": re.sub(r"\s*\[.*?\]", "", cells[name].get_text(" ", strip=True)) if name is not None and len(cells) > name else ""})
    return out


def fetch_members(get=requests.get):
    rows = []
    for index, page in PAGES.items():
        response = get(URL + page, headers=HEADERS, timeout=30)
        response.raise_for_status()
        rows += parse_constituents(response.text, index)
    frame = pd.DataFrame(rows).drop_duplicates("symbol")
    return frame.assign(as_of=date.today().isoformat()).sort_values(["index", "symbol"]).reset_index(drop=True)


def load_members(path=OUT):
    if not path.exists():
        return pd.DataFrame(columns=["symbol", "index", "name", "as_of"])
    return pd.read_csv(path, encoding="utf-8-sig").fillna("")


if __name__ == "__main__":
    members = fetch_members()
    members.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(members["index"].value_counts().to_string(), f"\n{len(members)} symbols -> {OUT}")
