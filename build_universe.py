"""조사 종목 범위: 미국 상장 보통주 중 시가총액 3억 달러 이상, 가격 5달러 이상, 하루 평균 거래대금 100만 달러 이상.

Run:  python build_universe.py          (data/universe_300m.csv 를 새로 만든다. 몇 분 걸린다)
자료(전부 무료): NASDAQ Trader 상장 목록(nasdaqlisted / otherlisted), yfinance 가격·거래량·시가총액.
제외: ETF·펀드·우선주·워런트·권리·유닛·SPAC·ADR(예탁증서)·시험 종목·부실 표시 종목.
기존 S&P 1500 종목(data/sp1500_members.csv)은 기준을 못 채워도 그대로 둔다 (target 열이 old).
"""
import argparse
import io
import re
import time
from datetime import date
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

import analysis

OUT = analysis.DATA_DIR / "universe_300m.csv"
BASE = "https://www.nasdaqtrader.com/dynamic/SymDir/"
# 이름 필터를 빠져나간 폐쇄형 펀드·SPAC·ADR 을 손으로 뺀 목록 (처음 만들 때 한글명 표와 맞춰 보다 발견). 다시 만들 때도 뺀다.
EXCLUDE_SYMBOLS = set("""ASA BDJ BGR BGY BKT BLW BME BTT BTZ BUI CET EVN GAB GAM GUT IIM IQI LEO NXP RMT RVT TY TYG VCV VGM VKQ VMO DXYZ PSUS BOT BCSS CEPF BDCI BXDC XRPN AEG BVN BZ CHT EQNR HMY KB MT NBTX PAC PAM PHG RNW TEO TLK""".split())
MIN_CAP, MIN_PRICE, MIN_DOLLAR_VOLUME = 3e8, 5.0, 1e6
BATCH = 100
EXCLUDE_NAME = re.compile(
    r"\b(warrants?|rights?|units?|preferred|pref|depositary|adr|ads|etf|etn|fund|notes?|debentures?|"
    r"acquisition|spac|blank check|trust preferred|beneficial interest|index|bond|income shares|"
    r"subordinated|senior notes|limited partnership interests?)\b", re.I)


def parse_listing(text, kind):
    """NASDAQ Trader 파일 -> DataFrame(symbol, name, exchange). 마지막 줄(File Creation Time)은 버린다."""
    df = pd.read_csv(io.StringIO(text), sep="|", dtype=str).fillna("")
    df = df[~df.iloc[:, 0].str.startswith("File Creation Time")]
    if kind == "nasdaq":
        out = pd.DataFrame({"symbol": df["Symbol"], "name": df["Security Name"], "exchange": "NASDAQ", "etf": df["ETF"],
                            "test": df["Test Issue"], "status": df["Financial Status"]})
    else:
        out = pd.DataFrame({"symbol": df["ACT Symbol"], "name": df["Security Name"], "exchange": df["Exchange"].map(
            {"N": "NYSE", "A": "NYSE American", "P": "NYSE Arca", "Z": "Cboe BZX", "V": "IEX"}).fillna(df["Exchange"]),
                            "etf": df["ETF"], "test": df["Test Issue"], "status": "N"})
    return out


def candidates(nasdaq_text, other_text):
    df = pd.concat([parse_listing(nasdaq_text, "nasdaq"), parse_listing(other_text, "other")], ignore_index=True)
    df = df[(df["etf"] == "N") & (df["test"] == "N") & (df["status"].isin(["N", ""]))]
    df = df[~df["symbol"].str.contains(r"[\$\^\s]|\.W|\.U|\.R", regex=True)]
    df = df[~df["name"].str.contains(EXCLUDE_NAME)]
    df = df[~df["exchange"].isin(["NYSE Arca", "Cboe BZX", "IEX"])]
    df["yf"] = df["symbol"].str.replace(".", "-", regex=False)
    return df.drop_duplicates("yf").reset_index(drop=True)


def price_screen(symbols, days=100):
    """최근 약 3개월 일별 자료로 (마지막 종가, 평균 거래대금). 못 받은 종목은 빠진다."""
    rows = {}
    for i in range(0, len(symbols), BATCH):
        part = symbols[i:i + BATCH]
        data = None
        for attempt in range(3):
            try:
                data = yf.download(part, period="4mo", auto_adjust=False, progress=False, group_by="column", threads=True)
                break
            except Exception:  # noqa: BLE001
                time.sleep(2 ** attempt)
        if data is None or data.empty:
            continue
        close, vol = data["Close"], data["Volume"]
        if not isinstance(close, pd.DataFrame):
            continue
        dollar = (close * vol).tail(60).mean()
        last = close.ffill().iloc[-1]
        for s in part:
            if s in last.index and pd.notna(last[s]) and pd.notna(dollar.get(s)):
                rows[s] = (float(last[s]), float(dollar[s]))
        print("screen", min(i + BATCH, len(symbols)), "/", len(symbols), flush=True)
    return rows


def market_caps(symbols, workers=3):
    """fast_info 의 시가총액(가격 x 주식 수). .info 는 동시에 여러 개 부르면 야후가 401 을 돌려줘서 쓰지 않는다."""
    from concurrent.futures import ThreadPoolExecutor

    def one(s):
        for attempt in range(6):
            try:
                cap = yf.Ticker(s).fast_info["marketCap"]
                return s, (float(cap) if cap else None), "EQUITY", ""
            except Exception:  # noqa: BLE001
                time.sleep(1 + 2 * attempt)
        return s, None, None, ""
    with ThreadPoolExecutor(workers) as pool:
        return {s: (c, q, sec) for s, c, q, sec in pool.map(one, symbols)}


def build():
    nasdaq = requests.get(BASE + "nasdaqlisted.txt", timeout=60).text
    other = requests.get(BASE + "otherlisted.txt", timeout=60).text
    cand = candidates(nasdaq, other)
    print("candidates", len(cand), flush=True)
    cache = Path(__file__).parent / "research" / "cache" / "universe_screen.pkl"
    if cache.exists():
        screen = pd.read_pickle(cache)
    else:
        screen = price_screen(list(cand["yf"]))
        cache.parent.mkdir(exist_ok=True)
        pd.to_pickle(screen, cache)
    passed = [s for s, (price, dv) in screen.items() if price >= MIN_PRICE and dv >= MIN_DOLLAR_VOLUME]
    print("price/volume pass", len(passed), flush=True)
    cache_caps = Path(__file__).parent / "research" / "cache" / "universe_caps.pkl"
    caps = pd.read_pickle(cache_caps) if cache_caps.exists() else {}
    todo = [s for s in passed if caps.get(s, (None,))[0] is None]
    for i in range(0, len(todo), 300):                      # 실패한 것만 다시, 중간 결과는 저장
        caps.update(market_caps(todo[i:i + 300]))
        pd.to_pickle(caps, cache_caps)
        print("caps", min(i + 300, len(todo)), "/", len(todo), flush=True)
    rows = []
    for _, r in cand.iterrows():
        s = r["yf"]
        if s not in caps:
            continue
        cap, qt, sector = caps[s]
        if qt != "EQUITY" or not cap or cap < MIN_CAP:
            continue
        price, dv = screen[s]
        rows.append({"symbol": r["symbol"], "name": r["name"].split(" - ")[0].strip(), "exchange": r["exchange"], "market_cap": int(cap),
                     "price": round(price, 2), "avg_dollar_volume": int(dv), "sector": sector, "target": "new"})
    new = pd.DataFrame(rows)
    new = new[~new["symbol"].isin(EXCLUDE_SYMBOLS)]
    old = pd.read_csv(analysis.DATA_DIR / "sp1500_members.csv", encoding="utf-8-sig")["symbol"].str.replace(".", "-", regex=False)
    new.loc[new["symbol"].str.replace(".", "-", regex=False).isin(set(old)), "target"] = "old"
    new = new.sort_values("symbol").reset_index(drop=True)
    new.insert(0, "built", date.today().isoformat())
    return new


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    df = build()
    df.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(df["target"].value_counts().to_dict(), "->", OUT)
