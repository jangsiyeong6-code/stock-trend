"""앞으로 가는 종이 거래 기록기 — 증권사·거래소 연결, API 키, 실제 주문 전혀 없음. 공개 가격(yfinance)만 읽는다.

최종 규칙(research/lab_log.json 의 R6b)의 목표 비중을 계산하고, 가상의 거래와 포트폴리오 가치(원화)를 data/paper_lab.csv 에 한 줄씩 덧붙인다.
시작 자금 10,000,000원. 이 파일이 '진짜 바깥 표본' 결과가 된다 (규칙은 이미 고정되어 있다).

규칙: 미국 주식(SPY) 40%·장기국채(TLT) 20%·금(GLD) 20%·중기국채(IEF) 20%.
      비트코인이 월말 종가 기준 최근 10개월 평균 위면 비트코인 5%, 나머지 네 곳은 95% 비율로 줄임. 아니면 비트코인 0%.
      월말마다(마지막 거래일 종가로 판단) 목표로 다시 맞춘다. 주 1회 돌리므로 실제 가상 거래는 월말 뒤 처음 도는 날의 종가로 한다.
비용: 거래액의 0.15% (한쪽).

    python research/paper_tracker.py            # 주 1회 (최신 가격 읽고, 필요하면 가상 거래, data/paper_lab.csv 에 한 줄 추가)
    python research/paper_tracker.py --dry      # 파일에 쓰지 않고 결과만 보기
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CSV = ROOT / "data" / "paper_lab.csv"
START_KRW = 10_000_000
COST = 0.0015
BASE = {"SPY": 0.40, "TLT": 0.20, "GLD": 0.20, "IEF": 0.20}
CRYPTO, CRYPTO_W, TREND_MONTHS = "BTC-USD", 0.05, 10
ASSETS = list(BASE) + [CRYPTO]
TICKERS = ASSETS + ["KRW=X"]


def decision_date(idx):
    """마지막으로 끝난 월말 거래일. 최신 날짜가 그 달의 마지막 거래일이면 그날, 아니면 지난달 마지막 거래일."""
    idx = pd.DatetimeIndex(idx).sort_values()
    last = idx[-1]
    nxt_bd = last + pd.offsets.BDay(1)
    if nxt_bd.month != last.month:
        return last
    prev = idx[idx.to_period("M") < last.to_period("M")]
    return prev[-1] if len(prev) else None


def target_weights(close, asof=None):
    """close: 일별 종가(날짜 x [SPY,TLT,GLD,IEF,BTC-USD]). 반환 (비중 dict, 판단일). 판단일까지의 자료만 쓴다."""
    d = decision_date(close.index if asof is None else close.loc[:asof].index)
    if d is None:
        return None, None
    c = close.loc[:d]
    me = c.index[pd.Series(c.index, index=c.index).groupby(c.index.to_period("M")).transform("max") == c.index]
    btc = c[CRYPTO].loc[me]
    on = bool(len(btc) >= TREND_MONTHS and btc.iloc[-1] > btc.iloc[-TREND_MONTHS:].mean())
    w = {a: v * ((1 - CRYPTO_W) if on else 1.0) for a, v in BASE.items()}
    w[CRYPTO] = CRYPTO_W if on else 0.0
    return w, d


def step(prev, prices, fx, weights, dec, price_date, run_date, cost=COST):
    """한 번의 기록 한 줄을 만든다 (순수 계산). prev: 직전 줄(dict) 또는 None. prices: {자산: 달러 가격}."""
    cols = ASSETS
    if prev is None:
        units = {a: 0.0 for a in cols}
        cash = float(START_KRW)
    else:
        units = {a: float(prev[f"units_{a}"]) for a in cols}
        cash = float(prev["cash_krw"])
    val = {a: units[a] * prices[a] * fx for a in cols}
    total = sum(val.values()) + cash
    trade = {a: 0.0 for a in cols}
    cost_krw = 0.0
    last_dec = None if prev is None else str(prev["decision_date"])
    if weights is not None and str(dec.date()) != last_dec:
        want = {a: weights[a] * total for a in cols}
        cost_krw = cost * sum(abs(want[a] - val[a]) for a in cols)
        scale = (total - cost_krw) / total
        for a in cols:
            tgt = weights[a] * (total - cost_krw)
            trade[a] = tgt - val[a]
            units[a] = tgt / (prices[a] * fx)
        cash = (1 - sum(weights.values())) * (total - cost_krw)
        total -= cost_krw
        val = {a: units[a] * prices[a] * fx for a in cols}
    row = {"run_date": str(run_date), "price_date": str(price_date.date()), "decision_date": str(dec.date()) if dec is not None else "",
           "usdkrw": fx, "value_krw": total, "cash_krw": cash, "cost_krw": cost_krw,
           "return_since_start": total / START_KRW - 1}
    for a in cols:
        row[f"price_usd_{a}"] = prices[a]
        row[f"units_{a}"] = units[a]
        row[f"weight_{a}"] = val[a] / total if total else 0.0
        row[f"trade_krw_{a}"] = trade[a]
    return row


def load_prices():
    import yfinance as yf
    d = yf.download(TICKERS, start="2013-01-01", auto_adjust=True, progress=False)["Close"]
    d = d.dropna(subset=["SPY"]).ffill()
    return d[ASSETS], d["KRW=X"]


def run(csv=CSV, dry=False, loader=load_prices, today=None):
    close, fx = loader()
    price_date = close.index[-1]
    old = pd.read_csv(csv) if Path(csv).exists() and Path(csv).stat().st_size else None
    if old is not None and len(old) and str(old["price_date"].iloc[-1]) == str(price_date.date()):
        return None                                           # 같은 가격 날짜는 두 번 쓰지 않는다
    w, dec = target_weights(close)
    prev = old.iloc[-1].to_dict() if old is not None and len(old) else None
    row = step(prev, {a: float(close[a].iloc[-1]) for a in ASSETS}, float(fx.iloc[-1]), w, dec if dec is not None else price_date, price_date,
               today or pd.Timestamp.now().date())
    if not dry:
        Path(csv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([row]).to_csv(csv, mode="a" if old is not None else "w", header=old is None, index=False)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(CSV))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    row = run(a.csv, a.dry)
    if row is None:
        print("이미 오늘 가격 날짜의 줄이 있습니다 (새 줄 없음).")
        return
    print(json.dumps({k: row[k] for k in ("price_date", "decision_date", "value_krw", "return_since_start", "cost_krw")}, ensure_ascii=False))
    print("목표 비중:", {a: round(row[f"weight_{a}"], 3) for a in ASSETS})


if __name__ == "__main__":
    main()
