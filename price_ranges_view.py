"""종목 화면의 '앞으로 가격 범위' 카드. 계산은 build_price_ranges.py 가 매주 만든 data/price_ranges.csv 를 읽기만 한다. 근거: docs/PRICE_RANGES.md"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import build_price_ranges as bpr
from md_text import no_strike

TABLE = Path(__file__).resolve().parent / "data" / "price_ranges.csv"
CALIBRATION = Path(bpr.CALIBRATION)
HORIZON_LABEL = {"1m": "1개월 뒤", "6m": "6개월 뒤", "1y": "1년 뒤"}
WARNING = [
    "보통 때를 기준으로 한 범위입니다. 시장이 크게 무너지는 때에는 가격이 이 범위 밖으로 나갈 수 있습니다. "
    "실제로 2020년 초 급락 때는 80% 범위에 약 3분의 1만 들어갔습니다.",
    "이 범위는 오를지 내릴지를 알려 주지 않습니다. 위아래로 얼마나 흔들릴 수 있는지만 보여 줍니다.",
    "1년 범위는 시험 기간이 짧아 1개월·6개월 범위보다 덜 검증됐습니다.",
]
NO_HISTORY = "가격 기록이 짧아서(약 40주 미만) 범위를 만들 수 없어요."
NOT_FOUND = "이 종목은 주간 표에 없고, 이번 조회에서 가격을 받지 못해 범위 자료가 없어요. 잠시 뒤 다시 검색해 보세요."


@st.cache_data(ttl=3600)
def load_table():
    return pd.read_csv(TABLE, dtype={"symbol": str})


def lookup(table, symbol):
    r = table[table["symbol"] == str(symbol).upper()]
    return None if r.empty else r.iloc[0].to_dict()


def money(value):
    return f"{value:,.2f}" if value < 1000 else f"{value:,.0f}"


def pct(ratio):
    """가격 비율 -> '+12%' / '−9%' (현재 가격 대비)."""
    v = round((ratio - 1) * 100)
    return f"+{v}%" if v > 0 else (f"−{-v}%" if v < 0 else "0%")


def range_cell(base, lo, hi):
    """'120.5 – 150.2 달러 (−10% – +12%)' 형태 (물결표 없이 줄표)."""
    return f"{money(base * lo)} – {money(base * hi)} ({pct(lo)} – {pct(hi)})"


def range_table(rec):
    """한 종목 줄 -> 표 행 목록 [{구간, 80% 범위, 50% 범위}], 자료 부족이면 빈 목록."""
    if rec is None or rec.get("status") != "ok":
        return []
    base = float(rec["base_price"])
    rows = []
    for key, label in HORIZON_LABEL.items():
        row = {"기간": label}
        for lv in (80, 50):
            row[f"{lv}% 범위"] = range_cell(base, float(rec[f"{key}_{lv}_lo"]), float(rec[f"{key}_{lv}_hi"]))
        rows.append(row)
    return rows


@st.cache_data(ttl=3600)
def load_calibration():
    raw = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    return {k: ({float(p): v for p, v in q.items()} if q else None) for k, q in raw.items()}


def weekly_closes(bars, today=None):
    """일봉(종가 시각이 인덱스) -> 끝난 주의 마지막 종가. 아직 끝나지 않은 이번 주는 뺀다(표와 같은 주 단위)."""
    close = bars["Close"].dropna()
    if close.empty:
        return close
    idx = close.index.tz_localize(None) if close.index.tz is not None else close.index
    close = pd.Series(close.to_numpy(), index=idx)
    weekly = close.resample("W-FRI").last().dropna()
    now = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz="America/New_York").tz_localize(None)
    # 그 주의 금요일이 아직 안 지났고 마지막 거래일이 그 금요일보다 앞이면 이번 주 값은 미완성이다.
    if len(weekly) and weekly.index[-1] > close.index[-1].normalize() and now.normalize() <= weekly.index[-1]:
        weekly = weekly.iloc[:-1]
    return weekly


def live_record(bars, calibration):
    """표에 없는 종목: 최근 1년 일봉으로 표와 똑같은 계산(build_price_ranges)을 해서 표 한 줄과 같은 모양의 dict. 기록이 짧으면 자료 부족 dict."""
    weekly = weekly_closes(bars)
    last = float(bars["Close"].dropna().iloc[-1])
    asof = bars["Close"].dropna().index[-1].date().isoformat()
    rec = {"status": "자료 부족", "base_price": last, "as_of": asof}
    if len(weekly) < bpr.MIN_LONG + 1:
        return rec
    sigma = bpr.sigma_blend(weekly).iloc[-1]
    if not np.isfinite(sigma):
        return rec
    rec["status"] = "ok"
    for k, h in bpr.HORIZONS.items():
        for lv, (lo, hi) in bpr.range_ratios(float(sigma), h, calibration.get(k)).items():
            rec[f"{k}_{lv}_lo"], rec[f"{k}_{lv}_hi"] = round(lo, 4), round(hi, 4)
    rec["live"] = True
    return rec


def with_latest_price(rec, bars):
    """표의 범위 비율은 그대로 두고, 곱하는 기준 가격만 가장 최근 종가로 바꾼다."""
    if rec is None or rec.get("status") != "ok" or bars is None or bars.empty:
        return rec
    close = bars["Close"].dropna()
    if close.empty or not close.iloc[-1] > 0:
        return rec
    return {**rec, "base_price": float(close.iloc[-1]), "as_of": close.index[-1].date().isoformat(), "latest": True}


def card_text(rec):
    """(안내 한 줄, 표 행 목록). 자료가 없거나 모자라면 안내만."""
    if rec is None:
        return NOT_FOUND, []
    if rec.get("status") != "ok":
        return NO_HISTORY, []
    day = "최근 종가" if rec.get("latest") else "주간 표 기준"
    note = " 이 종목은 주간 표에 없어서 최근 1년 가격으로 같은 방식으로 바로 계산했습니다." if rec.get("live") else ""
    return (f"기준 가격 {money(float(rec['base_price']))} ({day}, 기준일 {rec['as_of']}). 범위 안에 들어올 가능성이 각각 50%, 80%가 되도록 "
            "과거 자료로 맞춘 범위입니다." + note), range_table(rec)


def show_price_ranges(symbol, bars=None):
    """bars: 이번 검색에서 받은 일봉(없으면 None). 있으면 기준 가격을 최근 종가로 쓰고, 표에 없는 종목은 바로 계산한다."""
    try:
        rec = lookup(load_table(), symbol)
    except (OSError, ValueError):
        rec = None
    have_bars = bars is not None and not bars.empty
    if have_bars and (rec is None or rec.get("status") != "ok"):
        try:
            rec = live_record(bars, load_calibration())
        except (OSError, ValueError, KeyError):
            pass
    rec = with_latest_price(rec, bars) if have_bars else rec
    intro, rows = card_text(rec)
    with st.container(border=True, key="eq_price_ranges"):
        st.subheader("앞으로 가격 범위")
        st.markdown(no_strike(intro))
        if rows:
            st.table(pd.DataFrame(rows).set_index("기간"))
        for w in WARNING:
            st.markdown(no_strike("- " + w))
