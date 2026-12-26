"""종목 화면의 '앞으로 가격 범위' 카드. 계산은 build_price_ranges.py 가 매주 만든 data/price_ranges.csv 를 읽기만 한다. 근거: docs/PRICE_RANGES.md"""
from pathlib import Path

import pandas as pd
import streamlit as st

from md_text import no_strike

TABLE = Path(__file__).resolve().parent / "data" / "price_ranges.csv"
HORIZON_LABEL = {"1m": "1개월 뒤", "6m": "6개월 뒤", "1y": "1년 뒤"}
WARNING = [
    "보통 때를 기준으로 한 범위입니다. 시장이 크게 무너지는 때에는 가격이 이 범위 밖으로 나갈 수 있습니다. "
    "실제로 2020년 초 급락 때는 80% 범위에 약 3분의 1만 들어갔습니다.",
    "이 범위는 오를지 내릴지를 알려 주지 않습니다. 위아래로 얼마나 흔들릴 수 있는지만 보여 줍니다.",
    "1년 범위는 시험 기간이 짧아 1개월·6개월 범위보다 덜 검증됐습니다.",
]
NO_HISTORY = "가격 기록이 짧아서(약 40주 미만) 범위를 만들 수 없어요."
NOT_FOUND = "이 종목은 가격 범위 자료가 없어요."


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


def card_text(rec):
    """(안내 한 줄, 표 행 목록). 자료가 없거나 모자라면 안내만."""
    if rec is None:
        return NOT_FOUND, []
    if rec.get("status") != "ok":
        return NO_HISTORY, []
    return (f"기준 가격 {money(float(rec['base_price']))} (기준일 {rec['as_of']}). 범위 안에 들어올 가능성이 각각 50%, 80%가 되도록 "
            "과거 자료로 맞춘 범위입니다."), range_table(rec)


def show_price_ranges(symbol):
    try:
        rec = lookup(load_table(), symbol)
    except (OSError, ValueError):
        return
    intro, rows = card_text(rec)
    with st.container(border=True, key="eq_price_ranges"):
        st.subheader("앞으로 가격 범위")
        st.markdown(no_strike(intro))
        if rows:
            st.table(pd.DataFrame(rows).set_index("기간"))
        for w in WARNING:
            st.markdown(no_strike("- " + w))
