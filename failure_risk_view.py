"""종목 화면의 '상장폐지(실패) 위험 등급' 카드. 계산은 failure_risk_score.py 가 매주 만든 data/failure_risk.csv 를 읽기만 한다."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

import failure_risk_score as frs
from md_text import no_strike

TABLE = Path(frs.OUT)
MODEL = Path(frs.MODEL)
CAUTION = ("통계로 본 경고일 뿐, 이 회사가 실제로 망한다는 예측이 아닙니다. 공매도·공시·재무 같은 공개 자료의 모양이 "
           "과거에 망한 회사들과 얼마나 비슷한지를 본 것이고, 같은 등급이어도 대부분의 회사는 계속 거래됩니다.")
FALLBACK_NOTE = "이 회사는 재무 항목 일부(운전자본·영업이익 등)가 보고서에 없어 비슷한 다른 항목으로 대신 계산했어요. 이런 회사의 과거 비율은 따로 쟀고, 실패한 회사 수가 적어 오차가 커요."
NEG_EQUITY_NOTE = "자사주를 많이 사들여 자기자본이 줄어든 우량 회사도 재무 점수가 낮게 나올 수 있어요."
BAND_STYLE = {"매우 높음": "🔴", "높음": "🟠", "보통": "🟡", "낮음": "🟢"}


@st.cache_data(ttl=3600)
def load_table():
    return pd.read_csv(TABLE, dtype={"symbol": str})


@st.cache_data(ttl=3600)
def load_model():
    return json.loads(MODEL.read_text(encoding="utf-8"))


def lookup(table, symbol):
    """종목 한 줄 -> dict. 표에 없으면 None."""
    r = table[table["symbol"] == symbol]
    return None if r.empty else r.iloc[0].to_dict()


NOT_IN_TABLE = "이 종목은 등급 표에 아직 없어요. 표는 매주 공매도·공시·재무 자료가 갖춰진 종목만 담아서, 최근에 상장했거나 자료가 모자란 종목은 빠집니다."
FOREIGN_WORDS = ("depositary", "ordinary share", "adr", "ads", "ltd", "limited", "plc", "n.v.", "s.a.", "ag")


def not_in_table_reason(security=""):
    """표에 없는 종목의 이유 문장. 거래소 목록의 증권 이름이 외국 회사처럼 보이면 그렇게 알려 준다."""
    words = set(str(security or "").lower().replace(",", " ").split())
    if words & set(FOREIGN_WORDS) or "depositary" in str(security).lower():
        return MISSING_FOREIGN_NOT_IN_TABLE
    return NOT_IN_TABLE


MISSING_FOREIGN_NOT_IN_TABLE = ("이 종목은 외국 회사로 보여요. 외국 회사는 재무 자료 형식이 달라 미국 회사용 점수표로 검증하지 못해서 등급 표에 없어요. "
                                "이 화면의 다른 자료(가격·뉴스)는 그대로 볼 수 있어요.")


def card_text(model, rec, security=""):
    """(제목 줄, 설명 목록, 이유 목록). 자료가 부족하거나 표에 없으면 '자료 부족'."""
    if rec is None:
        return "자료 부족", [not_in_table_reason(security)], []
    if rec.get("status") == "자료 부족":
        why = frs.MISSING_TEXT.get(str(rec.get("missing") or "") if rec else "", "공매도·재무 자료가 모자라서 등급을 낼 수 없어요.")
        return "자료 부족", [why], []
    if rec.get("status") != "ok":
        return rec["status"], ["이미 파산 신청 공시가 있어 등급을 내지 않아요."], []
    band = rec["band"]
    fb = int(rec.get("fallback") or 0) == 1
    lines = [frs.band_sentence(model, band, fallback=fb)]
    if fb:
        lines.append(FALLBACK_NOTE)
    reasons = [x for x in str(rec.get("reasons") or "").split(" | ") if x and x != "nan"] if band != "낮음" else []
    return band, lines, reasons


def show_failure_risk(symbol, security=""):
    try:
        table, model = load_table(), load_model()
    except (OSError, ValueError):
        return
    title, lines, reasons = card_text(model, lookup(table, symbol), security)
    with st.container(border=True, key="eq_failure_risk"):
        st.subheader("상장폐지(실패) 위험 등급")
        st.markdown(no_strike(f"**{BAND_STYLE.get(title, '⚪')} {title}**"))
        for ln in lines:
            st.markdown(no_strike(ln))
        if reasons:
            st.markdown("이렇게 나온 이유 (공개 자료 기준)")
            for r in reasons:
                st.markdown(no_strike(f"- {r}"))
            if any("Altman" in r for r in reasons):
                st.markdown(no_strike(NEG_EQUITY_NOTE))
        st.markdown(no_strike("*" + CAUTION + "*"))
