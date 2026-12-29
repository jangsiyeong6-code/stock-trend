"""종목 화면의 '재무제표' 카드. 계산은 collect_financials.py 가 매주 만든 data/financials_summary.csv.gz · financials_status.csv.gz 를 읽기만 한다 (네트워크 없음, AI 없음).
근거·한계: docs/FINANCIALS.md"""
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from md_text import no_strike

DATA = Path(__file__).resolve().parent / "data"
SUMMARY = DATA / "financials_summary.csv.gz"
STATUS = DATA / "financials_status.csv.gz"

SOURCE = "SEC 공시(10-K·10-Q 등 XBRL 재무 자료)"
FP_KO = {"Q1": "1분기", "Q2": "2분기", "Q3": "3분기", "Q4": "4분기", "FY": "연간"}
ROWS = [("revenue", "매출"), ("operating_income", "영업이익"), ("net_income", "순이익"), ("eps_diluted", "주당순이익(EPS, 희석)"),
        ("fcf", "잉여현금흐름"), ("debt", "부채(이자 내는 빚)"), ("cash", "현금")]
MONEY = {"revenue", "operating_income", "net_income", "fcf", "debt", "cash"}
RATIOS = [("gross_margin", "매출총이익률", "pct"), ("op_margin", "영업이익률", "pct"), ("net_margin", "순이익률", "pct"),
          ("rev_yoy", "매출 성장률(1년 전 대비)", "pct"), ("ni_yoy", "순이익 성장률(1년 전 대비)", "pct"),
          ("debt_to_equity", "부채비율(빚 ÷ 자기자본)", "x"), ("current_ratio", "유동비율", "x"), ("roe", "ROE(자기자본이익률)", "pct"),
          ("pe", "PER(공시일 주가 ÷ 최근 4분기 EPS)", "x"), ("ps", "PSR(공시일 시가총액 ÷ 최근 4분기 매출)", "x")]
REASONS = {
    "no_cik": "이 종목은 SEC 회사 번호(CIK)와 연결되지 않았어요. 워런트·권리·단위 같은 파생 증권이거나 목록에 아직 없는 종목일 수 있어요.",
    "no_xbrl": "SEC에 재무제표 자료(XBRL)를 낸 기록이 없어요. 최근에 상장했거나, 재무제표를 낼 의무가 없는 증권일 수 있어요.",
    "stale": "마지막으로 낸 재무제표가 2년도 더 지났어요. 보고서를 늦게 내고 있거나 더 내지 않는 회사예요.",
    "missing": "이 종목의 재무 요약이 아직 없어요. 최근에 상장했거나 재무제표가 아직 수집되지 않았을 수 있어요(매주 갱신).",
    "etf": "ETF·펀드는 회사가 아니라서 재무제표(매출·순이익)가 없어요.",
}
NOTE_FOREIGN = "외국 회사라서 연간 보고서(20-F·40-F)만 있는 경우가 많고, 금액은 원래 통화(달러가 아닐 수 있음)로 표시해요. 보고 기준(IFRS)이 달라 미국 회사와 직접 비교하면 안 돼요."
NOTE_ANNUAL_ONLY = "분기 보고서가 없어서 연간 값만 보여 줘요."
NOTE_DERIVED = "4분기와 일부 분기 현금흐름은 보고서에 없어서 '연간(또는 누적) 값에서 앞 분기를 뺀 값'으로 계산했어요."
NOTE_NONUSD = "금액이 달러가 아니라서 PER·PSR(달러 주가가 필요)은 계산하지 않았어요."
NOTE_PIT = "각 값은 회사가 그 보고서를 공시한 날 알려진 값 기준이에요(나중에 정정된 값은 새 공시일로 따로 보관). 아래 숫자는 가장 최근 공시 기준이에요."


# ---------------------------------------------------------------- 불러오기
@st.cache_data(ttl=3600)
def load_summary():
    return pd.read_csv(SUMMARY, dtype={"cik": "int64"})


@st.cache_data(ttl=3600)
def load_status():
    return pd.read_csv(STATUS, dtype={"ticker": str})


def lookup_status(status, symbol):
    """표시 심볼(BRK.B)·야후 형식(BRK-B) 모두 찾는다. 없으면 None."""
    s = str(symbol or "").upper()
    for key in dict.fromkeys([s, s.replace(".", "-")]):
        r = status[status["ticker"] == key]
        if not r.empty:
            return r.iloc[0].to_dict()
    return None


# ---------------------------------------------------------------- 글자 만들기 (순수 함수, 시험 대상)
def currency_name(code):
    return "달러" if code in (None, "", "USD") or pd.isna(code) else str(code)


def scale_unit(max_abs):
    """가장 큰 값(통화 단위) -> (나누는 수, 단위 이름). 조·억·만 중 읽기 쉬운 것."""
    for div, name in ((1e12, "조"), (1e8, "억"), (1e4, "만")):
        if max_abs >= div:
            return div, name
    return 1.0, ""


def money_text(thousands, code="USD"):
    """요약 파일의 금액(천 단위) -> '4,788억 달러' 같은 글자. 비어 있으면 '–'."""
    if thousands is None or pd.isna(thousands):
        return "–"
    v = float(thousands) * 1000
    div, name = scale_unit(abs(v))
    num = abs(v) / div
    body = f"{num:,.1f}" if name and num < 100 else f"{num:,.0f}"
    return f"{'−' if v < 0 else ''}{body}{name} {currency_name(code)}"


def eps_text(v):
    if v is None or pd.isna(v):
        return "–"
    return f"{v:,.2f}".replace("-", "−")


def pct_text(v):
    if v is None or pd.isna(v):
        return "–"
    return f"{v * 100:+.1f}%".replace("-", "−") if abs(v) < 1e6 else "–"


def pct_plain(v):
    return "–" if v is None or pd.isna(v) else f"{v * 100:.1f}%".replace("-", "−")


def x_text(v):
    return "–" if v is None or pd.isna(v) else f"{v:.2f}배" if abs(v) < 10 else f"{v:.1f}배"


def period_label(row):
    fp = FP_KO.get(str(row.get("fp")), "")
    end = str(row["period_end"])[:7]
    return f"{end} ({'연간' if row['ptype'] == 'Y' else fp})" if fp or row["ptype"] == "Y" else end


def split_rows(rows):
    """한 회사의 요약 줄 -> (연간 표, 분기 표), 각각 오래된 기간부터."""
    y = rows[rows["ptype"] == "Y"].sort_values("period_end")
    q = rows[rows["ptype"] == "Q"].sort_values("period_end")
    return y, q


def table_frame(rows):
    """기간이 열, 항목이 행인 표시용 표 (글자). 열 이름은 기간 라벨."""
    if rows.empty:
        return pd.DataFrame()
    cols = {}
    for _, r in rows.iterrows():
        col = []
        for key, _label in ROWS:
            v = r.get(key)
            col.append(eps_text(v) if key == "eps_diluted" else money_text(v, r.get("currency")))
        cols[period_label(r)] = col
    return pd.DataFrame(cols, index=[label for _, label in ROWS])


def ratio_frame(y, q):
    """비율 표: 최근 연간·최근 분기."""
    out = {}
    for name, rows in (("최근 연간", y), ("최근 분기", q)):
        if rows.empty:
            continue
        r = rows.iloc[-1]
        col = []
        for key, _label, kind in RATIOS:
            v = r.get(key)
            col.append(x_text(v) if kind == "x" else pct_text(v) if key.endswith("yoy") else pct_plain(v))
        out[f"{name} ({str(r['period_end'])[:7]})"] = col
    return pd.DataFrame(out, index=[label for _, label, _ in RATIOS])


def chart_data(rows):
    """막대 그래프용 긴 표: 기간 라벨, 항목(매출·순이익), 값(조·억·만 단위로 나눈 값)과 단위 이름."""
    if rows.empty:
        return pd.DataFrame(columns=["기간", "항목", "값"]), ""
    cur = rows.iloc[-1].get("currency")
    top = max(abs(rows["revenue"].dropna()).max() if rows["revenue"].notna().any() else 0,
              abs(rows["net_income"].dropna()).max() if rows["net_income"].notna().any() else 0) * 1000
    div, name = scale_unit(top)
    recs = []
    for _, r in rows.iterrows():
        for key, label in (("revenue", "매출"), ("net_income", "순이익")):
            v = r.get(key)
            if pd.notna(v):
                recs.append({"기간": str(r["period_end"])[:7], "항목": label, "값": float(v) * 1000 / div})
    return pd.DataFrame(recs), f"{name} {currency_name(cur)}".strip()


def asof_text(rows):
    """가장 최근 공시일·서식."""
    if rows.empty:
        return ""
    r = rows.sort_values("filed").iloc[-1]
    return f"{r['filed']} 공시({r['form']}) 기준"


def reason_for(rec):
    if rec is None:
        return REASONS["missing"]
    return REASONS.get(rec.get("status"), REASONS["missing"])


def notes_for(rows, status):
    out = []
    if status in ("foreign",) or (not rows.empty and (rows["taxonomy"] == "ifrs-full").any()):
        out.append(NOTE_FOREIGN)
    y, q = split_rows(rows)
    if q.empty and not y.empty:
        out.append(NOTE_ANNUAL_ONLY)
    if not rows.empty and (rows["derived"] == 1).any():
        out.append(NOTE_DERIVED)
    if not rows.empty and (rows["currency"].fillna("USD") != "USD").any():
        out.append(NOTE_NONUSD)
    return out


# ---------------------------------------------------------------- 화면
def bar_chart(data, unit):
    base = alt.Chart(data).mark_bar().encode(
        x=alt.X("기간:N", sort=None, title=None),
        xOffset="항목:N",
        y=alt.Y("값:Q", title=f"단위: {unit}" if unit.strip() else None),
        color=alt.Color("항목:N", scale=alt.Scale(domain=["매출", "순이익"], range=["#4C78A8", "#F58518"]), legend=alt.Legend(orient="bottom", title=None)),
        tooltip=["기간", "항목", alt.Tooltip("값:Q", format=",.1f")])
    return base.properties(height=240)


def note(text):
    """작은 안내 글(기울임). 다른 카드처럼 마크다운으로 쓴다."""
    st.markdown(no_strike("*" + text + "*"))


def show_block(rows, title):
    if rows.empty:
        st.markdown(f"**{title}**: 이 기간의 자료가 없어요.")
        return
    st.markdown(f"**{title}**")
    st.dataframe(table_frame(rows), width="stretch")
    data, unit = chart_data(rows)
    if len(data):
        st.altair_chart(bar_chart(data, unit), width="stretch")


def show_financials(symbol, security="", etf=False):
    if etf:
        return
    try:
        status_t, summary = load_status(), load_summary()
    except (OSError, ValueError):
        return
    rec = lookup_status(status_t, symbol)
    with st.container(border=True, key="eq_financials"):
        st.subheader("재무제표 (최근 5년·8분기)")
        if rec is None or pd.isna(rec.get("cik")) or rec.get("status") in ("no_cik", "no_xbrl"):
            st.info(reason_for(rec))
            return
        rows = summary[summary["cik"] == int(rec["cik"])]
        if rows.empty:
            st.info(reason_for(rec))
            return
        y, q = split_rows(rows)
        note(f"출처: {SOURCE}. {asof_text(rows)}.")
        if rec.get("status") == "stale":
            st.warning(REASONS["stale"])
        tab_y, tab_q = st.tabs(["연간 (최근 5년)", "분기 (최근 8개)"])
        with tab_y:
            show_block(y, "연간")
        with tab_q:
            show_block(q, "분기")
        ratios = ratio_frame(y, q)
        if not ratios.empty:
            st.markdown("**주요 비율**")
            st.dataframe(ratios, width="stretch")
        for n in notes_for(rows, rec.get("status")):
            note(n)
        note(NOTE_PIT + " 애널리스트 예상치·어닝 서프라이즈는 유료 자료라 수집하지 않아요.")
