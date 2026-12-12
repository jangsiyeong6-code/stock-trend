"""전체 종목의 과거 예측 성적 (2022년 이후, 미리 계산해 저장한 파일)."""
import pandas as pd
import streamlit as st

import prediction_scorecard as scorecard


@st.cache_data(show_spinner=False)
def stored():
    return scorecard.load_stored()


st.title("예측 성적")
try:
    sc = stored()
except (OSError, ValueError):
    st.warning("저장된 예측 성적 파일이 없습니다. build_prediction_scorecard.py를 실행해 만드세요.")
    st.stop()

st.markdown(f"{sc['start']}부터 {sc['end']}까지, {sc['n_tickers']:,}개 종목의 {sc['n']:,}건 예측을 "
            "그다음 주 실제 결과(SPY보다 올랐는지)와 맞춰 본 결과입니다.")
left, right = st.columns(2)
left.metric("공식 적중률", f"{sc['formula_rate'] * 100:.1f}%", f"{sc['formula_hits']:,}/{sc['n']:,}건", delta_color="off")
right.metric(f"기준(항상 '{sc['base_pick']}') 적중률", f"{sc['base_rate'] * 100:.1f}%",
             f"{sc['base_hits']:,}/{sc['n']:,}건", delta_color="off")
gap = (sc["formula_rate"] - sc["base_rate"]) * 100
st.markdown("공식이 단순 기준보다 " + (f"{gap:.1f}%p 더 잘 맞혔습니다." if gap > 0.5 else
            f"{-gap:.1f}%p 덜 맞혔습니다." if gap < -0.5 else "거의 차이 없이 맞혔습니다.")
            + " 적중률이 50% 안팎이라, 이 확률로 다음 주 방향을 맞히는 힘은 거의 없습니다.")

st.subheader("확률 구간별 실제 결과")
table = pd.DataFrame(sc["calibration"])
table["예측 평균"] = table["예측 평균"].map(lambda v: "-" if pd.isna(v) else f"{v * 100:.1f}%")
table["실제 이긴 비율"] = table["실제 이긴 비율"].map(lambda v: "-" if pd.isna(v) else f"{v * 100:.1f}%")
st.dataframe(table, hide_index=True)
st.markdown("예측 평균과 실제 이긴 비율이 비슷할수록 확률이 믿을 만합니다. "
            "두 숫자가 많이 다르면 그 구간의 확률은 실제보다 과장된 것입니다.")
