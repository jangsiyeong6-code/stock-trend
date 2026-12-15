"""'크게 떨어질 확률'의 과거 기록 (2022년 이후 전체 종목, 미리 계산해 저장한 파일)."""
import pandas as pd
import streamlit as st

import drop_model


@st.cache_data(show_spinner=False)
def stored():
    return drop_model.load_scorecard()


st.title("예측 성적")
try:
    card = stored()
except (OSError, ValueError):
    st.warning("저장된 예측 기록 파일이 없습니다. build_drop_model.py를 실행해 만드세요.")
    st.stop()

first = card["targets"]["1"]
st.markdown(f"앱의 '크게 떨어질 확률'을 {card['start']}부터 {first['끝']}까지 {first['종목 수']:,}개 종목에 대해 "
            "그 시점까지 끝난 결과만으로 맞춘 모델로 다시 계산해, 실제로 떨어진 비율과 맞춰 본 기록입니다.")
st.markdown(drop_model.ACCURACY_LINE)

for h in drop_model.HORIZONS:
    t = card["targets"][str(h)]
    st.subheader(f"{drop_model.LABELS[h]} 떨어질 확률")
    left, right, third = st.columns(3)
    left.metric("예측 평균", drop_model.percent(t["예측 평균"]), f"{t['건수']:,}건", delta_color="off")
    right.metric("실제로 떨어진 비율", drop_model.percent(t["실제 비율"]), delta_color="off")
    third.metric("평균 어긋남(ECE)", f"{t['ECE'] * 100:.1f}%p", delta_color="off")
    st.markdown("**앱이 이 확률이라고 했을 때 실제로 떨어진 비율**")
    st.dataframe(drop_model.record_table(t), hide_index=True)
    years = pd.DataFrame([{"연도": y["연도"], "예측 평균": drop_model.percent(y["예측 평균"]),
                           "실제 비율": drop_model.percent(y["실제 비율"]),
                           "차이(%p)": f"{(y['예측 평균'] - y['실제 비율']) * 100:+.1f}", "건수": f"{y['건수']:,}"} for y in t["연도별"]])
    with st.expander("연도별"):
        st.dataframe(years, hide_index=True)
st.markdown("예측 평균과 실제 비율이 비슷할수록 확률이 믿을 만합니다. 6개월 확률은 어긋남이 커서 앱에서 구간으로만 보여줍니다.")
