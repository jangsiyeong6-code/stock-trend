# 데이터 기록

## 새 종목 27개 검색량 (`data/weekly_us_stock_search.csv`)

- 종목: AAPL, MSFT, AMZN, GOOGL, ADBE, CRM, ORCL, IBM, INTC, QCOM, TXN, AVGO, AMAT, LRCX, KLAC, MU, NFLX, DIS, JPM, BAC, V, MA, WMT, COST, HD, CAT, XOM
- 출처: Google Trends
  - 검색어: `<TICKER> stock` (예: `AAPL stock`)
  - 지역: 미국
  - 검색 유형: 웹 검색
  - 기간: 2021-11-21 ~ 2026-11-22 (주간, 주 시작일은 일요일)
- 파일 출처: 친구의 PR #3 (`origin/feature/more-tickers` 가지의 `ata/weekly_us_stock_search.csv`)을 그대로 복사함

## 종목 선택

- 종목은 팀원이 골랐다.
- 선택 기준은 기록되지 않았고, 고를 때 수익률을 봤는지도 확인하지 못했다. (팀원의 PR #3 설명에는 "실행 환경에 Python이 없어 앱 구동과 yfinance 응답 검증은 아직 못 했습니다"라고 적혀 있다.)
- 따라서 종목 선택이 결과와 무관하다고 단정하지 않는다.

## 검증 상태

- 검증 완료 (3종목): AAPL, JPM, XOM
  - 2026-12-06에 Google Trends에서 직접 다시 받아 비교했고, 겹치는 260주가 모두 같았다.
- 아직 직접 대조하지 않음 (24종목): MSFT, AMZN, GOOGL, ADBE, CRM, ORCL, IBM, INTC, QCOM, TXN, AVGO, AMAT, LRCX, KLAC, MU, NFLX, DIS, BAC, V, MA, WMT, COST, HD, CAT

## 분석 기준

- 급증 기준은 기본값을 그대로 쓴다: 직전 8주 평균의 2배 이상, 직전 8주 평균 최소 5, 연속 급증은 첫 주만.
- 새 종목의 급증 후보는 `data/new_spikes.csv`에 저장했다 (검색량만으로 찾음, 수익률 컬럼 없음).

## 실적 발표일 (`data/earnings_dates.csv`, `data/new_spikes_earnings.csv`)

- 출처: yfinance `get_earnings_dates(limit=100)`, 2026-12-06에 30종목 받음. 날짜만 저장하고 EPS 등 숫자는 버렸다.
- 2026-12 이후 날짜는 예정일이라 바뀔 수 있다 (현재 급증 판정에는 쓰이지 않음).
- 30종목 모두 2021-11-21 이전부터 빠진 분기 없이(간격 120일 이하) 받아졌다.
- 판정: 급증한 주(일~토, 미국 동부 시간 날짜) 안에 실적일이 있으면 "예". 없고 앞뒤 실적일 간격이 120일 이하면 "아니오". 못 받았거나 간격이 크면 "알수없음"으로 두고 추측하지 않는다.
- 검증: 원래 3종목 19건에 같은 방법을 적용하니 뉴스 분류 "실적·매출 전망" 14건 중 13건이 "예", 나머지 5건은 모두 "아니오"였다. 불일치 1건은 TSLA 2025-03-09 (그 주에 실적 발표일 없음). 뉴스 분류는 바꾸지 않았다.
- 다시 만들기: `python earnings_flag.py` (새로 받기) 또는 `python earnings_flag.py --cached` (저장된 날짜 사용).
