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
