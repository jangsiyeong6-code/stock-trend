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

## v3 새 종목 68개 (`data/weekly_us_stock_search_v3.csv`, `data/ticker_groups_v3.csv`)

### 종목 선정 규칙

- 그룹은 S&P 500(대형) / S&P 400(중형) / S&P 600(소형) 편입 기준이다.
- 기존 종목은 제외했다. 알파벳순으로 정렬한 뒤 25개를 균등 간격으로 골랐고, 티커가 2글자 이하인 종목은 다음 예비 종목으로 교체했다.
- 검색량 평균이 5 미만인 종목은 미리 정한 예비 순서대로 교체했다.
- 탈락 종목 (원래 표본에서 탈락): IEX, ALSN, ESNT, JEF, QLYS, RRX, AAMI, AGNT, BFAM, CALY, FUL, KMPR, NABL, RHP, STAA
- 예비 종목 중 이것도 탈락해서 제외한 종목: FHI, MIDD, INVX, MBGL, OMCL, SXI, VYX
- 최종 종목 수: 대형 25, 중형 23, 소형 20 (합계 68)

### 데이터

- 구글 트렌드 주간 검색량 (일~토)
- 검색어 `<티커> stock`, 지역 미국, 웹 검색, 기간 최근 5년
- 종목별로 따로 0~100 정규화
- 2026-12-07 다운로드
- 파일 기간은 2021-12-05 ~ 2026-12-06 (262주)이다. 마지막 주(2026-12-06 시작)는 아직 끝나지 않아, 기존 `load_trends`와 똑같이 급증 계산에서 뺐다.

### 한계

- (a) 편입 기준이 현재 시점이라, 지금 잘나가는 종목이 섞였을 수 있다 (생존 편향).
- (b) EYE, COCO, TRIP, SEI처럼 일반 단어와 같은 티커는 관련 없는 검색이 섞일 수 있다.
- (c) 종목별로 정규화했기 때문에 종목 간 검색량 크기는 비교할 수 없다.
- (d) 뉴스 분류는 수익률을 보지 않고 먼저 했다.

### 처리 기록

- 급증 주: `analysis.detect_spikes` + 기본 기준(8주, 2배, 기준선 5, 연속이면 첫 주만)을 그대로 썼다 → `data/new_spikes_v3.csv`
- 실적 표시: `earnings_flag.py`의 판정 함수를 그대로 썼다. 실적일은 yfinance로 2026-12-07에 받아 `data/earnings_dates_v3.csv`에 저장했다 → `data/new_spikes_v3_earnings.csv`
- 실적일이 비거나 간격이 큰 종목·기간 (해당 급증 주는 "알수없음"): AMCR, GLPI, DXC, SEI, AIR, ROIV (간격 120일 초과), COCO (2022-03-10 이전 없음)
- 수익률은 계산하지 않았다 (주가를 받지 않음).
- 다시 만들기: `python spikes_v3.py` (실적일 새로 받기) 또는 `python spikes_v3.py --cached`
