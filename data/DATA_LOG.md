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

## v4 새 종목 (`data/weekly_us_stock_search_v4.csv`, `data/ticker_groups_v4.csv`)

- 함께 저장한 파일: `data/downloaded_tickers.csv` (받은 종목 전체와 사용/제외 상태, v3 포함), `docs/SAMPLE_AND_CRITERIA.md` (종목 목록과 뉴스 분류 기준). 모두 다운로드 원본을 그대로 복사했다.

### 선정 규칙

- S&P 500(대형) / S&P 400(중형) / S&P 600(소형)의 현재 편입 목록 기준이다.
- 알파벳순으로 정렬한 뒤 균등 간격으로 골랐다. 기존 종목과 v3 종목은 제외했다.
- 구글 트렌드 5년 주간 평균이 5 미만이면 미리 정한 예비 순서대로 교체했다.
- 검색량 낮아 제외한 14종목: AXTA, CRBG, EHC, ECPG, HTH, NPK, REYN, SKYW, TRNO, WABC, CHH, ALG, GRBK, IOSP
- 데이터: 구글 트렌드 주간(일~토), 검색어 `<티커> stock`, 미국, 웹 검색, 최근 5년, 종목별 0~100 정규화. 파일 기간은 2021-12-05 ~ 2026-12-06이다. 마지막 미완성 주(2026-12-06 시작)는 급증 계산에서 뺐다.

### 기존 종목과 겹친 TXN 제외

- 원본 v4 파일은 41종목(대형 15)이고, 그 안에 **TXN**이 들어 있다. TXN은 저장소의 기존 30종목 중 하나다 (PR #5에서 추가).
- `docs/SAMPLE_AND_CRITERIA.md`의 "기존 종목" 목록에는 TXN과 AMAT이 빠져 있고, 저장소에 없는 META가 들어 있다. 그래서 기존 종목 제외 규칙에 어긋나게 뽑힌 것으로 보인다.
- 원본 파일은 그대로 두고, 급증 계산에서만 TXN을 뺐다. 예비 종목으로 교체하지는 않았다 (예비 순서 목록이 없음).
- 확인 결과 v3 68종목과 기존 종목, v4와 v3 사이에는 겹치는 종목이 없다. AMAT은 v3·v4 어디에도 없다.
- 저장소의 기존 30종목: AMD NVDA TSLA AAPL MSFT AMZN GOOGL ADBE CRM ORCL IBM INTC QCOM TXN AVGO AMAT LRCX KLAC MU NFLX DIS JPM BAC V MA WMT COST HD CAT XOM

### 최종 종목 수와 급증 주 개수 (TXN 제외 후)

- 종목 수: 대형 14, 중형 14, 소형 12 (합계 40)
- 급증 주 (규칙은 v3와 같음: 8주, 2배, 기준선 5, 연속이면 첫 주만):

| 그룹 | 실적 주 | 비실적 주 | 알수없음 | 합계 |
|---|---|---|---|---|
| 대형 | 83 | 77 | 0 | 160 |
| 중형 | 65 | 113 | 3 | 181 |
| 소형 | 17 | 61 | 13 | 91 |
| 합계 | 165 | 251 | 16 | 432 |

- "알수없음" 16건은 yfinance 실적일이 비어 있거나 늦게 시작하는 종목의 급증 주다: MFP 9건 (2026-11-17 이전 없음), KRMN 4건 (2025-05 이전 없음, 간격 큼), NXT 3건 (2023-05 이전 없음). 추측하지 않고 그대로 두었다. 그 밖에 BMRN은 2022-10-26 ~ 2023-02-27 간격이 크지만, 그 기간에 걸린 급증 주는 없었다.
- 실적일 원본은 `data/earnings_dates_v4.csv` (yfinance, 2026-12-07에 받음)이다. 수익률은 계산하지 않았다 (주가를 받지 않음).
- 다시 만들기: `python spikes_v4.py` 또는 `python spikes_v4.py --cached`

### 한계

- 현재 시점 편입 기준이라, 지금 잘나가는 종목이 섞였을 수 있다.
- 일반 단어와 같은 티커는 관련 없는 검색이 섞일 수 있다 (예: CAKE, CHEF, ADAM, PJT).
- 종목별로 정규화했기 때문에 종목 간 검색량 크기는 비교할 수 없다.

## v3·v4 뉴스 분류 (`data/news_classification_v3_v4.csv`)

- 원본: 다운로드한 `news_classification_v3_v4_merged.csv`를 그대로 복사했다. 밤사이 작업 요약은 `docs/NIGHT_SUMMARY.md`에 있다.
- 행 수: 977행 (v3 545행 = 비실적·알수없음 급증 주 전부, v4 432행 = 급증 주 전부)
- 분류 방식: 수익률은 보지 않고, 급증한 주(일~토)와 그 직전의 뉴스만으로 분류했다. 기준은 `docs/SAMPLE_AND_CRITERIA.md`에 있다.
- 열: 종목, 급증한 주(일요일 시작), 분류, 뉴스 성격/요약, 출처(날짜), 링크, 확신도, 차수(v3/v4), 그룹(대형/중형/소형), 검색상태
- "미확인"의 뜻: 그 주 날짜에 맞는 뉴스를 찾지 못했다는 뜻이고, "뉴스가 없었다"는 뜻이 아니다. 검색상태 "검색했으나 없음"은 검색은 했지만 날짜가 맞는 뉴스를 못 찾은 것이다.
  - 미확인 515행 중 479행은 검색상태가 "검색했으나 없음"이다. 나머지 36행(모두 v3)은 검색상태가 비어 있지만, 요약을 보면 대부분 검색은 했으나 그 주 뉴스를 못 찾은 경우다. 원본은 고치지 않았다.
- v4는 실적 주 표시를 나중에 받아서, 실적 주도 같이 분류했다. 실적주여부는 분류가 끝난 뒤에 붙였다. v4 실적 주 165건 중 163건이 "실적·매출 전망", 2건이 "미확인"이다.
- 실적주여부 붙이기: (차수, 종목, 급증한 주) 기준으로 `new_spikes_v3_earnings.csv` / `new_spikes_v4_earnings.csv`에서 붙였고, 977행 모두 붙었다 → `data/news_classification_v3_v4_with_earnings.csv` (`attach_earnings_v3_v4.py`). v4 TXN은 원래 없다.
- MFP: 2026년 상장 종목이라, 그 이전 급증은 다른 뜻의 "MFP" 검색일 가능성이 크다 (NIGHT_SUMMARY 참고).

## 분기 실적 결과와 발표 후 주가 반응 (`data/earnings_results.csv`)

- 대상: `data/ticker_profiles.csv` 174종목 + 기존 30종목 합집합 175종목 (과거 유사 사례 화면이 쓰는 종목 전부). 실패 종목 0개 (`data/earnings_results_failed.csv`는 헤더만 있음).
- 출처: yfinance `get_earnings_dates(limit=100)` (2026-12-09 받음) + yfinance 일봉(수정주가). 기간은 유사 사례 화면의 주가 기간(10년)과 같게 2016-12-09 이후 발표만 남겼다.
- 행 수: 6,730행 (발표 완료 6,545 + 예정 172 + 과거 중 EPS 없음 13). 종목당 보통 41개 분기. 발표 완료 중 반응 계산을 못 한 것은 26건 (주가 기간 밖 또는 상장 직후), 발표 시각을 모르는 것(미상) 3건.
- 열: symbol, report_date(미 동부 날짜), report_time(미 동부), timing(장전 <9:30 / 장중 / 장후 ≥16:00 / 미상=00:00), eps_estimate, eps_actual, surprise_pct(yfinance 값), reaction_date, gap_pct(반응일 시가/전일 종가-1, %), close_pct(반응일 종가/전일 종가-1, %), volume_ratio(반응일 거래량 / 직전 20거래일 평균).
- 반응일: 장후 발표는 다음 거래일, 장전·장중 발표는 같은 날. 예정(미발표) 행은 EPS 예상치만 있고 반응 열은 비어 있다. 예정일은 바뀔 수 있다.
- 검증: GOOG 2026-10-28 장후, EPS 2.67 vs 예상 2.98 (-10.53%), 2026-10-29 종가 -12.29%, 시가 갭 -11.82% (`tests/test_earnings_results.py`가 -12.3%를 확인).
- 앱에서의 사용: 과거 유사 사례 표의 "실적" 열 (그 주에 실적 발표가 있던 사례), 상황 요약의 "실적" 항목(최근 실적 + 다음 예정일), 이번 주에 실적이 있으면 실적 주 사례만의 상승/하락 비율. 검색한 종목은 실적을 yfinance에서 바로 다시 받고(실패하면 이 파일을 사용), 비교 종목은 이 파일을 쓴다.
- 한계: 발표 시각은 yfinance 값이라 틀릴 수 있다. 실적 시각이 장중이면 반응일의 시가 갭은 실적 반응이 아닐 수 있다. 현재 편입 종목만 있어 생존 편향이 있다.
- 다시 만들기: `python earnings_results.py` (없는 종목만 받고 이어서 진행), `--refresh` (전체 다시 받기), `--tickers GOOG,AAPL`.

## S&P Composite 1500로 비교 종목 확대 (`data/sp1500_members.csv`, `data/ticker_profiles.csv`, `data/weekly_prices.csv.gz`)

- 목적: 과거 유사 사례의 비교 종목(소형/중형/대형 × 업종)을 174개에서 S&P Composite 1500 전체로 넓힌다. 검색량(구글 트렌드) 자료는 새 종목에 받지 않았고 급증 자료는 그대로다.
- 편입 목록 `data/sp1500_members.csv` (symbol, index, name, as_of): 위키백과 "List of S&P 500/400/600 companies"의 구성 종목 표, 2026-12-09에 받음. S&P 500 503, S&P 400 400, S&P 600 598, 합계 1,501종목 (중복 없음). `python sp1500.py`로 다시 만든다. 현재 시점 편입 기준이라 과거에 편입·편출된 종목은 반영되지 않는다 (생존 편향).
- 종목 정보 `data/ticker_profiles.csv`: 기존 열(symbol, sector, industry, market_cap, as_of)에 `index`(편입 지수) 열을 추가했다. 1,500행 (S&P 500 503 / 400 400 / 600 597). yfinance `info`로 2026-12-09에 받음. 기존 174종목은 1개(VAL, 편입 목록에 없음)를 빼고 모두 1,500에 들어 있다. 시가총액이 없어 제외한 종목: CWEN.A (`data/ticker_profiles_failed.csv`). 다시 만들기: `python build_ticker_profiles.py` (없는 종목만 이어서 받음, 재시도·백오프, 200개마다 저장) 또는 `--refresh`.
- 주봉 `data/weekly_prices.csv.gz` (symbol, session, open, close, volume): 종목·완료된 주(일~토)당 1행. session = 그 주 마지막 거래일, open = 첫 거래일 시가, close = 마지막 거래일 종가, volume = 합계. 수정주가(받은 날 기준), 10년(2016-12-09 ~ 2026-12-04), 1,490종목 733,662행, 10.1 MB (일봉이면 약 10배). 앱의 유사 사례 계산은 주간 수치만 쓰고(주 시작 시가·마지막 종가·거래량 합) 같은 주 마지막 거래일 종가로 다음 주·1개월 수익률을 재므로 일봉과 같은 값이 나온다 (AAPL로 일봉과 비교: 주간 수익률 차이 < 1e-5, 거래량 비율 차이 0). 이후 주식분할이 있으면 옛 행이 어긋나므로 주기적으로 `python build_weekly_prices.py --refresh`가 필요하다. 이어받기는 `python build_weekly_prices.py`.
- 주봉이 없는 종목: 상장폐지·인수로 가격이 없는 11종목 (ACA, BLFS, DV, HLX, HZO, INDV, LXP, PCRX, QRVO, RAMP, VAL) → `data/weekly_prices_failed.csv`. 앱은 주봉이 없는 비교 종목만 예전처럼 실시간으로 받는다. 검색한 종목 자신은 항상 실시간 일봉을 쓴다.
- 실적 `data/earnings_results.csv`: 위 1,501종목으로 확대 (56,503행, 발표 완료 54,851행, 반응 계산된 것 54,637행, 4.0 MB). 실패 0종목. 상장 직후 등으로 8행 미만인 종목 32개.
- 앱 변화: 비교 종목은 주봉 파일에서 읽는다 (같은 업종·같은 규모 종목 수 우선, 한 번에 최대 40종목). 종목 소개 줄에 편입 지수를 표시한다.
- 추가된 자료 크기 (Part A 대비): 주봉 10.1 MB + 실적 +3.5 MB + 종목정보/편입목록 ~0.2 MB ≈ 14 MB.
- 표본 크기 (2026-12-09 조회, 상승/하락 기준율 계산에 쓰인 사례 수): GOOG(대형) 251건 → 1,684건 (같은 업종·규모 192 → 1,025, 같은 업종·다른 규모 0 → 600). 소형주 예시 ADEA(소형·기술, 그 주 +4.2%) 2,416건 → 2,168건이지만 같은 업종·같은 규모 사례는 121 → 1,445건으로 늘고 다른 규모 비중이 줄었다 (비교 종목 한도 40개 안에서 같은 규모를 우선하기 때문).

## 한글 종목명 검색 (`data/korean_names.csv`)

- 홈 검색창에 한글을 넣으면 `korean_names.py`가 이 표에서 종목을 찾고, 미국 거래소 목록(Nasdaq Trader)과 맞춰 조회한다. 열: `symbol, korean_name, english_name, aliases`.
- 별칭(`aliases`)은 `|`로 구분한다 (예: `메타 플랫폼스` 행의 별칭 `메타|페이스북|페북`). 공백·대소문자·특수문자는 무시하고 비교하므로 `마이크로 소프트`와 `마이크로소프트`를 따로 적을 필요가 없다.
- 순위: 이름/별칭이 정확히 같으면 그것만, 없으면 앞부분이 같은 것, 없으면 포함하는 것 순서다 (2글자 이상일 때만 부분 일치). 같은 단계에서는 표의 위쪽 행이 먼저이므로 인기 종목을 위에 둔다. 여러 개가 나오면 화면에서 고르게 한다 (최대 10개).
- 종목을 추가하려면 한 줄만 덧붙이면 된다. `ticker_profiles.csv`나 다른 유니버스 파일에 없는 종목도 상관없다 (S&P 1500 확장 때 새로 들어온 종목도 같은 방식으로 추가). `symbol`은 중복하지 않는다 (먼저 나온 행만 쓴다).
- `english_name`은 ETF처럼 주식 상장 목록에 없는 종목을 표시할 때와 거래소 목록 조회가 실패했을 때 쓴다. ETF는 이름에 `ETF`/`Trust`/`Fund`/`Shares` 같은 단어가 있어야 ETF로 취급한다.
- 현재 행 수는 `python -c "import korean_names as k; print(len(k.load_names()))"`로 확인한다. 테스트 `tests/test_korean_names.py`가 `ticker_profiles.csv`의 모든 종목이 표에 있는지 확인하므로, 유니버스를 늘린 뒤 이 테스트가 실패하면 빠진 종목의 한글명을 추가한다.
- 2026-12-09 S&P 1500 확장분(PR #41) 1,217개 종목의 한글명을 추가했다. 외부 사이트에서 가져오지 않고, `sp1500_members.csv`의 영문 회사명을 기준으로 표준 외래어 표기(Inc./Corp./Holdings 등은 생략)로 직접 작성했다. 증권사·포털에서 흔히 쓰는 줄임말은 별칭에 넣었다. 기존 행은 바꾸지 않았고, 구글(GOOG/GOOGL)·퀀텀컴퓨팅(QBTS/QUBT)처럼 실제 같은 회사 쌍이 아닌 한 이름이 겹치지 않게 했다. 증권사 표기와 다른 이름은 별칭을 덧붙여 보완한다.
- 2026-12-09 S&P 1500 밖의 미국 상장 보통주 1,620개와 ETF/ETN 62개의 한글명을 추가했다(PR #42와 같은 규칙). 대상은 Nasdaq Trader 목록(`equity_search` 기준)에서 `sp1500_members.csv`에 없고 시가총액이 약 3억 달러 이상인 보통주(시가총액은 Nasdaq 스크리너 한 번 호출로 받음)와, 한국 투자자가 많이 보유하는 종목(`trends_targets.csv`의 extra 중 빠진 것)이다. 폐쇄형 펀드·우선주는 제외했다. 기존 행은 바꾸지 않았고, 이름이 겹치는 별칭은 뺐다(BBD/BBDO 같은 실제 같은 회사 쌍만 이름이 같다).
- `data/korean_listed.csv`: 한국 거래소 상장 종목(삼성전자, 카카오 등)과 별칭·종목코드 목록이다. 미국 종목에 없는 한글 입력이 여기에 걸리면 "미국 주식만 지원" 안내를 보여준다. 같은 형식(`korean_name, aliases`)으로 추가한다.

## 구글 트렌드 추가 수집 (완료, v5로 합침)

- 대상: `data/trends_targets.csv` — S&P 1500 중 기존 `weekly_us_stock_search*.csv`에 없는 종목 + S&P 1500 밖의 인기 미국 종목(IONQ, RKLB, SOFI, HOOD, MSTR, COIN 등). 1,437개 (S&P 1500 1,367 + 기타 70).
- 방식: `collect_trends.py`가 구글 트렌드 웹 API를 직접 호출한다. 검색어 `<TICKER> stock`, 지역 미국, 웹 검색, 최근 5년(`today 5-y`), 주간(일~토), 종목별 0~100 정규화, 한 번에 한 종목.
- 속도: 요청 사이 45~90초 무작위 대기, 429/차단 시 5분부터 최대 1시간까지 2배씩 늘려 기다림. 병렬 없음.
- 저장: 종목별 파일 `refresh-data/trends_staging/<TICKER>.csv` (git 제외), 진행 상황 `status.json`, 기록 `collector.log`. 중단 후 다시 실행하면 이미 받은 종목은 건너뛴다.
- 5년 평균 < 5인 종목은 로그에 "검색량 낮음"으로 표시하고 나중에 제외한다 (원본 파일은 보관).
- 기존 데이터와 비교 (같은 날 받은 v4의 HIMS·CDNS): 형식·척도(0~100, 262주, 같은 주 시작일)는 같다. 값은 완전히 같지는 않다 — HIMS 72.5% 일치(최대 차 4), CDNS 15.6% 일치(최대 차 17, 상관 0.98, 평균 24.9 vs 24.4). 구글 트렌드가 요청마다 표본을 달리 뽑는 것으로 보이며, 브라우저 내보내기와 달리 정확히 재현되지는 않는다. 종목 간 규모 비교는 원래도 불가능하다.
- 수집이 끝나면 합쳐서 새 데이터 파일로 추가하고 이 기록을 갱신한다.

### 묶음 수집 방식으로 전환 (2026-12-09)

- `collect_trends.py --batched`: 새 종목 4개 + 기준 종목(ARW, 이미 단일 수집함) 1개를 한 번에 요청해 사전 선별하고, 남은 종목은 비슷한 검색량끼리 최대 5개씩 묶어 다시 받는다. 각 종목은 자기 최댓값 기준으로 0~100 다시 맞춘다(반올림). 묶음 안 최댓값이 10 미만이라 판단이 거친 종목은 사전 선별에서 빼지 않는다.
- 검증(단일 수집과 비교, 8종목 중 5종목 확인): ARW 상관 0.994(급증 15 vs 14, 공통 14), AGCO 1.000(4 vs 4), APPF 0.997(5 vs 5), AA 0.999(1 vs 1), AVNT 0.72(평균 0.9로 검색량 낮음 종목이라 제외 대상). 평균은 ±0.5 이내.
- 이미 받은 종목(45개 이상)은 단일 방식 값 그대로 두었다. 사전 선별로 "검색량 낮음" 처리된 종목의 파일은 거친 값이다(어차피 제외).

### v5로 합침 (2026-12-10)

- 수집 결과: 1,437종목 모두 받음, 실패 0. 5년 평균 5 미만인 412종목은 "검색량 낮음"으로 제외했다. 기존 저장소에 이미 있는 AMD·NVDA·TSLA(`data/<T>.csv`)는 기존 파일을 그대로 쓰고 새 값은 버렸다.
- 파일: `data/weekly_us_stock_search_v5.csv` (1,022종목, v4와 같은 형식, 마지막 미완성 주 포함), `data/ticker_groups_v5.csv` (대형/중형/소형은 S&P 500/400/600 기준, S&P 1500 밖은 기타 64종목), `data/new_spikes_v5.csv` (급증 10,491주, 985종목; 기본 급증 기준 그대로).
- 다시 만들기: `python build_trends_v5.py` (수집 폴더 `refresh-data/trends_staging/` 필요). 합친 뒤 수집 폴더는 `trends_staging_collected`로 옮겼다 (git 제외).
- 앱: `signal_split.py`가 `weekly_us_stock_search*.csv`를 읽으므로 코드 변경 없이 새 종목의 검색량·"검색량 급증했던 사례만"이 반영된다.
- 뉴스 조사는 하지 않았다 (v5 급증 주는 뉴스 분류·실적 표시가 없다).
- 값은 묶음 방식(최대 5종목 함께 요청 후 종목별 0~100 재조정)으로 받은 것이 대부분이며, 단일 수집과 상관 0.99 이상으로 검증했다.

### v5 급증 주 상위 1,000건 뉴스 조사 (2026-12-10)

- `data/new_spikes_v5.csv` 중 검색량/기준선이 큰 1,000주(`data/news_v5_targets.csv`)를 조사해 `news_classification_v3_v4.csv`(차수=v5), `news_sentiment_v3_v4.csv`에 더했다. 앱은 코드 변경 없이 `signal_split`이 읽는다. 방법·결과·걸린 시간: `docs/NEWS_V5.md`, 효과 분석: `docs/NEWS_SENTIMENT_EFFECT_V5.md`. 증거 파일 `news_v5_evidence.jsonl`, `news_v5_gnews.jsonl`.

### v5 나머지 급증 주 뉴스 조사 (2026-12-10)

- v5 급증 주 10,491건 전부를 조사했다 (처음 1,000건은 #51). 원인 4,941건 / 뉴스 없음 5,550건. 상세: `docs/NEWS_V5.md`, 효과 분석: `docs/NEWS_SENTIMENT_EFFECT_V5_FULL.md`. 헤드라인 채택 목록 `data/news_v5_keep_headlines.txt`.

### 미국 시총 3억 달러 이상 종목 추가 수집 시작 (2026-12-12, 진행 중)

- 대상: `data/trends_targets.csv`를 새 목록(1,608종목)으로 교체했다. Nasdaq Trader 목록의 보통주(ETF·우선주·워런트·유닛 제외) 중 Nasdaq 스크리너 시가총액 3억 달러 이상이고 `weekly_us_stock_search*.csv`·이전 수집 대상에 없는 종목. 폐쇄형 펀드는 뺐다. 만드는 법: `python build_trends_targets_extra.py`.
- 프로필: 위 종목과 검색 데이터는 있으나 프로필이 없던 종목의 업종·산업·시가총액을 `ticker_profiles.csv`에 추가했다 (`build_ticker_profiles.py`가 이제 이 둘도 유니버스에 포함한다). 새 종목의 `index`는 비어 있다.
- 수집: 같은 방식(`python -u collect_trends.py --batched`, 45~90초 간격, 429 시 5분~1시간 백오프)을 윈도우 작업 스케줄러 `stock-trend-trends-collector`로 실행한다 (지금 + 로그온 시, 재개 가능). 진행: `refresh-data/trends_staging/status.json`, 로그 `collector.log`. 사전 선별의 기준 종목 ARW는 v5 열로 `ARW.csv`를 만들어 두었다.
- 수집이 끝난 뒤 합치기·급증 계산·뉴스 조사는 별도 단계다.

### v6: 수집한 검색량 합치기 + 급증 주 + 뉴스 (2026-12-16, 일부)

- 수집(`refresh-data/trends_staging/`, 읽기만 함) 1,058종목 중 5년 평균 5 미만 560종목을 제외(`data/trends_v6_excluded.csv`)하고 498종목을 `data/weekly_us_stock_search_v6.csv`, `ticker_groups_v6.csv`에 합쳤다 (ARW는 v5에 이미 있어 건너뜀). 급증 주 5,086건(485종목): `data/new_spikes_v6.csv` (v5와 같은 기본 급증 기준, 끝난 주만).
- 뉴스: 1,648건 조사(원인 1,596·뉴스 없음 52; 실적 1,148·SEC 410·Google News 37·GDELT 1), 3,438건은 Google News·GDELT가 이 PC를 429로 제한해 **대기**(분류 파일에 넣지 않음). 헤드라인은 v5와 달리 사람 선별 없이 규칙만 써서 확신도 '낮음'. 새 종목 실적 이력 498종목을 `earnings_results.py`로 받았다. 상세 `docs/NEWS_V6.md`.
- 이후 한 번에 이어가기: `python update_v6.py` (새 수집 CSV 합치기 → 새 종목 실적 → 급증 → 대기 뉴스 조회 → 분류 추가; 모두 멱등·재개 가능. 네트워크 없이 합치기만: `--no-news`).

## 조사 종목 범위 확대 (시가총액 3억 달러 이상, 2026-12-13)
- `build_universe.py` → `data/universe_300m.csv`: 미국 상장 보통주 중 시가총액 ≥ $300M, 가격 ≥ $5, 최근 60거래일 평균 거래대금 ≥ $1M (NASDAQ Trader 상장 목록 + yfinance). ETF·펀드·우선주·워런트·권리·유닛·SPAC·ADR 제외(이름 필터 + 빠져나간 50개 수동 제외). 2,690개 = 기존 S&P 1500 `old` 1,440 + 새로 넣은 `new` 1,250. 만든 날짜는 `built` 열.
- 새 종목의 프로필은 `data/ticker_profiles.csv`, 주간 가격(10년)은 `data/weekly_prices.csv.gz`에 추가(10.1MB → 16.1MB). 한글명은 `data/korean_names.csv`에 49개 추가.
- 크게 떨어질 확률 모델(`build_drop_model.py`)을 이 넓은 종목으로 2000년부터 다시 맞췄다(2022+ 비교는 docs/PREDICTION_RESEARCH.md가 아닌 `data/drop_scorecard.json`의 `check`).

## 공매도 · 내부자 거래 · 13F (2026-12-24)
- FINRA 격주 공매도 잔고(2017-12-29~)·일별 Reg SHO 공매도 거래량(2018-07~), SEC Form 4 내부자 거래(2006~, 분기 일괄), SEC 13F(2013-06~), SEC 발행주식수(XBRL frames). 수집기 `collect_short_insider_13f.py`, 설명·결과 `docs/NEW_DATA_SHORT_INSIDER_13F.md`. 원본은 `research/cache/b/`(git 제외).

## SEC 공시 사건 · 실적/재무 · 시장 포지셔닝 (2026-12-24)
- SEC `submissions` 일괄 zip → `filings_events_weekly.csv.gz`(NT 10-K/10-Q·8-K 항목 4.01/4.02/5.02/3.01/1.03/2.06/2.02·S-3·424B 의 주별 건수, 2016~), SEC `companyfacts` 일괄 zip → `fundamentals_quarterly.csv.gz`(분기 EPS·매출·이익·자산·부채 등, 처음 공시된 접수일 기준, 2012~), CBOE VIX9D/VIX/VIX3M/VIX6M·풋/콜(2019-10 까지)·CFTC 선물 포지션 → `market_positioning_weekly.csv.gz`. 수집기 `collect_filings_earnings.py`, 설명·결과 `docs/NEW_DATA_FILINGS_EARNINGS.md`. 원본 zip(약 3GB)은 `research/cache/c/`(git 제외).

## 새 자료 A: 위키백과 조회수 + FRED 거시지표 (2026-12-24)
- 위키백과 주간 조회수(`collect_wikipedia.py`): 종목 2,690개 중 1,479개를 영어 위키백과 문서에 연결(시가총액 합계 88.8%), 2015-07-05~2026-12-13 598주. `data/wikipedia_map.csv`(연결·품질), `wikipedia_pageviews_weekly.csv.gz`(1.6MB), `wikipedia_spikes.csv`(급증 주 5,579건). 위키미디어 속도 제한(분당 10건 안팎) 때문에 처음 전체 받기에 약 3시간.
- FRED 거시 주간 표(`collect_macro.py`): `data/macro_weekly.csv`, 12개 지표, 그 주 금요일까지 공개된 값만.
- 예측 시험: `research/predict_wiki_macro.py` → `research/results_wiki_macro.json`. 결론: 도움이 안 됨(비교 164개, 본페로니·BH 통과 0). 자세히는 `docs/NEW_DATA_WIKI_MACRO.md`.

## 긴 채우기: 뉴스 2차 재조회 + 위키백과 전체 이력 (2026-12-25)
- v6 급증 주 중 첫 조회에서 원인이 없던 2,078주를 2차 규칙(티커·전체 회사명 질의, 원래 창 안의 기사만)으로 재조회했다 (`scripts/long_fill_news.py`, 429가 나오면 5분부터 1시간까지 늘려 가며 기다리고 이어 갔다). 앞서 한 226주를 합해 2,304주 모두 끝났고, 원인 헤드라인 85주를 찾았다 (모두 Google News). 뉴스 없음은 2,300건에서 2,219건으로 줄었다. GDELT는 이 PC에서 아직 429라 쓰지 못했다. 설명 `docs/NEWS_V6.md`.
- 위키백과 연결을 1,479개에서 2,251개(ok)로 넓히고(상장폐지 522개 포함) 새 종목의 2015-07 이후 전체 이력 598주를 받았다. `data/wikipedia_map.csv`, `wikipedia_pageviews_weekly.csv.gz`(2.3MB), `wikipedia_spikes.csv`(8,788건). 설명 `docs/NEW_DATA_WIKI_MACRO.md`.

