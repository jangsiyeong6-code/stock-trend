# 표본 종목 목록 + 뉴스 분류 기준 (친구 공유용)

## 1. 지금까지 구글 트렌드를 받은 종목

### 기존 종목 (이전에 이미 있던 것. 새 표본에서 제외)
AMD NVDA TSLA AAPL GOOGL ADBE CRM ORCL IBM INTC QCOM AVGO LRCX KLAC MU NFLX DIS JPM BAC V WMT HD COST CAT XOM MA MSFT AMZN META

### v3 (68종목, PR #7로 저장소에 합쳐짐)
- 대형 S&P500 (25): CBOE ALB ARE BKR CDW CNP CVS DOW EQIX FDS HBAN JKHY LIN MDLZ MTD NXPI RCL SJM SWKS TRMB UPS WDC AMCR DASH LDOS
- 중형 S&P400 (23): ATI BJ CBSH CMC CUBE DTM FLR GLPI HOMB LECO MOH NJR OKTA PCTY SIRI STAG TREX VAL AMH CACI HUBS ONB ROIV
- 소형 S&P600 (20): APLE COCO CWEN DXC EYE HCC IIPR LPG MDU PENN PRLB SEI TRIP VAC WEN AIR BXMT CZR FORM RELY
- 검색량 낮아 제외(받았지만 안 씀): IEX ALSN ESNT JEF QLYS RRX AAMI AGNT BFAM CALY FUL KMPR NABL RHP STAA FHI MIDD INVX MBGL OMCL SXI VYX

### v4 (41종목, 아직 저장소에 안 들어감. weekly_v4_wide.csv / groups_v4.csv)
- 대형 (15): AEE ARES CDNS DVN FFIV GWW IQV LULU MSCI PAYX RJF STX TXN WEC CRL
- 중형 (14): AGNC CBT HIMS KNX MSA NXT PLNT SAIA STRL UBSI WHR FLG ANF BMRN
- 소형 (12): ADAM ARR CAKE CRSR FRPT KRMN MFP PJT BCC CHEF CXW ESI
- 검색량 낮아 제외: AXTA CRBG EHC ECPG HTH NPK REYN SKYW TRNO WABC CHH ALG GRBK IOSP

### 합계 (기존 제외, 새로 쓸 수 있는 종목)
대형 40 / 중형 37 / 소형 32 = 109종목

### 선정 규칙 (수익률 보기 전에 정함)
- S&P 500(대형) / 400(중형) / 600(소형) 현재 편입 목록 기준 (Wikipedia). 기존 종목 제외.
- 알파벳순 정렬 → 균등 간격으로 뽑기. 티커 2글자 이하 제외.
- 구글 트렌드 5년 주간 평균이 5 미만이면 제외하고, 미리 정한 예비 순서대로 교체.
- 검색어는 "<티커> stock", 미국, 웹 검색, 종목별로 따로 0~100 정규화.
- 한계: 현재 시점 편입 기준이라 지금 잘나가는 종목이 섞였을 수 있음 / EYE, COCO, TRIP, SEI처럼 일반 단어 티커는 관련 없는 검색이 섞임 / 종목 간 검색량 크기는 비교 불가.

## 2. 뉴스 분류 기준

목적: 검색량이 급증한 주에 "그 주에 어떤 뉴스가 있었는가"를 분류한다. 수익률은 나중에 합쳐서 본다.

### 가장 중요한 규칙: 수익률을 보지 않는다 (눈 가리고 분류)
- 주가가 올랐나 내렸나, 얼마나 움직였나를 찾거나 쓰지 않는다. "stock jumps/falls" 기사에서도 사건(무슨 일이 있었나)만 기록한다.
- 급증 주 다음 주 이후 날짜의 기사는 쓰지 않는다.
- 앱(Streamlit)의 수익률 화면도 분류 끝날 때까지 열지 않는다.

### 대상
- 급증한 주: 검색량이 직전 8주 평균의 2배 이상, 직전 8주 평균 5 이상, 연속이면 첫 주만.
- 실적 발표 주(실적주여부=예)는 뉴스 분류에서 제외한다. 실적 주는 따로 비교한다.
- 실적주여부가 "알수없음"인 건 실적 발표가 그 주에 있었는지 함께 확인한다. 있었으면 "실적·매출 전망".

### 분류 (이 이름 그대로)
1. 실적·매출 전망: 실적 발표, 가이던스, 애널리스트 목표가·등급 변경
2. 루머·테마: 인수설, 테마주 급등, 소셜미디어 화제
3. 계약·투자 확대: 수주, 인수합병 발표, 투자·증설
4. 소송·규제·사고: 소송, 규제·관세·정책 조치, 사고, 재해, 조사
5. 신제품·기술 발표
6. 기타: 시장 전체 이벤트(지정학·유가·시장 급락), 주식분할, 경영진 교체, 배당, 지수 편입, 위에 안 맞는 뉴스
7. 미확인: 검색했는데 그 주의 뚜렷한 뉴스를 못 찾음. 지어내지 않는다.

애매할 때: 정책이 그 회사/산업에 직접 영향 주는 조치(관세, 지분 투자, 수출통제, 법안)는 "소송·규제·사고". 전쟁·유가·거시경제는 "기타".

### 날짜 규칙
- 사건이 급증한 주(일~토) 안이거나 바로 직전 며칠에 일어난 것이어야 한다. 날짜 확인이 안 되면 "미확인".
- 주 시작 며칠 전 사건을 근거로 했으면 확신도를 낮춘다.

### 검색 규칙
- 기억만으로 분류하지 않는다. 검색해서 출처와 날짜를 확인한다.
- 출처 문장을 그대로 옮기지 말고 짧게 요약한다.

### 확신도
높음(날짜·사건 모두 확실) / 중간 / 낮음(날짜 근처 정황) / 없음(미확인)

### 출력 열
종목, 급증한 주(일요일 시작), 분류, 뉴스 성격/요약, 출처(날짜), 링크, 확신도

### 중요한 주의: "미확인"의 두 종류를 구분한다
- 검색했지만 못 찾음
- 검색 자체를 못 함 (검색 한도 등)
둘 다 "미확인"이지만 요약란에 어느 쪽인지 적는다. 분석에서 "뉴스 없음"으로 읽으면 안 된다.

## 3. 지금 상태
- v3의 비실적 급증 주 545건(알수없음 포함)을 AI 12개가 나눠서 분류했지만, 검색 한도 때문에 439건이 "미확인"(대부분 검색을 못 한 것)이다. 파일: news_v3_partial.csv
- v4 종목은 급증 주 찾기, 실적 표시, 뉴스 분류가 모두 아직이다.
