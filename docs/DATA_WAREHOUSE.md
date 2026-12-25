# 자료 창고 (data warehouse)

"자료를 최대한 많이 모아 두었다가 나중에 필요할 때 꺼내 쓰자"를 위한 로컬 창고입니다. 규칙 기반 수집만 하고(AI 호출 없음), 전부 무료 공개 자료이며 비밀번호·유료 키가 없습니다.

## 어디에 있나

- **창고 폴더: `C:\stock-data`** (환경 변수 `STOCK_DATA_DIR` 로 바꿀 수 있음). 크기가 커서 **git(깃허브)에는 올리지 않습니다.** 사이트가 이 저장소에서 다시 배포되기 때문에 저장소는 가볍게 둡니다.
- 저장소에 들어 있는 것은 코드(`data_warehouse/`), **카탈로그**(`data_warehouse/catalog.json`: 모든 자료의 설명서), **작은 견본**(`data_warehouse/samples/*.csv`: 각 자료의 처음 20줄) 뿐입니다.
- 형식은 **Parquet**(압축된 표 파일)이고, 자료별 폴더로 나뉩니다. SQL 로 열 수 있게 `C:\stock-data\warehouse.duckdb` 도 있습니다(실제 데이터를 복사한 것이 아니라 Parquet 를 가리키는 '뷰').
- 용량 규칙: 창고 전체 15GB 상한, 큰 내려받기 전에 C: 남은 공간이 15GB 아래로 떨어질 것 같으면 그 단계는 멈춥니다(받은 것은 그대로 남고, 다시 실행하면 이어받습니다).

## 무엇이 들어 있나

정확한 행 수·기간·크기는 `python -m data_warehouse status` 로 언제든 볼 수 있습니다(아래 표는 만든 날 기준).

<!-- TABLE -->
| 자료 이름 | 내용 | 기간 | 행 수 | 크기 |
|---|---|---|---|---|
| `us_master` | 미국 증권 마스터 | 스냅샷 | 17,641 | 0.5MB |
| `us_ticker_history` | CIK(회사 고유번호)별 티커 이력 | 스냅샷 | 11,966 | 0.1MB |
| `us_prices_daily` | 미국 전 종목(상장 + 시세가 남아 있는 상장폐지) 일봉 | 1962-01-02 – 2026-12-24 | 42,570,121 | 731.3MB |
| `us_shares_outstanding` | 회사별 발행주식수(표지에 적힌 수, dei | 2009-04-15 – 2026-12-23 | 381,332 | 4.5MB |
| `us_no_data_tickers` | 시세를 받지 못한 티커 목록(야후에 없음). | 스냅샷 | 2,612 | 14KB |
| `etf_index_daily` | 주요 지수(S&P500·나스닥·다우·러셀·VIX·해외 지수), 섹터·업종·해외·채권·원자재 ETF, 환율, 원자재 선물 일봉(가능한 가장 긴 기… | 1928-01-19 – 2026-12-25 | 2,464,638 | 47.6MB |
| `kr_master` | 한국 상장·상장폐지 종목 목록(코드·이름·시장·상장/폐지일·폐지사유). | 스냅샷 | 7,124 | 0.2MB |
| `kr_prices_daily` | 코스피·코스닥 지수와 한국 상장 종목 일봉 (미국 일봉과 같은 열). | 1996-12-11 – 2026-12-25 | 1,635,316 | 29.6MB |
| `crypto_daily` | 코인 일봉(UTC) | 2013-01-01 – 2026-12-24 | 1,557,409 | 38.7MB |
| `crypto_funding` | 바이낸스 선물 펀딩비(8시간마다). | 2019-09-10 – 2026-12-25 | 1,280,419 | 5.3MB |
| `crypto_hourly` | BTC·ETH 1시간봉 (2017–). | 2017-08-17 – 2026-12-25 | 163,758 | 6.3MB |
| `sec_facts` | SEC XBRL 재무 사실 전부(companyfacts) | 2009-04-15 – 2026-12-23 | 127,835,905 | 604.9MB |
| `sec_companies` | SEC 에 등록된 회사·개인 약 100만 건의 기본 정보 | 스냅샷 | 998,668 | 21.0MB |
| `sec_filings` | 공시 색인 | 1993-08-13 – 2026-12-23 | 8,552,903 | 203.8MB |
| `fred_series` | FRED 거시지표 수백 개(금리·스프레드·물가·고용·주택·통화량·생산·소비심리·유가·환율·해외) | 1854-12-01 – 2036-10-01 | 898,719 | 3.8MB |
| `fred_meta` | FRED 지표 목록 | 스냅샷 | 310 | 12KB |
| `treasury_yield_curve` | 미 재무부 일별 수익률 곡선 (1개월–30년 만기, 1990–). | 1990-01-02 – 2026-12-24 | 9,252 | 0.2MB |
| `fama_french` | Ken French 라이브러리 | 1926-01-26 – 2026-10-30 | 4,836,133 | 15.5MB |
| `cboe_indexes` | CBOE 지수 일별 | 1986-06-20 – 2026-12-24 | 193,369 | 1.4MB |
| `news_causes` | 구글 검색량 급증 주의 '뉴스 원인' 분류(원인·요약·출처·링크·확신도). 라운드 v3–v6. | 2022-01-30 – 2026-12-06 | 16,554 | 0.7MB |
| `news_returns` | 뉴스 분류 + 다음 주 초과수익률(v3·v4). | 2022-01-30 – 2026-11-29 | 977 | 62KB |
| `google_trends_weekly` | 구글 트렌드 주간 검색량(0–100, 종목별로 따로 정규화) 긴 표. 버전별(v1,v3–v6). | 2021-11-21 – 2026-12-13 | 433,517 | 0.4MB |
| `trend_spike_weeks` | 구글 검색량 급증 주 목록(v6). | 2022-02-06 – 2026-12-06 | 5,086 | 24KB |
| `wikipedia_pageviews_weekly` | 위키백과 주간 조회수(종목별) 긴 표. | 2015-07-05 – 2026-12-13 | 884,442 | 1.6MB |
| `short_interest` | FINRA 공매도 잔고(격월)·days-to-cover. | 2017-12-29 – 2026-11-30 | 481,157 | 9.2MB |
| `short_volume_weekly` | FINRA 일별 공매도 거래량을 주간으로 요약(공매도 비율). | 2018-07-29 – 2026-12-20 | 993,722 | 3.8MB |
| `insider_weekly` | 내부자 거래(Form 4) 주간 요약 | 2006-01-01 – 2026-04-19 | 362,869 | 4.0MB |
| `inst13f_quarterly` | 13F 기관 보유 합계(분기) | 2013-06-30 – 2026-09-30 | 96,592 | 0.9MB |
| `filings_events_weekly` | 공시 사건(지연공시 NT 10-K/Q, 8-K 항목, S-3 등) 주간 개수. | 2016-01-03 – 2026-12-20 | 153,122 | 0.3MB |
| `fundamentals_quarterly` | 분기 재무 요약(EPS·매출·순이익·현금흐름·자산·부채 등). | 2012-01-01 – 2026-12-03 | 116,254 | 7.6MB |
| `shares_outstanding_repo` | 저장소가 모은 발행주식수(상장·상장폐지). | 2009-03-27 – 2026-12-18 | 112,071 | 1.0MB |
| `market_positioning_weekly` | VIX 기간구조·풋콜비율·CFTC 포지셔닝(주간). | 2010-01-03 – 2026-12-20 | 886 | 46KB |
| `macro_weekly` | FRED 주요 12개 지표의 주간 표(공개 지연 반영). | 1999-01-03 – 2026-12-13 | 1,459 | 47KB |
| `weekly_prices` | 주간 가격(저장소 연구에 쓴 종목, 2016-12–). | 2016-12-09 – 2026-12-11 | 1,212,895 | 14.2MB |
| `delisted_weekly_prices` | 상장폐지 종목 주간 종가(검증된 것만). | 2016-10-30 – 2026-12-20 | 608 | 8KB |
| `delisted_events` | 상장폐지 사건(2017–) | 2017-01-13 – 2026-12-28 | 2,130 | 0.1MB |
| `delisted_insider_weekly` | 상장폐지 종목의 내부자 거래 주간 요약. | 2016-01-03 – 2026-04-12 | 28,928 | 0.4MB |
| `delisted_short_interest` | 상장폐지 종목의 공매도 잔고. | 스냅샷 | 54,462 | 1.4MB |
| `delisted_short_volume_weekly` | 상장폐지 종목의 주간 공매도 거래 비율. | 2018-07-29 – 2026-11-22 | 107,425 | 0.5MB |
| `delisted_inst13f_quarterly` | 상장폐지 종목의 13F 기관 보유(분기). | 스냅샷 | 10,829 | 0.1MB |
| `earnings_results` | 실적 발표 결과 | 2016-12-09 – 2027-05-13 | 70,322 | 0.9MB |
| `earnings_dates` | 실적 발표일 목록(v4). | 2001-11-01 – 2027-03-31 | 3,039 | 11KB |
| `sp1500_members` | S&P 1500 구성 종목(현재). | 스냅샷 | 1,501 | 24KB |
| `ticker_profiles` | 종목 프로필 | 스냅샷 | 3,206 | 43KB |
| `universe_300m` | 시총 3억 달러 이상 미국 종목 목록(연구용). | 스냅샷 | 2,690 | 94KB |
| `paper_lab` | 종이 거래 기록. | 스냅샷 | 1 | 18KB |
| **합계** | | | | **1.76GB** (상한 15GB) |
<!-- /TABLE -->

## 나중에 여는 법

가장 쉬운 방법은 파이썬 한 줄입니다 (저장소 폴더에서 실행).

```python
from data_warehouse import load

load("us_prices_daily", ticker="AAPL", start="2020-01-01")        # 애플 일봉 (2020 이후)
load("us_master", where="status = 'delisted'")                    # 상장폐지 종목 목록
load("fred_series", series_id=["DGS10", "DGS2"])                  # 미 국채 10년·2년 금리
load("sec_facts", cik=320193, tag="Assets", filed_before="2023-01-01")   # 그 날짜까지 공시된 애플 총자산 (시점 정확)
load("crypto_daily", symbol="BTCUSDT", market="binance_spot")     # 비트코인 일봉
```

- `load(이름, 열이름=값)` 은 같은 값만, 값 목록을 주면 그 중 하나인 것만 가져옵니다. `start=`, `end=` 는 날짜 범위, `columns=[...]` 는 가져올 열, `limit=` 은 행 수 제한입니다.
- 어떤 자료가 있는지는 `python -m data_warehouse status`, 각 자료의 열·주의점은 `data_warehouse/catalog.json` 에 있습니다.

SQL 로 보고 싶다면 DuckDB 를 쓰면 됩니다(엑셀로는 행이 너무 많은 것이 많습니다).

```python
import duckdb
con = duckdb.connect(r"C:\stock-data\warehouse.duckdb", read_only=True)
print(con.execute("""
    select m.ticker, m.name, p.date, p.close
    from us_prices_daily p join us_master m on m.yahoo_ticker = p.ticker
    where m.status = 'delisted' and p.date >= '2020-01-01'
    order by p.date desc limit 20
""").df())
```

폴더를 옮기거나 새 자료가 생긴 뒤에는 `python -m data_warehouse duckdb` 로 이 SQL 파일을 다시 만들면 됩니다.

## 주의할 점 (시점과 편향)

자료마다 "그 시점에 실제로 알 수 있었던 값인가"가 다릅니다. 백테스트에 쓰려면 카탈로그의 `pit`(시점 주의) 항목을 꼭 읽으세요. 대표적인 것만 적으면:

- **재무(`sec_facts`)**: 접수일(`filed`)이 있어 시점 정확합니다. 백테스트에는 `filed`가 기준일 이전인 것만 쓰세요. 같은 기간 값이 정정공시로 여러 번 나오며 모두 남겼습니다.
- **FRED 거시지표**: 나중에 수정된 최신 값입니다(당시 처음 발표값이 아님). 고용·GDP·물가는 선견 편향이 생길 수 있습니다.
- **일봉 `adj_close`**: 받은 날 기준 수정종가입니다. 과거 시점 분석에는 원래 `close` 와 `dividends`, `splits` 를 쓰세요. 주간 갱신은 최근 2주만 다시 받으므로, 이후에 배당·분할이 생기면 옛 행의 `adj_close` 는 새 기준과 조금 어긋납니다(정확한 수정종가가 필요하면 `close`, `dividends`, `splits` 로 직접 계산하는 편이 안전합니다).
- **S&P 1500·시총 3억 달러 목록**: 현재 기준이라 생존 편향이 있습니다. 상장폐지 종목은 `us_master`, `delisted_events` 에 따로 있습니다.
- **구글 트렌드**: 0–100 눈금이 조회 기간마다 다시 잡혀 종목끼리·버전끼리 직접 비교하면 위험합니다.

## 매주 자동 갱신

주간 자동 업데이트(`weekly_update.py`)에 `warehouse` 단계가 있습니다. 이 PC 의 예약 작업이 돌 때 창고 폴더가 있으면 `python -m data_warehouse weekly` 로 새 주 자료만 덧붙이고(미국·한국·ETF 일봉 최근 2주, 코인, FRED, 재무부 수익률, CBOE, 저장소 자료 옮기기), 분기에 한 번 SEC 일괄 파일을 새로 받아 바꿔 끼웁니다. 다른 단계와 격리되어 있어 실패해도 나머지에 영향이 없고, 시간 제한(60분)에 걸리면 받은 것은 남기고 다음 주에 이어서 받습니다. 창고 폴더가 없으면 건너뜁니다. SEC 단계는 환경 변수 `STOCK_TREND_SEC_USER_AGENT` 가 없으면 건너뜁니다(값은 어디에도 기록하지 않습니다).

수동 실행:

```
python -m data_warehouse jobs                 # 수집 작업 이름 목록
python -m data_warehouse collect us_prices    # 하나만 (또는 이름 여러 개; 이어받기 가능)
python -m data_warehouse catalog              # 카탈로그·견본 다시 만들기
python -m data_warehouse duckdb               # SQL 파일 다시 만들기
python -m data_warehouse status               # 크기·기간 요약
```

## 백업

`C:\stock-data` 폴더를 통째로 복사하면 끝입니다(외장 하드·다른 PC). 복사본에서 쓰려면 환경 변수 `STOCK_DATA_DIR` 를 그 폴더로 지정하고 `python -m data_warehouse duckdb` 를 한 번 실행하세요. `_raw`, `_logs` 폴더는 임시·로그라 백업에서 빼도 됩니다(`_state` 는 이어받기 기록이라 같이 복사하는 편이 좋습니다).

## 못 모은 것 / 알려진 빈틈

GAPS_LIST
