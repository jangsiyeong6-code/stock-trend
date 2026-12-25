# 자료 창고 (data warehouse)

"자료를 최대한 많이 모아 두었다가 나중에 필요할 때 꺼내 쓰자"를 위한 로컬 창고입니다. 규칙 기반 수집만 하고(AI 호출 없음), 전부 무료 공개 자료이며 비밀번호·유료 키가 없습니다.

## 어디에 있나

- **창고 폴더: `C:\stock-data`** (환경 변수 `STOCK_DATA_DIR` 로 바꿀 수 있음). 크기가 커서 **git(깃허브)에는 올리지 않습니다.** 사이트가 이 저장소에서 다시 배포되기 때문에 저장소는 가볍게 둡니다.
- 저장소에 들어 있는 것은 코드(`data_warehouse/`), **카탈로그**(`data_warehouse/catalog.json`: 모든 자료의 설명서), **작은 견본**(`data_warehouse/samples/*.csv`: 각 자료의 처음 20줄) 뿐입니다.
- 형식은 **Parquet**(압축된 표 파일)이고, 자료별 폴더로 나뉩니다. SQL 로 열 수 있게 `C:\stock-data\warehouse.duckdb` 도 있습니다(실제 데이터를 복사한 것이 아니라 Parquet 를 가리키는 '뷰').
- 용량 규칙: 창고 전체 15GB 상한, 큰 내려받기 전에 C: 남은 공간이 15GB 아래로 떨어질 것 같으면 그 단계는 멈춥니다(받은 것은 그대로 남고, 다시 실행하면 이어받습니다).

## 무엇이 들어 있나

정확한 행 수·기간·크기는 `python -m data_warehouse status` 로 언제든 볼 수 있습니다(아래 표는 만든 날 기준).

SIZE_TABLE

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
