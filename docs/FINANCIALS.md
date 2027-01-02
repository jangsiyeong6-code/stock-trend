# 재무제표 (SEC 공시 기반)

각 미국 상장 종목의 **분기·연간 재무제표(손익·재무상태·현금흐름)** 를 SEC 공시에서 모아 자료 창고에 쌓고, 종목 화면에 보여 줍니다. 무료 공개 자료만 쓰고, 규칙으로만 계산합니다(AI 호출 없음).

## 한눈에

- **출처**: SEC 가 공개하는 XBRL 재무 자료(companyfacts). 회사가 10-K(연간)·10-Q(분기)·20-F·40-F(외국 회사 연간)에 적어 낸 숫자 그대로입니다.
- **범위**: 2009년 무렵부터(XBRL 의무화 이후). 현재 상장 종목, 상장폐지 종목, 티커를 나중에 다른 회사가 이어 쓴 종목, 외국 회사(IFRS)까지 포함합니다.
- **언제 알려졌나(시점 정확)**: 모든 줄에 **공시일(`filed`)** 이 있어, 그날 이전에는 알 수 없던 값을 쓰지 않게 해 줍니다. 정정공시·재작성은 지우지 않고 **따로 한 줄(새 버전)** 로 남깁니다.
- **어디에**: 자료 창고(`C:\stock-data`, 환경 변수 `STOCK_DATA_DIR`)의 `financials`(종목별 재무표)·`financials_facts`(바탕 사실), 사이트용 작은 요약은 저장소 `data/financials_summary.csv.gz`·`data/financials_status.csv.gz`.
- **매주 갱신**: 주간 자동 업데이트의 `financials` 단계가 지난 며칠 새 보고서를 낸 회사만 SEC 에서 다시 받습니다.

## 모으는 항목

| 묶음 | 항목 |
|---|---|
| 손익 | 매출, 매출원가, 매출총이익, 영업이익, 순이익, 주당순이익(기본·희석), 가중평균 주식 수(기본·희석) |
| 재무상태 | 총자산, 총부채, 자기자본, 현금, 재고, 매출채권, 유동자산, 유동부채, 부채(이자 내는 빚) |
| 현금흐름 | 영업현금흐름, 설비투자, **잉여현금흐름**(영업현금흐름 − 설비투자), 배당 지급, 자사주 매입 |
| 비율(저장된 숫자로 계산) | 매출총이익률·영업이익률·순이익률, 매출·순이익·주당순이익 성장률(1년 전 같은 기간 대비), 부채비율(빚 ÷ 자기자본), 부채총계 ÷ 자기자본, 유동비율, ROE, PER, PSR |

기간은 **분기(`Q`)** 와 **연간(`Y`)** 입니다. 한 줄 = 한 회사의 한 기간을 한 공시일에 알던 대로 적은 것입니다.

### 비율을 어떻게 계산하나

- 마진 = 해당 항목 ÷ 매출(매출이 0 이하이면 비워 둠).
- 성장률 = (이번 값 − 1년 전 값) ÷ 1년 전 값. 1년 전 값이 0 이하이면 정의할 수 없어 비워 둡니다. 분기는 4분기 전과, 연간은 1년 전과 비교합니다.
- 부채비율 = 빚 ÷ 자기자본. 자기자본이 0 이하(자본잠식)이면 비워 둡니다.
- 유동비율 = 유동자산 ÷ 유동부채.
- ROE = 최근 4분기 순이익(연간 줄은 그 해 순이익) ÷ 기간 끝 자기자본.
- PER = **공시일 이전 가장 가까운 거래일의 종가**(`us_prices_daily` 의 원래 종가, 7일 넘게 오래된 가격은 쓰지 않음) ÷ 최근 4분기 희석 EPS. EPS 가 0 이하면 비웁니다.
- PSR = 공시일 종가 × 가중평균 주식 수 ÷ 최근 4분기 매출.
- PER·PSR 은 **금액이 달러인 회사만** 계산합니다(외국 통화 회사는 비움). 4분기 줄의 주식 수가 없으면 같은 해 연간 줄의 주식 수를 씁니다.

## 항목과 SEC 태그의 대응표

회사마다 같은 뜻의 숫자를 다른 태그 이름으로 적습니다(예: 매출은 `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet` 등). 아래 표의 **앞쪽 태그가 우선**입니다. 같은 기간은 **처음 공시된 때 쓴 태그**(처음 공시 안에서는 우선순위가 가장 높은 태그)를 끝까지 따라갑니다. 나중 보고서가 다른 태그(예: 비지배지분 포함 자본)로만 적은 값은 같은 숫자가 아닐 수 있어 새 버전으로 치지 않습니다. 회사가 해마다 태그를 바꿔도 기간마다 따로 고릅니다. 코드는 `financials.py` 의 `FIELDS` 입니다.

| 항목 | 종류 | 우선순위대로 보는 SEC 태그 (앞 것이 우선) |
|---|---|---|
| 매출 (`revenue`) | 기간 합계 | `Revenues`, `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`, `RevenueFromContractWithCustomerIncludingAssessedTax`, `SalesRevenueGoodsNet`, `SalesRevenueServicesNet`, `RegulatedAndUnregulatedOperatingRevenue`, `RevenuesNetOfInterestExpense`, `Revenue` (IFRS), `RevenueFromContractsWithCustomers` (IFRS) |
| 매출원가 (`cost_of_revenue`) | 기간 합계 | `CostOfRevenue`, `CostOfGoodsAndServicesSold`, `CostOfGoodsSold`, `CostOfServices`, `CostOfSales` (IFRS) |
| 매출총이익 (`gross_profit`) | 기간 합계 | `GrossProfit`, `GrossProfit` (IFRS) |
| 영업이익 (`operating_income`) | 기간 합계 | `OperatingIncomeLoss`, `ProfitLossFromOperatingActivities` (IFRS), `OperatingProfitLossOperating` (IFRS) |
| 순이익 (`net_income`) | 기간 합계 | `NetIncomeLoss`, `ProfitLoss`, `NetIncomeLossAvailableToCommonStockholdersBasic`, `ProfitLossAttributableToOwnersOfParent` (IFRS), `ProfitLoss` (IFRS) |
| 주당순이익(기본) (`eps_basic`) | 주당 | `EarningsPerShareBasic`, `EarningsPerShareBasicAndDiluted`, `BasicEarningsLossPerShare` (IFRS) |
| 주당순이익(희석) (`eps_diluted`) | 주당 | `EarningsPerShareDiluted`, `EarningsPerShareBasicAndDiluted`, `DilutedEarningsLossPerShare` (IFRS) |
| 가중평균 주식 수(기본) (`shares_basic`) | 주식 수 | `WeightedAverageNumberOfSharesOutstandingBasic`, `WeightedAverageNumberOfSharesOutstandingBasicAndDiluted`, `WeightedAverageShares` (IFRS) |
| 가중평균 주식 수(희석) (`shares_diluted`) | 주식 수 | `WeightedAverageNumberOfDilutedSharesOutstanding`, `WeightedAverageNumberOfSharesOutstandingBasicAndDiluted`, `AdjustedWeightedAverageShares` (IFRS), `WeightedAverageShares` (IFRS) |
| 총자산 (`total_assets`) | 그날 잔액 | `Assets`, `Assets` (IFRS) |
| 총부채 (`total_liabilities`) | 그날 잔액 | `Liabilities`, `Liabilities` (IFRS) |
| 자기자본 (`equity`) | 그날 잔액 | `StockholdersEquity`, `StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest`, `EquityAttributableToOwnersOfParent` (IFRS), `Equity` (IFRS) |
| 현금 (`cash`) | 그날 잔액 | `CashAndCashEquivalentsAtCarryingValue`, `CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents`, `Cash`, `CashAndDueFromBanks`, `CashAndCashEquivalents` (IFRS) |
| 재고 (`inventory`) | 그날 잔액 | `InventoryNet`, `Inventories` (IFRS) |
| 매출채권 (`receivables`) | 그날 잔액 | `AccountsReceivableNetCurrent`, `ReceivablesNetCurrent`, `AccountsReceivableNet`, `TradeAndOtherCurrentReceivables` (IFRS), `CurrentTradeReceivables` (IFRS) |
| 유동자산 (`current_assets`) | 그날 잔액 | `AssetsCurrent`, `CurrentAssets` (IFRS) |
| 유동부채 (`current_liabilities`) | 그날 잔액 | `LiabilitiesCurrent`, `CurrentLiabilities` (IFRS) |
| 빚 합계(조각 1) (`debt_total`) | 그날 잔액 | `LongTermDebt`, `DebtLongtermAndShorttermCombinedAmount`, `LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities`, `Borrowings` (IFRS) |
| 장기 빚(조각 2) (`debt_noncurrent`) | 그날 잔액 | `LongTermDebtNoncurrent`, `LongTermDebtAndCapitalLeaseObligations`, `ConvertibleNotesPayableNoncurrent`, `LongtermBorrowings` (IFRS) |
| 단기 빚 합계(조각 3) (`debt_current_total`) | 그날 잔액 | `DebtCurrent`, `CurrentBorrowingsAndCurrentPortionOfNoncurrentBorrowings` (IFRS) |
| 1년 안 만기 장기 빚(조각 4) (`ltd_current`) | 그날 잔액 | `LongTermDebtCurrent`, `LongTermDebtAndCapitalLeaseObligationsCurrent`, `CurrentPortionOfLongtermBorrowings` (IFRS) |
| 단기 차입(조각 5) (`short_borrow`) | 그날 잔액 | `ShortTermBorrowings`, `ShorttermBorrowings` (IFRS) |
| 영업현금흐름 (`cfo`) | 기간 합계 | `NetCashProvidedByUsedInOperatingActivities`, `NetCashProvidedByUsedInOperatingActivitiesContinuingOperations`, `CashFlowsFromUsedInOperatingActivities` (IFRS) |
| 설비투자 (`capex`) | 기간 합계 | `PaymentsToAcquirePropertyPlantAndEquipment`, `PaymentsToAcquireProductiveAssets`, `PaymentsToAcquireOtherPropertyPlantAndEquipment`, `PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities` (IFRS), `PurchaseOfPropertyPlantAndEquipmentIntangibleAssetsOtherThanGoodwillInvestmentPropertyAndOtherNoncurrentAssets` (IFRS) |
| 배당 지급 (`dividends_paid`) | 기간 합계 | `PaymentsOfDividends`, `PaymentsOfDividendsCommonStock`, `DividendsPaidClassifiedAsFinancingActivities` (IFRS), `DividendsPaid` (IFRS) |
| 자사주 매입 (`buybacks`) | 기간 합계 | `PaymentsForRepurchaseOfCommonStock`, `PaymentsToAcquireOrRedeemEntitysShares` (IFRS) |

- **빚**은 한 태그로 합쳐 내는 회사가 드물어 조각으로 받아 합칩니다. `LongTermDebt`(합계) 가 있으면 그것, 없으면 `장기 빚 + 단기 빚` 입니다. 단기 빚은 `DebtCurrent` 가 있으면 그것, 없으면 `1년 안 만기 장기 빚 + 단기 차입` 입니다. 장기·단기 모두 없으면 비워 둡니다(빚이 0 인 것과 구분하려고 0 으로 채우지 않습니다).
- **매출총이익**이 없으면 `매출 − 매출원가` 로 채웁니다.
- 금액은 회사 보고 통화(대부분 USD) 하나로 통일하고, 다른 통화로 적힌 값은 버립니다. 사용한 통화는 `currency` 열에 있습니다.
- 외국 회사는 `ifrs-full`(국제회계기준) 태그를 같은 항목으로 연결했고, 어느 기준인지 `taxonomy` 열(`us-gaap` 또는 `ifrs-full`)에 적습니다.

## 분기와 4분기는 어떻게 만드나

10-Q 는 분기 값(3개월)과 누적 값(6개월·9개월)을 함께 냅니다. 현금흐름은 **누적으로만** 나옵니다. 그리고 4분기 보고서는 따로 없고 연간 보고서(10-K)만 있습니다.

- 3개월 값이 직접 나오면 그대로 씁니다(`derived = False`).
- 없으면 누적 값의 차이로 만듭니다: 2분기 = 6개월 − 1분기, 3분기 = 9개월 − 6개월, **4분기 = 연간 − 9개월**(9개월 누적이 없으면 연간 − 1·2·3분기 합). 이런 값은 `derived = True` 이고, 알려진 날은 두 값이 모두 공시된 날입니다.
- 가중평균 주식 수는 뺄셈이 맞지 않아 4분기를 만들지 않습니다.
- 4분기 EPS 는 연간 EPS 에서 앞 분기 누적을 뺀 근삿값입니다(주식 수가 분기마다 다르기 때문에 정확히 맞지는 않습니다).
- 52·53주 회사처럼 기간이 며칠 어긋나도(기간 길이와 잔액 날짜 모두 7일 안) 같은 기간으로 묶습니다.

## 시점 정확(point-in-time)과 정정공시

- 같은 기간 값이 이후 보고서에 비교 숫자로 다시 나오는데, **값이 바뀐 경우(재작성)만** 새 버전으로 남깁니다. 반올림 수준(0.05% 이하)의 차이는 새 버전으로 치지 않습니다.
- 정정공시(10-K/A, 10-Q/A 등)는 값이 같아도 **항상 따로 남깁니다**(`form` 열에 서식이 있음).
- `financials` 의 한 줄은 "그 공시일까지 알려진 모든 항목의 최신 값"을 담습니다. 백테스트에서는 `filed <= 기준일` 인 줄 중 같은 (회사, 기간종류, 기간끝)에서 가장 최근 줄을 쓰면 됩니다.
- 누적 차이로 만든 분기 값은 처음 공시된 값끼리 뺍니다(나중에 재작성돼도 그 분기 값은 다시 만들지 않습니다).
- 회계연도 표기(`fy`, `fp`)는 그 기간이 처음 공시될 때의 값입니다.

## 채워진 정도 (현재 상장 종목의 최신 버전 기준, 비율)

연간 69,380건, 분기 232,614건(현재 상장 종목에 속한 회사의 기간 수). 숫자는 해당 항목이 비어 있지 않은 줄의 비율(%)입니다.

| 항목 | 연간 | 분기 | 외국(IFRS) 연간 |
|---|---|---|---|
| 매출 | 82.2 | 81.2 | 79.0 |
| 매출총이익 | 57.2 | 55.2 | 59.0 |
| 영업이익 | 78.1 | 78.2 | 71.0 |
| 순이익 | 99.3 | 99.7 | 96.4 |
| EPS(희석) | 89.9 | 91.4 | 76.4 |
| 가중평균 주식 수(희석) | 79.7 | 61.3 | 90.2 |
| 총자산 | 93.0 | 92.7 | 89.2 |
| 총부채 | 76.8 | 75.5 | 76.3 |
| 자기자본 | 98.1 | 94.7 | 97.7 |
| 현금 | 97.7 | 97.6 | 96.0 |
| 재고 | 45.7 | 42.9 | 53.3 |
| 매출채권 | 64.4 | 60.8 | 70.7 |
| 부채(빚) | 56.2 | 52.1 | 61.6 |
| 영업현금흐름 | 97.5 | 96.5 | 93.6 |
| 설비투자 | 79.3 | 73.6 | 82.1 |
| 잉여현금흐름 | 79.1 | 73.6 | 79.6 |
| 배당 지급 | 39.7 | 36.7 | 44.0 |
| 자사주 매입 | 42.0 | 36.1 | 23.6 |
| 매출총이익률 | 56.0 | 53.5 | 55.4 |
| 매출 성장률 | 71.4 | 69.2 | 65.8 |
| 부채비율 | 50.1 | 46.5 | 57.6 |
| 유동비율 | 75.1 | 73.1 | 76.3 |
| ROE | 83.6 | 74.8 | 89.6 |
| PER | 48.0 | 46.8 | 15.4 |
| PSR | 63.5 | 59.8 | 26.8 |

비어 있는 이유는 대부분 **그 항목이 그 회사에 해당하지 않아서**입니다(재고 없는 서비스업, 배당·자사주 매입을 안 하는 회사, 빚이 없는 회사, 매출총이익을 따로 안 내는 회사 등). PER 이 낮은 것은 적자 회사(EPS 가 0 이하)와 가격이 없는 상장폐지 회사 때문입니다.

회사 수:

- 재무표가 생긴 회사 9,050곳(상장폐지 종목 목록 1,479곳 전부, 상장폐지 사건 2,130곳 전부, 티커 재사용 목록 147곳 전부 포함. 이 목록 회사는 모두 SEC 재무 자료가 있습니다).
- 외국 회사(20-F·40-F)로 재무표가 생긴 회사 1,525곳(그중 IFRS 태그를 쓴 회사 792곳).
- 사이트 요약에는 현재 상장 종목 6,378개 회사가 들어 있습니다. 종목별 상태는 `data/financials_status.csv.gz`: 정상 6,672종목, 외국 회사 1,479종목, SEC 재무 자료 없음 1,809종목(최근 상장·워런트·유닛·우선주 등), 2년 넘게 보고서 없음 156종목, 회사 번호 없음 136종목.

## 알려진 한계

- **은행·보험·리츠** 는 매출·영업이익·매출총이익을 일반 기업과 다른 방식으로 적어(이자수익 등) 매출 칸이 비는 경우가 많습니다.
- XBRL 의무화 이전(2009년 전) 재무는 없습니다. 한국 기업 재무는 수집하지 않습니다.
- 4분기·일부 분기 현금흐름은 계산값(위 설명). 분기 보고서 자체가 없는 회사(외국 회사 등)는 연간만 있습니다.
- **외국 회사(IFRS)**: 연간 중심이고 통화가 달러가 아닐 수 있습니다. 회계 기준이 달라 미국 회사와 직접 비교하면 안 됩니다. 일부 외국 회사는 US GAAP 로 보고하며 이때는 미국 회사와 같은 방식으로 처리합니다. 6-K(수시 보고)에 있는 재무 숫자는 쓰지 않습니다(정기보고서만).
- 같은 회사의 주식 종류가 여럿(예: GOOG·GOOGL)이면 회사 한 곳의 재무를 둘 다 같이 보여 줍니다. PER 은 가격이 가장 긴 종목 하나의 가격으로 계산됩니다.
- 한 회사가 보고서 안에서 쓴 태그가 표에 없으면 그 항목은 빕니다(회사 고유 확장 태그는 쓰지 않습니다).
- PER·PSR 은 공시일 종가와 EPS·주식 수로 계산한 참고용 숫자이며, 분할이 있었던 종목은 당시 값 기준입니다.
- 정정 공시 때문에 같은 기간에 여러 줄이 있을 수 있습니다(전체 기간의 약 절반이 둘 이상: 재작성뿐 아니라 항목마다 처음 공시된 날이 다른 경우도 포함). 최신 값만 필요하면 가장 최근 `filed` 줄을 쓰세요.

## 수집하지 않는 것 (유료 자료)

**애널리스트 예상치와 어닝 서프라이즈(예상 대비 실적 차이)** 는 유료 데이터 공급자의 자료라서 긁어 오지 않습니다. 이 저장소는 회사가 낸 실제 보고 숫자만 모읍니다. (실적 발표일과 발표 직후 주가 반응은 `docs/EARNINGS_MOVES.md` 의 별도 자료입니다.)

## 종목 화면에서

종목을 검색하면 "재무제표 (최근 5년·8분기)" 카드가 나옵니다.

- 연간 5년, 분기 8개 표(매출·영업이익·순이익·EPS·잉여현금흐름·부채·현금)와 매출·순이익 막대 그래프.
- 주요 비율: 마진, 성장률, 부채비율, 유동비율, ROE, PER, PSR.
- **출처(SEC 공시)** 와 **최근 공시일 기준**이 카드 위에 적힙니다. 값은 가장 최근 공시 기준입니다.
- 외국 회사는 있는 것만 보여 주고 이유를 적습니다. 자료가 없으면 이유를 적습니다(최근 상장, 파생 증권, ETF 는 해당 없음 등).
- 화면은 미리 계산한 작은 파일(`data/financials_summary.csv.gz`, 약 3MB)만 읽고 캐시하므로 빠릅니다. 이 파일에는 현재 상장 종목의 연간 최근 5개·분기 최근 8개, 핵심 항목만 천 단위로 담습니다.

## 쓰는 법

```python
from data_warehouse import load

load("financials", cik=320193, ptype="Y")                       # 애플 연간 재무표 (공시 버전 전부)
load("financials", cik=320193, filed_before="2022-01-01")        # 그 날짜까지 알려진 것만 (시점 정확)
load("financials_facts", cik=320193, field="revenue")            # 매출의 원래 태그·서식·공시일
```

```
python collect_financials.py build          # 창고 sec_facts 에서 처음부터 다시 만들기 (이어하기 가능, 인터넷 안 씀, 약 5분)
python collect_financials.py weekly         # 새 공시 회사만 갱신 (SEC User-Agent 환경 변수 필요)
python collect_financials.py weekly --dry-run   # 어떤 회사를 받을지만 보기
python collect_financials.py summary        # 사이트용 요약 파일만 다시 쓰기
python collect_financials.py coverage       # 항목별 채워진 비율
```

## 매주 갱신은 어떻게

주간 업데이트(`weekly_update.py`)의 `financials` 단계(창고 단계 바로 뒤)가 합니다. 다른 단계와 격리되어 있어 실패해도 나머지에 영향이 없습니다.

1. SEC 가 매일 만드는 공시 색인(`daily-index`)에서 지난번 처리일 4일 전부터 오늘까지 10-K·10-Q·20-F·40-F(와 정정본)를 낸 회사를 찾습니다.
2. 우리 대상 회사만 골라 그 회사의 companyfacts(`data.sec.gov/api/xbrl/companyfacts`)를 받아 같은 규칙으로 다시 계산하고 창고의 그 회사 줄을 바꿔 끼웁니다.
3. 사이트용 요약을 다시 씁니다(내용이 같으면 파일 바이트도 같습니다).

SEC 요청은 초당 4건 이하(SEC 한도는 10건)로 느리게 보내고, SEC User-Agent 는 환경 변수 `STOCK_TREND_SEC_USER_AGENT` 에서만 읽으며 어디에도 기록하지 않습니다(없으면 이 단계는 건너뜁니다). 시간 제한(45분)에 걸리면 못 받은 회사는 다음 주에 이어서 합니다. 분기에 한 번 창고 `sec_facts` 를 SEC 일괄 파일로 새로 받을 때는 `python collect_financials.py build` 로 다시 만들 수 있습니다.

`companyfacts` API 가 회사별 전체 이력을 한 번에 주기 때문에, 회사 사이를 가로질러 보는 `frames` API 는 쓰지 않았습니다(같은 숫자를 더 많은 요청으로 받게 됩니다).

## 저장소·창고 크기

- 창고에 늘어난 것: `financials` 85MB + `financials_facts` 52MB, 합쳐서 약 137MB.
- 저장소에 늘어난 것: `data/financials_summary.csv.gz` 약 3.0MB, `data/financials_status.csv.gz` 약 0.09MB. 같은 내용이면 같은 파일이 되도록 압축합니다. 새 보고서가 나온 주에는 파일이 바뀌어 깃에 그만큼 새로 쌓입니다(매주 바뀐다고 가정하면 최대 연 150MB 정도).
