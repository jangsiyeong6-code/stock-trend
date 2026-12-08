# 검색량 급증과 다음 주 성과

미국 Google Trends에서 종목 검색 관심이 급증한 주를 찾고, 다음 주까지의 종목 성과를 SPY와 비교하는 Streamlit 앱입니다. **자료 보기**에서 전체 대시보드와 보관된 검색량, 그래프, 과거 사례, 추가 표본을 열 수 있습니다. **갱신 데이터**에서는 가져온 CSV, 연결된 보도자료, 과거 성과를 같은 종목과 미국 동부 기준일로 확인할 수 있습니다.

## 처음 실행하기

Python 3.12 이상과 Git을 설치한 뒤, 저장소에 접근할 수 있는 계정으로 내려받습니다. PowerShell에서 실행하세요.

```powershell
git clone https://github.com/Kst0302/stock-trend.git
cd stock-trend
python -m pip install -r requirements.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

브라우저에서 `http://localhost:8501`을 엽니다. 종료하려면 PowerShell에서 Ctrl+C를 누르세요. 과거 주가 조회에는 인터넷 연결이 필요합니다.

## 최신 공식 뉴스

홈 화면에서 미국 종목 코드 또는 회사명을 입력하고 **검색**을 누르면 최신 공식 뉴스, 조회 완료 시각, 같은 이유의 과거 사례 비교가 표시됩니다. AMD, NVDA, AAPL, MSFT, TSLA는 SEC 종목 목록에 접속할 수 없어도 등록된 영문·한글 회사명 또는 종목 코드로 검색할 수 있습니다. 최신 발행사 피드는 AMD, NVDA, AAPL, MSFT에 제공됩니다. TSLA는 검증된 CIK로 SEC 제출 API를 조회합니다. MSFT의 최신 발행사 자료는 Microsoft Source 보도자료 RSS에서 가져오며, 공개 시각은 RSS의 시간대 포함 게시 시각을 사용합니다. [Microsoft Source 보도자료](https://news.microsoft.com/source/tag/press-releases/) 다른 종목은 SEC 공식 종목 목록의 코드 또는 회사명이 정확히 일치해야 합니다. 회사명이 여러 종목에 해당하면 원하는 코드를 입력하세요. SEC 조회는 검증된 CIK가 있으면 제출 API를 직접 요청하고, 다른 종목은 공식 종목 목록에서 CIK를 확인합니다. 출처별 최근 자료를 최대 10건 표시하며, 접속 실패도 출처별로 표시합니다. SEC 요청에는 `STOCK_TREND_SEC_USER_AGENT` 환경 변수로 운영 주체와 연락처를 설정할 수 있습니다. 앱은 프로세스 안에서 SEC 요청 간격을 제한합니다. [SEC EDGAR API](https://www.sec.gov/search-filings/edgar-application-programming-interfaces) · [SEC 접근 정책](https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data)

**과거 공식 자료 조회**에서 날짜와 페이지를 선택하면 현재 피드와 별도로, 선택한 연도의 발행사 보관 페이지와 해당 날짜의 SEC 일별 공개 색인을 요청합니다. AMD 보관 페이지는 시간대를 포함한 공개 시각을 제공합니다. Apple·NVIDIA 보관 페이지의 날짜만 있는 항목은 가능한 시간대 전체를 공개 구간으로 사용합니다. SEC 날짜는 해당 공시가 포함된 공개 색인의 날짜이며, 색인 응답의 `Last-Modified`로 공개 확인 상한을 잡습니다. 이 헤더가 없으면 공시는 목록에 남고 비교에 필요한 공개 구간은 미확인으로 표시됩니다. SEC 접수 시각과 Apple Atom 업데이트 시각은 별도 열에서 확인할 수 있습니다. Apple 피드에 게시 시각이 없으면 업데이트 시각만 표시합니다. [AMD IR](https://ir.amd.com/news-events/press-releases) · [Apple Newsroom](https://www.apple.com/newsroom/archive/) · [NVIDIA Newsroom](https://nvidianews.nvidia.com/news?c=21926) · [SEC 일별 색인](https://www.sec.gov/Archives/edgar/daily-index/)

과거 비교는 같은 종목과 유형에서 공식 자료의 공개 구간이 급증 주 안에 있고, 다음 주에 실제로 검색 지수를 확인할 수 있었던 사례를 집계합니다. 급증 판정은 기본 8주·2배·최소 5 기준을 적용합니다. 다운로드 날짜만 있으면 미국 동부 기준 다음 날 0시를 사용합니다. 가져온 파일은 원본 해시와 함께 기록한 가져오기 시각도 확인합니다. 최근 CSV로 본 오래된 지수에는 과거에 확보했다는 근거가 필요합니다. 진입은 급증 주 바로 다음 주에서 신호 이후의 첫 NYSE 종가이고, 종료는 그 주의 마지막 예정 종가입니다. 구간의 종목과 SPY 수정 종가가 모두 필요합니다. 선택한 자료의 공개 구간 시작 전에 완료된 비교를 집계합니다. 결과는 SPY 초과 건수/비교 가능 건수와 검증에 사용한 출처를 표시합니다. 20건 미만이면 표본 경고를 표시합니다. [검색 자료 출처 기록](data/DATA_LOG.md)

## 데이터를 갱신하는 순서

### 1. Google Trends에서 CSV를 내려받기

Google Trends에서 `AAPL stock`처럼 종목 하나를 검색합니다. **미국**, **웹 검색**, **모든 카테고리**를 선택하고, 시간에 따른 관심도 그래프가 주간 간격으로 표시되는 기간을 고릅니다. CSV와 공유 링크를 함께 저장합니다. 다른 기간에 내려받은 지수는 척도가 달라질 수 있으므로, 매번 사용할 전체 기간을 한 파일로 받습니다. [Google Trends CSV 내보내기 안내](https://support.google.com/trends/answer/4365538)

PowerShell에서 이번 갱신에 사용할 폴더를 정하고 실제 파일 경로, 공유 링크, 다운로드 날짜를 입력합니다.

```powershell
$env:STOCK_TREND_SNAPSHOT = Join-Path (Get-Location) "refresh-data\$(Get-Date -Format yyyy-MM-dd)"
$csv = Read-Host "내려받은 CSV 경로"
$url = Read-Host "Google Trends 공유 링크"
$downloaded = Read-Host "실제 다운로드 날짜 (YYYY-MM-DD)"
python import_trends.py "$csv" --ticker AAPL --downloaded-on "$downloaded" --source "$url"
```

CSV는 종목 한 개의 미국 주간 내보내기 형식이어야 합니다. 일요일 시작일, 연속된 주, 검색 지수 범위, 중복 주를 검사합니다. 같은 폴더에 동일 종목을 다시 가져오면 오류를 표시하므로 새 갱신 폴더를 사용하세요. 폴더에는 원래 CSV와 출처·다운로드일·해시 기록이 저장됩니다. 다운로드 당시 진행 중이던 주는 급증 계산에서 제외합니다.

### 2. 연결된 보도자료 가져오기

같은 PowerShell 창에서 실행합니다. 시작일은 확인할 검색량 기간의 시작일에 맞춥니다.

```powershell
$since = Read-Host "조회 시작일 (YYYY-MM-DD)"
$through = Read-Host "조회 종료일 (YYYY-MM-DD)"
python refresh_news.py --ticker AAPL --since "$since" --through "$through"
```

현재 자동 연결은 미국 법무부 공식 보도자료의 AAPL 검색입니다. 명령 끝에 `--include-blog`를 붙이면 같은 기간의 공식 블로그도 확인합니다. 회사명이 제목에 명시된 항목의 제목, 게시일, 문서 ID, 원문 주소를 저장합니다. 일반 기사·소셜 게시글은 이용 권한과 접근 방법이 확인된 출처가 필요합니다. 미국 법무부 항목은 규제·법 집행 관련 공식 자료 목록에 표시합니다. 방향성 표현 분석은 보관 뉴스 요약과 직접 입력한 글에 제공됩니다. [미국 법무부 뉴스 API](https://www.justice.gov/developer) · [미국 법무부 이용 정책](https://www.justice.gov/legalpolicies)

### 3. 같은 기준일로 화면 확인하기

위 명령을 실행한 PowerShell 창에서 앱을 시작하거나 다시 시작합니다. **갱신 데이터 한눈에 보기**에서 검색량 자료, 종목, 공통 기준일을 선택합니다. 검색량과 보도자료는 선택한 주를 보여주고, 과거 성과 표는 같은 종목의 기준일까지의 신규 급증 사례를 집계합니다. 조회 기간과 비교 가능한 건수를 함께 확인하세요.

수익률은 급증 주 마지막 NYSE 거래일의 배당·분할 조정 종가부터 다음 주 마지막 거래일의 조정 종가까지 계산합니다. 종목과 SPY는 같은 날짜를 사용합니다. 두 종가가 없거나 종료 거래일 장이 아직 끝나지 않았으면 초과수익률은 빈칸입니다.

## 보관된 v3·v4 요약 다시 만들기

이 명령은 저장소의 기존 검색량·뉴스 분류를 읽고 Yahoo Finance에서 새로 받은 종가로 검토본을 만듭니다.

```powershell
python returns_v3_v4.py --output-dir ../stock-trend-refresh
```

검토본의 표본 수, 빈칸 사유, 기존 결과와의 차이를 확인한 뒤 결과 CSV와 요약 문서를 함께 반영합니다. 원본 자료의 수집 조건과 기간은 [데이터 기록](data/DATA_LOG.md)에 있습니다. [Google Trends 공식 API](https://developers.google.com/search/apis/trends)는 알파 접근 승인이 필요하므로 현재 검색량 갱신은 위의 CSV 방식으로 진행합니다. 승인 뒤 확인할 설정과 검증 순서는 [Google Trends API 알파 연동 계획](docs/GOOGLE_TRENDS_ALPHA.md)에 있습니다.

## 문제 확인하기

- 패키지가 없다는 오류가 나면 `python -m pip install -r requirements.txt`를 다시 실행합니다.
- 갱신 화면에 가져온 자료가 없으면 앱을 시작한 PowerShell의 `STOCK_TREND_SNAPSHOT` 경로를 확인합니다.
- 가져오기나 법무부 조회가 실패하면 갱신 화면의 **최근 갱신 기록 (UTC)**에서 이유를 확인합니다. 로컬 갱신 폴더의 `refresh-status/`에도 기록이 남습니다.
- 주가 또는 보도자료 요청이 실패하면 연결을 확인하고 다시 실행합니다.
- 변경 후 테스트는 저장소 폴더에서 `python -m unittest discover -s tests -v`로 실행합니다.
