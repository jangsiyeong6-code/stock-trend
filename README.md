# 검색량 급증 vs SPY

구글 트렌드 검색량이 갑자기 늘어난 다음 주에 AMD·NVDA·TSLA 주가가 시장(SPY)보다 더 올랐는지 확인하는 Streamlit 앱이에요.

## 다음 주 성과 계산

급증한 주의 마지막 미국 거래일 종가를 기준으로 다음 주 마지막 거래일 종가까지의
변화를 계산합니다. 종목과 SPY 모두 NYSE 거래 일정에서 정한 같은 날짜의
배당·분할 조정 종가를 사용합니다. 휴장으로 금요일 거래가 없으면 그 주의 마지막
거래일을 사용합니다. 그 날짜의 종가가 없거나 종료 거래일 장이 아직 끝나지
않았으면 해당 수익률은 비워 둡니다. 초과수익률은 종목 수익률에서 SPY 수익률을
뺀 값이며, 양수일 때만 SPY 초과로 셉니다.

Streamlit의 **추가 표본** 페이지에서 `data/new_spikes*.csv`에 기록된 급증 사례의
수익률과 실적주 여부를 볼 수 있습니다.

## 폴더 구성

| 파일 | 설명 |
|---|---|
| `app.py` | 웹 화면 (Streamlit 앱) |
| `analysis.py` | 급증 찾기와 수익률 계산 |
| `data/AMD.csv`, `data/NVDA.csv`, `data/TSLA.csv` | 구글 트렌드 주간 검색량 (앱이 읽는 파일) |
| `data/spikes.csv`, `data/news_classification.csv` | 급증한 주 목록과 그 주의 뉴스 정리 (참고 자료) |

## 처음 실행하는 방법 (Windows)

### 1. 준비물 설치

- **Python 3.10 이상**: https://www.python.org/downloads/
  설치 첫 화면에서 **"Add python.exe to PATH"를 꼭 체크**하세요.
- **Git**: https://git-scm.com/download/win (설치 중 옵션은 기본값 그대로 두면 돼요)

### 2. 프로젝트 내려받기

PowerShell을 열고(시작 메뉴에서 "PowerShell" 검색) 아래를 한 줄씩 붙여 넣고 Enter를 누르세요.

> **주의:** OneDrive 안의 폴더(바탕 화면, 문서 등)는 피하세요. Git과 OneDrive가 동시에 파일을 건드리면 충돌이 생길 수 있어요.

```powershell
mkdir C:\projects -Force
cd C:\projects
git clone https://github.com/Kst0302/stock-trend.git
cd stock-trend
```

비공개 저장소라서, 먼저 이메일로 온 **협업자 초대를 수락**해야 내려받을 수 있어요. `git clone` 중 로그인 창이 뜨면 본인 GitHub 계정으로 로그인하세요.

### 3. 필요한 패키지 설치 (처음 한 번만)

```powershell
python -m pip install -r requirements.txt
```

### 4. 앱 실행

```powershell
python -m streamlit run app.py
```

잠시 후 브라우저가 자동으로 열려요. 열리지 않으면 화면에 나온 주소(보통 http://localhost:8501)를 브라우저에 붙여 넣으세요.
앱을 끄려면 PowerShell 창에서 **Ctrl + C**를 누르세요.

> 처음 실행할 때는 인터넷에서 주가를 받아오느라 시간이 조금 걸려요(yfinance 사용).

## 데이터 갱신

저장소의 뉴스 분류와 검색량 CSV를 그대로 사용해 최신 Yahoo Finance 수정 종가로
v3·v4 결과 CSV와 요약 문서의 검토본을 만듭니다. 새 폴더 이름을 사용하세요.

```powershell
python returns_v3_v4.py --output-dir ../stock-trend-refresh
```

검토본의 표본 수와 빈칸 사유를 확인하고, 기존 결과와 대조한 뒤 결과 CSV와 요약
문서를 함께 반영합니다. 확인할 종가가 없는 행은 빈칸과 사유를 유지합니다.

검색량은 [Google Trends CSV 내보내기](https://support.google.com/trends/answer/4365538)로
별도 확보합니다. `data/DATA_LOG.md`의 종목별 검색어·지역·검색 유형에 맞춰 동일한
범위의 전체 시계열을 다시 받고, 해당 기간과 검색 조건을 기록합니다. 다운로드 기간에
따라 0~100 척도가 달라질 수 있어 다른 기간으로 내보낸 지수는 이어 붙이지 않습니다.
신규 뉴스 분류에는 게시일과 원문 링크를 기록하고, 실제 확보한 자료를 검토한 뒤 반영합니다.
[Google Trends API](https://developers.google.com/search/apis/trends)는 알파 접근 승인이
필요합니다.

## 같이 작업하는 방법

작업 시작 전에 항상 최신 내용을 먼저 받아오세요.

```powershell
git pull
```

수정한 뒤 올리기:

```powershell
git add .
git commit -m "무엇을 바꿨는지 짧게"
git push
```

## 문제가 생기면

- **`python`을 찾을 수 없다고 나올 때**: Python 설치 때 "Add to PATH"를 체크하지 않은 경우예요. Python을 다시 설치하면서 체크하세요.
- **`No module named ...` 오류**: 3단계(`python -m pip install -r requirements.txt`)를 다시 실행하세요.
- **주가 데이터 오류**: 인터넷 연결을 확인하고 잠시 뒤 다시 실행하세요.
- **비밀 키 파일**(`.env`, `.streamlit/secrets.toml`)은 `.gitignore`에 들어 있어서 GitHub에 올라가지 않아요. 필요하면 서로 따로 전달하세요.
