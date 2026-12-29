# 매주 자동 업데이트

이 PC가 매주 토요일 오전 9시에 데이터를 스스로 새로 고치고, 문제가 없으면 GitHub에 올립니다. 올라가면 Streamlit Cloud 앱이 알아서 다시 배포됩니다. 사람이 할 일은 없습니다.

GitHub Actions(클라우드)는 쓰지 않습니다. 구글이 클라우드 서버를 막고, SEC에 보내는 User-Agent(환경 변수 `STOCK_TREND_SEC_USER_AGENT`)는 이 PC에만 두기 때문입니다. 이 값은 화면·로그·GitHub 어디에도 남기지 않습니다.

## 무엇이 언제 도나

토요일 09:00에 PC가 꺼져 있거나 인터넷이 없었다면, 켜지고 인터넷이 연결된 뒤 바로 돕니다. 한 번에 한 개만 돕니다.

순서는 이렇습니다. 한 단계가 실패해도 나머지는 계속 돕니다.

1. **가격**: 이미 가진 종목의 새로 끝난 주 가격을 붙입니다. (Yahoo Finance)
2. **구글 트렌드**: 구글이 응답하는지만 확인합니다. 따로 도는 트렌드 수집기가 켜져 있으면 건드리지 않고 건너뜁니다. 지금 방식으로는 종목의 '이번 주 값만' 더할 수 없어서(구글이 조회 기간마다 눈금을 다시 잡습니다), 새 검색량은 기존 수집기가 모은 파일을 합칠 때 들어갑니다.
3. **뉴스 원인**: 새로 생겼거나 아직 비어 있는 급증 주의 원인을 `update_v6.py --gnews`로 찾습니다. 최대 90분만 쓰고, 못 한 주는 다음 주에 이어서 합니다. 구글이 막으면 받은 데까지만 저장하고 멈춥니다.
4. **종이 거래 기록**: `research/paper_tracker.py`로 가상 포트폴리오 한 줄을 추가합니다. (실제 주문 없음)
5. **내부자 거래**(`insider`): 종목별 발행주식수와 SEC 내부자 거래(Form 4) 분기 자료를 새로 받습니다. SEC User-Agent 가 없으면 건너뜁니다. 분기 자료라서 분기가 끝나고 SEC 가 올린 뒤에야 새 행이 생깁니다.
6. **공매도**(`short`): FINRA 격주 공매도 잔고와 일별 공매도 거래량을 새로 붙입니다. SEC 키가 필요 없습니다. (발행주식수는 5번 결과를 씁니다.)
7. **13F 기관 보유**(`f13`): SEC 13F 분기 자료를 새로 받습니다. 이것도 User-Agent 가 없으면 건너뜁니다. 자세한 설명은 [새 자료 B](NEW_DATA_SHORT_INSIDER_13F.md).
8. **공시 사건 · 재무**(`filings`): SEC 가 매일 만드는 일괄 파일(합쳐서 약 3GB, 받는 데 몇 분)로 지연 신고·8-K 항목·증자 공시와 분기 실적·재무를 새로 만듭니다. User-Agent 가 없으면 건너뜁니다.
9. **시장 포지셔닝**(`market`): CBOE VIX 기간구조와 CFTC 선물 포지션을 새로 받습니다. SEC 키가 필요 없습니다. 자세한 설명은 [새 자료 C](NEW_DATA_FILINGS_EARNINGS.md).
10. **위키백과 조회수**(`wikipedia`): 종목마다 받은 마지막 주 뒤만 이어 받고 급증 주를 다시 뽑습니다(40분 시간 상자, 큰 종목부터). 연결표가 없거나 위키미디어가 막으면 건너뜁니다. [새 자료 A](NEW_DATA_WIKI_MACRO.md).
11. **거시지표**(`macro`): FRED 12개 지표의 주간 표를 새로 만듭니다. 못 받은 지표는 이전 값을 유지합니다.
12. **자료 품질 점검**(`data_quality`): 맨 끝 단계입니다. 가격·폐지·종목 목록·창고를 읽기만 하고 `data/data_quality_report.txt` 를 쓰며, 새 문제가 늘면 경고만 남깁니다(막지 않음). [자료 품질 점검](DATA_QUALITY.md)
13. **재무제표**(`financials`): 자료 창고 단계 바로 뒤에 돕니다. 지난 며칠 새 10-K·10-Q·20-F·40-F 를 낸 회사만 SEC 에서 다시 받아 창고의 `financials` 를 갱신하고 `data/financials_summary.csv.gz` 를 다시 씁니다(초당 4건 이하로 느리게, 45분 시간 제한). User-Agent 나 창고가 없으면 건너뜁니다. [재무제표](FINANCIALS.md)

마지막으로 테스트를 돌립니다.

- 테스트가 통과했고 바뀐 파일이 데이터 파일(`data/` 아래, 그리고 매번 다시 쓰이는 `docs/NEWS_V6.md`)뿐이면 → `weekly data update 날짜`로 커밋해 `main`에 올립니다.
- 테스트가 실패했거나 다른 파일이 바뀌었으면 → `main`은 건드리지 않고 `auto/weekly-날짜` 브랜치로만 올리고 멈춥니다. GitHub에서 직접 확인하고 합칠지 정해 주세요.
- 작업 폴더가 지저분하거나 `main`이 아니면 아무것도 하지 않고 멈춥니다. 강제로 덮어쓰는(force push) 일은 없습니다.

## 결과는 어디서 보나

작업은 이 PC의 전용 폴더 `%LOCALAPPDATA%\stock-trend-weekly\stock-trend`에서만 합니다 (평소 쓰는 작업 폴더와 별개). 결과 파일은 그 안의 `.weekly` 폴더에 있고 GitHub에는 올라가지 않습니다.

- `.weekly\status.json`: 마지막 실행 시각, 단계별 결과(ok / skipped / failed), 새로 붙은 행 수, 아직 비어 있는 뉴스 주 수(`still_pending_news`)
- `.weekly\weekly-날짜.log`: 자세한 기록
- `.weekly\scheduler.log`: 예약 작업이 남긴 화면 출력

GitHub에서는 `weekly data update …` 커밋이 올라오면 성공입니다.

## 설치 / 확인 / 끄기

처음 한 번 (PowerShell):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_weekly_task.ps1
```

전용 폴더가 없으면 만들고 필요한 패키지를 설치한 뒤 예약 작업 `stock-trend-weekly-update`를 등록합니다. 다시 실행하면 갱신됩니다.

- 아무것도 바꾸지 않고 확인만: `python weekly_update.py --clone "%LOCALAPPDATA%\stock-trend-weekly\stock-trend" --dry-run`
- 지금 바로 한 번 돌리기: `Start-ScheduledTask -TaskName stock-trend-weekly-update`
- **끄기**: `powershell -ExecutionPolicy Bypass -File scripts\uninstall_weekly_task.ps1` (작업 스케줄러에서 `stock-trend-weekly-update`를 지워도 같습니다). 폴더까지 지우려면 `-RemoveFiles`를 붙입니다.

## 알아둘 점

- 가격은 받은 날 기준으로 보정된 값이라, 주식 분할이 생기면 옛 행이 어긋날 수 있습니다. 가끔 `python build_weekly_prices.py --refresh`로 전부 새로 받으세요.
- 새 구글 트렌드 값(새 종목, 새 급증 주)은 별도 트렌드 수집기가 끝나야 늘어납니다. 그 전에는 뉴스 단계가 남은 주를 채우는 일만 합니다.
- 규칙 기반이며 AI/LLM은 쓰지 않습니다.
