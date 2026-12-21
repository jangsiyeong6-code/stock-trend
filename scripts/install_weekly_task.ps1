<#
 매주 토요일 09:00 에 자동 업데이트(weekly_update.py)를 도는 Windows 예약 작업 `stock-trend-weekly-update` 를 만들거나 갱신한다.
 - 전용 복제본이 없으면 만든다 (기본: %LOCALAPPDATA%\stock-trend-weekly\stock-trend) 그리고 requirements 를 설치한다.
 - 콘솔 창 없이 돈다 (wscript + .vbs). 놓친 시간은 PC 가 켜진 뒤 바로 돈다 (StartWhenAvailable), 네트워크가 있을 때만.
 - SEC User-Agent 는 사용자 환경 변수 STOCK_TREND_SEC_USER_AGENT 에서만 읽힌다 (이 스크립트는 값을 읽거나 저장하지 않는다).
 실행:  powershell -ExecutionPolicy Bypass -File scripts\install_weekly_task.ps1
 지우기: scripts\uninstall_weekly_task.ps1
#>
param(
    [string]$Python = "C:\Users\jsy03\AppData\Local\Python\pythoncore-3.15-64\python.exe",
    [string]$Base = (Join-Path $env:LOCALAPPDATA "stock-trend-weekly"),
    [string]$RepoUrl = "https://github.com/jangsiyeong6-code/stock-trend.git",
    [string]$TaskName = "stock-trend-weekly-update",
    [string]$Time = "09:00"
)
$ErrorActionPreference = "Stop"
if (-not (Test-Path $Python)) { throw "Python 을 찾을 수 없습니다: $Python" }
$clone = Join-Path $Base "stock-trend"
New-Item -ItemType Directory -Force $Base | Out-Null

if (-not (Test-Path (Join-Path $clone ".git"))) {
    Write-Host "전용 복제본을 만듭니다: $clone"
    git clone $RepoUrl $clone
    if ($LASTEXITCODE -ne 0) { throw "git clone 실패" }
} else {
    Write-Host "전용 복제본이 이미 있습니다: $clone"
}
Write-Host "필요한 패키지를 설치합니다 (requirements.txt + pytest, requests)"
& $Python -m pip install --quiet -r (Join-Path $clone "requirements.txt") pytest requests
if ($LASTEXITCODE -ne 0) { throw "pip install 실패" }

# 콘솔 창 없이 실행하는 .vbs (수집기 collector.vbs 와 같은 방식). 로그는 복제본의 .weekly 폴더 (git 밖).
$vbs = Join-Path $Base "weekly.vbs"
$log = Join-Path $clone ".weekly\scheduler.log"
$cmd = 'cmd.exe /c cd /d ""{0}"" && ""{1}"" -u weekly_update.py --clone ""{0}"" >> ""{2}"" 2>&1' -f $clone, $Python, $log
New-Item -ItemType Directory -Force (Join-Path $clone ".weekly") | Out-Null
@(
    'Set sh = CreateObject("WScript.Shell")',
    ('sh.Run "{0}", 0, True' -f $cmd)
) | Set-Content -Path $vbs -Encoding ASCII

$action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument ('"{0}"' -f $vbs) -WorkingDirectory $clone
$trigger = New-ScheduledTaskTrigger -Weekly -DaysOfWeek Saturday -At $Time
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable `
    -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -MultipleInstances IgnoreNew `
    -ExecutionTimeLimit (New-TimeSpan -Hours 6)
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger $trigger -Settings $settings `
    -Description "stock-trend 주간 자동 업데이트 (토 $Time). 끄기: scripts\uninstall_weekly_task.ps1" -Force | Out-Null

Write-Host "완료: 예약 작업 '$TaskName' (매주 토요일 $Time, 놓치면 켜진 뒤 바로)."
Write-Host "지금 한 번 시험하려면:  Start-ScheduledTask -TaskName $TaskName"
Write-Host "아무것도 바꾸지 않는 확인:  $Python weekly_update.py --clone `"$clone`" --dry-run"
