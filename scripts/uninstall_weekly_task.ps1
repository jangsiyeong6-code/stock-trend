<#
 주간 자동 업데이트 예약 작업 `stock-trend-weekly-update` 를 지운다. 복제본·로그는 지우지 않는다(원하면 -RemoveFiles).
 실행:  powershell -ExecutionPolicy Bypass -File scripts\uninstall_weekly_task.ps1
#>
param(
    [string]$TaskName = "stock-trend-weekly-update",
    [string]$Base = (Join-Path $env:LOCALAPPDATA "stock-trend-weekly"),
    [switch]$RemoveFiles
)
$ErrorActionPreference = "Stop"
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
    Write-Host "예약 작업 '$TaskName' 을 지웠습니다."
} else {
    Write-Host "예약 작업 '$TaskName' 이 없습니다."
}
if ($RemoveFiles -and (Test-Path $Base)) {
    Remove-Item -Recurse -Force $Base
    Write-Host "폴더를 지웠습니다: $Base"
}
