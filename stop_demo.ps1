# SafeSite AI - 데모 종료 스크립트
# Django 서버와 ngrok 프로세스를 모두 정리

Write-Host "데모 종료 중..." -ForegroundColor Yellow

# ngrok 종료
Get-Process ngrok -ErrorAction SilentlyContinue | ForEach-Object {
    Write-Host "  - ngrok (PID $($_.Id)) 종료" -ForegroundColor DarkGray
    Stop-Process -Id $_.Id -Force
}

# Django (manage.py runserver) 가 실행 중인 python 프로세스 종료
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object {
    $_.CommandLine -like "*manage.py*runserver*"
} | ForEach-Object {
    Write-Host "  - Django runserver (PID $($_.ProcessId)) 종료" -ForegroundColor DarkGray
    Stop-Process -Id $_.ProcessId -Force
}

Write-Host "완료." -ForegroundColor Green
Start-Sleep -Seconds 1
