# SafeSite AI - 데모 시작 스크립트
# - Django 서버 + ngrok 터널을 한 번에 띄움
# - 종료할 땐 stop_demo.ps1 실행

$ErrorActionPreference = "Continue"
$root = Split-Path -Parent $MyInvocation.MyCommand.Definition
$venv = Join-Path $root ".venv\Scripts\Activate.ps1"
$webapp = Join-Path $root "webapp"

# ngrok 경로 찾기 (PATH 또는 winget 기본 경로)
$ngrok = (Get-Command ngrok -ErrorAction SilentlyContinue).Source
if (-not $ngrok) {
    $ngrok = "C:\Users\user\AppData\Local\Microsoft\WinGet\Packages\Ngrok.Ngrok_Microsoft.Winget.Source_8wekyb3d8bbwe\ngrok.exe"
}
if (-not (Test-Path $ngrok)) {
    Write-Host "[ERROR] ngrok 을 찾을 수 없습니다. winget install Ngrok.Ngrok 실행 후 다시 시도하세요." -ForegroundColor Red
    Read-Host "Enter 를 누르면 종료"
    exit 1
}

# Authtoken 등록 여부 확인
$ngrokConfig = Join-Path $env:LOCALAPPDATA "ngrok\ngrok.yml"
if (-not (Test-Path $ngrokConfig)) {
    Write-Host ""
    Write-Host "===========================================================" -ForegroundColor Yellow
    Write-Host " ngrok authtoken 이 아직 등록되지 않았습니다." -ForegroundColor Yellow
    Write-Host ""
    Write-Host "  1) https://dashboard.ngrok.com/get-started/your-authtoken 접속" -ForegroundColor Cyan
    Write-Host "  2) 토큰 복사 후 아래 칸에 붙여넣고 Enter" -ForegroundColor Cyan
    Write-Host "===========================================================" -ForegroundColor Yellow
    $token = Read-Host "  authtoken"
    if ($token) {
        & $ngrok config add-authtoken $token
    } else {
        Write-Host "[ERROR] 토큰이 비어있습니다. 종료합니다." -ForegroundColor Red
        exit 1
    }
}

# Django 서버 창 (새 PowerShell)
Write-Host "[1/2] Django 서버 시작..." -ForegroundColor Green
$djangoCmd = @"
`$Host.UI.RawUI.WindowTitle = 'SafeSite AI - Django Server'
Set-Location '$root'
& '$venv'
Set-Location '$webapp'
python manage.py migrate --noinput
python manage.py runserver 0.0.0.0:8000
"@
Start-Process powershell -ArgumentList "-NoExit", "-Command", $djangoCmd

Start-Sleep -Seconds 4

# ngrok 터널 창 (새 PowerShell)
Write-Host "[2/2] ngrok 터널 시작..." -ForegroundColor Green
$ngrokCmd = @"
`$Host.UI.RawUI.WindowTitle = 'SafeSite AI - ngrok Tunnel'
Write-Host '터널을 여는 중... 잠시 후 https://xxxx.ngrok-free.app URL 이 표시됩니다.' -ForegroundColor Cyan
Write-Host '브라우저에서 http://127.0.0.1:4040 으로 들어가면 실시간 요청 로그를 볼 수 있습니다.' -ForegroundColor Cyan
Write-Host ''
& '$ngrok' http 8000 --region=ap
"@
Start-Process powershell -ArgumentList "-NoExit", "-Command", $ngrokCmd

Start-Sleep -Seconds 3

Write-Host ""
Write-Host "===========================================================" -ForegroundColor Green
Write-Host "  데모가 시작되었습니다." -ForegroundColor Green
Write-Host ""
Write-Host "  로컬 접속 : http://127.0.0.1:8000/" -ForegroundColor White
Write-Host "  외부 URL  : ngrok 창에서 확인 (https://xxxx.ngrok-free.app)" -ForegroundColor White
Write-Host "  ngrok UI  : http://127.0.0.1:4040/" -ForegroundColor White
Write-Host ""
Write-Host "  종료하려면 stop_demo.ps1 실행 또는 두 PowerShell 창 닫기" -ForegroundColor Yellow
Write-Host "===========================================================" -ForegroundColor Green
Write-Host ""

# ngrok URL 자동 추출 (4040 API 사용) - 약간 기다린 후
Start-Sleep -Seconds 5
try {
    $resp = Invoke-RestMethod -Uri "http://127.0.0.1:4040/api/tunnels" -ErrorAction Stop
    $publicUrl = $resp.tunnels | Where-Object { $_.proto -eq "https" } | Select-Object -First 1 -ExpandProperty public_url
    if ($publicUrl) {
        Write-Host "🌐 외부 접속 URL : $publicUrl" -ForegroundColor Magenta
        Set-Clipboard -Value $publicUrl
        Write-Host "   (클립보드에 복사되었습니다 - Ctrl+V 로 붙여넣기)" -ForegroundColor DarkGray
    }
} catch {
    Write-Host "(ngrok URL 자동 감지 실패 - ngrok 창에서 직접 확인하세요)" -ForegroundColor DarkGray
}

Write-Host ""
Read-Host "Enter 를 누르면 이 창을 닫습니다 (서버는 계속 실행)"
