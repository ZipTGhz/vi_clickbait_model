@echo off
chcp 65001 > nul
title Dừng VN Anti-Clickbait Server
cd /d "%~dp0"

if "%PORT%"=="" set PORT=7860

echo =====================================================================
echo  ĐANG DỪNG TIẾN TRÌNH SERVER TRÊN CỔNG %PORT%...
echo =====================================================================

set FOUND=0
for /f "usebackq delims=" %%a in (`powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | Where-Object { $_ -gt 0 }"`) do (
    set FOUND=1
    echo Đang dừng tiến trình Server PID: %%a...
    taskkill /f /pid %%a > nul 2>&1
)

echo.
if "%FOUND%"=="1" (
    echo [XONG] Đã dừng tiến trình server đang lắng nghe trên cổng %PORT%.
) else (
    echo [THÔNG BÁO] Không tìm thấy tiến trình server nào đang lắng nghe trên cổng %PORT%.
)
timeout /t 2 > nul
