@echo off
chcp 65001 >nul
setlocal

cd /d "%~dp0"
echo ============================================================
echo   SciGraph v3.0 - Research Paper Assistant Workstation
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python not found in PATH. Please install Python 3.9+ first.
    pause
    exit /b 1
)

set PORT=6006
if not "%SCI_PORT%"=="" set PORT=%SCI_PORT%

echo Starting server at http://127.0.0.1:%PORT%/ ...
echo (Tip: Press Ctrl+C in this window to stop the server.)
echo.

start "" cmd /c "timeout /t 2 /nobreak >nul & start http://127.0.0.1:%PORT%/"
python scripts\web_server.py

pause
