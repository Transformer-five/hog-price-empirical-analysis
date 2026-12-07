@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

git add -A
git diff --cached --quiet
if %errorlevel%==0 (
    echo [!] 工作区没有新改动，无需同步
    goto :end
)

for /f "tokens=1-2 delims= " %%a in ("%date%") do set d=%%a %%b
if "%~1"=="" (
    git commit -m "update: %date% %time%"
) else (
    git commit -m "%~1"
)

git push origin HEAD
if %errorlevel%==0 (
    echo [OK] 已同步到 GitHub
) else (
    echo [X] 推送失败，请检查网络或代理
)

:end
echo.
pause
