@echo off
setlocal
cd /d "%~dp0"

echo === 同步到 GitHub: hog-price-empirical-analysis ===
git add -A
git diff --cached --quiet
if %errorlevel%==0 (
    echo [!] 工作区没有新改动，无需同步
    goto :end
)

if "%~1"=="" (
    git commit -m "update: %date% %time%"
) else (
    git commit -m "%~1"
)

git push origin HEAD
if %errorlevel%==0 (
    echo [OK] 已同步到 GitHub
    git --no-pager log --oneline -1
) else (
    echo [X] 推送失败，请检查网络或代理设置
)

:end
echo.
pause
