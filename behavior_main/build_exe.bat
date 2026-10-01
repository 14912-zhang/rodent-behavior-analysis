@echo off
rem Build BehaviorPlatform.exe with PyInstaller (run from behavior_main/)
rem Uses the "yolo" conda environment explicitly (has torch+cu121, ultralytics, PyInstaller).
rem Full PyInstaller output is written to build_log.txt next to this script.
setlocal
set PY=C:\Users\24690\anaconda3\envs\yolo\python.exe
set LOG=%~dp0build_log.txt
cd /d "%~dp0"

rem --- sanity checks ---------------------------------------------------------
if not exist "%PY%" (
    echo ERROR: python not found: %PY%
    pause
    exit /b 1
)
if not exist BehaviorPlatform.spec (
    echo ERROR: BehaviorPlatform.spec not found in %CD%
    pause
    exit /b 1
)

rem Warn if less than 10 GB free on the current drive (torch build needs ~8-12 GB)
for /f "usebackq" %%A in (`powershell -NoProfile -Command "[int]((Get-PSDrive D).Free/1GB)"`) do set FREE_GB=%%A
echo Free space on D:: %FREE_GB% GB
if defined FREE_GB if %FREE_GB% LSS 10 (
    echo WARNING: less than 10 GB free - the build needs roughly 8-12 GB and may fail.
)

rem --- build -----------------------------------------------------------------
echo Building... this takes 5-15 minutes. Full output goes to build_log.txt
"%PY%" -m PyInstaller --noconfirm --clean BehaviorPlatform.spec > "%LOG%" 2>&1
set RC=%ERRORLEVEL%

echo.
echo ===== build_log.txt (last 40 lines) =====
powershell -NoProfile -Command "Get-Content '%LOG%' -Tail 40"
echo ===== end of output =====

if not "%RC%"=="0" (
    echo.
    echo Build FAILED ^(exit code %RC%^). Full log: %LOG%
    pause
    exit /b 1
)

echo.
echo Build OK: dist\BehaviorPlatform\BehaviorPlatform.exe
pause
