@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ================================================================
echo   CRAG-LRL 2.0  (1=demo 2=full experiments 3=menu)
echo ================================================================
set /p choice=1/2/3 + Enter:
if "%choice%"=="1" goto demo
if "%choice%"=="2" goto bench
goto menu
:demo
python run_demo.py --demo all
pause
exit /b
:bench
python run_all.py
pause
exit /b
:menu
python run_demo.py
pause
exit /b