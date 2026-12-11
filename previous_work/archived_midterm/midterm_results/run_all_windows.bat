@echo off
cd /d "%~dp0"
py -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
py run_analysis.py
if errorlevel 1 exit /b 1
py linear_regression_benchmark.py
if errorlevel 1 exit /b 1
py verify_results.py
if errorlevel 1 exit /b 1
echo Analyses and checks complete; see resultsigures
pause
