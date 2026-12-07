@echo off
setlocal EnableExtensions
REM =====================================================================
REM  run_benchmark.bat
REM  Measures the ray-mode engines on one of your scenarios: speed of each
REM  phase, GPU speed-up, GPU vs CPU agreement, and noise vs particle count.
REM  Run it from the copy that run_validation.bat set up. Double-click it.
REM
REM  For timings you will quote, run it while the machine is otherwise idle
REM  (no background simulation): the CPU runs share the processor.
REM =====================================================================

REM ---- Settings: edit these lines if needed ----------------------------
REM Optional: an install this script must never run in (e.g. one used for
REM production runs). Empty = no such check.
set "ORIGINAL="
REM A ray-mode configuration, relative to the copy.
set "CONFIG=config_beamline_example.json"
REM The beam file to use: part of its name.
set "BEAM=beamlets_div7_tilt0_oribend0"
REM Extra particles-per-beamlet values for the GPU (noise vs particle count).
set "GPU_PARTICLES=4000000,10000000"
REM 1 = also run the CPU engine on 1 core, like the official engine. Slow:
REM     as long as one of your usual single-core runs.
set "SINGLE_CORE=1"
REM -----------------------------------------------------------------------

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
if exist "%ROOT%\src\beamontarget" goto :root_found
pushd "%ROOT%\..\.."
set "ROOT=%CD%"
popd
:root_found
if not exist "%ROOT%\src\beamontarget" goto :not_a_copy
if /I "%ROOT%"=="%ORIGINAL%" goto :is_original
cd /d "%ROOT%"
set "PY=%ROOT%\venv\Scripts\python.exe"
if not exist "%PY%" goto :no_venv
if not exist "%ROOT%\tools\gpu_validation\benchmark.py" goto :no_script

set "ARGS="%CONFIG%" --beam "%BEAM%""
if defined GPU_PARTICLES set ARGS=%ARGS% --gpu-particles %GPU_PARTICLES%
if "%SINGLE_CORE%"=="1" set "ARGS=%ARGS% --single-core"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
set "OUT=%ROOT%\BENCHMARK_%STAMP%"

echo.
echo === BeamOnTarget benchmark, in: %ROOT%
echo.
"%PY%" tools\gpu_validation\benchmark.py %ARGS% --out "%OUT%"
if not exist "%OUT%\benchmark.md" goto :no_report
echo.
echo === Done. Report: %OUT%\benchmark.md
start "" notepad "%OUT%\benchmark.md"
goto :end

:not_a_copy
echo ERROR: put this file in your BeamOnTarget copy (the folder with src and install.bat).
goto :fail
:is_original
echo ERROR: this is the ORIGINAL install. Run the benchmark from the copy only.
goto :fail
:no_venv
echo ERROR: no venv in this copy. Run run_validation.bat first: it sets everything up.
goto :fail
:no_script
echo ERROR: tools\gpu_validation\benchmark.py is missing. Extract the latest update zip into this copy.
goto :fail
:no_report
echo ERROR: no report was written. Read the messages above.
goto :fail
:fail
echo.
pause
exit /b 1
:end
echo.
pause
exit /b 0
