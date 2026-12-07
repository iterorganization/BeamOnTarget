@echo off
setlocal EnableExtensions
REM =====================================================================
REM  run_em_step_study.bat
REM  EM mode (fields + reactions): compares your current step settings
REM  with a converged reference and with the faster drift-kick-drift
REM  settings, on one beam file. Writes report.md. Double-click it.
REM  Run it from the copy that run_validation.bat set up.
REM =====================================================================

REM ---- Settings: edit these lines if needed ----------------------------
REM Optional: an install this script must never run in (e.g. one used for
REM production runs). Empty = no such check.
set "ORIGINAL="
REM An EM-mode configuration, relative to the copy.
set "CONFIG=config_beamline_example.json"
REM The beam file to use: part of its name (empty = the first one).
set "BEAM="
REM gpu, fast (compiled CPU engine, if present) or standard
set "ENGINE=gpu"
REM Particles per beamlet for every run (empty = as in the config).
REM 1000000 or more gives a noise well below 0.5 %.
set "PARTICLES="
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
if not exist "%ROOT%\tools\gpu_validation\em_step_study.py" goto :no_script

set "ARGS="%CONFIG%" --engine %ENGINE%"
if defined BEAM set ARGS=%ARGS% --beam "%BEAM%"
if defined PARTICLES set ARGS=%ARGS% --particles %PARTICLES%
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
set "OUT=%ROOT%\EM_STEP_STUDY_%STAMP%"

echo.
echo === BeamOnTarget EM step study, in: %ROOT%
echo     5 runs of one beam file: 2 references (small step), current, dkd, dkd+fine.
echo.
"%PY%" tools\gpu_validation\em_step_study.py %ARGS% --out "%OUT%"
if not exist "%OUT%\report.md" goto :no_report
echo.
echo === Done. Report: %OUT%\report.md
start "" notepad "%OUT%\report.md"
goto :end

:not_a_copy
echo ERROR: put this file in your BeamOnTarget copy (the folder with src and install.bat).
goto :fail
:is_original
echo ERROR: this is the ORIGINAL install. Run the study from the copy only.
goto :fail
:no_venv
echo ERROR: no venv in this copy. Run run_validation.bat first.
goto :fail
:no_script
echo ERROR: tools\gpu_validation\em_step_study.py is missing. Extract the update zip again.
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
