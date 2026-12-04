@echo off
setlocal EnableExtensions
REM =====================================================================
REM  run_validation.bat
REM  Sets up this COPY of BeamOnTarget with the new engines and checks
REM  them against the results you already have. Double-click it.
REM  Safe to run again: steps already done are skipped.
REM
REM  What it does:
REM    1. refuses to run in the original install
REM    2. makes sure the copy has its OWN Python environment (venv)
REM    3. adds the new code from BeamOnTarget_update_v2.zip if needed
REM    4. installs warp-lang (GPU) and numba (fast EM engine)
REM    5. checks the code location, the GPU and Numba
REM    6. dry run: stops if reference results are missing
REM    7. runs the validation at low priority and opens report.md
REM =====================================================================

REM ---- Settings: edit these lines if needed ----------------------------
REM The original install. This script refuses to run there.
set "ORIGINAL=D:\scharfm1\Documents\Giulio\4 - Exit Scraper\BeamOnTarget-main\BeamOnTarget-main"
REM Configs to validate, relative to the copy, separated by spaces.
REM To also test the fast EM engine add:  CONFIGURATION\ES_CONFIG_MF.json
set "CONFIGS=CONFIGURATION\ES_TEST_RUN.json"
REM Only beam files whose name contains this text (empty = all of them).
set "ONLY="
REM 1 = also time the standard engine once per case (as long as a normal run).
set "CPU_TIMING=0"
REM 1 = run below normal priority, so the background simulation is not slowed.
set "LOW_PRIORITY=1"
REM -----------------------------------------------------------------------

REM The copy's root: this file's folder, or two levels up if it sits in tools\gpu_validation.
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
if exist "%ROOT%\src\beamontarget" goto :root_found
pushd "%ROOT%\..\.."
set "ROOT=%CD%"
popd
:root_found
if not exist "%ROOT%\src\beamontarget" goto :not_a_copy
if not exist "%ROOT%\install.bat" goto :not_a_copy
if /I "%ROOT%"=="%ORIGINAL%" goto :is_original
cd /d "%ROOT%"
set "PY=%ROOT%\venv\Scripts\python.exe"
echo.
echo === BeamOnTarget validation, in: %ROOT%
echo.

REM ---- 2. Own environment ------------------------------------------------
echo [1/6] Python environment
if not exist "%PY%" goto :install_venv
call :code_is_here
if not errorlevel 1 goto :venv_ok
echo       The venv here was copied from another install and runs its code.
echo       Renaming it to venv_copied (nothing is deleted) and installing a new one.
if exist "%ROOT%\venv_copied" goto :venv_copied_exists
ren "%ROOT%\venv" venv_copied
if errorlevel 1 goto :venv_in_use
:install_venv
echo       Installing a new environment for this copy (a few minutes)...
call "%ROOT%\install.bat"
if not exist "%PY%" goto :install_failed
call :code_is_here
if errorlevel 1 goto :still_wrong_code
:venv_ok
echo       OK: this copy has its own environment.

REM ---- 3. New code ---------------------------------------------------------
echo [2/6] New engines in the code
if exist "%ROOT%\src\beamontarget\engine\em_fast.py" if exist "%ROOT%\src\beamontarget\engine\engine_gpu.py" goto :code_ok
set "ZIP="
if exist "%ROOT%\BeamOnTarget_update_v2.zip" set "ZIP=%ROOT%\BeamOnTarget_update_v2.zip"
if not defined ZIP if exist "%USERPROFILE%\Downloads\BeamOnTarget_update_v2.zip" set "ZIP=%USERPROFILE%\Downloads\BeamOnTarget_update_v2.zip"
if not defined ZIP goto :no_zip
echo       Extracting %ZIP%
powershell -NoProfile -ExecutionPolicy Bypass -Command "Expand-Archive -LiteralPath '%ZIP%' -DestinationPath '%ROOT%' -Force"
if not exist "%ROOT%\src\beamontarget\engine\em_fast.py" goto :extract_failed
:code_ok
echo       OK: GPU engine and fast EM engine present.

REM ---- 4. Packages ---------------------------------------------------------
echo [3/6] warp-lang and numba
"%PY%" -c "import warp, numba" >nul 2>&1
if not errorlevel 1 goto :packages_ok
"%PY%" -m pip install warp-lang numba
if errorlevel 1 goto :pip_failed
:packages_ok
echo       OK: packages installed.

REM ---- 5. Checks -----------------------------------------------------------
echo [4/6] Checks
"%PY%" -c "from beamontarget.engine import engine_gpu, em_fast; ok, d = engine_gpu.gpu_status(); okf, df = em_fast.status(); print('      GPU  :', d); print('      Numba:', df); raise SystemExit(0 if ok and okf else 4)"
if errorlevel 1 goto :engines_missing

REM ---- 6. Dry run -----------------------------------------------------------
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "STAMP=%%i"
set "OUT=%ROOT%\GPU_VALIDATION_%STAMP%"
set "DRY=%TEMP%\bot_dryrun_%STAMP%.txt"
echo [5/6] Dry run (checks the reference results exist)
"%PY%" tools\gpu_validation\validate_gpu.py --dry-run %CONFIGS% > "%DRY%" 2>&1
type "%DRY%"
findstr /C:"MISSING" "%DRY%" >nul
if not errorlevel 1 goto :missing_refs
findstr /C:"Traceback" /C:"cannot read config" "%DRY%" >nul
if not errorlevel 1 goto :dry_failed

REM ---- 7. Validation ---------------------------------------------------------
set "ARGS=%CONFIGS% --out "%OUT%""
if defined ONLY set ARGS=%ARGS% --only "%ONLY%"
if "%CPU_TIMING%"=="1" set "ARGS=%ARGS% --cpu"
echo [6/6] Validation runs (results go to %OUT%)
echo       Each beam file runs twice with the new engine. This window shows progress.
if "%LOW_PRIORITY%"=="1" (
    start "" /B /WAIT /BELOWNORMAL "%PY%" tools\gpu_validation\validate_gpu.py %ARGS%
) else (
    "%PY%" tools\gpu_validation\validate_gpu.py %ARGS%
)
if not exist "%OUT%\report.md" goto :no_report
echo.
echo === Done. Report: %OUT%\report.md
start "" notepad "%OUT%\report.md"
goto :end

REM ---- helpers / errors --------------------------------------------------------
:code_is_here
REM errorlevel 0 when this venv imports BeamOnTarget from THIS folder's src.
"%PY%" -c "import os, sys, beamontarget; p = os.path.normcase(os.path.abspath(beamontarget.__file__)); r = os.path.normcase(os.path.join(os.path.abspath(sys.argv[1]), 'src')); raise SystemExit(0 if p.startswith(r) else 3)" "%ROOT%" >nul 2>&1
exit /b %errorlevel%

:not_a_copy
echo ERROR: put this file in your BeamOnTarget copy (the folder with src and install.bat).
goto :fail
:is_original
echo ERROR: this is the ORIGINAL install (%ORIGINAL%).
echo        Run this script from the copy only, so the background simulation is not touched.
goto :fail
:venv_copied_exists
echo ERROR: both venv and venv_copied exist here. Delete venv_copied, then run again.
goto :fail
:venv_in_use
echo ERROR: could not rename the venv folder: a program is using it.
echo        Close any BeamOnTarget window or (venv) prompt opened in this copy, then run again.
goto :fail
:install_failed
echo ERROR: install.bat did not create venv. Read its messages above.
goto :fail
:still_wrong_code
echo ERROR: the new environment still does not use this folder's code. Send Claude this window's text.
goto :fail
:no_zip
echo ERROR: BeamOnTarget_update_v2.zip not found. Put it in %ROOT% or in your Downloads folder.
goto :fail
:extract_failed
echo ERROR: extracting the zip did not add the new engine files.
goto :fail
:pip_failed
echo ERROR: pip could not install warp-lang / numba. Read its messages above.
goto :fail
:engines_missing
echo ERROR: the GPU or Numba is not usable (see the two lines above).
echo        "no CUDA GPU" usually means the NVIDIA driver needs updating.
goto :fail
:missing_refs
echo.
echo STOPPED: some reference results are MISSING (listed above). Nothing was run.
echo          Copy those result folders from the original, or remove that case, then run again.
goto :fail
:dry_failed
echo STOPPED: the dry run failed (see above). Nothing was run.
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
