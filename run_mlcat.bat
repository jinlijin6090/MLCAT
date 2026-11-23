@echo off
REM ============================================================
REM  mlcat launcher (Windows)
REM   * Portable build: uses the bundled runtime next to this file,
REM       miniforge3\envs\fairchem_UMA_NEW\python.exe
REM   * Source checkout: falls back to the "python" found on PATH, e.g. from
REM       a prompt where "conda activate mlcat" was run (see README).
REM  All paths are derived from this file's own folder (%~dp0, NOT %CD%).
REM ============================================================
setlocal EnableExtensions
set "HERE=%~dp0"
if "%HERE:~-1%"=="\" set "HERE=%HERE:~0,-1%"

REM settings live in <this folder>\config ; local UMA weights (optional) in
REM <this folder>\model_bundle\models\<model>.pt
set "MLCAT_HOME=%HERE%"
if not defined MLCAT_MODELS_DIR if exist "%HERE%\model_bundle\models" set "MLCAT_MODELS_DIR=%HERE%\model_bundle\models"

REM this folder's mlcat package goes first on the import path
if defined PYTHONPATH set "PYTHONPATH=%HERE%;%PYTHONPATH%"
if not defined PYTHONPATH set "PYTHONPATH=%HERE%"

set "PY=%HERE%\miniforge3\envs\fairchem_UMA_NEW\python.exe"
if exist "%PY%" goto run

REM no bundled runtime: use the first real "python" on PATH (skip the
REM Microsoft Store alias in WindowsApps, which only opens the Store)
set "PY="
for /f "delims=" %%P in ('where python 2^>nul') do call :pick "%%P"
if defined PY goto fallback
echo [mlcat] No bundled runtime found at:
echo [mlcat]     "%HERE%\miniforge3\envs\fairchem_UMA_NEW"
echo [mlcat] and no "python" on PATH.
echo [mlcat] Create the Python environment once ^(see README.md^):
echo [mlcat]     conda env create -f environment.yml
echo [mlcat]     conda activate mlcat
echo [mlcat] then start this launcher again from that prompt ^(or run: python -m mlcat^).
pause
endlocal
exit /b 1

:fallback
echo [mlcat] Bundled runtime not found - using the python on PATH:
echo [mlcat]     "%PY%"

:run
cd /d "%HERE%"
echo [mlcat] MLCAT_HOME=%MLCAT_HOME%
"%PY%" -m mlcat %*
if errorlevel 1 goto failed
endlocal
exit /b 0

:failed
echo [mlcat] mlcat exited with an error ^(see the messages above^).
echo [mlcat] If Python modules are missing, create the environment described in
echo [mlcat] README.md:  conda env create -f environment.yml
pause
endlocal
exit /b 1

:pick
if defined PY goto :eof
echo %~1| findstr /i /c:"WindowsApps" >nul && goto :eof
set "PY=%~1"
goto :eof
