@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto fail
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto fail
".venv\Scripts\python.exe" run.py %*
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo Check the error above. Use 64-bit Python 3.12 with the Windows py launcher.
pause
exit /b 1
