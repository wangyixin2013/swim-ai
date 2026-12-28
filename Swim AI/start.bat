@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Creating a separate local Python environment for SwimAI...
 python -m venv .venv
 if errorlevel 1 goto failed
)
if not exist ".venv\swimai-0.1.ready" (
 echo Installing the web app dependencies. No PyTorch installation is needed.
 ".venv\Scripts\python.exe" -m pip install -r requirements.txt
 if errorlevel 1 goto failed
 echo ready>".venv\swimai-0.1.ready"
)
".venv\Scripts\python.exe" start.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Setup or startup failed. See the message above and README.md.
pause
exit /b 1
