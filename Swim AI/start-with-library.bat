@echo off
setlocal
cd /d "%~dp0"
if not exist "..\.venv\Scripts\python.exe" goto missing
if not exist "..\data\library.db" goto missing
set "SWIMAI_DATA=%CD%\..\data"
set "SWIMAI_DATABASE_URL="
"..\.venv\Scripts\python.exe" start.py
if errorlevel 1 pause
exit /b
:missing
echo Place this version one level inside the original SwimAI folder, next to its start.bat.
echo To use a fresh library instead, run start.bat in this folder.
pause
exit /b 1
