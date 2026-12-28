@echo off
cd /d "%~dp0"
if not exist ".gpuenv\Scripts\python.exe" (
  py -3.12 -m venv .gpuenv
  if errorlevel 1 goto fail
)
".gpuenv\Scripts\python.exe" -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
if errorlevel 1 goto fail
".gpuenv\Scripts\python.exe" -m pip install -r requirements-core.txt onnxruntime-gpu==1.22.0
if errorlevel 1 goto fail
".gpuenv\Scripts\python.exe" run.py %*
if errorlevel 1 goto fail
pause
exit /b 0
:fail
echo Check the error above. Use 64-bit Python 3.12 with the Windows py launcher.
pause
exit /b 1
