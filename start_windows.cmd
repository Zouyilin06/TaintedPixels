@echo off
setlocal
cd /d "%~dp0"

if not defined TP_WORK_ROOT set "TP_WORK_ROOT=%USERPROFILE%\Documents\FOLDER D\tp-work"

set "TORCH_HOME=%TP_WORK_ROOT%\cache\torch"
set "HF_HOME=%TP_WORK_ROOT%\cache\huggingface"
set "TEMP=%TP_WORK_ROOT%\temp"
set "TMP=%TP_WORK_ROOT%\temp"

if not exist "%TEMP%" mkdir "%TEMP%"

echo Starting TaintedPixels Research Platform...
echo Workspace: %TP_WORK_ROOT%
echo Website: http://127.0.0.1:8001

python -c "import sys, types, pathlib; app = types.ModuleType('app'); app.__path__ = [str(pathlib.Path.cwd())]; sys.modules['app'] = app; import uvicorn; uvicorn.run('app.main:app', host='127.0.0.1', port=8001)"

pause