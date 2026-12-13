@echo off
cd /d "%~dp0"

set TORCH_HOME=D:\tp-work\cache\torch
set HF_HOME=D:\tp-work\cache\huggingface
set TEMP=D:\tp-work\temp
set TMP=D:\tp-work\temp

echo Starting TaintedPixels Research Platform...

"D:\tp-work\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000

pause
