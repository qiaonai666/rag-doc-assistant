@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1

set "PYW_CMD=pythonw"
if exist ".venv\Scripts\pythonw.exe" (
    ".venv\Scripts\python.exe" -c "import sentence_transformers" >nul 2>nul && set "PYW_CMD=.venv\Scripts\pythonw.exe"
)

start "" "%PYW_CMD%" web_app.py
