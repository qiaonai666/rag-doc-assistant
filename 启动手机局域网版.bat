@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1

set "PY_CMD=python"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sentence_transformers" >nul 2>nul && set "PY_CMD=.venv\Scripts\python.exe"
)

echo 正在启动 RAG 文档助手（手机局域网模式，同一 Wi-Fi 可访问）...
"%PY_CMD%" web_app.py --lan
pause
