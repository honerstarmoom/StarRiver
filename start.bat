@echo off
cd /d "%~dp0"
call .venv\Scripts\python.exe run.py
if %errorlevel% neq 0 (
    echo.
    echo 启动失败，尝试使用系统 Python...
    python run.py
)
pause
