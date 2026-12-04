@echo off
rem Double-click this file in File Explorer to open the Debate Arena window.
rem Type your question in the window; two agents debate it; the judge concludes.
chcp 65001 >nul
set PYTHONIOENCODING=utf-8
cd /d "%~dp0"

rem Start the Ollama server if it is not running yet.
curl -s http://127.0.0.1:11434/api/version >nul 2>&1
if errorlevel 1 (
    start "" /min "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" serve
    timeout /t 5 /nobreak >nul
)

start "" ".venv\Scripts\pythonw.exe" debate_gui.py
