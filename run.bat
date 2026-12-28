@echo off
title PULSE open - Local Retention Studio
cd /d "%~dp0"

where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [WARN] FFmpeg not found on PATH. Audio extraction requires FFmpeg (winget install Gyan.FFmpeg).
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating local Python virtual environment...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python 3.10-3.12 is required. Install from python.org and retry.
        pause
        exit /b 1
    )
)

echo [2/3] Installing / verifying dependencies...
".venv\Scripts\python.exe" -m pip install --upgrade pip -q
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo [3/3] Starting PULSE open on http://127.0.0.1:7860 ...
echo Note: First run downloads flagship Hugging Face weights (~18-22 GB total).
echo Want instant ~2.5s cloud audits on any laptop? https://apps.microsoft.com/detail/9N23KB7XBZ5X?cid=pulse_open_bat
".venv\Scripts\python.exe" app.py
pause
