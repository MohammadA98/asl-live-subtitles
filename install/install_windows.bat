@echo off
REM ============================================================
REM  ASL Live Subtitles - one-click installer for Windows
REM  Double-click this file. It creates an isolated Python
REM  environment and a launcher on this folder's root.
REM ============================================================
setlocal
cd /d "%~dp0.."

echo.
echo  ASL Live Subtitles - installing...
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo  [!] Python was not found.
    echo      Please install Python 3.10-3.12 from https://www.python.org/downloads/
    echo      IMPORTANT: tick "Add python.exe to PATH" during installation,
    echo      then double-click this installer again.
    pause
    exit /b 1
)

python -c "import sys; sys.exit(0 if (3,9) <= sys.version_info[:2] <= (3,12) else 1)"
if errorlevel 1 (
    echo  [!] Your Python version is not supported (need 3.9 - 3.12).
    pause
    exit /b 1
)

if not exist .venv (
    echo  Creating environment...
    python -m venv .venv
)

echo  Installing packages (this can take a few minutes)...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip >nul
pip install -e .
if errorlevel 1 (
    echo  [!] Installation failed. Check your internet connection and retry.
    pause
    exit /b 1
)

> "ASL Live Subtitles.bat" (
    echo @echo off
    echo cd /d "%%~dp0"
    echo call .venv\Scripts\activate.bat
    echo start "" pythonw -m asl_subtitles
)

echo.
echo  ============================================
echo   Done! Double-click "ASL Live Subtitles.bat"
echo   in this folder to launch the app.
echo.
echo   For Zoom/Discord support, also install
echo   OBS Studio once: https://obsproject.com
echo   (open OBS, click "Start Virtual Camera",
echo   then close it - that installs the driver)
echo  ============================================
echo.
pause
